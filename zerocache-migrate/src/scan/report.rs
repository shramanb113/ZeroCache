use std::collections::BTreeSet;
use std::fmt::Write;

use serde::Serialize;

use super::rules::{Confidence, Finding, Kind};
use super::{distinct_models, ScanReport};

const VECTOR_INDEX_MAX: u32 = 2000;
const HALFVEC_INDEX_MAX: u32 = 4000;
const MAX_SITES_SHOWN: usize = 10;

#[derive(Serialize, Clone, Debug)]
pub struct Hazard {
    pub id: &'static str,
    pub title: String,
    pub detail: String,
    pub confidence: Confidence,
    pub sites: Vec<String>,
}

fn site(f: &Finding) -> String {
    format!("{}:{}", f.path, f.line)
}

fn live(f: &&Finding) -> bool {
    f.confidence != Confidence::Verify
}

pub fn derive_hazards(findings: &[Finding]) -> Vec<Hazard> {
    let mut out = Vec::new();

    let indexes: Vec<&Finding> = findings
        .iter()
        .filter(|f| f.kind == Kind::Index)
        .filter(live)
        .collect();
    let plain_vector: Vec<&Finding> = findings
        .iter()
        .filter(|f| f.kind == Kind::VectorColumn)
        .filter(|f| f.ty.as_deref() == Some("vector"))
        .filter(live)
        .collect();

    if !indexes.is_empty() && !plain_vector.is_empty() {
        let over = plain_vector
            .iter()
            .any(|f| f.dims.unwrap_or(0) > VECTOR_INDEX_MAX);
        out.push(Hazard {
            id: "index-dimension-limit",
            title: "Moving to a model above 2,000 dimensions needs halfvec or fewer dimensions".into(),
            detail: if over {
                "A `vector` column above 2,000 dims sits next to an HNSW/IVFFlat index; pgvector rejects that index, so verify this schema is what is actually deployed.".into()
            } else {
                "`vector` columns with an HNSW/IVFFlat index cap at 2,000 dims. A model like text-embedding-3-large (3,072) ingests fine and then fails at CREATE INDEX. Use `halfvec` (up to 4,000) or the model's `dimensions` parameter.".into()
            },
            confidence: Confidence::Likely,
            sites: indexes.iter().map(|f| site(f)).collect(),
        });
    }

    let big_half: Vec<&Finding> = findings
        .iter()
        .filter(|f| f.ty.as_deref() == Some("halfvec") && f.dims.unwrap_or(0) > HALFVEC_INDEX_MAX)
        .filter(live)
        .collect();
    if !big_half.is_empty() {
        out.push(Hazard {
            id: "halfvec-dimension-limit",
            title: "`halfvec` above 4,000 dimensions cannot be indexed".into(),
            detail: "pgvector's HNSW/IVFFlat indexes cap `halfvec` at 4,000 dims. Reduce the model's output dimensions or search without an index.".into(),
            confidence: Confidence::Certain,
            sites: big_half.iter().map(|f| site(f)).collect(),
        });
    }

    let dim_sites: BTreeSet<String> = findings
        .iter()
        .filter(|f| {
            matches!(
                f.kind,
                Kind::VectorColumn | Kind::FunctionArg | Kind::EmbeddingDims
            )
        })
        .filter(live)
        .filter(|f| f.dims.is_some())
        .map(site)
        .collect();
    if dim_sites.len() >= 2 {
        out.push(Hazard {
            id: "dimension-hardcoded",
            title: format!("Embedding dimension is hardcoded in {} places", dim_sites.len()),
            detail: "Every site that encodes the dimension changes with the model. Column types, function arguments and ORM definitions must move together at the switch.".into(),
            confidence: Confidence::Certain,
            sites: dim_sites.into_iter().collect(),
        });
    }

    let search: Vec<&Finding> = findings
        .iter()
        .filter(|f| matches!(f.kind, Kind::MatchFunction | Kind::RpcCall))
        .filter(live)
        .collect();
    if !search.is_empty() {
        out.push(Hazard {
            id: "search-interface-must-change",
            title: format!("{} search function/RPC site(s) depend on the current vector type", search.len()),
            detail: "Functions like match_documents take a `vector(N)` argument and are called by name from application code. Both sides change at the switch.".into(),
            confidence: Confidence::Likely,
            sites: search.iter().map(|f| site(f)).collect(),
        });
    }

    let opclass: Vec<&Finding> = indexes
        .iter()
        .copied()
        .filter(|f| f.detail.as_deref().is_some_and(|d| d.contains("/vector_")))
        .collect();
    if !opclass.is_empty() {
        out.push(Hazard {
            id: "index-opclass-recreate",
            title: "Indexes use `vector_*_ops` operator classes".into(),
            detail: "Switching to `halfvec` needs the matching `halfvec_*_ops` class on a new index. The old index cannot be reused.".into(),
            confidence: Confidence::Likely,
            sites: opclass.iter().map(|f| site(f)).collect(),
        });
    }

    let models = distinct_models(findings);
    if models.len() > 1 {
        out.push(Hazard {
            id: "multiple-models",
            title: format!("{} different embedding models are referenced", models.len()),
            detail: format!(
                "Confirm which one produced the stored vectors: {}.",
                models.into_iter().collect::<Vec<_>>().join(", ")
            ),
            confidence: Confidence::Verify,
            sites: findings
                .iter()
                .filter(|f| f.kind == Kind::ModelRef)
                .filter(live)
                .map(site)
                .collect(),
        });
    }

    out
}

fn conf(c: Confidence) -> &'static str {
    match c {
        Confidence::Certain => "certain",
        Confidence::Likely => "likely",
        Confidence::Verify => "verify",
    }
}

fn kind_title(k: Kind) -> &'static str {
    match k {
        Kind::ModelRef => "Embedding models",
        Kind::VectorColumn => "Vector columns",
        Kind::FunctionArg => "Vector function arguments",
        Kind::MatchFunction => "Match functions",
        Kind::RpcCall => "RPC calls",
        Kind::Index => "Vector indexes",
        Kind::EmbeddingDims => "Dimension parameters",
    }
}

pub fn render_markdown(r: &ScanReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "# Embedding migration scan\n");
    let _ = writeln!(
        s,
        "Scanned {} files under `{}` ({} skipped: unreadable or over 1 MB). Pattern-based: every finding carries a confidence label, and `verify` means check it by hand.\n",
        r.files_scanned, r.root, r.files_skipped
    );

    let _ = writeln!(s, "## Hazards\n");
    if r.hazards.is_empty() {
        let _ = writeln!(s, "None found.\n");
    }
    for h in &r.hazards {
        let _ = writeln!(
            s,
            "### {} ({})\n\n{}\n",
            h.title,
            conf(h.confidence),
            h.detail
        );
        for site in h.sites.iter().take(MAX_SITES_SHOWN) {
            let _ = writeln!(s, "- `{site}`");
        }
        if h.sites.len() > MAX_SITES_SHOWN {
            let _ = writeln!(s, "- ...and {} more", h.sites.len() - MAX_SITES_SHOWN);
        }
        let _ = writeln!(s);
    }

    let _ = writeln!(s, "## Findings\n");
    let kinds = [
        Kind::ModelRef,
        Kind::VectorColumn,
        Kind::FunctionArg,
        Kind::MatchFunction,
        Kind::RpcCall,
        Kind::Index,
        Kind::EmbeddingDims,
    ];
    for k in kinds {
        let fs: Vec<&Finding> = r.findings.iter().filter(|f| f.kind == k).collect();
        if fs.is_empty() {
            continue;
        }
        let _ = writeln!(s, "### {} ({})\n", kind_title(k), fs.len());
        for f in fs {
            let _ = writeln!(
                s,
                "- `{}:{}` [{}] `{}`",
                f.path,
                f.line,
                conf(f.confidence),
                f.text
            );
        }
        let _ = writeln!(s);
    }
    s
}
