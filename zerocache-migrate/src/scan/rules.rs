use std::sync::LazyLock;

use regex::Regex;
use serde::Serialize;

#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Confidence {
    Certain,
    Likely,
    Verify,
}

#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    ModelRef,
    VectorColumn,
    FunctionArg,
    MatchFunction,
    RpcCall,
    Index,
    EmbeddingDims,
}

#[derive(Serialize, Clone, Debug)]
pub struct Finding {
    pub kind: Kind,
    pub path: String,
    pub line: usize,
    pub text: String,
    pub confidence: Confidence,
    pub dims: Option<u32>,
    pub ty: Option<String>,
    pub model: Option<String>,
    pub detail: Option<String>,
}

const MODEL_DIMS: &[(&str, u32)] = &[
    ("text-embedding-3-small", 1536),
    ("text-embedding-3-large", 3072),
    ("text-embedding-ada-002", 1536),
    ("text-embedding-004", 768),
    ("gemini-embedding-001", 3072),
    ("mistral-embed", 1024),
    ("all-minilm-l6-v2", 384),
    ("all-mpnet-base-v2", 768),
];

static MODEL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(text-embedding-3-small|text-embedding-3-large|text-embedding-ada-002|text-embedding-004|gemini-embedding-[\w.-]+|mistral-embed|voyage-[\w.-]+|embed-(?:english|multilingual)(?:-light)?-v\d(?:\.\d)?|embed-v4\.0|nomic-embed-text[\w.-]*|baai/bge-[\w.-]+|bge-[\w-]+|all-minilm-l6-v2|all-mpnet-base-v2|amazon\.titan-embed[\w.:-]*)",
    )
    .expect("valid regex")
});
static VECTOR_TYPE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(vector|halfvec)\s*\(\s*(\d{1,5})\s*\)").expect("valid regex")
});
static DIMENSIONS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bdimensions?\s*[:=]\s*(\d{3,5})").expect("valid regex"));
static ORM_VECTOR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)\b(vector|halfvec)\s*\(\s*['"][^'"]*['"]\s*,\s*\{[^}]*\bdimensions\s*:\s*(\d{1,5})"#,
    )
    .expect("valid regex")
});
static HALFVEC_VARIABLE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bhalfvec\s*\(\s*[^)\s\d][^)]*\)").expect("valid regex"));
static DIM_SYMBOL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:\bVector\(\s*|\bdimensions?\s*[:=]\s*|\bdims?\s*=\s*)([A-Z][A-Z0-9_]{2,})\b")
        .expect("valid regex")
});
static FUNCTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bcreate\s+(?:or\s+replace\s+)?function\s+(?:[\w\x22]+\.)?([\w\x22]+)")
        .expect("valid regex")
});
static RPC: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)\.rpc\(\s*['"](match_\w+|\w*search\w*)['"]"#).expect("valid regex")
});
static INDEX_SQL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\busing\s+(hnsw|ivfflat)\s*\(\s*([\w\x22]+)\s*(?:(\w+_ops))?")
        .expect("valid regex")
});
static INDEX_ORM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)\.using\(\s*['"](hnsw|ivfflat)['"](?:[^)]*?['"](\w+_ops)['"])?"#)
        .expect("valid regex")
});

const FUNCTION_WINDOW: usize = 15;
const MIN_REAL_DIMS: u32 = 16;

fn model_dims(model: &str) -> Option<u32> {
    let m = model.to_ascii_lowercase();
    MODEL_DIMS.iter().find(|(n, _)| *n == m).map(|(_, d)| *d)
}

fn is_comment(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with("//") || t.starts_with('#') || t.starts_with("--") || t.starts_with('*')
}

fn is_test_path(path: &str) -> bool {
    let p = format!("/{}", path.to_ascii_lowercase());
    ["/test/", "/tests/", "/__tests__/", "/fixtures/", "/e2e/"]
        .iter()
        .any(|s| p.contains(s))
        || p.contains(".test.")
        || p.contains(".spec.")
}

fn clip(line: &str) -> String {
    let t = line.trim();
    if t.chars().count() > 160 {
        let mut s: String = t.chars().take(157).collect();
        s.push_str("...");
        s
    } else {
        t.to_string()
    }
}

pub fn scan_text(path: &str, content: &str) -> Vec<Finding> {
    let is_sql = path.to_ascii_lowercase().ends_with(".sql");
    let base = if is_sql {
        Confidence::Certain
    } else {
        Confidence::Likely
    };
    let test_path = is_test_path(path);
    let mut out = Vec::new();
    let mut in_function_until = 0usize;
    let mut current_fn: Option<String> = None;
    let mut fn_emitted = false;

    for (i, line) in content.lines().enumerate() {
        let n = i + 1;
        let commented = is_comment(line);
        let lower = line.to_ascii_lowercase();
        let header_ends =
            lower.contains("returns") || lower.contains("$$") || lower.contains("language ");
        let mut push = |kind, conf, dims, ty: Option<String>, model, detail| {
            out.push(Finding {
                kind,
                path: path.to_string(),
                line: n,
                text: clip(line),
                confidence: if commented || test_path {
                    Confidence::Verify
                } else {
                    conf
                },
                dims,
                ty,
                model,
                detail,
            });
        };

        if let Some(c) = FUNCTION.captures(line) {
            let name = c[1].trim_matches('"').to_string();
            in_function_until = n + FUNCTION_WINDOW;
            fn_emitted = name.to_ascii_lowercase().starts_with("match_");
            if fn_emitted {
                push(
                    Kind::MatchFunction,
                    base,
                    None,
                    None,
                    None,
                    Some(name.clone()),
                );
            }
            current_fn = Some(name);
        }

        for c in MODEL.captures_iter(line) {
            let Some(m) = c.get(1) else { continue };
            let quoted = line[..m.start()]
                .chars()
                .last()
                .is_some_and(|ch| matches!(ch, '\'' | '"' | '`'));
            let name = m.as_str().trim_end_matches(['.', '-', ':']).to_string();
            push(
                Kind::ModelRef,
                if quoted {
                    Confidence::Certain
                } else {
                    Confidence::Likely
                },
                model_dims(&name),
                None,
                Some(name),
                None,
            );
        }

        for c in VECTOR_TYPE.captures_iter(line) {
            let ty = c[1].to_ascii_lowercase();
            let dims: u32 = c[2].parse().unwrap_or(0);
            let kind = if n <= in_function_until && !is_sql_create_table(line) {
                Kind::FunctionArg
            } else {
                Kind::VectorColumn
            };
            let conf = if dims < MIN_REAL_DIMS {
                Confidence::Verify
            } else {
                base
            };
            push(kind, conf, Some(dims), Some(ty), None, None);
            let is_param = !lower.trim_start().starts_with("returns");
            if kind == Kind::FunctionArg && is_param && !fn_emitted {
                fn_emitted = true;
                push(
                    Kind::MatchFunction,
                    Confidence::Likely,
                    None,
                    None,
                    None,
                    current_fn.clone(),
                );
            }
        }

        if HALFVEC_VARIABLE.is_match(line) {
            push(
                Kind::VectorColumn,
                Confidence::Likely,
                None,
                Some("halfvec".into()),
                None,
                None,
            );
        }

        if let Some(c) = ORM_VECTOR.captures(line) {
            let ty = c[1].to_ascii_lowercase();
            push(
                Kind::VectorColumn,
                Confidence::Likely,
                c[2].parse().ok(),
                Some(ty),
                None,
                None,
            );
        } else if !VECTOR_TYPE.is_match(line) {
            if let Some(c) = DIMENSIONS.captures(line) {
                push(
                    Kind::EmbeddingDims,
                    Confidence::Likely,
                    c[1].parse().ok(),
                    None,
                    None,
                    None,
                );
            } else if let Some(c) = DIM_SYMBOL.captures(line) {
                push(
                    Kind::EmbeddingDims,
                    Confidence::Likely,
                    None,
                    None,
                    None,
                    Some(c[1].to_string()),
                );
            }
        }

        if let Some(c) = RPC.captures(line) {
            let name = c[1].to_string();
            let conf = if name.to_ascii_lowercase().starts_with("match_") {
                Confidence::Likely
            } else {
                Confidence::Verify
            };
            push(Kind::RpcCall, conf, None, None, None, Some(name));
        }

        if header_ends && n <= in_function_until {
            in_function_until = n;
        }

        if let Some(c) = INDEX_SQL.captures(line) {
            let method = c[1].to_ascii_lowercase();
            let ops = c.get(3).map(|m| m.as_str().to_ascii_lowercase());
            push(
                Kind::Index,
                base,
                None,
                None,
                None,
                Some(index_detail(&method, ops.as_deref())),
            );
        } else if let Some(c) = INDEX_ORM.captures(line) {
            let method = c[1].to_ascii_lowercase();
            let ops = c.get(2).map(|m| m.as_str().to_ascii_lowercase());
            push(
                Kind::Index,
                Confidence::Likely,
                None,
                None,
                None,
                Some(index_detail(&method, ops.as_deref())),
            );
        }
    }
    out
}

fn index_detail(method: &str, ops: Option<&str>) -> String {
    match ops {
        Some(o) => format!("{method}/{o}"),
        None => method.to_string(),
    }
}

fn is_sql_create_table(line: &str) -> bool {
    let l = line.to_ascii_lowercase();
    l.contains("create table") || l.contains("alter table")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(fs: &[Finding]) -> Vec<Kind> {
        fs.iter().map(|f| f.kind).collect()
    }

    #[test]
    fn sql_vector_column_is_certain_with_dims() {
        let fs = scan_text("db/schema.sql", "  embedding vector(1536),");
        assert_eq!(kinds(&fs), vec![Kind::VectorColumn]);
        assert_eq!(fs[0].dims, Some(1536));
        assert_eq!(fs[0].ty.as_deref(), Some("vector"));
        assert_eq!(fs[0].confidence, Confidence::Certain);
    }

    #[test]
    fn orm_vector_is_only_likely() {
        let fs = scan_text(
            "src/schema.ts",
            "embedding: vector('embedding', { dimensions: 1536 }),",
        );
        assert_eq!(fs.len(), 1);
        assert_eq!(fs[0].kind, Kind::VectorColumn);
        assert_eq!(fs[0].ty.as_deref(), Some("vector"));
        assert_eq!(fs[0].dims, Some(1536));
        let fs = scan_text("models.py", "embedding = Column(Vector(1536))");
        assert_eq!(fs[0].kind, Kind::VectorColumn);
        assert_eq!(fs[0].confidence, Confidence::Likely);
    }

    #[test]
    fn halfvec_type_is_captured() {
        let fs = scan_text("a.sql", "embedding halfvec(3072)");
        assert_eq!(fs[0].ty.as_deref(), Some("halfvec"));
        assert_eq!(fs[0].dims, Some(3072));
    }

    #[test]
    fn match_function_and_its_vector_argument() {
        let sql = "create or replace function match_documents (\n  query_embedding vector(1536),\n  match_count int\n) returns table (id bigint)";
        let fs = scan_text("fn.sql", sql);
        assert!(fs.iter().any(
            |f| f.kind == Kind::MatchFunction && f.detail.as_deref() == Some("match_documents")
        ));
        assert!(fs
            .iter()
            .any(|f| f.kind == Kind::FunctionArg && f.dims == Some(1536)));
        assert!(!fs.iter().any(|f| f.kind == Kind::VectorColumn));
    }

    #[test]
    fn any_function_taking_a_vector_is_a_search_function() {
        let sql = "create or replace function pg_search (\n  query_embedding vector(1536),\n  k int\n) returns table (id bigint)";
        let fs = scan_text("fn.sql", sql);
        let m: Vec<_> = fs
            .iter()
            .filter(|f| f.kind == Kind::MatchFunction)
            .collect();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].detail.as_deref(), Some("pg_search"));
        assert_eq!(m[0].confidence, Confidence::Likely);
    }

    #[test]
    fn return_type_and_local_variables_do_not_make_a_search_function() {
        let sql = "create function embed_text(txt text)\nreturns vector(768) as $$\ndeclare\n  v vector(768);\nbegin\n  return v;\nend $$ language plpgsql;";
        let fs = scan_text("f.sql", sql);
        assert!(!fs.iter().any(|f| f.kind == Kind::MatchFunction), "{fs:#?}");
    }

    #[test]
    fn findings_in_test_code_are_only_verify() {
        for p in [
            "src/__tests__/a.ts",
            "web/a.test.ts",
            "tests/seed.py",
            "e2e/db.sql",
            "src/fixtures/s.sql",
            "app/a.spec.tsx",
        ] {
            let fs = scan_text(p, "e vector(1536)");
            assert_eq!(fs[0].confidence, Confidence::Verify, "{p}");
        }
        let fs = scan_text("src/latest/schema.sql", "e vector(1536)");
        assert_eq!(fs[0].confidence, Confidence::Certain);
    }

    #[test]
    fn symbolic_dimensions_are_reported_without_a_number() {
        for line in [
            "Column(\"embedding\", Vector(VECTOR_DIM), nullable=False)",
            "embedding: vector(\"embedding\", { dimensions: EMBEDDING_DIMENSIONS }),",
            "store = PGVector(dim=EMBEDDING_DIM)",
        ] {
            let fs = scan_text("a.py", line);
            assert_eq!(fs.len(), 1, "{line}: {fs:#?}");
            assert_eq!(fs[0].kind, Kind::EmbeddingDims);
            assert_eq!(fs[0].dims, None);
            assert_eq!(fs[0].confidence, Confidence::Likely);
            assert!(fs[0]
                .detail
                .as_deref()
                .unwrap()
                .starts_with(|c: char| c.is_ascii_uppercase()));
        }
        assert!(scan_text("a.py", "x = Vector(ctx)").is_empty());
    }

    #[test]
    fn halfvec_with_a_variable_dimension_is_still_halfvec() {
        for line in [
            "(embedding::halfvec({embedding_dim}))",
            "return f\"halfvec({self.dim})\"",
        ] {
            let fs = scan_text("db.py", line);
            let h: Vec<_> = fs
                .iter()
                .filter(|f| f.ty.as_deref() == Some("halfvec"))
                .collect();
            assert_eq!(h.len(), 1, "{line}: {fs:#?}");
            assert_eq!(h[0].dims, None);
            assert_eq!(h[0].confidence, Confidence::Likely);
        }
    }

    #[test]
    fn match_function_is_not_reported_twice() {
        let sql = "create function match_docs (\n  q vector(8),\n  r vector(8)\n)";
        let fs = scan_text("fn.sql", sql);
        assert_eq!(
            fs.iter().filter(|f| f.kind == Kind::MatchFunction).count(),
            1
        );
    }

    #[test]
    fn column_after_function_window_is_a_column_again() {
        let mut sql = String::from("create function f() returns int as $$ select 1 $$;\n");
        sql.push_str(&"\n".repeat(20));
        sql.push_str("alter table docs add column e vector(768);");
        let fs = scan_text("m.sql", &sql);
        assert_eq!(kinds(&fs), vec![Kind::VectorColumn]);
    }

    #[test]
    fn model_quoted_is_certain_prose_is_likely_comment_is_verify() {
        let q = scan_text("a.ts", "const model = 'text-embedding-3-small';");
        assert_eq!(q[0].confidence, Confidence::Certain);
        assert_eq!(q[0].dims, Some(1536));
        let p = scan_text("a.ts", "uses text-embedding-3-large for docs");
        assert_eq!(p[0].confidence, Confidence::Likely);
        assert_eq!(p[0].dims, Some(3072));
        let c = scan_text("a.ts", "// model: \"text-embedding-3-small\"");
        assert_eq!(c[0].confidence, Confidence::Verify);
    }

    #[test]
    fn unknown_model_has_no_dims() {
        let fs = scan_text("a.py", "model = \"voyage-3-large\"");
        assert_eq!(fs[0].kind, Kind::ModelRef);
        assert_eq!(fs[0].dims, None);
    }

    #[test]
    fn rpc_call_detected_in_ts_and_python() {
        let ts = scan_text(
            "a.ts",
            "await supabase.rpc('match_documents', { query_embedding })",
        );
        assert_eq!(ts[0].kind, Kind::RpcCall);
        assert_eq!(ts[0].confidence, Confidence::Likely);
        let py = scan_text("a.py", "supabase.rpc(\"match_chunks\", params)");
        assert_eq!(py[0].detail.as_deref(), Some("match_chunks"));
    }

    #[test]
    fn sql_hnsw_index_with_opclass() {
        let fs = scan_text(
            "i.sql",
            "create index on docs using hnsw (embedding vector_cosine_ops);",
        );
        assert_eq!(fs[0].kind, Kind::Index);
        assert_eq!(fs[0].detail.as_deref(), Some("hnsw/vector_cosine_ops"));
        assert_eq!(fs[0].confidence, Confidence::Certain);
    }

    #[test]
    fn ivfflat_without_opclass_is_still_found() {
        let fs = scan_text("i.sql", "CREATE INDEX ON docs USING ivfflat (embedding);");
        assert_eq!(fs[0].detail.as_deref(), Some("ivfflat"));
    }

    #[test]
    fn drizzle_hnsw_index() {
        let fs = scan_text(
            "s.ts",
            "index('i').using('hnsw', t.embedding.op('vector_cosine_ops')),",
        );
        assert_eq!(fs[0].kind, Kind::Index);
        assert_eq!(fs[0].detail.as_deref(), Some("hnsw/vector_cosine_ops"));
        assert_eq!(fs[0].confidence, Confidence::Likely);
    }

    #[test]
    fn commented_sql_is_downgraded_to_verify() {
        let fs = scan_text("a.sql", "-- embedding vector(1536)");
        assert_eq!(fs[0].confidence, Confidence::Verify);
    }

    #[test]
    fn model_name_drops_trailing_punctuation() {
        let fs = scan_text("a.md.py", "# see gemini-embedding-001.");
        assert_eq!(fs[0].model.as_deref(), Some("gemini-embedding-001"));
    }

    #[test]
    fn toy_dimensions_are_only_verify() {
        let fs = scan_text("t.sql", "e vector(3)");
        assert_eq!(fs[0].confidence, Confidence::Verify);
    }

    #[test]
    fn plain_text_yields_nothing() {
        assert!(scan_text("a.ts", "const x = 1; // nothing here").is_empty());
    }
}
