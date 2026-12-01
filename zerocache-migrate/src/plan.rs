use std::fmt::Write;
use std::sync::LazyLock;

use regex::Regex;
use sqlx::Row;

use crate::migration::ident;
use crate::{Db, MigrateError, MigrationSpec, VectorType};

const MAX_DIMS: u32 = 16_000;
const VECTOR_INDEX_MAX: u32 = 2_000;
const HALFVEC_INDEX_MAX: u32 = 4_000;
const MIN_POSTGRES: i64 = 140_000;
const MIN_PGVECTOR_FOR_HALFVEC: (u32, u32) = (0, 7);

static INDEX_METHOD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)using\s+(hnsw|ivfflat)\b").expect("valid regex"));
static INDEX_OPS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b((?:vector|halfvec|sparsevec|bit)_\w+_ops)\b").expect("valid regex")
});
static OPCLASS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:vector|halfvec)_(.+_ops)$").expect("valid regex"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Clone, Debug)]
pub struct Problem {
    pub severity: Severity,
    pub code: &'static str,
    pub message: String,
}

fn problem(severity: Severity, code: &'static str, message: impl Into<String>) -> Problem {
    Problem {
        severity,
        code,
        message: message.into(),
    }
}

#[derive(Clone, Debug)]
pub struct PlanOptions {
    pub price_per_million_tokens: Option<f64>,
    pub chars_per_token: f64,
    pub requests_per_minute: u32,
    pub tokens_per_minute: u64,
    pub batch_size: usize,
}

impl Default for PlanOptions {
    fn default() -> Self {
        PlanOptions {
            price_per_million_tokens: None,
            chars_per_token: 4.0,
            requests_per_minute: 3000,
            tokens_per_minute: 1_000_000,
            batch_size: 256,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub rows: i64,
    pub total_chars: i64,
    pub est_tokens: u64,
    pub est_cost_usd: Option<f64>,
    pub price_note: String,
    pub requests: u64,
    pub eta_minutes: f64,
    pub existing_index: Option<String>,
    pub planned_index: Option<String>,
    pub problems: Vec<Problem>,
    pub grants: Vec<String>,
    pub postgres_version: String,
    pub pgvector_version: Option<String>,
}

impl Plan {
    pub fn has_errors(&self) -> bool {
        self.problems.iter().any(|p| p.severity == Severity::Error)
    }

    pub fn render(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "Migration plan\n");
        let _ = writeln!(s, "Rows with text: {}", self.rows);
        let _ = writeln!(
            s,
            "About {} tokens ({} characters)",
            self.est_tokens, self.total_chars
        );
        match self.est_cost_usd {
            Some(c) => {
                let _ = writeln!(s, "Estimated cost: ${c:.2} ({})", self.price_note);
            }
            None => {
                let _ = writeln!(s, "Estimated cost: unknown ({})", self.price_note);
            }
        }
        let _ = writeln!(
            s,
            "Estimated time: about {:.1} minutes ({} requests)",
            self.eta_minutes, self.requests
        );
        let _ = writeln!(
            s,
            "Postgres {}, pgvector {}",
            self.postgres_version,
            self.pgvector_version.as_deref().unwrap_or("not installed")
        );
        match (&self.existing_index, &self.planned_index) {
            (Some(old), Some(new)) => {
                let _ = writeln!(s, "Your index today: {old}. The new one will be: {new}.");
            }
            (Some(old), None) => {
                let _ = writeln!(
                    s,
                    "Your index today: {old}. Check the operator class by hand."
                );
            }
            _ => {
                let _ = writeln!(s, "No vector index found on this table.");
            }
        }
        if self.problems.is_empty() {
            let _ = writeln!(s, "\nNo problems found.");
        } else {
            let _ = writeln!(s);
            for p in &self.problems {
                let tag = if p.severity == Severity::Error {
                    "Problem"
                } else {
                    "Heads up"
                };
                let _ = writeln!(s, "{tag}: {}", p.message);
            }
        }
        let _ = writeln!(
            s,
            "\nTo run this with limited permissions, create a role like this:\n"
        );
        for g in &self.grants {
            let _ = writeln!(s, "  {g}");
        }
        s
    }
}

pub(crate) fn known_price(model: &str) -> Option<f64> {
    match model.to_ascii_lowercase().as_str() {
        "text-embedding-3-small" => Some(0.02),
        "text-embedding-3-large" => Some(0.13),
        "text-embedding-ada-002" => Some(0.10),
        _ => None,
    }
}

pub(crate) fn estimate(rows: i64, chars: i64, o: &PlanOptions) -> (u64, Option<f64>, u64, f64) {
    let tokens = (chars as f64 / o.chars_per_token).ceil() as u64;
    let cost = o
        .price_per_million_tokens
        .map(|p| tokens as f64 / 1_000_000.0 * p);
    let requests = (rows.max(0) as u64).div_ceil(o.batch_size.max(1) as u64);
    let by_tokens = tokens as f64 / o.tokens_per_minute.max(1) as f64;
    let by_requests = requests as f64 / o.requests_per_minute.max(1) as f64;
    (tokens, cost, requests, by_tokens.max(by_requests))
}

pub(crate) fn check_dimensions(ty: VectorType, dims: u32) -> Vec<Problem> {
    if dims > MAX_DIMS {
        return vec![problem(
            Severity::Error,
            "dimension-too-large",
            format!("{dims} dimensions is more than pgvector can store ({MAX_DIMS}). Ask the model for fewer dimensions."),
        )];
    }
    match ty {
        VectorType::Vector if dims > VECTOR_INDEX_MAX => vec![problem(
            Severity::Error,
            "index-dimension-limit",
            format!("a `vector` column can only be indexed up to {VECTOR_INDEX_MAX} dimensions, and this model gives {dims}. Use halfvec (indexes up to {HALFVEC_INDEX_MAX}) or ask the model for fewer dimensions. Otherwise the copy would finish and the index would fail at the very end."),
        )],
        VectorType::Halfvec if dims > HALFVEC_INDEX_MAX => vec![problem(
            Severity::Error,
            "halfvec-dimension-limit",
            format!("a `halfvec` column can only be indexed up to {HALFVEC_INDEX_MAX} dimensions, and this model gives {dims}. Ask the model for fewer dimensions."),
        )],
        _ => Vec::new(),
    }
}

pub(crate) fn matching_opclass(old: &str, new_type: VectorType) -> Option<String> {
    let c = OPCLASS.captures(old)?;
    let prefix = match new_type {
        VectorType::Vector => "vector",
        VectorType::Halfvec => "halfvec",
    };
    Some(format!("{prefix}_{}", &c[1]))
}

pub(crate) fn version_at_least(version: &str, min: (u32, u32)) -> bool {
    let mut parts = version.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    let have = (parts.next().unwrap_or(0), parts.next().unwrap_or(0));
    have >= min
}

pub async fn plan(db: &Db, spec: &MigrationSpec, opts: &PlanOptions) -> Result<Plan, MigrateError> {
    let schema = ident(&spec.schema)?;
    let table = ident(&spec.table)?;
    ident(&spec.id_column)?;
    let text = ident(&spec.text_column)?;
    let src = format!("{schema}.{table}");
    let pool = db.pool();
    let mut problems = check_dimensions(spec.new_type, spec.new_dims);

    let pg_num: i64 = sqlx::query("show server_version_num")
        .fetch_one(pool)
        .await?
        .get::<String, _>(0)
        .parse()
        .unwrap_or(0);
    let postgres_version: String = sqlx::query("show server_version")
        .fetch_one(pool)
        .await?
        .get(0);
    if pg_num < MIN_POSTGRES {
        problems.push(problem(
            Severity::Error,
            "old-postgres",
            "Postgres 14 or newer is needed.",
        ));
    }

    let pgvector_version: Option<String> =
        sqlx::query("select extversion::text from pg_extension where extname = 'vector'")
            .fetch_optional(pool)
            .await?
            .map(|r| r.get(0));
    match &pgvector_version {
        None => problems.push(problem(
            Severity::Error,
            "pgvector-missing",
            "The pgvector extension is not installed in this database.",
        )),
        Some(v)
            if spec.new_type == VectorType::Halfvec
                && !version_at_least(v, MIN_PGVECTOR_FOR_HALFVEC) =>
        {
            problems.push(problem(
                Severity::Error,
                "pgvector-too-old",
                format!("pgvector {v} is too old for halfvec. Version 0.7.0 or newer is needed."),
            ));
        }
        _ => {}
    }

    let counts = sqlx::query(&format!(
        "select count(t.{text}), coalesce(sum(length(t.{text})), 0)::bigint, count(*) from {src} t"
    ))
    .fetch_one(pool)
    .await?;
    let rows: i64 = counts.get(0);
    let total_chars: i64 = counts.get(1);
    let all_rows: i64 = counts.get(2);
    if all_rows == 0 {
        problems.push(problem(
            Severity::Warning,
            "no-rows",
            "The table has no rows.",
        ));
    } else if all_rows > rows {
        problems.push(problem(
            Severity::Warning,
            "rows-without-text",
            format!(
                "{} rows have no text and will not get a vector.",
                all_rows - rows
            ),
        ));
    }

    let (est_tokens, mut est_cost, requests, eta_minutes) = estimate(rows, total_chars, opts);
    let mut price_note = "price set by you".to_string();
    if opts.price_per_million_tokens.is_none() {
        match known_price(&spec.new_model) {
            Some(p) => {
                est_cost = Some(est_tokens as f64 / 1_000_000.0 * p);
                price_note =
                    format!("default ${p} per million tokens for this model, check your own price");
            }
            None => {
                price_note = "no default price for this model, pass a price to see a cost".into()
            }
        }
    }

    let index_row = sqlx::query(
        "select indexdef from pg_indexes where schemaname = $1 and tablename = $2 \
         and (indexdef ilike '%using hnsw%' or indexdef ilike '%using ivfflat%') limit 1",
    )
    .bind(&spec.schema)
    .bind(&spec.table)
    .fetch_optional(pool)
    .await?;
    let (mut existing_index, mut planned_index) = (None, None);
    if let Some(r) = index_row {
        let def: String = r.get(0);
        if let Some(m) = INDEX_METHOD.captures(&def) {
            let method = m[1].to_ascii_lowercase();
            match INDEX_OPS.captures(&def).map(|c| c[1].to_ascii_lowercase()) {
                Some(ops) => {
                    planned_index =
                        matching_opclass(&ops, spec.new_type).map(|n| format!("{method} with {n}"));
                    existing_index = Some(format!("{method} with {ops}"));
                }
                None => existing_index = Some(method),
            }
        }
    }

    let database: String = sqlx::query("select current_database()::text")
        .fetch_one(pool)
        .await?
        .get(0);
    let grants = vec![
        "create role zerocache_migrate login password '<choose a password>';".to_string(),
        format!(
            "grant create on database \"{}\" to zerocache_migrate;",
            database.replace('"', "")
        ),
        format!("grant usage on schema {schema} to zerocache_migrate;"),
        format!("grant select on {src} to zerocache_migrate;"),
    ];

    Ok(Plan {
        rows,
        total_chars,
        est_tokens,
        est_cost_usd: est_cost,
        price_note,
        requests,
        eta_minutes,
        existing_index,
        planned_index,
        problems,
        grants,
        postgres_version,
        pgvector_version,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_over_2000_dims_cannot_be_indexed() {
        let p = check_dimensions(VectorType::Vector, 3072);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].code, "index-dimension-limit");
        assert_eq!(p[0].severity, Severity::Error);
        assert!(p[0].message.contains("halfvec"));
    }

    #[test]
    fn limits_are_inclusive() {
        assert!(check_dimensions(VectorType::Vector, 2000).is_empty());
        assert!(check_dimensions(VectorType::Halfvec, 4000).is_empty());
        assert_eq!(
            check_dimensions(VectorType::Halfvec, 4001)[0].code,
            "halfvec-dimension-limit"
        );
    }

    #[test]
    fn nothing_can_exceed_16000() {
        let p = check_dimensions(VectorType::Halfvec, 16001);
        assert!(p.iter().any(|x| x.code == "dimension-too-large"));
    }

    #[test]
    fn index_opclass_follows_the_new_type() {
        assert_eq!(
            matching_opclass("vector_cosine_ops", VectorType::Halfvec).as_deref(),
            Some("halfvec_cosine_ops")
        );
        assert_eq!(
            matching_opclass("halfvec_l2_ops", VectorType::Vector).as_deref(),
            Some("vector_l2_ops")
        );
        assert_eq!(
            matching_opclass("bit_hamming_ops", VectorType::Vector),
            None
        );
    }

    #[test]
    fn versions_compare_by_number_not_text() {
        assert!(version_at_least("0.7.0", (0, 7)));
        assert!(version_at_least("0.10.1", (0, 7)));
        assert!(!version_at_least("0.6.2", (0, 7)));
        assert!(version_at_least("1.0", (0, 7)));
    }

    #[test]
    fn cost_and_time_follow_the_numbers() {
        let o = PlanOptions {
            price_per_million_tokens: Some(0.13),
            chars_per_token: 4.0,
            requests_per_minute: 100,
            tokens_per_minute: 1_000_000,
            batch_size: 10,
        };
        let (tokens, cost, requests, eta) = estimate(1000, 4_000_000, &o);
        assert_eq!(tokens, 1_000_000);
        assert!((cost.unwrap() - 0.13).abs() < 1e-9);
        assert_eq!(requests, 100);
        assert!((eta - 1.0).abs() < 1e-9);
    }

    #[test]
    fn request_limit_can_be_the_slower_one() {
        let o = PlanOptions {
            price_per_million_tokens: None,
            chars_per_token: 4.0,
            requests_per_minute: 10,
            tokens_per_minute: 10_000_000,
            batch_size: 1,
        };
        let (_, cost, requests, eta) = estimate(100, 400, &o);
        assert!(cost.is_none());
        assert_eq!(requests, 100);
        assert!((eta - 10.0).abs() < 1e-9);
    }

    #[test]
    fn known_models_have_a_default_price() {
        assert!(known_price("text-embedding-3-small").is_some());
        assert!(known_price("some-private-model").is_none());
    }
}
