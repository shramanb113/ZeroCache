use std::collections::HashMap;

use sqlx::Row;
use zerocache_core::{canonicalize_text, normalize_text};
use zerocache_ports::{EmbeddingProvider, ProviderError, ProviderUsage};

use crate::migration::{ident, side_table};
use crate::throttle::Throttle;
use crate::{Db, MigrateError};

#[derive(Clone, Debug)]
pub struct BackfillOpts {
    pub batch_size: usize,
    pub progress: Option<fn(u64)>,
    pub requests_per_minute: u32,
    pub tokens_per_minute: u64,
    /// Tries per page when the provider answers 429 or a server error.
    pub max_attempts: u32,
    /// First wait before a retry, doubled each time, with jitter.
    pub retry_base_ms: u64,
}

impl Default for BackfillOpts {
    fn default() -> Self {
        BackfillOpts {
            batch_size: 256,
            progress: None,
            requests_per_minute: 3000,
            tokens_per_minute: 1_000_000,
            max_attempts: 6,
            retry_base_ms: 1000,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BackfillReport {
    pub rows_embedded: u64,
}

struct Job {
    schema: String,
    table: String,
    id_column: String,
    text_column: String,
    new_model: String,
    new_dims: usize,
    new_type: String,
    checkpoint: Option<String>,
}

pub fn source_hash(text: &str) -> Vec<u8> {
    blake3::hash(canonicalize_text(text).as_bytes())
        .as_bytes()
        .to_vec()
}

fn vector_literal(v: &[f32]) -> String {
    let items: Vec<String> = v.iter().map(|x| x.to_string()).collect();
    format!("[{}]", items.join(","))
}

async fn load(db: &Db, id: i64) -> Result<Job, MigrateError> {
    let r = sqlx::query(
        "select schema_name, table_name, id_column, text_column, new_model, new_dims, new_type, checkpoint_id \
         from zerocache.migrations where id = $1",
    )
    .bind(id)
    .fetch_optional(db.pool())
    .await?
    .ok_or_else(|| MigrateError::NotFound(format!("migration {id}")))?;
    let new_type: String = r.get(6);
    if new_type != "vector" && new_type != "halfvec" {
        return Err(MigrateError::InvalidIdentifier(new_type));
    }
    let job = Job {
        schema: r.get(0),
        table: r.get(1),
        id_column: r.get(2),
        text_column: r.get(3),
        new_model: r.get(4),
        new_dims: r.get::<i32, _>(5) as usize,
        new_type,
        checkpoint: r.get(7),
    };
    for name in [&job.schema, &job.table, &job.id_column, &job.text_column] {
        ident(name)?;
    }
    Ok(job)
}

fn worth_retrying(e: &ProviderError) -> bool {
    matches!(e.status_hint(), Some(429) | Some(500..=599))
}

async fn embed_with_retry(
    provider: &dyn EmbeddingProvider,
    api_key: &str,
    model: &str,
    texts: &[String],
    opts: &BackfillOpts,
) -> Result<(Vec<Vec<f32>>, ProviderUsage), ProviderError> {
    let mut attempt = 0;
    loop {
        attempt += 1;
        match provider.embed_batch(api_key, model, texts).await {
            Err(e) if worth_retrying(&e) && attempt < opts.max_attempts => {
                let base = opts.retry_base_ms.saturating_mul(1 << (attempt - 1).min(6));
                let jitter = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| u64::from(d.subsec_nanos()) % (base / 2 + 1))
                    .unwrap_or(0);
                tokio::time::sleep(std::time::Duration::from_millis(base + jitter)).await;
            }
            other => return other,
        }
    }
}

pub async fn backfill(
    db: &Db,
    migration_id: i64,
    provider: &dyn EmbeddingProvider,
    api_key: &str,
    opts: &BackfillOpts,
) -> Result<BackfillReport, MigrateError> {
    let job = load(db, migration_id).await?;
    let src = format!("{}.{}", ident(&job.schema)?, ident(&job.table)?);
    let side = format!("zerocache.{}", ident(&side_table(&job.table))?);
    let (idc, txtc) = (ident(&job.id_column)?, ident(&job.text_column)?);
    let id_type: String = sqlx::query(
        "select format_type(atttypid, null) from pg_attribute          where attrelid = $1::regclass and attname = $2",
    )
    .bind(&src)
    .bind(&job.id_column)
    .fetch_one(db.pool())
    .await?
    .get(0);

    let page_sql = format!(
        "select t.{idc}::text, t.{txtc} from {src} t \
         where t.{txtc} is not null \
           and ($2::text is null or t.{idc} > $2::{id_type})            and not exists (select 1 from {side} s where s.id = t.{idc}) \
         order by t.{idc} limit $1"
    );
    let insert_sql = format!(
        "insert into {side} (id, embedding, src_hash, model) \
         select u.id::{id_type}, u.emb::{}({}), u.h, $4 \
         from unnest($1::text[], $2::text[], $3::bytea[]) as u(id, emb, h) \
         on conflict (id) do nothing",
        job.new_type, job.new_dims
    );

    let mut report = BackfillReport::default();
    let mut cursor = job.checkpoint.clone();
    let mut throttle = Throttle::new(opts.requests_per_minute, opts.tokens_per_minute);
    loop {
        let rows = sqlx::query(&page_sql)
            .bind(opts.batch_size as i64)
            .bind(&cursor)
            .fetch_all(db.pool())
            .await?;
        if rows.is_empty() {
            return Ok(report);
        }
        let page: Vec<(String, String)> = rows.iter().map(|r| (r.get(0), r.get(1))).collect();

        let mut unique: Vec<String> = Vec::new();
        let mut index_of: HashMap<String, usize> = HashMap::new();
        let provider_texts: Vec<String> = page.iter().map(|(_, t)| normalize_text(t)).collect();
        for t in &provider_texts {
            index_of.entry(t.clone()).or_insert_with(|| {
                unique.push(t.clone());
                unique.len() - 1
            });
        }
        let est_tokens = unique.iter().map(|t| t.len() as u64 / 4 + 1).sum();
        throttle.acquire(est_tokens).await;
        let (vectors, _usage) = embed_with_retry(provider, api_key, &job.new_model, &unique, opts)
            .await
            .map_err(|e| MigrateError::Provider(e.public_message()))?;
        if vectors.len() != unique.len() {
            return Err(MigrateError::CountMismatch {
                expected: unique.len(),
                got: vectors.len(),
            });
        }
        if let Some(bad) = vectors.iter().find(|v| v.len() != job.new_dims) {
            return Err(MigrateError::DimMismatch {
                expected: job.new_dims,
                got: bad.len(),
            });
        }

        let ids: Vec<String> = page.iter().map(|(i, _)| i.clone()).collect();
        let embs: Vec<String> = provider_texts
            .iter()
            .map(|t| vector_literal(&vectors[index_of[t]]))
            .collect();
        let hashes: Vec<Vec<u8>> = page.iter().map(|(_, t)| source_hash(t)).collect();
        let last = ids.last().cloned().unwrap_or_default();

        let mut tx = db.pool().begin().await?;
        sqlx::query(&insert_sql)
            .bind(&ids)
            .bind(&embs)
            .bind(&hashes)
            .bind(&job.new_model)
            .execute(&mut *tx)
            .await?;
        sqlx::query(
            "update zerocache.migrations set checkpoint_id = $1, updated_at = now() where id = $2",
        )
        .bind(&last)
        .bind(migration_id)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        cursor = Some(last);
        report.rows_embedded += page.len() as u64;
        if let Some(f) = opts.progress {
            f(report.rows_embedded);
        }
    }
}
