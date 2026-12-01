use std::collections::HashMap;

use sqlx::Row;
use zerocache_core::{canonicalize_text, normalize_text};
use zerocache_ports::EmbeddingProvider;

use crate::migration::side_table;
use crate::{Db, MigrateError};

#[derive(Clone, Debug)]
pub struct BackfillOpts {
    pub batch_size: usize,
    pub progress: Option<fn(u64)>,
}

impl Default for BackfillOpts {
    fn default() -> Self {
        BackfillOpts {
            batch_size: 256,
            progress: None,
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
}

fn q(ident: &str) -> String {
    format!("\"{}\"", ident.replace('"', ""))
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
        "select schema_name, table_name, id_column, text_column, new_model, new_dims, new_type \
         from zerocache.migrations where id = $1",
    )
    .bind(id)
    .fetch_optional(db.pool())
    .await?
    .ok_or_else(|| MigrateError::NotFound(format!("migration {id}")))?;
    Ok(Job {
        schema: r.get(0),
        table: r.get(1),
        id_column: r.get(2),
        text_column: r.get(3),
        new_model: r.get(4),
        new_dims: r.get::<i32, _>(5) as usize,
        new_type: r.get(6),
    })
}

pub async fn backfill(
    db: &Db,
    migration_id: i64,
    provider: &dyn EmbeddingProvider,
    api_key: &str,
    opts: &BackfillOpts,
) -> Result<BackfillReport, MigrateError> {
    let job = load(db, migration_id).await?;
    let src = format!("{}.{}", q(&job.schema), q(&job.table));
    let side = format!("zerocache.{}", q(&side_table(&job.table)));
    let (idc, txtc) = (q(&job.id_column), q(&job.text_column));
    let id_type: String = sqlx::query(&format!(
        "select format_type(atttypid, null) from pg_attribute \
         where attrelid = '{src}'::regclass and attname = $1"
    ))
    .bind(&job.id_column)
    .fetch_one(db.pool())
    .await?
    .get(0);

    let page_sql = format!(
        "select t.{idc}::text, t.{txtc} from {src} t \
         where t.{txtc} is not null \
           and not exists (select 1 from {side} s where s.id = t.{idc}) \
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
    loop {
        let rows = sqlx::query(&page_sql)
            .bind(opts.batch_size as i64)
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
        let (vectors, _usage) = provider
            .embed_batch(api_key, &job.new_model, &unique)
            .await
            .map_err(|e| MigrateError::Provider(e.0))?;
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
        report.rows_embedded += page.len() as u64;
        if let Some(f) = opts.progress {
            f(report.rows_embedded);
        }
    }
}
