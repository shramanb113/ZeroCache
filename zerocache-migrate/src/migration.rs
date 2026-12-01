use sqlx::Row;

use crate::{Db, MigrateError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorType {
    Vector,
    Halfvec,
}

impl VectorType {
    fn sql(self) -> &'static str {
        match self {
            VectorType::Vector => "vector",
            VectorType::Halfvec => "halfvec",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MigrationSpec {
    pub schema: String,
    pub table: String,
    pub id_column: String,
    pub text_column: String,
    pub old_model: String,
    pub new_model: String,
    pub new_dims: u32,
    pub new_type: VectorType,
}

pub(crate) fn ident(s: &str) -> Result<String, MigrateError> {
    let ok = !s.is_empty()
        && s.len() <= 63
        && s.chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if ok {
        Ok(format!("\"{s}\""))
    } else {
        Err(MigrateError::InvalidIdentifier(s.to_string()))
    }
}

pub(crate) fn side_table(table: &str) -> String {
    format!("{table}_embedding_next")
}

fn id_sql_type(data_type: &str) -> Result<&'static str, MigrateError> {
    match data_type {
        "bigint" => Ok("bigint"),
        "integer" => Ok("integer"),
        "smallint" => Ok("smallint"),
        "uuid" => Ok("uuid"),
        "text" | "character varying" => Ok("text"),
        other => Err(MigrateError::UnsupportedIdType(other.to_string())),
    }
}

pub fn describe_start(spec: &MigrationSpec) -> String {
    format!(
        concat!(
            "This is a practice run. Nothing has been changed.

",
            "Starting would create, in a separate schema called zerocache:
",
            "- zerocache.migrations, a small table that tracks progress
",
            "- zerocache.\"{}\", a table that will hold the new {}({}) vectors

",
            "It will not change {}.{} or any other table of yours.
",
            "Run again with --yes to do it.
"
        ),
        side_table(&spec.table),
        spec.new_type.sql(),
        spec.new_dims,
        spec.schema,
        spec.table
    )
}

pub async fn find_migration(db: &Db, spec: &MigrationSpec) -> Result<Option<i64>, MigrateError> {
    let exists: bool = sqlx::query("select to_regclass('zerocache.migrations') is not null")
        .fetch_one(db.pool())
        .await?
        .get(0);
    if !exists {
        return Ok(None);
    }
    let row = sqlx::query(
        "select id from zerocache.migrations where schema_name = $1 and table_name = $2 and new_model = $3",
    )
    .bind(&spec.schema)
    .bind(&spec.table)
    .bind(&spec.new_model)
    .fetch_optional(db.pool())
    .await?;
    Ok(row.map(|r| r.get(0)))
}

pub async fn start(db: &Db, spec: &MigrationSpec) -> Result<i64, MigrateError> {
    let schema = ident(&spec.schema)?;
    let table = ident(&spec.table)?;
    ident(&spec.id_column)?;
    ident(&spec.text_column)?;
    let side = ident(&side_table(&spec.table))?;

    let pool = db.pool();
    let id_type: Option<String> = sqlx::query(
        "select data_type::text from information_schema.columns \
         where table_schema = $1 and table_name = $2 and column_name = $3",
    )
    .bind(&spec.schema)
    .bind(&spec.table)
    .bind(&spec.id_column)
    .fetch_optional(pool)
    .await?
    .map(|r| r.get(0));
    let id_type =
        id_sql_type(&id_type.ok_or_else(|| {
            MigrateError::NotFound(format!("{schema}.{table}.{}", spec.id_column))
        })?)?;
    let _ = table;

    let mut tx = pool.begin().await?;
    sqlx::query("create schema if not exists zerocache")
        .execute(&mut *tx)
        .await?;
    sqlx::query(
        "create table if not exists zerocache.migrations (\
            id bigserial primary key, \
            schema_name text not null, table_name text not null, \
            id_column text not null, text_column text not null, \
            old_model text not null, new_model text not null, \
            new_dims int not null, new_type text not null, \
            state text not null, checkpoint_id text, zerocache_ver text not null, \
            started_at timestamptz not null default now(), \
            updated_at timestamptz not null default now(), \
            unique (schema_name, table_name, new_model))",
    )
    .execute(&mut *tx)
    .await?;
    sqlx::query(
        "insert into zerocache.migrations \
         (schema_name, table_name, id_column, text_column, old_model, new_model, new_dims, new_type, state, zerocache_ver) \
         values ($1,$2,$3,$4,$5,$6,$7,$8,'expanded',$9) \
         on conflict (schema_name, table_name, new_model) do nothing",
    )
    .bind(&spec.schema)
    .bind(&spec.table)
    .bind(&spec.id_column)
    .bind(&spec.text_column)
    .bind(&spec.old_model)
    .bind(&spec.new_model)
    .bind(spec.new_dims as i32)
    .bind(spec.new_type.sql())
    .bind(env!("CARGO_PKG_VERSION"))
    .execute(&mut *tx)
    .await?;
    let migration_id: i64 = sqlx::query(
        "select id from zerocache.migrations where schema_name = $1 and table_name = $2 and new_model = $3",
    )
    .bind(&spec.schema)
    .bind(&spec.table)
    .bind(&spec.new_model)
    .fetch_one(&mut *tx)
    .await?
    .get(0);
    sqlx::query(&format!(
        "create table if not exists zerocache.{side} (\
            id {id_type} primary key, \
            embedding {}({}) not null, \
            src_hash bytea not null, \
            model text not null)",
        spec.new_type.sql(),
        spec.new_dims
    ))
    .execute(&mut *tx)
    .await?;
    let _ = schema;
    tx.commit().await?;
    Ok(migration_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> MigrationSpec {
        MigrationSpec {
            schema: "public".into(),
            table: "docs".into(),
            id_column: "id".into(),
            text_column: "content".into(),
            old_model: "a".into(),
            new_model: "b".into(),
            new_dims: 3072,
            new_type: VectorType::Halfvec,
        }
    }

    #[test]
    fn the_dry_run_says_what_will_be_created_and_what_will_not_change() {
        let d = describe_start(&spec());
        assert!(d.contains("zerocache.migrations"), "{d}");
        assert!(d.contains("zerocache.\"docs_embedding_next\""), "{d}");
        assert!(d.contains("halfvec(3072)"), "{d}");
        assert!(d.contains("will not change"), "{d}");
        assert!(!d.contains('\u{2014}'));
    }

    #[test]
    fn identifiers_must_be_plain() {
        assert!(ident("docs").is_ok());
        assert!(ident("_docs2").is_ok());
        for bad in ["", "1docs", "a-b", "a b", "a;b", "a\"b", &"x".repeat(64)] {
            assert!(ident(bad).is_err(), "{bad}");
        }
    }
}
