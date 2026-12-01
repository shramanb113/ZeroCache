use sqlx::postgres::PgPoolOptions;
use sqlx::{PgPool, Row};

use crate::migration::ident;
use crate::MigrateError;

#[derive(Clone)]
pub struct Db {
    pool: PgPool,
}

impl Db {
    pub async fn connect(url: &str) -> Result<Db, MigrateError> {
        let pool = PgPoolOptions::new().max_connections(5).connect(url).await?;
        Ok(Db { pool })
    }

    pub(crate) fn pool(&self) -> &PgPool {
        &self.pool
    }

    #[doc(hidden)]
    pub async fn execute(&self, sql: &str) -> Result<(), MigrateError> {
        sqlx::query(sql).execute(&self.pool).await?;
        Ok(())
    }

    pub async fn columns_of(&self, schema: &str, table: &str) -> Result<Vec<String>, MigrateError> {
        let rows = sqlx::query(
            "select column_name::text from information_schema.columns \
             where table_schema = $1 and table_name = $2 order by column_name",
        )
        .bind(schema)
        .bind(table)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.iter().map(|r| r.get::<String, _>(0)).collect())
    }

    pub async fn schema_exists(&self, schema: &str) -> Result<bool, MigrateError> {
        let row = sqlx::query(
            "select exists (select 1 from information_schema.schemata where schema_name = $1)",
        )
        .bind(schema)
        .fetch_one(&self.pool)
        .await?;
        Ok(row.get(0))
    }

    pub async fn count_migrations(&self) -> Result<i64, MigrateError> {
        let row = sqlx::query("select count(*) from zerocache.migrations")
            .fetch_one(&self.pool)
            .await?;
        Ok(row.get(0))
    }

    pub async fn migration_state(&self, id: i64) -> Result<String, MigrateError> {
        let row = sqlx::query("select state from zerocache.migrations where id = $1")
            .bind(id)
            .fetch_optional(&self.pool)
            .await?
            .ok_or_else(|| MigrateError::NotFound(format!("migration {id}")))?;
        Ok(row.get(0))
    }

    pub async fn side_row_count(&self, side_table: &str) -> Result<i64, MigrateError> {
        let sql = format!("select count(*) from zerocache.{}", ident(side_table)?);
        Ok(sqlx::query(&sql).fetch_one(&self.pool).await?.get(0))
    }

    pub async fn side_models(&self, side_table: &str) -> Result<Vec<String>, MigrateError> {
        let sql = format!(
            "select distinct model from zerocache.{} order by 1",
            ident(side_table)?
        );
        let rows = sqlx::query(&sql).fetch_all(&self.pool).await?;
        Ok(rows.iter().map(|r| r.get::<String, _>(0)).collect())
    }

    pub async fn checkpoint(&self, id: i64) -> Result<Option<String>, MigrateError> {
        let row = sqlx::query("select checkpoint_id from zerocache.migrations where id = $1")
            .bind(id)
            .fetch_one(&self.pool)
            .await?;
        Ok(row.get(0))
    }

    #[doc(hidden)]
    pub async fn dump(&self, sql: &str) -> Result<Vec<String>, MigrateError> {
        let rows = sqlx::query(sql).fetch_all(&self.pool).await?;
        Ok(rows
            .iter()
            .map(|r| {
                (0..r.len())
                    .map(|i| {
                        r.try_get::<String, _>(i)
                            .or_else(|_| r.try_get::<i64, _>(i).map(|v| v.to_string()))
                            .unwrap_or_default()
                    })
                    .collect::<Vec<_>>()
                    .join("|")
            })
            .collect())
    }
}
