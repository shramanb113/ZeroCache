mod support;

use zerocache_migrate::{start, MigrateError, MigrationSpec, VectorType};

fn spec() -> MigrationSpec {
    MigrationSpec {
        schema: "public".into(),
        table: "docs".into(),
        id_column: "id".into(),
        text_column: "content".into(),
        old_model: "text-embedding-3-small".into(),
        new_model: "text-embedding-3-large".into(),
        new_dims: 8,
        new_type: VectorType::Halfvec,
    }
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn start_creates_state_and_side_table_without_touching_the_users_table() {
    let t = support::pg().await;
    t.db.execute("create table docs (id bigint primary key, content text, embedding vector(3))")
        .await
        .unwrap();
    let before = t.db.columns_of("public", "docs").await.unwrap();

    let id = start(&t.db, &spec()).await.unwrap();

    assert_eq!(t.db.migration_state(id).await.unwrap(), "expanded");
    let side =
        t.db.columns_of("zerocache", "docs_embedding_next")
            .await
            .unwrap();
    assert_eq!(side, vec!["embedding", "id", "model", "src_hash"]);
    assert_eq!(t.db.columns_of("public", "docs").await.unwrap(), before);
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn start_twice_with_the_same_spec_returns_the_same_migration() {
    let t = support::pg().await;
    t.db.execute("create table docs (id bigint primary key, content text)")
        .await
        .unwrap();
    let a = start(&t.db, &spec()).await.unwrap();
    let b = start(&t.db, &spec()).await.unwrap();
    assert_eq!(a, b);
    assert_eq!(t.db.count_migrations().await.unwrap(), 1);
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn start_rejects_unsafe_identifiers_before_touching_the_database() {
    let t = support::pg().await;
    let mut bad = spec();
    bad.table = "docs; drop table docs".into();
    assert!(matches!(
        start(&t.db, &bad).await,
        Err(MigrateError::InvalidIdentifier(_))
    ));
    assert!(!t.db.schema_exists("zerocache").await.unwrap());
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn find_migration_is_none_before_start_and_the_id_after() {
    let t = support::pg().await;
    t.db.execute("create table docs (id bigint primary key, content text)")
        .await
        .unwrap();
    assert_eq!(
        zerocache_migrate::find_migration(&t.db, &spec())
            .await
            .unwrap(),
        None
    );
    let id = start(&t.db, &spec()).await.unwrap();
    assert_eq!(
        zerocache_migrate::find_migration(&t.db, &spec())
            .await
            .unwrap(),
        Some(id)
    );
}
