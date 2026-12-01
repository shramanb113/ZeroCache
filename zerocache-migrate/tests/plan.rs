mod support;

use zerocache_migrate::{plan, MigrationSpec, PlanOptions, VectorType};

fn spec(dims: u32, ty: VectorType) -> MigrationSpec {
    MigrationSpec {
        schema: "public".into(),
        table: "docs".into(),
        id_column: "id".into(),
        text_column: "content".into(),
        old_model: "text-embedding-3-small".into(),
        new_model: "text-embedding-3-large".into(),
        new_dims: dims,
        new_type: ty,
    }
}

async fn seed(t: &support::TestPg) {
    t.db.execute("create table docs (id bigint primary key, content text, embedding vector(3))")
        .await
        .unwrap();
    t.db.execute("insert into docs values (1,'aaaa'),(2,'bbbbbbbb'),(3,null)")
        .await
        .unwrap();
    t.db.execute("create index on docs using hnsw (embedding vector_cosine_ops)")
        .await
        .unwrap();
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn plan_counts_rows_and_estimates_cost_without_changing_anything() {
    let t = support::pg().await;
    seed(&t).await;
    let before = t.db.columns_of("public", "docs").await.unwrap();

    let p = plan(
        &t.db,
        &spec(3072, VectorType::Halfvec),
        &PlanOptions::default(),
    )
    .await
    .unwrap();

    assert_eq!(p.rows, 2);
    assert_eq!(p.total_chars, 12);
    assert_eq!(p.est_tokens, 3);
    assert!(p.est_cost_usd.is_some());
    assert!(!p.has_errors(), "{:#?}", p.problems);
    assert_eq!(t.db.columns_of("public", "docs").await.unwrap(), before);
    assert!(!t.db.schema_exists("zerocache").await.unwrap());
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn plan_catches_the_index_limit_before_any_money_is_spent() {
    let t = support::pg().await;
    seed(&t).await;
    let p = plan(
        &t.db,
        &spec(3072, VectorType::Vector),
        &PlanOptions::default(),
    )
    .await
    .unwrap();
    assert!(p.has_errors());
    assert!(p.problems.iter().any(|x| x.code == "index-dimension-limit"));
    assert!(p.render().contains("halfvec"));
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn plan_matches_the_existing_index_for_the_new_type() {
    let t = support::pg().await;
    seed(&t).await;
    let p = plan(
        &t.db,
        &spec(3072, VectorType::Halfvec),
        &PlanOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        p.existing_index.as_deref(),
        Some("hnsw with vector_cosine_ops")
    );
    assert_eq!(
        p.planned_index.as_deref(),
        Some("hnsw with halfvec_cosine_ops")
    );
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn plan_prints_least_privilege_grants() {
    let t = support::pg().await;
    seed(&t).await;
    let p = plan(
        &t.db,
        &spec(3072, VectorType::Halfvec),
        &PlanOptions::default(),
    )
    .await
    .unwrap();
    let all = p.grants.join("\n");
    assert!(all.contains("grant select on \"public\".\"docs\""), "{all}");
    assert!(all.contains("grant create on database"), "{all}");
    assert!(!all.to_lowercase().contains("superuser"));
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn plan_warns_about_rows_with_no_text() {
    let t = support::pg().await;
    seed(&t).await;
    let p = plan(
        &t.db,
        &spec(3072, VectorType::Halfvec),
        &PlanOptions::default(),
    )
    .await
    .unwrap();
    assert!(p.problems.iter().any(|x| x.code == "rows-without-text"));
}
