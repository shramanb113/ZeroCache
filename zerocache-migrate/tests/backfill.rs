mod support;

use support::FakeProvider;
use zerocache_migrate::{backfill, start, BackfillOpts, MigrationSpec, VectorType};

fn spec() -> MigrationSpec {
    MigrationSpec {
        schema: "public".into(),
        table: "docs".into(),
        id_column: "id".into(),
        text_column: "content".into(),
        old_model: "old".into(),
        new_model: "new".into(),
        new_dims: 8,
        new_type: VectorType::Halfvec,
    }
}

async fn seed(t: &support::TestPg, rows: usize) {
    t.db.execute("create table docs (id bigint primary key, content text)")
        .await
        .unwrap();
    t.db.execute(&format!(
        "insert into docs select g, 'document number ' || g from generate_series(1, {rows}) g"
    ))
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn backfill_fills_every_row_and_records_progress() {
    let t = support::pg().await;
    seed(&t, 5).await;
    let id = start(&t.db, &spec()).await.unwrap();
    let p = FakeProvider::default();

    let r = backfill(&t.db, id, &p, "key", &BackfillOpts { batch_size: 2 })
        .await
        .unwrap();

    assert_eq!(r.rows_embedded, 5);
    assert_eq!(t.db.side_row_count("docs_embedding_next").await.unwrap(), 5);
    assert_eq!(t.db.checkpoint(id).await.unwrap().as_deref(), Some("5"));
    assert_eq!(
        t.db.side_models("docs_embedding_next").await.unwrap(),
        vec!["new"]
    );
    assert_eq!(p.texts(), 5);
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn running_backfill_again_costs_nothing() {
    let t = support::pg().await;
    seed(&t, 5).await;
    let id = start(&t.db, &spec()).await.unwrap();
    let p = FakeProvider::default();
    backfill(&t.db, id, &p, "key", &BackfillOpts { batch_size: 3 })
        .await
        .unwrap();

    let again = backfill(&t.db, id, &p, "key", &BackfillOpts { batch_size: 3 })
        .await
        .unwrap();

    assert_eq!(again.rows_embedded, 0);
    assert_eq!(p.texts(), 5);
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn a_failure_keeps_finished_pages_and_the_next_run_finishes_the_rest() {
    let t = support::pg().await;
    seed(&t, 6).await;
    let id = start(&t.db, &spec()).await.unwrap();
    let flaky = FakeProvider {
        fail_after_texts: Some(4),
        ..Default::default()
    };

    let first = backfill(&t.db, id, &flaky, "key", &BackfillOpts { batch_size: 2 }).await;
    assert!(first.is_err());
    assert_eq!(t.db.side_row_count("docs_embedding_next").await.unwrap(), 4);

    let steady = FakeProvider::default();
    backfill(&t.db, id, &steady, "key", &BackfillOpts { batch_size: 2 })
        .await
        .unwrap();
    assert_eq!(t.db.side_row_count("docs_embedding_next").await.unwrap(), 6);
    assert_eq!(steady.texts(), 2);
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn identical_texts_on_one_page_are_sent_to_the_provider_once() {
    let t = support::pg().await;
    t.db.execute("create table docs (id bigint primary key, content text)")
        .await
        .unwrap();
    t.db.execute("insert into docs values (1,'same'),(2,'same'),(3,'other')")
        .await
        .unwrap();
    let id = start(&t.db, &spec()).await.unwrap();
    let p = FakeProvider::default();

    let r = backfill(&t.db, id, &p, "key", &BackfillOpts { batch_size: 10 })
        .await
        .unwrap();

    assert_eq!(r.rows_embedded, 3);
    assert_eq!(p.texts(), 2);
}
