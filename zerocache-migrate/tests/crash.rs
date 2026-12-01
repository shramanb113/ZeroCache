mod support;

use support::FakeProvider;
use zerocache_migrate::{backfill, start, BackfillOpts, Db, MigrationSpec, VectorType};

const ROWS: usize = 600;
const BATCH: usize = 7;

fn spec(table: &str) -> MigrationSpec {
    MigrationSpec {
        schema: "public".into(),
        table: table.into(),
        id_column: "id".into(),
        text_column: "content".into(),
        old_model: "old".into(),
        new_model: "new".into(),
        new_dims: 8,
        new_type: VectorType::Halfvec,
    }
}

async fn make_table(db: &Db, name: &str) {
    db.execute(&format!(
        "create table {name} (id bigint primary key, content text)"
    ))
    .await
    .unwrap();
    db.execute(&format!(
        "insert into {name} select g, 'document number ' || g from generate_series(1, {ROWS}) g"
    ))
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "needs Docker"]
async fn twenty_interruptions_end_in_the_same_state_as_one_clean_run() {
    let t = support::pg().await;
    make_table(&t.db, "docs_clean").await;
    make_table(&t.db, "docs_crashy").await;
    let opts = BackfillOpts {
        batch_size: BATCH,
        ..Default::default()
    };

    let clean_id = start(&t.db, &spec("docs_clean")).await.unwrap();
    backfill(&t.db, clean_id, &FakeProvider::default(), "k", &opts)
        .await
        .unwrap();

    let id = start(&t.db, &spec("docs_crashy")).await.unwrap();
    let mut crashes = 0usize;
    let mut billed = 0usize;
    for round in 0..20 {
        let p = FakeProvider {
            crash_on_call: Some(1 + round % 5),
            ..Default::default()
        };
        let result = backfill(&t.db, id, &p, "k", &opts).await;
        billed += p.texts();
        if result.is_err() {
            crashes += 1;
        }
    }
    let finisher = FakeProvider::default();
    backfill(&t.db, id, &finisher, "k", &opts).await.unwrap();
    billed += finisher.texts();

    assert_eq!(crashes, 20, "every interrupted run should have failed");
    let dump = |t: &str| {
        format!(
        "select id, embedding::text, encode(src_hash,'hex'), model from zerocache.\"{t}_embedding_next\" order by id"
    )
    };
    assert_eq!(
        t.db.dump(&dump("docs_clean")).await.unwrap(),
        t.db.dump(&dump("docs_crashy")).await.unwrap()
    );
    assert_eq!(
        t.db.side_row_count("docs_crashy_embedding_next")
            .await
            .unwrap(),
        ROWS as i64
    );
    assert!(
        billed <= ROWS + crashes * BATCH,
        "billed {billed} texts, more than {ROWS} rows plus one lost page per crash"
    );
}
