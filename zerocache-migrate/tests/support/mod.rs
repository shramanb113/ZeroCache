use std::time::Duration;

use testcontainers::core::{IntoContainerPort, WaitFor};
use testcontainers::runners::AsyncRunner;
use testcontainers::{ContainerAsync, GenericImage, ImageExt};
use zerocache_migrate::Db;

pub struct TestPg {
    pub db: Db,
    _container: ContainerAsync<GenericImage>,
}

pub async fn pg() -> TestPg {
    let container = GenericImage::new("pgvector/pgvector", "pg16")
        .with_exposed_port(5432.tcp())
        .with_wait_for(WaitFor::message_on_stderr(
            "database system is ready to accept connections",
        ))
        .with_env_var("POSTGRES_PASSWORD", "pw")
        .start()
        .await
        .expect("start pgvector container");
    let port = container.get_host_port_ipv4(5432).await.expect("port");
    let url = format!("postgres://postgres:pw@127.0.0.1:{port}/postgres");
    for _ in 0..60 {
        if let Ok(db) = Db::connect(&url).await {
            if db.execute("select 1").await.is_ok() {
                db.execute("create extension if not exists vector")
                    .await
                    .unwrap();
                return TestPg {
                    db,
                    _container: container,
                };
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    panic!("postgres never became ready");
}
