#![allow(dead_code)]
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

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use zerocache_ports::{EmbeddingProvider, ProviderError, ProviderUsage};

#[derive(Clone, Default)]
pub struct FakeProvider {
    pub texts_embedded: Arc<AtomicUsize>,
    pub fail_after_texts: Option<usize>,
    pub calls: Arc<AtomicUsize>,
    pub crash_on_call: Option<usize>,
    pub rate_limited_calls: usize,
    pub attempts: Arc<AtomicUsize>,
}

impl FakeProvider {
    pub fn texts(&self) -> usize {
        self.texts_embedded.load(Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl EmbeddingProvider for FakeProvider {
    async fn embed_batch(
        &self,
        _api_key: &str,
        _model: &str,
        texts: &[String],
    ) -> Result<(Vec<Vec<f32>>, ProviderUsage), ProviderError> {
        let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
        if attempt < self.rate_limited_calls {
            return Err(ProviderError(
                "HTTP status client error (429 Too Many Requests) for url (https://x)".into(),
            ));
        }
        if let Some(limit) = self.fail_after_texts {
            if self.texts() + texts.len() > limit {
                return Err(ProviderError("injected failure".into()));
            }
        }
        self.texts_embedded.fetch_add(texts.len(), Ordering::SeqCst);
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if self.crash_on_call == Some(call) {
            return Err(ProviderError("crashed after the provider was paid".into()));
        }
        let vecs = texts
            .iter()
            .map(|t| (0..8).map(|i| (t.len() + i) as f32).collect())
            .collect();
        Ok((vecs, ProviderUsage::default()))
    }

    fn version(&self) -> &'static str {
        "fake"
    }

    fn cache_scope(&self, _model: &str) -> Result<String, ProviderError> {
        Ok("fake".into())
    }
}
