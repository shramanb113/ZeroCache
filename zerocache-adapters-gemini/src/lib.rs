use reqwest_middleware::ClientBuilder;
use reqwest_retry::{policies::ExponentialBackoff, RetryTransientMiddleware};
use serde::{Deserialize, Serialize};
use zerocache_ports::{
    EmbedOptions, EmbeddingProvider, ImageEmbeddingProvider, ProviderError, ProviderUsage,
};

// See zerocache-adapters-openai for why this is a single conservative
// constant shared uniformly across adapters rather than a tuned per-provider
// limit.
const MAX_BATCH_SIZE: usize = 100;

// A hung upstream connection must not block a request indefinitely -- 30s
// is a conservative ceiling for a same-region HTTPS call to a major
// provider's embeddings endpoint, not a measured SLA (none of the three
// providers publish one). Uniform across adapters for the same reason
// MAX_BATCH_SIZE is uniform: no verified per-provider number to tune to.
const PROVIDER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

// See zerocache-adapters-openai for the full rationale -- this is the
// exact scenario that motivated the retry logic in the first place: a
// real 429 from Gemini surfaced during battle-testing on 2026-07-24.
// reqwest-retry's default strategy retries 5xx / 408 / 429 / connection
// errors, never other 4xx -- exactly right with no custom configuration
// needed.
const MAX_RETRIES: u32 = 3;

pub struct GeminiProvider {
    client: reqwest_middleware::ClientWithMiddleware,
    base_url: String,
}

impl GeminiProvider {
    pub fn new(base_url: impl Into<String>) -> Self {
        let inner = reqwest::Client::builder()
            .timeout(PROVIDER_TIMEOUT)
            .build()
            .expect("reqwest client with a timeout is always constructible");
        let retry_policy = ExponentialBackoff::builder().build_with_max_retries(MAX_RETRIES);
        Self {
            client: ClientBuilder::new(inner)
                .with(RetryTransientMiddleware::new_with_policy(retry_policy))
                .build(),
            base_url: base_url.into(),
        }
    }
}

#[derive(Serialize)]
struct BatchEmbedRequest {
    requests: Vec<EmbedContentRequest>,
}

#[derive(Serialize)]
struct EmbedContentRequest {
    model: String,
    content: Content,
    #[serde(
        rename = "outputDimensionality",
        skip_serializing_if = "Option::is_none"
    )]
    output_dimensionality: Option<u32>,
}

#[derive(Serialize)]
struct Content {
    parts: Vec<Part>,
}

#[derive(Serialize)]
struct Part {
    text: String,
}

#[derive(Deserialize)]
struct BatchEmbedResponse {
    embeddings: Vec<ContentEmbedding>,
}

#[derive(Deserialize)]
struct ContentEmbedding {
    values: Vec<f32>,
}

#[async_trait::async_trait]
impl EmbeddingProvider for GeminiProvider {
    async fn embed_batch(
        &self,
        api_key: &str,
        model: &str,
        texts: &[String],
    ) -> Result<(Vec<Vec<f32>>, ProviderUsage), ProviderError> {
        self.embed_batch_with(api_key, model, texts, &EmbedOptions::default())
            .await
    }

    async fn embed_batch_with(
        &self,
        api_key: &str,
        model: &str,
        texts: &[String],
        options: &EmbedOptions,
    ) -> Result<(Vec<Vec<f32>>, ProviderUsage), ProviderError> {
        let qualified_model = format!("models/{model}");
        let mut vectors = Vec::with_capacity(texts.len());

        for chunk in texts.chunks(MAX_BATCH_SIZE) {
            let body = BatchEmbedRequest {
                requests: chunk
                    .iter()
                    .map(|text| EmbedContentRequest {
                        model: qualified_model.clone(),
                        content: Content {
                            parts: vec![Part { text: text.clone() }],
                        },
                        output_dimensionality: options.dimensions,
                    })
                    .collect(),
            };

            let sent = self
                .client
                .post(format!(
                    "{}/v1beta/models/{model}:batchEmbedContents",
                    self.base_url
                ))
                .header("x-goog-api-key", api_key)
                .json(&body)
                .send()
                .await
                .map_err(|e| ProviderError(e.to_string()))?;
            let response = checked(sent)
                .await?
                .json::<BatchEmbedResponse>()
                .await
                .map_err(|e| ProviderError(e.to_string()))?;

            if response.embeddings.len() != chunk.len() {
                return Err(ProviderError(format!(
                    "expected {} embeddings in response, got {}",
                    chunk.len(),
                    response.embeddings.len()
                )));
            }

            vectors.extend(response.embeddings.into_iter().map(|e| e.values));
        }

        // Gemini's embedding API does not report token usage.
        Ok((vectors, ProviderUsage::default()))
    }

    fn version(&self) -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    fn cache_scope(&self, _model: &str) -> Result<String, ProviderError> {
        // This adapter's wire shape is fixed, so the only thing that can vary
        // between two instances is which endpoint they talk to.
        Ok(self.base_url.clone())
    }
}

use zerocache_ports::ImageInput;

#[derive(Serialize)]
struct ImageBatchEmbedRequest {
    requests: Vec<ImageEmbedContentRequest>,
}

#[derive(Serialize)]
struct ImageEmbedContentRequest {
    model: String,
    content: ImageContent,
}

#[derive(Serialize)]
struct ImageContent {
    parts: Vec<ImagePart>,
}

#[derive(Serialize)]
struct ImagePart {
    inline_data: InlineImageData,
}

#[derive(Serialize)]
struct InlineImageData {
    mime_type: String,
    data: String,
}

#[async_trait::async_trait]
impl ImageEmbeddingProvider for GeminiProvider {
    async fn embed_image_batch(
        &self,
        api_key: &str,
        model: &str,
        images: &[ImageInput],
    ) -> Result<(Vec<Vec<f32>>, ProviderUsage), ProviderError> {
        let qualified_model = format!("models/{model}");
        let mut vectors = Vec::with_capacity(images.len());

        for chunk in images.chunks(MAX_BATCH_SIZE) {
            let body = ImageBatchEmbedRequest {
                requests: chunk
                    .iter()
                    .map(|image| ImageEmbedContentRequest {
                        model: qualified_model.clone(),
                        content: ImageContent {
                            parts: vec![ImagePart {
                                inline_data: InlineImageData {
                                    mime_type: image.mime_type.clone(),
                                    data: image.data.clone(),
                                },
                            }],
                        },
                    })
                    .collect(),
            };

            let sent = self
                .client
                .post(format!(
                    "{}/v1beta/models/{model}:batchEmbedContents",
                    self.base_url
                ))
                .header("x-goog-api-key", api_key)
                .json(&body)
                .send()
                .await
                .map_err(|e| ProviderError(e.to_string()))?;
            let response = checked(sent)
                .await?
                .json::<BatchEmbedResponse>()
                .await
                .map_err(|e| ProviderError(e.to_string()))?;

            if response.embeddings.len() != chunk.len() {
                return Err(ProviderError(format!(
                    "expected {} embeddings in response, got {}",
                    chunk.len(),
                    response.embeddings.len()
                )));
            }

            vectors.extend(response.embeddings.into_iter().map(|e| e.values));
        }

        Ok((vectors, ProviderUsage::default()))
    }

    fn version(&self) -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    fn cache_scope(&self, _model: &str) -> Result<String, ProviderError> {
        // This adapter's wire shape is fixed, so the only thing that can vary
        // between two instances is which endpoint they talk to.
        Ok(self.base_url.clone())
    }
}

async fn checked(response: reqwest::Response) -> Result<reqwest::Response, ProviderError> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().await.unwrap_or_default();
    Err(zerocache_ports::upstream_error(
        status.as_u16(),
        status.canonical_reason().unwrap_or(""),
        &body,
    ))
}

#[cfg(test)]
mod tests {
    use httpmock::prelude::*;
    use serde_json::json;

    use super::*;
    use zerocache_ports::ImageInput;

    #[tokio::test]
    async fn dimensions_become_output_dimensionality_upstream() {
        let server = MockServer::start_async().await;
        let mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/m:batchEmbedContents")
                    .json_body_partial(r#"{"requests":[{"outputDimensionality":256}]}"#);
                then.status(200)
                    .json_body(json!({ "embeddings": [{ "values": [1.0] }] }));
            })
            .await;
        let provider = GeminiProvider::new(server.base_url());
        provider
            .embed_batch_with(
                "k",
                "m",
                &["a".to_string()],
                &EmbedOptions {
                    dimensions: Some(256),
                },
            )
            .await
            .unwrap();
        assert_eq!(mock.hits_async().await, 1);
    }

    #[tokio::test]
    async fn embed_batch_sends_x_goog_api_key_not_bearer_auth() {
        let server = MockServer::start_async().await;
        let mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/text-embedding-004:batchEmbedContents")
                    .header("x-goog-api-key", "test-key")
                    .json_body(json!({
                        "requests": [
                            { "model": "models/text-embedding-004", "content": { "parts": [{ "text": "a" }] } },
                            { "model": "models/text-embedding-004", "content": { "parts": [{ "text": "b" }] } }
                        ]
                    }));
                then.status(200).json_body(json!({
                    "embeddings": [
                        { "values": [1.0] },
                        { "values": [2.0] }
                    ]
                }));
            })
            .await;

        let provider = GeminiProvider::new(server.base_url());
        let (vectors, usage) = provider
            .embed_batch(
                "test-key",
                "text-embedding-004",
                &["a".to_string(), "b".to_string()],
            )
            .await
            .unwrap();

        mock.assert_async().await;
        assert_eq!(vectors, vec![vec![1.0], vec![2.0]]);
        assert_eq!(
            usage.prompt_tokens, 0,
            "Gemini does not report usage; must stay zero, not fabricated"
        );
        assert_eq!(usage.total_tokens, 0);
    }

    #[tokio::test]
    async fn embed_batch_returns_error_on_http_error_status() {
        let server = MockServer::start_async().await;
        server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/text-embedding-004:batchEmbedContents");
                then.status(403)
                    .json_body(json!({ "error": { "message": "API key not valid" } }));
            })
            .await;

        let provider = GeminiProvider::new(server.base_url());
        let result = provider
            .embed_batch("bad-key", "text-embedding-004", &["x".to_string()])
            .await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn embed_batch_returns_error_on_malformed_response_body() {
        let server = MockServer::start_async().await;
        server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/text-embedding-004:batchEmbedContents");
                then.status(200).body("not json");
            })
            .await;

        let provider = GeminiProvider::new(server.base_url());
        let result = provider
            .embed_batch("test-key", "text-embedding-004", &["x".to_string()])
            .await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn embed_batch_returns_error_when_embedding_count_does_not_match_request_count() {
        let server = MockServer::start_async().await;
        server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/text-embedding-004:batchEmbedContents");
                then.status(200)
                    .json_body(json!({ "embeddings": [{ "values": [1.0] }] }));
            })
            .await;

        let provider = GeminiProvider::new(server.base_url());
        let result = provider
            .embed_batch(
                "test-key",
                "text-embedding-004",
                &["a".to_string(), "b".to_string()],
            )
            .await;

        assert!(
            result.is_err(),
            "a count mismatch must be a hard error, not a silent misalignment"
        );
    }

    #[tokio::test]
    async fn embed_batch_splits_large_input_into_chunks_and_concatenates_in_order() {
        let server = MockServer::start_async().await;

        let first_chunk = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/text-embedding-004:batchEmbedContents")
                    .matches(|req| {
                        let body: serde_json::Value =
                            serde_json::from_slice(req.body.as_deref().unwrap_or_default()).unwrap();
                        body["requests"].as_array().map(|a| a.len()) == Some(100)
                    });
                then.status(200).json_body_obj(&json!({
                    "embeddings": (0..100).map(|i| json!({ "values": [i as f64] })).collect::<Vec<_>>()
                }));
            })
            .await;
        let second_chunk = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/text-embedding-004:batchEmbedContents")
                    .matches(|req| {
                        let body: serde_json::Value =
                            serde_json::from_slice(req.body.as_deref().unwrap_or_default()).unwrap();
                        body["requests"].as_array().map(|a| a.len()) == Some(50)
                    });
                then.status(200).json_body_obj(&json!({
                    "embeddings": (0..50).map(|i| json!({ "values": [1000.0 + i as f64] })).collect::<Vec<_>>()
                }));
            })
            .await;

        let texts: Vec<String> = (0..150).map(|i| format!("text-{i}")).collect();
        let provider = GeminiProvider::new(server.base_url());
        let (vectors, _usage) = provider
            .embed_batch("test-key", "text-embedding-004", &texts)
            .await
            .unwrap();

        first_chunk.assert_async().await;
        second_chunk.assert_async().await;
        assert_eq!(vectors.len(), 150);
        assert_eq!(vectors[0], vec![0.0]);
        assert_eq!(vectors[99], vec![99.0]);
        assert_eq!(vectors[100], vec![1000.0]);
        assert_eq!(vectors[149], vec![1049.0]);
    }

    #[tokio::test]
    async fn embed_batch_retries_on_transient_429_before_giving_up() {
        // The exact scenario that motivated this feature: a real 429 from
        // Gemini during battle-testing on 2026-07-24.
        let server = MockServer::start_async().await;
        let mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/text-embedding-004:batchEmbedContents");
                then.status(429)
                    .json_body(json!({ "error": { "message": "rate limit exceeded" } }));
            })
            .await;

        let provider = GeminiProvider::new(server.base_url());
        let result = provider
            .embed_batch("test-key", "text-embedding-004", &["x".to_string()])
            .await;

        assert!(
            result.is_err(),
            "must still fail once retries are exhausted, not hang or silently succeed"
        );
        assert_eq!(
            mock.hits_async().await,
            (MAX_RETRIES + 1) as usize,
            "1 initial attempt + MAX_RETRIES retries -- proves retry actually happened, not just that failure was reported"
        );
    }

    #[tokio::test]
    async fn embed_batch_does_not_retry_on_a_fatal_4xx_error() {
        let server = MockServer::start_async().await;
        let mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/text-embedding-004:batchEmbedContents");
                then.status(403)
                    .json_body(json!({ "error": { "message": "API key not valid" } }));
            })
            .await;

        let provider = GeminiProvider::new(server.base_url());
        let result = provider
            .embed_batch("bad-key", "text-embedding-004", &["x".to_string()])
            .await;

        assert!(result.is_err());
        assert_eq!(
            mock.hits_async().await,
            1,
            "a 403 will never succeed on retry -- retrying it would only slow down a real auth failure for no benefit"
        );
    }

    #[tokio::test]
    async fn embed_image_batch_sends_inline_data_with_correct_mime_type() {
        let server = MockServer::start_async().await;
        let mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/gemini-embedding-2:batchEmbedContents")
                    .header("x-goog-api-key", "test-key")
                    .json_body(json!({
                        "requests": [
                            {
                                "model": "models/gemini-embedding-2",
                                "content": { "parts": [{ "inline_data": { "mime_type": "image/png", "data": "aGVsbG8=" } }] }
                            }
                        ]
                    }));
                then.status(200).json_body(json!({ "embeddings": [{ "values": [0.5, 0.6] }] }));
            })
            .await;

        let provider = GeminiProvider::new(server.base_url());
        let images = vec![ImageInput {
            mime_type: "image/png".to_string(),
            data: "aGVsbG8=".to_string(),
        }];
        let (vectors, usage) = provider
            .embed_image_batch("test-key", "gemini-embedding-2", &images)
            .await
            .unwrap();

        mock.assert_async().await;
        assert_eq!(vectors, vec![vec![0.5, 0.6]]);
        assert_eq!(
            usage.prompt_tokens, 0,
            "Gemini embeddings never report usage, image path included"
        );
    }

    #[tokio::test]
    async fn embed_image_batch_produces_one_independent_vector_per_image_not_a_combined_one() {
        let server = MockServer::start_async().await;
        let mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/gemini-embedding-2:batchEmbedContents")
                    .matches(|req| {
                        let body: serde_json::Value =
                            serde_json::from_slice(req.body.as_deref().unwrap_or_default())
                                .unwrap();
                        // Two requests entries, each with exactly one part --
                        // proves images are batched as independent embed
                        // requests, not combined into one interleaved part list.
                        body["requests"].as_array().map(|a| a.len()) == Some(2)
                            && body["requests"][0]["content"]["parts"]
                                .as_array()
                                .map(|a| a.len())
                                == Some(1)
                    });
                then.status(200).json_body(json!({
                    "embeddings": [{ "values": [1.0] }, { "values": [2.0] }]
                }));
            })
            .await;

        let provider = GeminiProvider::new(server.base_url());
        let images = vec![
            ImageInput {
                mime_type: "image/png".to_string(),
                data: "aGVsbG8=".to_string(),
            },
            ImageInput {
                mime_type: "image/jpeg".to_string(),
                data: "d29ybGQ=".to_string(),
            },
        ];
        let (vectors, _usage) = provider
            .embed_image_batch("test-key", "gemini-embedding-2", &images)
            .await
            .unwrap();

        mock.assert_async().await;
        assert_eq!(vectors, vec![vec![1.0], vec![2.0]]);
    }

    #[tokio::test]
    async fn embed_image_batch_returns_error_on_http_error_status() {
        let server = MockServer::start_async().await;
        server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/gemini-embedding-2:batchEmbedContents");
                then.status(403)
                    .json_body(json!({ "error": { "message": "API key not valid" } }));
            })
            .await;

        let provider = GeminiProvider::new(server.base_url());
        let images = vec![ImageInput {
            mime_type: "image/png".to_string(),
            data: "aGVsbG8=".to_string(),
        }];
        let result = provider
            .embed_image_batch("bad-key", "gemini-embedding-2", &images)
            .await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn embed_image_batch_returns_error_when_vector_count_does_not_match_image_count() {
        let server = MockServer::start_async().await;
        server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/v1beta/models/gemini-embedding-2:batchEmbedContents");
                then.status(200)
                    .json_body(json!({ "embeddings": [{ "values": [1.0] }] }));
            })
            .await;

        let provider = GeminiProvider::new(server.base_url());
        let images = vec![
            ImageInput {
                mime_type: "image/png".to_string(),
                data: "aGVsbG8=".to_string(),
            },
            ImageInput {
                mime_type: "image/png".to_string(),
                data: "d29ybGQ=".to_string(),
            },
        ];
        let result = provider
            .embed_image_batch("test-key", "gemini-embedding-2", &images)
            .await;

        assert!(
            result.is_err(),
            "a count mismatch must be a hard error, same discipline as the text path"
        );
    }
}
