mod app;
mod coalesce;
mod completion;
mod config;
mod dashboard;
mod image;
mod messages;
mod otel;
#[cfg(feature = "semantic")]
mod semantic;
mod spend;
mod sse;
mod wire;

use std::collections::HashMap;
use std::sync::Arc;

use axum::{
    extract::{rejection::JsonRejection, Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use tower_http::trace::TraceLayer;

use app::{
    check_store_readiness, delete_batch, embed_batch, AppError, AppState, DeleteRequest,
    EmbedRequest, Metrics,
};
use completion::{complete, delete_completion, CompletionDeleteRequest, CompletionRequest};
use config::{
    Config, StorageBackend, DEFAULT_GEMINI_BASE_URL, DEFAULT_HUGGINGFACE_BASE_URL,
    DEFAULT_MISTRAL_BASE_URL, DEFAULT_OPENAI_BASE_URL,
};
use wire::{
    DeleteResponse, Embedding, EmbeddingObject, EmbeddingsRequest, EmbeddingsResponse,
    ErrorResponse, Usage,
};
use zerocache_adapters_anthropic::AnthropicMessagesProvider;
use zerocache_adapters_azure::new_provider as new_azure_provider;
use zerocache_adapters_bedrock::new_provider as new_bedrock_provider;
use zerocache_adapters_gemini::GeminiProvider;
use zerocache_adapters_huggingface::HuggingFaceProvider;
use zerocache_adapters_mistral::MistralProvider;
use zerocache_adapters_openai::{OpenAiProvider, OpenAiWireChatProvider};
use zerocache_adapters_redis::{RedisCoordinator, RedisStore};
use zerocache_adapters_sled::SledStore;
use zerocache_adapters_vertexai::new_provider as new_vertexai_provider;
use zerocache_core::derive_owner_id;
use zerocache_ports::{
    CompletionStore, EmbedOptions, EmbeddingProvider, EmbeddingStore, ImageEmbeddingProvider,
};

#[tokio::main]
async fn main() {
    // `zerocache-http --health-check` probes the local /health endpoint and
    // exits 0/1. This is the container HEALTHCHECK -- the `FROM scratch` image
    // has no curl/wget/shell, so the binary is its own probe.
    if std::env::args().any(|a| a == "--health-check") {
        std::process::exit(health_check_probe());
    }

    let tracer_provider = otel::init();
    let config = Config::from_env();
    log_overridden_base_urls(&config);
    log_chat_providers(&config);
    log_messages_providers(&config);

    #[cfg(not(feature = "semantic"))]
    if config.semantic_enabled {
        tracing::info!(
            "ZEROCACHE_SEMANTIC is set but this binary was built without the `semantic` feature -- ignoring"
        );
    }

    // One concrete store instance, exposed as multiple trait objects: the
    // embedding, completion, and (sled only) vector-store paths all share the
    // same sled DB / redis pool -- opening a second handle to the same sled
    // directory would fail its exclusive lock.
    #[cfg(feature = "semantic")]
    let completion_vector_store: Option<Arc<dyn zerocache_ports::CompletionVectorStore>>;
    let (store, completion_store): (Arc<dyn EmbeddingStore>, Arc<dyn CompletionStore>) =
        match config.storage_backend {
            StorageBackend::Sled => {
                let sled = Arc::new(
                    SledStore::open(&config.storage_path, config.ttl)
                        .expect("failed to open sled store"),
                );
                #[cfg(feature = "semantic")]
                {
                    completion_vector_store =
                        Some(Arc::clone(&sled) as Arc<dyn zerocache_ports::CompletionVectorStore>);
                }
                if config.ttl.is_some() {
                    let sweeper = Arc::clone(&sled);
                    tokio::spawn(async move {
                        let mut tick = tokio::time::interval(std::time::Duration::from_secs(600));
                        loop {
                            tick.tick().await;
                            let store = Arc::clone(&sweeper);
                            match tokio::task::spawn_blocking(move || store.purge_expired()).await {
                                Ok(Ok(n)) if n > 0 => {
                                    tracing::info!(removed = n, "purged expired cache entries")
                                }
                                Ok(Err(e)) => tracing::warn!("expiry sweep failed: {e}"),
                                _ => {}
                            }
                        }
                    });
                }
                (
                    Arc::clone(&sled) as Arc<dyn EmbeddingStore>,
                    sled as Arc<dyn CompletionStore>,
                )
            }
            StorageBackend::Redis => {
                let redis = RedisStore::connect(&config.redis_url, config.ttl)
                    .expect("failed to connect to redis");
                #[cfg(feature = "semantic")]
                let redis = redis.with_semantic_index_maxlen(config.semantic_index_maxlen);
                let redis = Arc::new(redis);
                #[cfg(feature = "semantic")]
                {
                    completion_vector_store =
                        Some(Arc::clone(&redis) as Arc<dyn zerocache_ports::CompletionVectorStore>);
                }
                (
                    Arc::clone(&redis) as Arc<dyn EmbeddingStore>,
                    redis as Arc<dyn CompletionStore>,
                )
            }
        };

    // Redis-backed cross-replica single-flight only when the flag is set on the
    // redis backend; otherwise the in-process no-op. A redis-connect failure is
    // a hard boot failure -- the operator asked for it, don't silently downgrade.
    let coordinator: Arc<dyn zerocache_ports::CoalescingCoordinator> = match (
        &config.storage_backend,
        config.cross_replica_coalescing,
    ) {
        (StorageBackend::Redis, true) => {
            let c = RedisCoordinator::connect(&config.redis_url)
                .expect("failed to connect the cross-replica coordinator to redis");
            tracing::info!("cross-replica request coalescing is ON (redis single-flight)");
            Arc::new(c)
        }
        (StorageBackend::Sled, true) => {
            tracing::warn!(
                    "ZEROCACHE_CROSS_REPLICA_COALESCING is set but the storage backend is sled; cross-replica coalescing needs redis and is disabled"
                );
            Arc::new(coalesce::NoopCoordinator)
        }
        _ => Arc::new(coalesce::NoopCoordinator),
    };

    let gemini_provider = Arc::new(GeminiProvider::new(config.gemini_base_url.clone()));

    let mut providers: HashMap<String, Arc<dyn EmbeddingProvider>> = HashMap::new();
    providers.insert(
        "openai".to_string(),
        Arc::new(OpenAiProvider::new(config.openai_base_url.clone())),
    );
    providers.insert(
        "mistral".to_string(),
        Arc::new(MistralProvider::new(config.mistral_base_url.clone())),
    );
    providers.insert(
        "gemini".to_string(),
        Arc::clone(&gemini_provider) as Arc<dyn EmbeddingProvider>,
    );
    providers.insert(
        "huggingface".to_string(),
        Arc::new(HuggingFaceProvider::new(
            config.huggingface_base_url.clone(),
        )),
    );

    let mut image_providers: HashMap<String, Arc<dyn ImageEmbeddingProvider>> = HashMap::new();
    image_providers.insert(
        "gemini".to_string(),
        gemini_provider as Arc<dyn ImageEmbeddingProvider>,
    );

    // Registered unconditionally: both are constructible from pure defaults,
    // and a missing per-request coordinate (Vertex project, Bedrock region)
    // is a per-request resolution error, not a startup one.
    providers.insert(
        "bedrock".to_string(),
        Arc::new(new_bedrock_provider(
            config.bedrock_region.clone(),
            config.bedrock_endpoint_template.clone(),
        )),
    );
    providers.insert(
        "vertexai".to_string(),
        Arc::new(new_vertexai_provider(
            config.vertex_project.clone(),
            config.vertex_location.clone(),
            config.vertex_endpoint_template.clone(),
        )),
    );

    // Azure is the exception: an Azure resource name *is* its hostname, so
    // there is no default endpoint to fall back to. Either surface alone is
    // enough to register the provider -- a Foundry-only deployment (no Azure
    // OpenAI resource at all) is a real, supported configuration, and
    // AzureRouter::resolve returns a clean ProviderError naming the missing
    // env var if a caller's model then targets the unconfigured surface.
    // With both env vars unset, POST /azure/v1/embeddings returns the
    // existing 404 "unknown provider" straight out of the missing map key --
    // the same structural mechanism that already makes
    // /openai/v1/images/embeddings 404, with no extra enforcement code.
    if config.azure_openai_base_url.is_some() || config.azure_foundry_base_url.is_some() {
        providers.insert(
            "azure".to_string(),
            Arc::new(new_azure_provider(
                config.azure_openai_base_url.clone(),
                config.azure_foundry_base_url.clone(),
                config.azure_foundry_api_version.clone(),
                config.azure_auth_mode,
            )),
        );
    } else {
        tracing::info!(
            "neither ZEROCACHE_AZURE_OPENAI_BASE_URL nor ZEROCACHE_AZURE_FOUNDRY_BASE_URL is set -- the 'azure' provider is not registered and /azure/v1/embeddings will return 404"
        );
    }

    let port = config.port;

    // Chat-completion providers, keyed by `{provider}` path segment: one
    // OpenAiWireChatProvider per entry in the merged chat-provider registry
    // (BUILTIN_CHAT_PROVIDERS + ZEROCACHE_CHAT_PROVIDERS). An unregistered
    // name 404s out of the missing key.
    let mut completion_providers: HashMap<
        String,
        Arc<dyn zerocache_ports::ChatCompletionProvider>,
    > = HashMap::new();
    let mut completion_stream_providers: HashMap<
        String,
        Arc<dyn zerocache_ports::StreamingChatCompletionProvider>,
    > = HashMap::new();
    for (name, url) in &config.chat_providers {
        let adapter = Arc::new(OpenAiWireChatProvider::new(url.clone()));
        completion_providers.insert(
            name.clone(),
            adapter.clone() as Arc<dyn zerocache_ports::ChatCompletionProvider>,
        );
        completion_stream_providers.insert(
            name.clone(),
            adapter as Arc<dyn zerocache_ports::StreamingChatCompletionProvider>,
        );
    }

    // Anthropic /v1/messages providers: one AnthropicMessagesProvider per
    // entry in config.messages_providers (built-in `anthropic` + any
    // ZEROCACHE_MESSAGES_PROVIDERS additions).
    let mut messages_providers: HashMap<String, Arc<dyn zerocache_ports::MessagesProvider>> =
        HashMap::new();
    for (name, url) in &config.messages_providers {
        messages_providers.insert(
            name.clone(),
            Arc::new(AnthropicMessagesProvider::new(url.clone())),
        );
    }

    #[cfg(feature = "semantic")]
    let (semantic, semantic_poll_cursor) = match completion_vector_store {
        Some(vs) => match semantic::build_semantic_state(&config, vs) {
            Some(st) => {
                // rebuild_index runs a blocking paged XRANGE inline; intentional here —
                // this is before axum::serve, nothing else is scheduled on the runtime yet.
                // Do not move it after the server starts without wrapping it in spawn_blocking.
                let cursor = semantic::rebuild_index(&st, &config);
                (Some(st), cursor)
            }
            None => (None, None),
        },
        None => (None, None),
    };

    let state = Arc::new(AppState {
        store,
        providers,
        image_providers,
        metrics: Metrics::new(),
        in_flight: std::sync::Mutex::new(HashMap::new()),
        image_in_flight: std::sync::Mutex::new(HashMap::new()),
        completion_store,
        completion_providers,
        completion_stream_providers,
        messages_providers,
        completion_in_flight: std::sync::Mutex::new(HashMap::new()),
        coordinator,
        spend: config
            .max_tokens_per_hour
            .map_or_else(spend::SpendCap::off, spend::SpendCap::per_hour),
        #[cfg(feature = "semantic")]
        semantic,
    });

    #[cfg(feature = "semantic")]
    if let Some(cursor) = semantic_poll_cursor {
        tokio::spawn(semantic::run_semantic_poll_task(
            Arc::clone(&state),
            cursor,
            std::time::Duration::from_millis(config.semantic_poll_ms),
        ));
    }

    let admin_token: Arc<Option<String>> = Arc::new(config.admin_token.clone());
    if admin_token.is_some() {
        tracing::info!("/metrics and /dashboard require ZEROCACHE_ADMIN_TOKEN");
    }
    let admin_routes = Router::new()
        .route("/metrics", get(metrics_handler))
        .route("/dashboard", get(dashboard::index))
        .route("/dashboard/", get(dashboard::index))
        .route("/dashboard/*path", get(dashboard::asset))
        .route_layer(axum::middleware::from_fn(move |req, next| {
            let token = Arc::clone(&admin_token);
            require_admin(token, req, next)
        }));

    let app = Router::new()
        .route(
            "/:provider/v1/embeddings",
            post(embeddings_handler).delete(delete_handler),
        )
        .route(
            "/:provider/v1/images/embeddings",
            post(image_embeddings_handler).delete(delete_image_handler),
        )
        .route(
            "/:provider/v1/chat/completions",
            post(chat_completions_handler).delete(delete_chat_completions_handler),
        )
        .route(
            "/:provider/v1/messages",
            post(messages_handler).delete(delete_messages_handler),
        )
        .route("/health", get(health_handler))
        .route("/ready", get(ready_handler))
        .merge(admin_routes)
        .layer(axum::extract::DefaultBodyLimit::max(config.max_body_bytes))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state),
            track_http,
        ))
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port))
        .await
        .expect("failed to bind port");
    tracing::info!(port, "zerocache-http listening");
    tracing::info!("savings dashboard at http://localhost:{port}/dashboard");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("server error");

    // The batch span exporter buffers spans in memory; an unflushed exit
    // can silently drop whatever hasn't been sent yet. Only relevant when
    // OTLP export is actually enabled (otel::init returns None otherwise).
    if let Some(provider) = tracer_provider {
        if let Err(e) = provider.shutdown() {
            eprintln!("warning: failed to flush OpenTelemetry spans on shutdown: {e}");
        }
    }
}

/// Notes at startup when an operator has repointed a provider's base URL away
/// from its real default -- e.g. at a self-hosted vLLM/LM Studio/TGI instance.
///
/// This used to be a `warn!` about stale cache hits: `CacheKey::derive` did
/// not include the endpoint, so repointing an adapter silently reused vectors
/// computed by the previous upstream. That hazard is gone -- the cache key now
/// carries `EmbeddingProvider::cache_scope`, which for these four adapters is
/// the configured base URL, so repointing produces a clean cold cache instead
/// of a wrong hit. Kept at `info` because "your hit rate is about to drop to
/// zero" is still worth saying out loud once at startup; it just is not a
/// correctness warning anymore.
fn log_overridden_base_urls(config: &Config) {
    let overrides = [
        (
            "ZEROCACHE_OPENAI_BASE_URL",
            &config.openai_base_url,
            DEFAULT_OPENAI_BASE_URL,
        ),
        (
            "ZEROCACHE_MISTRAL_BASE_URL",
            &config.mistral_base_url,
            DEFAULT_MISTRAL_BASE_URL,
        ),
        (
            "ZEROCACHE_GEMINI_BASE_URL",
            &config.gemini_base_url,
            DEFAULT_GEMINI_BASE_URL,
        ),
        (
            "ZEROCACHE_HUGGINGFACE_BASE_URL",
            &config.huggingface_base_url,
            DEFAULT_HUGGINGFACE_BASE_URL,
        ),
    ];

    for (env_var_name, actual, default) in overrides {
        if actual != default {
            tracing::info!(
                "{env_var_name} is overridden to '{actual}' -- cache entries are keyed by endpoint, so requests against this endpoint start from a cold cache rather than reusing anything cached under the default endpoint"
            );
        }
    }
}

/// Logs the resolved chat-provider registry so a typo in
/// ZEROCACHE_CHAT_PROVIDERS shows up at boot, not on first request. Chat
/// provider URLs carry no secrets (BYOK: the key is per-request).
fn log_chat_providers(config: &Config) {
    for (name, url) in &config.chat_providers {
        tracing::info!("chat provider '{name}' -> {url}/chat/completions");
    }
}

/// Logs the resolved Messages-provider registry so a typo in
/// ZEROCACHE_MESSAGES_PROVIDERS shows at boot, not on first request. URLs
/// carry no secrets (BYOK: the key is per-request).
fn log_messages_providers(config: &Config) {
    for (name, url) in &config.messages_providers {
        tracing::info!("messages provider '{name}' -> {url}/v1/messages");
    }
}

/// Resolves on Ctrl+C (works on every platform, including the Windows dev
/// environment) or, on Unix only, SIGTERM (what Kubernetes sends a pod
/// before force-killing it after the grace period). Whichever fires first
/// wins; the other branch is simply dropped.
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }

    tracing::info!("shutdown signal received, finishing in-flight requests");
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<String> {
    let value = headers
        .get(axum::http::header::AUTHORIZATION)?
        .to_str()
        .ok()?;
    let (scheme, rest) = value.split_once(' ')?;
    let key = rest.trim();
    (scheme.eq_ignore_ascii_case("bearer") && !key.is_empty()).then(|| key.to_string())
}

/// The most inputs one embeddings request may carry, matching OpenAI's own limit.
const MAX_INPUTS: usize = 2048;

fn inputs_within_limit(n: usize) -> Result<(), (StatusCode, Json<ErrorResponse>)> {
    if n > MAX_INPUTS {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: format!("too many inputs: {n} (the limit is {MAX_INPUTS} per request)"),
            }),
        ));
    }
    Ok(())
}

/// Axum's default `Json<T>` extractor rejection is plain text, not this
/// app's `{"error": "..."}` shape every other error path uses -- a real gap
/// found via LangChain TS battle-testing (a consumer parsing all error
/// bodies uniformly broke on this one path). `.status()`/`.body_text()` are
/// generated by axum-core's `composite_rejection!` macro for every
/// `JsonRejection` variant, so this preserves the exact same status code
/// (400 for invalid JSON syntax, 422 for valid JSON that doesn't match the
/// target shape, etc.) and message axum already computed correctly --
/// only the response envelope changes.
/// What the caller sees for a failed upstream call: a rejected key, a rate
/// limit or a bad request keep their meaning, anything else is a gateway error.
fn provider_status(e: &zerocache_ports::ProviderError) -> StatusCode {
    let text = e.0.to_ascii_lowercase();
    if text.contains("api key not valid")
        || text.contains("api_key_invalid")
        || text.contains("incorrect api key")
    {
        return StatusCode::UNAUTHORIZED;
    }
    match e.status_hint() {
        Some(401 | 403) => StatusCode::UNAUTHORIZED,
        Some(429) => StatusCode::TOO_MANY_REQUESTS,
        Some(400 | 404 | 422) => StatusCode::BAD_REQUEST,
        _ => StatusCode::BAD_GATEWAY,
    }
}

fn json_rejection_to_error_response(rejection: JsonRejection) -> (StatusCode, Json<ErrorResponse>) {
    (
        rejection.status(),
        Json(ErrorResponse {
            error: rejection.body_text(),
        }),
    )
}

#[tracing::instrument(skip_all, fields(provider = %provider_name))]
async fn embeddings_handler(
    State(state): State<Arc<AppState>>,
    Path(provider_name): Path<String>,
    headers: HeaderMap,
    body: Result<Json<EmbeddingsRequest>, JsonRejection>,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    let Json(request) = body.map_err(json_rejection_to_error_response)?;

    let api_key = extract_bearer_token(&headers).ok_or_else(|| {
        (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "missing or malformed Authorization header (expected 'Bearer <key>')"
                    .to_string(),
            }),
        )
    })?;

    let provider = state
        .providers
        .get(&provider_name)
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorResponse {
                    error: format!("unknown provider '{provider_name}'"),
                }),
            )
        })?;

    let owner_id = derive_owner_id(&api_key);
    inputs_within_limit(request.input.len())?;
    let bad_request = |error: String| (StatusCode::BAD_REQUEST, Json(ErrorResponse { error }));
    let format = request.encoding().map_err(bad_request)?;
    let dimensions = request.checked_dimensions().map_err(bad_request)?;
    let model = request.model;
    let texts = request.input;

    refuse_over_cap(&state, &owner_id)?;
    let embed_request = EmbedRequest {
        provider,
        provider_name: &provider_name,
        api_key: &api_key,
        owner_id,
        model: &model,
        texts: &texts,
        options: EmbedOptions { dimensions },
    };

    let result = embed_batch(&state, embed_request).await;

    let (vectors, stats) = result.map_err(|err| {
        let status = match &err {
            AppError::Provider(p) => provider_status(p),
            AppError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(ErrorResponse {
                error: err.to_string(),
            }),
        )
    })?;

    state
        .spend
        .record(owner_id, u64::from(stats.provider_total_tokens));
    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| EmbeddingObject {
            object: "embedding",
            embedding: Embedding::encode(embedding, format),
            index,
        })
        .collect();

    let mut response = Json(EmbeddingsResponse {
        object: "list",
        data,
        model,
        usage: Usage {
            prompt_tokens: stats.provider_prompt_tokens,
            total_tokens: stats.provider_total_tokens,
        },
    })
    .into_response();

    let headers = response.headers_mut();
    headers.insert(
        "x-zerocache-hits",
        stats
            .hits
            .to_string()
            .parse()
            .expect("digit string is a valid header value"),
    );
    headers.insert(
        "x-zerocache-misses",
        stats
            .misses
            .to_string()
            .parse()
            .expect("digit string is a valid header value"),
    );

    Ok(response)
}

#[tracing::instrument(skip_all, fields(provider = %provider_name))]
async fn delete_handler(
    State(state): State<Arc<AppState>>,
    Path(provider_name): Path<String>,
    headers: HeaderMap,
    body: Result<Json<EmbeddingsRequest>, JsonRejection>,
) -> Result<Json<DeleteResponse>, (StatusCode, Json<ErrorResponse>)> {
    let Json(request) = body.map_err(json_rejection_to_error_response)?;

    let api_key = extract_bearer_token(&headers).ok_or_else(|| {
        (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "missing or malformed Authorization header (expected 'Bearer <key>')"
                    .to_string(),
            }),
        )
    })?;

    let provider = state
        .providers
        .get(&provider_name)
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorResponse {
                    error: format!("unknown provider '{provider_name}'"),
                }),
            )
        })?;

    let owner_id = derive_owner_id(&api_key);
    inputs_within_limit(request.input.len())?;
    let dimensions = request
        .checked_dimensions()
        .map_err(|error| (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })))?;
    let model = request.model;
    let texts = request.input;

    let delete_request = DeleteRequest {
        provider: provider.as_ref(),
        provider_name: &provider_name,
        owner_id,
        model: &model,
        texts: &texts,
        options: EmbedOptions { dimensions },
    };

    let deleted = delete_batch(&state, delete_request).await.map_err(|err| {
        let status = match &err {
            AppError::Provider(p) => provider_status(p),
            AppError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(ErrorResponse {
                error: err.to_string(),
            }),
        )
    })?;

    Ok(Json(DeleteResponse { deleted }))
}

#[tracing::instrument(skip_all, fields(provider = %provider_name))]
async fn image_embeddings_handler(
    State(state): State<Arc<AppState>>,
    Path(provider_name): Path<String>,
    headers: HeaderMap,
    body: Result<Json<EmbeddingsRequest>, JsonRejection>,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    let Json(request) = body.map_err(json_rejection_to_error_response)?;

    let api_key = extract_bearer_token(&headers).ok_or_else(|| {
        (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "missing or malformed Authorization header (expected 'Bearer <key>')"
                    .to_string(),
            }),
        )
    })?;

    let provider = state
        .image_providers
        .get(&provider_name)
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorResponse {
                    error: format!("provider '{provider_name}' does not support image embeddings"),
                }),
            )
        })?;

    if request.dimensions.is_some() || request.encoding_format.is_some() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "dimensions and encoding_format are not supported for image embeddings"
                    .to_string(),
            }),
        ));
    }
    let owner_id = derive_owner_id(&api_key);
    let model = request.model;

    let images: Vec<zerocache_ports::ImageInput> = request
        .input
        .iter()
        .map(|uri| image::parse_data_uri(uri))
        .collect::<Result<_, _>>()
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(ErrorResponse { error: e })))?;

    let embed_request = app::EmbedImageRequest {
        provider,
        provider_name: &provider_name,
        api_key: &api_key,
        owner_id,
        model: &model,
        images: &images,
    };

    let result = app::embed_image_batch(&state, embed_request).await;

    let (vectors, stats) = result.map_err(|err| {
        let status = match &err {
            AppError::Provider(p) => provider_status(p),
            AppError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(ErrorResponse {
                error: err.to_string(),
            }),
        )
    })?;

    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| EmbeddingObject {
            object: "embedding",
            embedding: Embedding::Floats(embedding),
            index,
        })
        .collect();

    let mut response = Json(EmbeddingsResponse {
        object: "list",
        data,
        model,
        usage: Usage {
            prompt_tokens: stats.provider_prompt_tokens,
            total_tokens: stats.provider_total_tokens,
        },
    })
    .into_response();

    let headers = response.headers_mut();
    headers.insert(
        "x-zerocache-hits",
        stats
            .hits
            .to_string()
            .parse()
            .expect("digit string is a valid header value"),
    );
    headers.insert(
        "x-zerocache-misses",
        stats
            .misses
            .to_string()
            .parse()
            .expect("digit string is a valid header value"),
    );

    Ok(response)
}

#[tracing::instrument(skip_all, fields(provider = %provider_name))]
async fn delete_image_handler(
    State(state): State<Arc<AppState>>,
    Path(provider_name): Path<String>,
    headers: HeaderMap,
    body: Result<Json<EmbeddingsRequest>, JsonRejection>,
) -> Result<Json<DeleteResponse>, (StatusCode, Json<ErrorResponse>)> {
    let Json(request) = body.map_err(json_rejection_to_error_response)?;

    let api_key = extract_bearer_token(&headers).ok_or_else(|| {
        (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "missing or malformed Authorization header (expected 'Bearer <key>')"
                    .to_string(),
            }),
        )
    })?;

    let provider = state
        .image_providers
        .get(&provider_name)
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorResponse {
                    error: format!("provider '{provider_name}' does not support image embeddings"),
                }),
            )
        })?;

    let owner_id = derive_owner_id(&api_key);
    let model = request.model;

    let images: Vec<zerocache_ports::ImageInput> = request
        .input
        .iter()
        .map(|uri| image::parse_data_uri(uri))
        .collect::<Result<_, _>>()
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(ErrorResponse { error: e })))?;

    let delete_request = app::DeleteImageRequest {
        provider: provider.as_ref(),
        provider_name: &provider_name,
        owner_id,
        model: &model,
        images: &images,
    };

    let deleted = app::delete_image_batch(&state, delete_request)
        .await
        .map_err(|err| {
            let status = match &err {
                AppError::Provider(p) => provider_status(p),
                AppError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
            };
            (
                status,
                Json(ErrorResponse {
                    error: err.to_string(),
                }),
            )
        })?;

    Ok(Json(DeleteResponse { deleted }))
}

/// `POST /{provider}/v1/chat/completions` -- the semantic completion cache.
/// The request/response body is the OpenAI chat shape, forwarded verbatim
/// to the upstream provider on a miss; a hit replays the stored body with a
/// `200`. An `X-Zerocache-Completion-Hit: true|false` header says which.
///
/// Only deterministic requests (temperature 0 or an explicit seed) are ever
/// cached -- anything else is a transparent passthrough. See
/// `crate::completion`.
#[tracing::instrument(skip_all, fields(provider = %provider_name))]
async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    Path(provider_name): Path<String>,
    headers: HeaderMap,
    body: Result<Json<serde_json::Value>, JsonRejection>,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    let Json(request_body) = body.map_err(json_rejection_to_error_response)?;

    let api_key = extract_bearer_token(&headers).ok_or_else(|| {
        (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "missing or malformed Authorization header (expected 'Bearer <key>')"
                    .to_string(),
            }),
        )
    })?;

    let provider = state
        .completion_providers
        .get(&provider_name)
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorResponse {
                    error: format!("unknown provider '{provider_name}'"),
                }),
            )
        })?;

    let model = request_body
        .get("model")
        .and_then(|m| m.as_str())
        .ok_or_else(|| {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(ErrorResponse {
                    error: "request body is missing a string 'model' field".to_string(),
                }),
            )
        })?
        .to_string();

    let wants_stream = request_body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    if wants_stream {
        let stream_provider = state
            .completion_stream_providers
            .get(&provider_name)
            .cloned()
            .ok_or_else(|| {
                (
                    StatusCode::NOT_FOUND,
                    Json(ErrorResponse {
                        error: format!("unknown provider '{provider_name}'"),
                    }),
                )
            })?;

        if !zerocache_core::completion_request_is_cacheable(&request_body) {
            return stream_passthrough(stream_provider, api_key, request_body).await;
        }

        let owner_id = derive_owner_id(&api_key);
        refuse_over_cap(&state, &owner_id)?;
        let outcome = completion::complete_streaming(
            Arc::clone(&state),
            completion::CompletionStreamRequest {
                stream_provider,
                provider_name: &provider_name,
                api_key: &api_key,
                owner_id,
                model: &model,
                body: &request_body,
            },
        )
        .await
        .map_err(|err| {
            let status = match &err {
                AppError::Provider(p) => provider_status(p),
                AppError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
            };
            (
                status,
                Json(ErrorResponse {
                    error: err.to_string(),
                }),
            )
        })?;

        return Ok(streaming_response(outcome));
    }

    let owner_id = derive_owner_id(&api_key);
    refuse_over_cap(&state, &owner_id)?;

    let outcome = complete(
        &state,
        CompletionRequest {
            provider,
            provider_name: &provider_name,
            api_key: &api_key,
            owner_id,
            model: &model,
            body: &request_body,
        },
    )
    .await
    .map_err(|err| {
        let status = match &err {
            AppError::Provider(p) => provider_status(p),
            AppError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(ErrorResponse {
                error: err.to_string(),
            }),
        )
    })?;

    if !outcome.hit {
        state
            .spend
            .record(owner_id, spend::tokens_in_reply(&outcome.response.body));
    }

    // Forward the upstream status verbatim (a hit is always 200); a value
    // outside the valid range would only come from a broken upstream, so
    // fall back to 502 rather than panic.
    let status = StatusCode::from_u16(outcome.response.status).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut response = (status, Json(outcome.response.body)).into_response();
    response.headers_mut().insert(
        "x-zerocache-completion-hit",
        if outcome.hit { "true" } else { "false" }
            .parse()
            .expect("static ascii is a valid header value"),
    );
    if let Some(kind) = outcome.hit_kind {
        response.headers_mut().insert(
            "x-zerocache-completion-hit-kind",
            match kind {
                completion::HitKind::Exact => "exact",
                completion::HitKind::Semantic => "semantic",
            }
            .parse()
            .expect("static ascii is a valid header value"),
        );
    }
    if let Some(score) = outcome.semantic_score {
        if let Ok(v) = format!("{score:.3}").parse() {
            response
                .headers_mut()
                .insert("x-zerocache-semantic-score", v);
        }
    }
    Ok(response)
}

/// `DELETE /{provider}/v1/chat/completions` -- evict the cache entry a
/// matching `POST` would have hit, scoped to the caller's own `owner_id`.
/// Same body shape and validation ladder as the `POST`; `stream` /
/// `stream_options` are on the canonicalization denylist, so a body carrying
/// either targets the same entry. Response: `{"deleted": 1}` -- the count is
/// keys requested, not keys found (deletion is idempotent), matching
/// `DELETE /{provider}/v1/embeddings`.
#[tracing::instrument(skip_all, fields(provider = %provider_name))]
async fn delete_chat_completions_handler(
    State(state): State<Arc<AppState>>,
    Path(provider_name): Path<String>,
    headers: HeaderMap,
    body: Result<Json<serde_json::Value>, JsonRejection>,
) -> Result<Json<DeleteResponse>, (StatusCode, Json<ErrorResponse>)> {
    let Json(request_body) = body.map_err(json_rejection_to_error_response)?;

    let api_key = extract_bearer_token(&headers).ok_or_else(|| {
        (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "missing or malformed Authorization header (expected 'Bearer <key>')"
                    .to_string(),
            }),
        )
    })?;

    let provider = state
        .completion_providers
        .get(&provider_name)
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorResponse {
                    error: format!("unknown provider '{provider_name}'"),
                }),
            )
        })?;

    let model = request_body
        .get("model")
        .and_then(|m| m.as_str())
        .ok_or_else(|| {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(ErrorResponse {
                    error: "request body is missing a string 'model' field".to_string(),
                }),
            )
        })?
        .to_string();

    let owner_id = derive_owner_id(&api_key);

    delete_completion(
        &state,
        CompletionDeleteRequest {
            provider,
            provider_name: &provider_name,
            owner_id,
            model: &model,
            body: &request_body,
        },
    )
    .await
    .map_err(|err| {
        let status = match &err {
            AppError::Provider(p) => provider_status(p),
            AppError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(ErrorResponse {
                error: err.to_string(),
            }),
        )
    })?;

    Ok(Json(DeleteResponse { deleted: 1 }))
}

/// Pipe an upstream SSE stream straight to the client with no caching, no
/// buffering, no metrics -- for a `stream:true` request that is not
/// deterministic enough to cache.
async fn stream_passthrough(
    provider: Arc<dyn zerocache_ports::StreamingChatCompletionProvider>,
    api_key: String,
    body: serde_json::Value,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    let (status, upstream) = provider
        .chat_completion_stream(&api_key, &body)
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )
        })?;

    let mapped = futures::StreamExt::map(upstream, |item| {
        item.map(axum::body::Bytes::from)
            .map_err(|e| std::io::Error::other(e.to_string()))
    });
    let mut response = Response::builder()
        .status(StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY))
        .body(axum::body::Body::from_stream(mapped))
        .expect("building a streaming response with a valid status cannot fail");
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        "text/event-stream".parse().expect("static ascii"),
    );
    response.headers_mut().insert(
        "x-zerocache-completion-hit",
        "false".parse().expect("static ascii"),
    );
    Ok(response)
}

/// Builds the forwarded `MessageHeaders` from the incoming request headers.
fn messages_headers_from(headers: &HeaderMap) -> zerocache_ports::MessageHeaders {
    let get = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    };
    // `HeaderMap::get` yields only the first value; a caller may send several
    // `anthropic-beta` lines. Comma-join them so none is lost upstream or from
    // the cache key. `anthropic-version` stays single.
    let beta = {
        let joined = headers
            .get_all("anthropic-beta")
            .iter()
            .filter_map(|v| v.to_str().ok())
            .collect::<Vec<_>>()
            .join(",");
        (!joined.is_empty()).then_some(joined)
    };
    zerocache_ports::MessageHeaders {
        anthropic_version: get("anthropic-version"),
        anthropic_beta: beta,
    }
}

/// `POST /{provider}/v1/messages` -- the Anthropic native completion cache.
/// The body is Anthropic's `/v1/messages` shape, forwarded verbatim upstream
/// on a miss; a hit replays the stored body with a `200`. Only deterministic
/// requests (`temperature: 0`, non-empty `messages`, no adaptive/enabled
/// `thinking`) are cached -- anything else is a transparent passthrough.
/// `stream: true` is a raw byte passthrough. See `crate::messages`.
#[tracing::instrument(skip_all, fields(provider = %provider_name))]
async fn messages_handler(
    State(state): State<Arc<AppState>>,
    Path(provider_name): Path<String>,
    headers: HeaderMap,
    body: Result<Json<serde_json::Value>, JsonRejection>,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    let Json(request_body) = body.map_err(json_rejection_to_error_response)?;

    let api_key = extract_bearer_token(&headers).ok_or_else(|| {
        (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "missing or malformed Authorization header (expected 'Bearer <key>')"
                    .to_string(),
            }),
        )
    })?;

    let provider = state
        .messages_providers
        .get(&provider_name)
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorResponse {
                    error: format!("unknown provider '{provider_name}'"),
                }),
            )
        })?;

    let model = request_body
        .get("model")
        .and_then(|m| m.as_str())
        .ok_or_else(|| {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(ErrorResponse {
                    error: "request body is missing a string 'model' field".to_string(),
                }),
            )
        })?
        .to_string();

    let msg_headers = messages_headers_from(&headers);

    let wants_stream = request_body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if wants_stream {
        return messages_stream_passthrough(provider, api_key, request_body, msg_headers).await;
    }

    let owner_id = derive_owner_id(&api_key);
    refuse_over_cap(&state, &owner_id)?;
    let outcome = messages::complete_messages(
        &state,
        messages::MessagesRequest {
            provider,
            provider_name: &provider_name,
            api_key: &api_key,
            owner_id,
            model: &model,
            body: &request_body,
            headers: msg_headers,
        },
    )
    .await
    .map_err(|err| {
        let status = match &err {
            AppError::Provider(p) => provider_status(p),
            AppError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(ErrorResponse {
                error: err.to_string(),
            }),
        )
    })?;

    if !outcome.hit {
        state
            .spend
            .record(owner_id, spend::tokens_in_reply(&outcome.response.body));
    }

    // Forward the upstream status verbatim (a hit is 200); an out-of-range
    // value can only come from a broken upstream -> 502.
    let status = StatusCode::from_u16(outcome.response.status).unwrap_or(StatusCode::BAD_GATEWAY);
    // Deferred: upstream rate-limit / request-id headers are not forwarded on this path
    // (needs a ports change touching the shared chat surface). See Deviations item 30.
    let mut response = (status, Json(outcome.response.body)).into_response();
    response.headers_mut().insert(
        "x-zerocache-completion-hit",
        if outcome.hit { "true" } else { "false" }
            .parse()
            .expect("static ascii is a valid header value"),
    );
    if outcome.hit_kind.is_some() {
        // v1 has only exact matches on this surface -- emit `exact` for
        // symmetry with the chat handler.
        response.headers_mut().insert(
            "x-zerocache-completion-hit-kind",
            "exact"
                .parse()
                .expect("static ascii is a valid header value"),
        );
    }
    Ok(response)
}

/// `DELETE /{provider}/v1/messages` -- evict the entry a matching `POST`
/// would hit, scoped to the caller's `owner_id`. Same validation ladder as
/// the `POST`; `stream` is on the canonicalization denylist so a body
/// carrying it targets the same entry. Response: `{"deleted": 1}`, idempotent.
#[tracing::instrument(skip_all, fields(provider = %provider_name))]
async fn delete_messages_handler(
    State(state): State<Arc<AppState>>,
    Path(provider_name): Path<String>,
    headers: HeaderMap,
    body: Result<Json<serde_json::Value>, JsonRejection>,
) -> Result<Json<DeleteResponse>, (StatusCode, Json<ErrorResponse>)> {
    let Json(request_body) = body.map_err(json_rejection_to_error_response)?;

    let api_key = extract_bearer_token(&headers).ok_or_else(|| {
        (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "missing or malformed Authorization header (expected 'Bearer <key>')"
                    .to_string(),
            }),
        )
    })?;

    let provider = state
        .messages_providers
        .get(&provider_name)
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(ErrorResponse {
                    error: format!("unknown provider '{provider_name}'"),
                }),
            )
        })?;

    let model = request_body
        .get("model")
        .and_then(|m| m.as_str())
        .ok_or_else(|| {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(ErrorResponse {
                    error: "request body is missing a string 'model' field".to_string(),
                }),
            )
        })?
        .to_string();

    let owner_id = derive_owner_id(&api_key);

    messages::delete_messages(
        &state,
        messages::MessagesDeleteRequest {
            provider,
            provider_name: &provider_name,
            owner_id,
            model: &model,
            body: &request_body,
            headers: messages_headers_from(&headers),
        },
    )
    .await
    .map_err(|err| {
        let status = match &err {
            AppError::Provider(p) => provider_status(p),
            AppError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(ErrorResponse {
                error: err.to_string(),
            }),
        )
    })?;

    Ok(Json(DeleteResponse { deleted: 1 }))
}

/// Pipe an Anthropic `/v1/messages` SSE stream straight to the client with no
/// caching, buffering, or metrics -- every `stream: true` request on this
/// surface (buffer-and-replay is deferred). `text/event-stream` for a 2xx
/// status, `application/json` otherwise (a non-2xx yields an error body).
async fn messages_stream_passthrough(
    provider: Arc<dyn zerocache_ports::MessagesProvider>,
    api_key: String,
    body: serde_json::Value,
    headers: zerocache_ports::MessageHeaders,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    let (status, upstream) = provider
        .messages_stream_passthrough(&api_key, &body, &headers)
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )
        })?;

    let mapped = futures::StreamExt::map(upstream, |item| {
        item.map(axum::body::Bytes::from)
            .map_err(|e| std::io::Error::other(e.to_string()))
    });
    let is_2xx = (200..300).contains(&status);
    let mut response = Response::builder()
        .status(StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY))
        .body(axum::body::Body::from_stream(mapped))
        .expect("building a streaming response with a valid status cannot fail");
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        if is_2xx {
            "text/event-stream"
        } else {
            "application/json"
        }
        .parse()
        .expect("static ascii"),
    );
    response.headers_mut().insert(
        "x-zerocache-completion-hit",
        "false".parse().expect("static ascii"),
    );
    Ok(response)
}

/// Turns a `complete_streaming` outcome into the HTTP response: a
/// `text/event-stream` body plus the same `X-Zerocache-Completion-Hit` /
/// `-Hit-Kind` / `-Semantic-Score` headers the non-streaming handler sets, or
/// the forwarded non-2xx upstream error.
fn streaming_response(outcome: completion::StreamingOutcome) -> Response {
    match outcome {
        completion::StreamingOutcome::Stream {
            body,
            hit,
            hit_kind,
            semantic_score,
        } => {
            let mut response = Response::builder()
                .status(StatusCode::OK)
                .body(body)
                .expect("building a streaming response with a valid status cannot fail");
            let headers = response.headers_mut();
            headers.insert(
                axum::http::header::CONTENT_TYPE,
                "text/event-stream".parse().expect("static ascii"),
            );
            headers.insert(
                "x-zerocache-completion-hit",
                if hit { "true" } else { "false" }
                    .parse()
                    .expect("static ascii is a valid header value"),
            );
            if let Some(kind) = hit_kind {
                headers.insert(
                    "x-zerocache-completion-hit-kind",
                    match kind {
                        completion::HitKind::Exact => "exact",
                        completion::HitKind::Semantic => "semantic",
                    }
                    .parse()
                    .expect("static ascii is a valid header value"),
                );
            }
            if let Some(score) = semantic_score {
                if let Ok(v) = format!("{score:.3}").parse() {
                    response
                        .headers_mut()
                        .insert("x-zerocache-semantic-score", v);
                }
            }
            response
        }
        completion::StreamingOutcome::UpstreamError(resp) => {
            let status = StatusCode::from_u16(resp.status).unwrap_or(StatusCode::BAD_GATEWAY);
            let mut response = (status, Json(resp.body)).into_response();
            response.headers_mut().insert(
                "x-zerocache-completion-hit",
                "false".parse().expect("static ascii"),
            );
            response
        }
    }
}

/// Whether a request may see the operator pages. Open when no token is set;
/// otherwise the token must arrive as a bearer header, a cookie, or `?token=`.
fn admin_allowed(token: Option<&str>, headers: &HeaderMap, query: Option<&str>) -> bool {
    let Some(want) = token else { return true };
    let same = |got: &str| {
        got.len() == want.len()
            && got
                .bytes()
                .zip(want.bytes())
                .fold(0u8, |acc, (a, b)| acc | (a ^ b))
                == 0
    };
    if let Some(got) = extract_bearer_token(headers) {
        if same(&got) {
            return true;
        }
    }
    if let Some(cookies) = headers
        .get(axum::http::header::COOKIE)
        .and_then(|v| v.to_str().ok())
    {
        for part in cookies.split(';') {
            if let Some(got) = part.trim().strip_prefix("zc_admin=") {
                if same(got) {
                    return true;
                }
            }
        }
    }
    query
        .into_iter()
        .flat_map(|q| q.split('&'))
        .filter_map(|kv| kv.strip_prefix("token="))
        .any(same)
}

async fn require_admin(
    token: Arc<Option<String>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let allowed = admin_allowed(token.as_deref(), req.headers(), req.uri().query());
    if !allowed {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "this page needs the admin token (ZEROCACHE_ADMIN_TOKEN)".to_string(),
            }),
        )
            .into_response();
    }
    // Remember a token given in the address bar, so the dashboard's own
    // polling of /metrics works without changing the page.
    let from_query = token.is_some()
        && extract_bearer_token(req.headers()).is_none()
        && req
            .uri()
            .query()
            .is_some_and(|q| q.split('&').any(|kv| kv.starts_with("token=")));
    let mut response = next.run(req).await;
    if from_query {
        if let Some(t) = token.as_deref() {
            if let Ok(v) = format!("zc_admin={t}; Path=/; HttpOnly; SameSite=Strict").parse() {
                response
                    .headers_mut()
                    .append(axum::http::header::SET_COOKIE, v);
            }
        }
    }
    response
}

/// Refuses a caller who has used up their hourly token allowance.
fn refuse_over_cap(
    state: &AppState,
    owner: &[u8; 32],
) -> Result<(), (StatusCode, Json<ErrorResponse>)> {
    state.spend.check(owner).map_err(|seconds| {
        (
            StatusCode::TOO_MANY_REQUESTS,
            Json(ErrorResponse {
                error: format!(
                    "hourly token limit reached for this key (ZEROCACHE_MAX_TOKENS_PER_HOUR), try again in {seconds} seconds"
                ),
            }),
        )
    })
}

async fn track_http(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let route = req
        .extensions()
        .get::<axum::extract::MatchedPath>()
        .map(|m| m.as_str().to_string())
        .unwrap_or_else(|| "unmatched".to_string());
    let method = req.method().to_string();
    let started = std::time::Instant::now();
    let response = next.run(req).await;
    state.metrics.record_http(
        &route,
        &method,
        response.status().as_u16(),
        started.elapsed().as_secs_f64(),
    );
    response
}

async fn metrics_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let len = |n: usize| n;
    state.metrics.set_in_flight(
        len(state.in_flight.lock().map(|m| m.len()).unwrap_or(0)),
        len(state.image_in_flight.lock().map(|m| m.len()).unwrap_or(0)),
        len(state
            .completion_in_flight
            .lock()
            .map(|m| m.len())
            .unwrap_or(0)),
    );
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        state.metrics.encode(),
    )
}

async fn health_handler() -> StatusCode {
    StatusCode::OK
}

/// Blocking one-shot HTTP/1.0 GET to the local `/health` endpoint. Returns a
/// process exit code: 0 if the server answered `200`, 1 otherwise. Uses only
/// `std::net` so it adds no dependency and works in the dependency-free
/// `FROM scratch` image.
fn health_check_probe() -> i32 {
    use std::io::{Read, Write};

    let port: u16 = std::env::var("ZEROCACHE_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8080);
    let timeout = std::time::Duration::from_secs(3);

    let mut stream = match std::net::TcpStream::connect(("127.0.0.1", port)) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    if stream
        .write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return 1;
    }

    let mut buf = String::new();
    if stream.read_to_string(&mut buf).is_err() {
        return 1;
    }

    let ok = buf.starts_with("HTTP/1.0 200") || buf.starts_with("HTTP/1.1 200");
    i32::from(!ok)
}

async fn ready_handler(State(state): State<Arc<AppState>>) -> StatusCode {
    match check_store_readiness(&state).await {
        Ok(()) => StatusCode::OK,
        Err(_) => StatusCode::SERVICE_UNAVAILABLE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn stream_passthrough_forwards_upstream_bytes_and_status() {
        use futures::StreamExt;
        struct Mock;
        #[async_trait::async_trait]
        impl zerocache_ports::StreamingChatCompletionProvider for Mock {
            async fn chat_completion_stream(
                &self,
                _k: &str,
                _r: &serde_json::Value,
            ) -> Result<(u16, zerocache_ports::SseByteStream), zerocache_ports::ProviderError>
            {
                let s = futures::stream::iter(vec![
                    Ok(b"data: {\"x\":1}\n\n".to_vec()),
                    Ok(b"data: [DONE]\n\n".to_vec()),
                ]);
                Ok((200, Box::pin(s)))
            }
            fn version(&self) -> &'static str {
                "mock"
            }
            fn cache_scope(&self, _m: &str) -> Result<String, zerocache_ports::ProviderError> {
                Ok("s".into())
            }
        }

        // `ErrorResponse` is not `Debug`, so `.unwrap()` on the error arm
        // won't compile -- match instead.
        let resp = match stream_passthrough(
            std::sync::Arc::new(Mock),
            "sk".to_string(),
            serde_json::json!({"model": "m", "stream": true, "temperature": 0.9}),
        )
        .await
        {
            Ok(r) => r,
            Err((status, _)) => panic!("stream_passthrough errored with {status}"),
        };

        assert_eq!(resp.status(), 200);
        assert_eq!(
            resp.headers().get("content-type").unwrap(),
            "text/event-stream"
        );
        assert_eq!(
            resp.headers().get("x-zerocache-completion-hit").unwrap(),
            "false"
        );
        let mut body = resp.into_body().into_data_stream();
        let mut buf = Vec::new();
        while let Some(chunk) = body.next().await {
            buf.extend_from_slice(&chunk.unwrap());
        }
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "data: {\"x\":1}\n\ndata: [DONE]\n\n"
        );
    }

    // --- Anthropic /v1/messages handlers ---

    use std::collections::HashMap as StdHashMap;
    use std::sync::Mutex as StdMutex;

    use zerocache_ports::{
        ChatCompletionResponse, CompletionStore, CompletionUsage, EmbeddingStore, MessageHeaders,
        MessagesProvider, ProviderError, SseByteStream, StoreError,
    };

    struct MsgStore(StdMutex<StdHashMap<zerocache_core::CacheKey, Vec<u8>>>);
    impl CompletionStore for MsgStore {
        fn get(&self, k: &zerocache_core::CacheKey) -> Result<Option<Vec<u8>>, StoreError> {
            Ok(self.0.lock().unwrap().get(k).cloned())
        }
        fn put(&self, k: zerocache_core::CacheKey, v: Vec<u8>) -> Result<(), StoreError> {
            self.0.lock().unwrap().insert(k, v);
            Ok(())
        }
        fn delete(&self, k: &zerocache_core::CacheKey) -> Result<(), StoreError> {
            self.0.lock().unwrap().remove(k);
            Ok(())
        }
    }

    struct NoEmb;
    impl EmbeddingStore for NoEmb {
        fn get(&self, _k: &zerocache_core::CacheKey) -> Result<Option<Vec<f32>>, StoreError> {
            Ok(None)
        }
        fn put(&self, _k: zerocache_core::CacheKey, _v: Vec<f32>) -> Result<(), StoreError> {
            Ok(())
        }
        fn delete(&self, _k: &zerocache_core::CacheKey) -> Result<(), StoreError> {
            Ok(())
        }
    }

    struct MsgProvider(std::sync::atomic::AtomicUsize);
    #[async_trait::async_trait]
    impl MessagesProvider for MsgProvider {
        async fn messages(
            &self,
            _k: &str,
            _r: &serde_json::Value,
            _h: &MessageHeaders,
        ) -> Result<ChatCompletionResponse, ProviderError> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(ChatCompletionResponse {
                status: 200,
                body: serde_json::json!({
                    "type": "message",
                    "content": [{"type": "text", "text": "hi"}],
                    "usage": {"input_tokens": 2, "output_tokens": 1}
                }),
                usage: CompletionUsage {
                    prompt_tokens: 2,
                    completion_tokens: 1,
                    total_tokens: 3,
                },
            })
        }
        async fn messages_stream_passthrough(
            &self,
            _k: &str,
            _r: &serde_json::Value,
            _h: &MessageHeaders,
        ) -> Result<(u16, SseByteStream), ProviderError> {
            Ok((200, Box::pin(futures::stream::empty())))
        }
        fn version(&self) -> &'static str {
            "p-v1"
        }
        fn cache_scope(&self, _m: &str) -> Result<String, ProviderError> {
            Ok("https://api.anthropic.com".into())
        }
    }

    fn messages_state() -> (Arc<AppState>, Arc<MsgProvider>) {
        let p = Arc::new(MsgProvider(std::sync::atomic::AtomicUsize::new(0)));
        let mut mp: StdHashMap<String, Arc<dyn MessagesProvider>> = StdHashMap::new();
        mp.insert(
            "anthropic".to_string(),
            Arc::clone(&p) as Arc<dyn MessagesProvider>,
        );
        let state = Arc::new(AppState {
            store: Arc::new(NoEmb),
            providers: StdHashMap::new(),
            image_providers: StdHashMap::new(),
            metrics: Metrics::new(),
            in_flight: StdMutex::new(StdHashMap::new()),
            image_in_flight: StdMutex::new(StdHashMap::new()),
            completion_store: Arc::new(MsgStore(StdMutex::new(StdHashMap::new()))),
            completion_providers: StdHashMap::new(),
            completion_stream_providers: StdHashMap::new(),
            messages_providers: mp,
            completion_in_flight: StdMutex::new(StdHashMap::new()),
            coordinator: Arc::new(crate::coalesce::NoopCoordinator),
            spend: crate::spend::SpendCap::off(),
            #[cfg(feature = "semantic")]
            semantic: None,
        });
        (state, p)
    }

    fn bearer(key: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(
            axum::http::header::AUTHORIZATION,
            format!("Bearer {key}").parse().unwrap(),
        );
        h
    }

    #[tokio::test]
    async fn messages_handler_miss_then_hit_and_delete_re_miss() {
        let (state, p) = messages_state();
        let hdrs = bearer("sk-caller");
        let body = serde_json::json!({
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "temperature": 0
        });

        let call = |st: Arc<AppState>, h: HeaderMap, b: serde_json::Value| async move {
            messages_handler(State(st), Path("anthropic".to_string()), h, Ok(Json(b))).await
        };

        // miss
        let r1 = call(Arc::clone(&state), hdrs.clone(), body.clone())
            .await
            .unwrap_or_else(|(s, _)| panic!("miss errored: {s}"));
        assert_eq!(
            r1.headers().get("x-zerocache-completion-hit").unwrap(),
            "false"
        );
        assert_eq!(p.0.load(std::sync::atomic::Ordering::SeqCst), 1);

        // hit
        let r2 = call(Arc::clone(&state), hdrs.clone(), body.clone())
            .await
            .unwrap_or_else(|(s, _)| panic!("hit errored: {s}"));
        assert_eq!(
            r2.headers().get("x-zerocache-completion-hit").unwrap(),
            "true"
        );
        assert_eq!(
            r2.headers().get("x-zerocache-completion-hit-kind").unwrap(),
            "exact"
        );
        assert_eq!(p.0.load(std::sync::atomic::Ordering::SeqCst), 1);

        // delete, then re-miss
        let del = delete_messages_handler(
            State(Arc::clone(&state)),
            Path("anthropic".to_string()),
            hdrs.clone(),
            Ok(Json(body.clone())),
        )
        .await
        .unwrap_or_else(|(s, _)| panic!("delete errored: {s}"));
        assert_eq!(del.0.deleted, 1);

        let r3 = call(Arc::clone(&state), hdrs.clone(), body.clone())
            .await
            .unwrap_or_else(|(s, _)| panic!("re-miss errored: {s}"));
        assert_eq!(
            r3.headers().get("x-zerocache-completion-hit").unwrap(),
            "false"
        );
        assert_eq!(p.0.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn messages_handler_unknown_provider_is_404_and_missing_auth_is_401_and_no_model_is_422()
    {
        let (state, _p) = messages_state();
        let body = serde_json::json!({
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0
        });

        // unknown provider, valid auth -> 404
        let got = messages_handler(
            State(Arc::clone(&state)),
            Path("nope".to_string()),
            bearer("sk-caller"),
            Ok(Json(body.clone())),
        )
        .await
        .err()
        .map(|(s, _)| s);
        assert_eq!(got, Some(StatusCode::NOT_FOUND));

        // known provider, no Authorization header -> 401
        let got = messages_handler(
            State(Arc::clone(&state)),
            Path("anthropic".to_string()),
            HeaderMap::new(),
            Ok(Json(body.clone())),
        )
        .await
        .err()
        .map(|(s, _)| s);
        assert_eq!(got, Some(StatusCode::UNAUTHORIZED));

        // known provider, valid auth, body with no string `model` -> 422
        let got = messages_handler(
            State(Arc::clone(&state)),
            Path("anthropic".to_string()),
            bearer("sk-caller"),
            Ok(Json(serde_json::json!({"messages": []}))),
        )
        .await
        .err()
        .map(|(s, _)| s);
        assert_eq!(got, Some(StatusCode::UNPROCESSABLE_ENTITY));
    }

    #[tokio::test]
    async fn messages_handler_stream_true_is_a_passthrough_that_caches_nothing() {
        use futures::StreamExt;

        let p = Arc::new(MsgProvider(std::sync::atomic::AtomicUsize::new(0)));
        let store = Arc::new(MsgStore(StdMutex::new(StdHashMap::new())));
        let mut mp: StdHashMap<String, Arc<dyn MessagesProvider>> = StdHashMap::new();
        mp.insert(
            "anthropic".to_string(),
            Arc::clone(&p) as Arc<dyn MessagesProvider>,
        );
        let state = Arc::new(AppState {
            store: Arc::new(NoEmb),
            providers: StdHashMap::new(),
            image_providers: StdHashMap::new(),
            metrics: Metrics::new(),
            in_flight: StdMutex::new(StdHashMap::new()),
            image_in_flight: StdMutex::new(StdHashMap::new()),
            completion_store: Arc::clone(&store) as Arc<dyn CompletionStore>,
            completion_providers: StdHashMap::new(),
            completion_stream_providers: StdHashMap::new(),
            messages_providers: mp,
            completion_in_flight: StdMutex::new(StdHashMap::new()),
            coordinator: Arc::new(crate::coalesce::NoopCoordinator),
            spend: crate::spend::SpendCap::off(),
            #[cfg(feature = "semantic")]
            semantic: None,
        });

        let body = serde_json::json!({
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "temperature": 0,
            "stream": true
        });

        let resp = messages_handler(
            State(Arc::clone(&state)),
            Path("anthropic".to_string()),
            bearer("sk-caller"),
            Ok(Json(body)),
        )
        .await
        .unwrap_or_else(|(s, _)| panic!("stream passthrough errored: {s}"));

        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers().get("content-type").unwrap(),
            "text/event-stream"
        );
        assert_eq!(
            resp.headers().get("x-zerocache-completion-hit").unwrap(),
            "false"
        );

        // passthrough must not go through `complete_messages`
        assert_eq!(p.0.load(std::sync::atomic::Ordering::SeqCst), 0);

        // drain the (empty) body so the response future completes
        let mut b = resp.into_body().into_data_stream();
        while let Some(chunk) = b.next().await {
            chunk.unwrap();
        }
        assert!(
            store.0.lock().unwrap().is_empty(),
            "the passthrough path stores nothing"
        );
    }
}

#[cfg(test)]
mod provider_status_tests {
    use super::provider_status;
    use axum::http::StatusCode;
    use zerocache_ports::ProviderError;

    fn e(code: &str) -> ProviderError {
        ProviderError(format!("HTTP status client error ({code}) for url (u)"))
    }

    #[test]
    fn upstream_statuses_keep_their_meaning() {
        assert_eq!(
            provider_status(&e("401 Unauthorized")),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            provider_status(&e("403 Forbidden")),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            provider_status(&e("429 Too Many Requests")),
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(
            provider_status(&e("400 Bad Request")),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            provider_status(&e("503 Service Unavailable")),
            StatusCode::BAD_GATEWAY
        );
        assert_eq!(
            provider_status(&ProviderError("timeout".into())),
            StatusCode::BAD_GATEWAY
        );
    }
}

#[cfg(test)]
mod request_limits_tests {
    use super::*;

    fn auth(v: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(axum::http::header::AUTHORIZATION, v.parse().unwrap());
        h
    }

    #[test]
    fn the_bearer_scheme_is_case_insensitive_and_a_key_is_required() {
        assert_eq!(
            extract_bearer_token(&auth("Bearer k1")).as_deref(),
            Some("k1")
        );
        assert_eq!(
            extract_bearer_token(&auth("bearer k1")).as_deref(),
            Some("k1")
        );
        assert_eq!(
            extract_bearer_token(&auth("BEARER  k1 ")).as_deref(),
            Some("k1")
        );
        assert_eq!(extract_bearer_token(&auth("Bearer ")), None);
        assert_eq!(extract_bearer_token(&auth("Bearer    ")), None);
        assert_eq!(extract_bearer_token(&auth("Basic abc")), None);
    }

    #[test]
    fn too_many_inputs_are_refused_before_any_provider_work() {
        let texts: Vec<String> = (0..MAX_INPUTS + 1).map(|i| i.to_string()).collect();
        assert!(inputs_within_limit(texts.len()).is_err());
        assert!(inputs_within_limit(MAX_INPUTS).is_ok());
    }
}

#[cfg(test)]
mod admin_tests {
    use super::*;

    fn with(header: &str, value: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(
            axum::http::HeaderName::from_bytes(header.as_bytes()).unwrap(),
            value.parse().unwrap(),
        );
        h
    }

    #[test]
    fn open_when_no_token_is_configured() {
        assert!(admin_allowed(None, &HeaderMap::new(), None));
    }

    #[test]
    fn a_token_is_required_and_accepted_three_ways() {
        let t = Some("s3cret");
        assert!(!admin_allowed(t, &HeaderMap::new(), None));
        assert!(!admin_allowed(
            t,
            &with("authorization", "Bearer nope"),
            None
        ));
        assert!(!admin_allowed(t, &HeaderMap::new(), Some("token=nope")));
        assert!(admin_allowed(
            t,
            &with("authorization", "Bearer s3cret"),
            None
        ));
        assert!(admin_allowed(
            t,
            &with("cookie", "a=b; zc_admin=s3cret"),
            None
        ));
        assert!(admin_allowed(
            t,
            &HeaderMap::new(),
            Some("x=1&token=s3cret")
        ));
    }
}
