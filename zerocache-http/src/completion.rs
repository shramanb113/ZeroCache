//! Semantic LLM completion cache -- the orchestration layer for
//! `POST /{provider}/v1/chat/completions`. Composes the pure pieces from
//! `zerocache_core` (`canonicalize_completion_request`,
//! `completion_request_is_cacheable`, `CacheKey::derive_completion`) with the
//! `CompletionStore` / `ChatCompletionProvider` ports.
//!
//! v1 scope: OpenAI `/v1/chat/completions` shape, non-streaming, Tier-1
//! canonical exact-match only. Streaming replay, a local-embedder semantic
//! tier, and Anthropic `/v1/messages` are follow-ups.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use futures::future::FutureExt;
use serde::{Deserialize, Serialize};
use tracing::Instrument;

use zerocache_core::{canonicalize_completion_request, completion_request_is_cacheable, CacheKey};
use zerocache_ports::{
    ChatCompletionProvider, ChatCompletionResponse, CompletionUsage, FollowSignal, ProviderError,
    StreamingChatCompletionProvider,
};

use crate::app::{run_store_task, AppError, AppState, SharedCompletion, SharedCompletionOutput};
use crate::coalesce::{
    coalesce_cross_replica, spawn_complete, spawn_follow, spawn_try_lead, CoalesceTiming,
    Coalesced, CrossReplica,
};

/// The stored form of a cached completion: the upstream response body plus
/// the token counts it reported, so a later hit can both replay the body and
/// tell the metrics layer exactly how many tokens the caller did not get
/// billed for.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct CachedCompletion {
    pub(crate) body: serde_json::Value,
    pub(crate) prompt_tokens: u32,
    pub(crate) completion_tokens: u32,
    pub(crate) total_tokens: u32,
    /// Verbatim upstream SSE payload (minus a withheld injected usage chunk).
    /// `None` for an entry filled by a non-streaming miss -- a `stream:true`
    /// hit on such an entry re-chunks `body` instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    raw_sse: Option<Vec<u8>>,
}

impl CachedCompletion {
    /// The token counts this record carries, as the `CompletionUsage` the
    /// metrics layer wants.
    pub(crate) fn usage_struct(&self) -> CompletionUsage {
        CompletionUsage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            total_tokens: self.total_tokens,
        }
    }
}

/// Derives the completion cache key from the output-affecting request fields.
/// Shared by `complete`, `complete_streaming`, and `delete_completion` so the
/// three derivations -- the canonicalization step and the `derive_completion`
/// argument order -- cannot drift apart. The caller resolves `version` and
/// `cache_scope` from its own (differently-typed) provider handle first.
fn derive_completion_key(
    owner_id: [u8; 32],
    provider_name: &str,
    cache_scope: &str,
    model: &str,
    version: &str,
    body: &serde_json::Value,
) -> CacheKey {
    CacheKey::derive_completion(
        owner_id,
        provider_name,
        cache_scope,
        model,
        version,
        &canonicalize_completion_request(body),
    )
}

pub(crate) fn encode_cached(response: &ChatCompletionResponse) -> Vec<u8> {
    let record = CachedCompletion {
        body: response.body.clone(),
        prompt_tokens: response.usage.prompt_tokens,
        completion_tokens: response.usage.completion_tokens,
        total_tokens: response.usage.total_tokens,
        raw_sse: None,
    };
    serde_json::to_vec(&record)
        .expect("a CachedCompletion built from a serde_json::Value always re-serializes")
}

/// Everything one `POST /{provider}/v1/chat/completions` call needs.
pub struct CompletionRequest<'a> {
    pub provider: Arc<dyn ChatCompletionProvider>,
    pub provider_name: &'a str,
    pub api_key: &'a str,
    pub owner_id: [u8; 32],
    pub model: &'a str,
    /// The full parsed OpenAI chat-completion request body.
    pub body: &'a serde_json::Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitKind {
    Exact,
    #[cfg_attr(not(feature = "semantic"), allow(dead_code))]
    Semantic,
}

pub struct CompletionOutcome {
    /// What to send back to the caller: the replayed cached response
    /// (status 200) on a hit, or the live upstream response (its real
    /// status) otherwise.
    pub response: ChatCompletionResponse,
    /// True when `response` came from cache with no provider call.
    pub hit: bool,
    /// `Some` on any hit; emitted as `X-Zerocache-Completion-Hit-Kind`.
    pub hit_kind: Option<HitKind>,
    /// `Some` only on a semantic hit; emitted as `X-Zerocache-Semantic-Score`.
    pub semantic_score: Option<f32>,
}

/// Runs the completion cache flow for one request:
///  1. If the request is not deterministic enough to cache
///     (`completion_request_is_cacheable`: temperature 0 or an explicit
///     seed, `n` absent/1), forward it upstream and return the response
///     untouched -- nothing stored, nothing counted.
///  2. Otherwise derive the completion cache key and look it up. On a hit,
///     replay the stored body (as a synthetic `200`) and record the tokens
///     the caller was not billed for.
///  3. On a miss, fetch upstream (coalescing concurrent identical misses via
///     `AppState.completion_in_flight`), store the response iff it is a
///     2xx, and record the miss.
#[tracing::instrument(skip_all, fields(provider = %request.provider_name, hit))]
pub async fn complete(
    state: &AppState,
    request: CompletionRequest<'_>,
) -> Result<CompletionOutcome, AppError> {
    if !completion_request_is_cacheable(request.body) {
        let response = request
            .provider
            .chat_completion(request.api_key, request.body)
            .await
            .map_err(AppError::Provider)?;
        return Ok(CompletionOutcome {
            response,
            hit: false,
            hit_kind: None,
            semantic_score: None,
        });
    }

    let version = request.provider.version();
    let cache_scope = request
        .provider
        .cache_scope(request.model)
        .map_err(AppError::Provider)?;
    let key = derive_completion_key(
        request.owner_id,
        request.provider_name,
        &cache_scope,
        request.model,
        version,
        request.body,
    );

    let cached = {
        let store = Arc::clone(&state.completion_store);
        run_store_task(move || store.get(&key).map_err(AppError::Store))
            .instrument(tracing::info_span!("store_lookup"))
            .await?
    };

    // A stored record that no longer deserializes (format drift, a truncated
    // write) is treated as a miss, not a hard error: content-addressed
    // entries are never wrong, only absent, so this should degrade to
    // "call the provider", never "fail the request".
    if let Some(record) =
        cached.and_then(|bytes| serde_json::from_slice::<CachedCompletion>(&bytes).ok())
    {
        let usage = CompletionUsage {
            prompt_tokens: record.prompt_tokens,
            completion_tokens: record.completion_tokens,
            total_tokens: record.total_tokens,
        };
        state
            .metrics
            .record_completion_hit(request.provider_name, false, &usage);
        tracing::Span::current().record("hit", true);
        return Ok(CompletionOutcome {
            response: ChatCompletionResponse {
                status: 200,
                body: record.body,
                usage,
            },
            hit: true,
            hit_kind: Some(HitKind::Exact),
            semantic_score: None,
        });
    }

    tracing::Span::current().record("hit", false);

    #[cfg(feature = "semantic")]
    let mut semantic_ctx: Option<(zerocache_semantic::ScopeKey, [u8; 32], Vec<f32>)> = None;

    #[cfg(feature = "semantic")]
    if let Some(sem) = &state.semantic {
        if let Some((fuzzy_text, coarse_hash)) =
            crate::semantic::semantic_inputs(sem.match_unit, request.body)
        {
            let scope = crate::semantic::scope_key(
                &request.owner_id,
                request.provider_name,
                &cache_scope,
                request.model,
            );
            let embedder = Arc::clone(&sem.embedder);
            let qvec = match tokio::task::spawn_blocking(move || embedder.embed(&fuzzy_text))
                .await
                .expect("embed task panicked")
            {
                Ok(v) => Some(v),
                Err(e) => {
                    tracing::warn!("semantic: embed failed, falling back to provider: {e}");
                    None
                }
            };

            if let Some(qvec) = qvec {
                if let Some(hit) = crate::semantic::semantic_probe(
                    sem,
                    &state.completion_store,
                    scope,
                    coarse_hash,
                    &qvec,
                )
                .await?
                {
                    if let Ok(record) =
                        serde_json::from_slice::<CachedCompletion>(&hit.record_bytes)
                    {
                        let usage = CompletionUsage {
                            prompt_tokens: record.prompt_tokens,
                            completion_tokens: record.completion_tokens,
                            total_tokens: record.total_tokens,
                        };
                        state
                            .metrics
                            .record_completion_hit(request.provider_name, false, &usage);
                        state
                            .metrics
                            .record_completion_semantic_hit(request.provider_name, false);
                        tracing::Span::current().record("hit", true);
                        return Ok(CompletionOutcome {
                            response: ChatCompletionResponse {
                                status: 200,
                                body: record.body,
                                usage,
                            },
                            hit: true,
                            hit_kind: Some(HitKind::Semantic),
                            semantic_score: Some(hit.score),
                        });
                    }
                }
                semantic_ctx = Some((scope, coarse_hash, qvec));
            }
        }
    }

    let (response, coalesced) = fetch_completion_coalesced(state, &request, key).await?;

    if let Coalesced::FromPeer = coalesced {
        // A peer replica filled this entry while we waited: a genuine cache
        // hit, just very fresh. Record tokens saved; do not re-store.
        state
            .metrics
            .record_completion_hit(request.provider_name, false, &response.usage);
        state
            .metrics
            .record_cross_replica_coalesced(request.provider_name, "completion");
        tracing::Span::current().record("hit", true);
        return Ok(CompletionOutcome {
            response,
            hit: true,
            hit_kind: Some(HitKind::Exact),
            semantic_score: None,
        });
    }

    // `Piggyback` is a miss (item 21) but the request it rode on already
    // stored this exact value; re-storing here would overwrite a streaming
    // claimer's `raw_sse`-carrying record with a `raw_sse: None` one.
    if matches!(coalesced, Coalesced::Local) && (200..300).contains(&response.status) {
        let bytes = encode_cached(&response);
        let store = Arc::clone(&state.completion_store);
        run_store_task(move || store.put(key, bytes).map_err(AppError::Store))
            .instrument(tracing::info_span!("store_write_back"))
            .await?;

        #[cfg(feature = "semantic")]
        if let (Some(sem), Some((scope, coarse_hash, qvec))) =
            (&state.semantic, semantic_ctx.take())
        {
            crate::semantic::record_vector(sem, key, scope, coarse_hash, qvec).await;
        }
    }

    state
        .metrics
        .record_completion_miss(request.provider_name, false);
    Ok(CompletionOutcome {
        response,
        hit: false,
        hit_kind: None,
        semantic_score: None,
    })
}

/// Everything a `DELETE /{provider}/v1/chat/completions` call needs. Only the
/// output-affecting fields matter -- the same ones the cache key is built from
/// -- so a matching `POST` body and this request resolve to one key.
pub struct CompletionDeleteRequest<'a> {
    pub provider: Arc<dyn ChatCompletionProvider>,
    pub provider_name: &'a str,
    pub owner_id: [u8; 32],
    pub model: &'a str,
    pub body: &'a serde_json::Value,
}

/// Evicts the cache entry a matching `POST /{provider}/v1/chat/completions`
/// would have hit, scoped to this caller's `owner_id`. Idempotent: deleting an
/// absent key succeeds. With the semantic tier enabled the request's vector
/// record and in-memory index node are dropped too -- the same self-heal
/// `semantic_probe` performs on a stale entry.
#[tracing::instrument(skip_all, fields(provider = %request.provider_name))]
pub async fn delete_completion(
    state: &AppState,
    request: CompletionDeleteRequest<'_>,
) -> Result<(), AppError> {
    let version = request.provider.version();
    let cache_scope = request
        .provider
        .cache_scope(request.model)
        .map_err(AppError::Provider)?;
    let key = derive_completion_key(
        request.owner_id,
        request.provider_name,
        &cache_scope,
        request.model,
        version,
        request.body,
    );

    let store = Arc::clone(&state.completion_store);
    run_store_task(move || store.delete(&key).map_err(AppError::Store))
        .instrument(tracing::info_span!("store_delete"))
        .await?;

    #[cfg(feature = "semantic")]
    if let Some(sem) = &state.semantic {
        let scope = crate::semantic::scope_key(
            &request.owner_id,
            request.provider_name,
            &cache_scope,
            request.model,
        );
        sem.index.tombstone(scope, &key);
        let vs = Arc::clone(&sem.vector_store);
        if let Err(e) =
            run_store_task(move || vs.delete(&key, &scope).map_err(AppError::Store)).await
        {
            tracing::warn!("completion delete: failed to drop the semantic vector record: {e}");
        }
    }

    Ok(())
}

/// Fetches one completion, coalescing with any identical concurrent in-flight
/// fetch on this replica (`AppState.completion_in_flight`) and -- for the
/// claiming request, inside the shared future so in-process piggybackers
/// benefit too -- across replicas via `state.coordinator`
/// (`crate::coalesce::coalesce_cross_replica`). Returns the response plus a
/// `Coalesced` marker: `FromPeer` only when this replica read the value back
/// from the store after a peer filled it. An in-process piggybacker is always
/// `Local` (it counts as a miss, item 21).
async fn fetch_completion_coalesced(
    state: &AppState,
    request: &CompletionRequest<'_>,
    key: CacheKey,
) -> Result<(ChatCompletionResponse, Coalesced), AppError> {
    enum Claim {
        Owned(SharedCompletion),
        Piggyback(SharedCompletion),
    }

    let claim = {
        let mut in_flight = state
            .completion_in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        if let Some(existing) = in_flight.get(&key) {
            Claim::Piggyback(existing.clone())
        } else {
            let provider = Arc::clone(&request.provider);
            let api_key = request.api_key.to_string();
            let body = request.body.clone();
            let coordinator = Arc::clone(&state.coordinator);
            let completion_store = Arc::clone(&state.completion_store);

            let fut: Pin<Box<dyn Future<Output = SharedCompletionOutput> + Send>> = Box::pin(
                async move {
                    let outcome = coalesce_cross_replica::<ChatCompletionResponse, _, _>(
                        &coordinator,
                        key,
                        CoalesceTiming::PROD,
                        || {
                            let store = Arc::clone(&completion_store);
                            async move {
                                let bytes = run_store_task(move || {
                                    store.get(&key).map_err(AppError::Store)
                                })
                                .await
                                .unwrap_or(None);
                                Ok(bytes
                                    .and_then(|b| {
                                        serde_json::from_slice::<CachedCompletion>(&b).ok()
                                    })
                                    .map(|rec| ChatCompletionResponse {
                                        status: 200,
                                        body: rec.body,
                                        usage: CompletionUsage {
                                            prompt_tokens: rec.prompt_tokens,
                                            completion_tokens: rec.completion_tokens,
                                            total_tokens: rec.total_tokens,
                                        },
                                    }))
                            }
                        },
                        {
                            let store = Arc::clone(&completion_store);
                            move || async move {
                                let response = provider
                                    .chat_completion(&api_key, &body)
                                    .await
                                    .map_err(AppError::Provider)?;
                                // Store before returning, so the coordinator's
                                // `done` signal implies a readable entry for
                                // peers. The caller's write-back repeats it --
                                // an identical content-addressed value, and it
                                // is the one that surfaces a store error.
                                if (200..300).contains(&response.status) {
                                    let bytes = encode_cached(&response);
                                    let _ = run_store_task(move || {
                                        store.put(key, bytes).map_err(AppError::Store)
                                    })
                                    .await;
                                }
                                Ok(response)
                            }
                        },
                    )
                    .await;

                    match outcome {
                        Ok(CrossReplica::Led(resp)) => Ok((Arc::new(resp), Coalesced::Local)),
                        Ok(CrossReplica::Followed(resp)) => {
                            Ok((Arc::new(resp), Coalesced::FromPeer))
                        }
                        Err(AppError::Provider(e)) => Err(e),
                        // Defensive: the read closure maps store errors to
                        // Ok(None), so this is unreachable today.
                        Err(AppError::Store(e)) => Err(ProviderError(format!(
                            "store error during coalesced completion fetch: {e}"
                        ))),
                    }
                }
                .instrument(tracing::info_span!("provider_call")),
            );
            let shared: SharedCompletion = fut.shared();
            in_flight.insert(key, shared.clone());
            Claim::Owned(shared)
        }
    };

    match claim {
        Claim::Owned(fut) => {
            let result = fut.await;
            // Drop the completed future from the map so a later, genuinely
            // new miss for this key starts a fresh fetch.
            state
                .completion_in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
            let (response, coalesced) = result.map_err(AppError::Provider)?;
            Ok(((*response).clone(), coalesced))
        }
        Claim::Piggyback(fut) => {
            // An in-process piggybacker counts as a miss (item 21) regardless
            // of how the claim itself resolved -- but the claimer already
            // stored the value, so `complete()` must skip its write-back.
            let (response, _) = fut.await.map_err(AppError::Provider)?;
            Ok(((*response).clone(), Coalesced::Piggyback))
        }
    }
}

// --- streaming completion cache (see crate::sse) ---

/// Everything one `stream:true` `POST /{provider}/v1/chat/completions` call
/// needs. The streaming counterpart to `CompletionRequest`.
pub struct CompletionStreamRequest<'a> {
    pub stream_provider: Arc<dyn StreamingChatCompletionProvider>,
    pub provider_name: &'a str,
    pub api_key: &'a str,
    pub owner_id: [u8; 32],
    pub model: &'a str,
    pub body: &'a serde_json::Value,
}

/// What `complete_streaming` resolves to. `Stream` carries a live SSE body
/// (a tee of the upstream on a miss, a paced replay on a hit); `UpstreamError`
/// is a non-2xx upstream response, forwarded verbatim and never cached.
pub enum StreamingOutcome {
    Stream {
        body: axum::body::Body,
        hit: bool,
        hit_kind: Option<HitKind>,
        semantic_score: Option<f32>,
    },
    UpstreamError(ChatCompletionResponse),
}

/// The streaming counterpart to `complete()`. Mirrors its exact-match and
/// (feature-gated) semantic-probe lookup blocks verbatim; on a hit it replays
/// the stored completion as a paced SSE stream, and on a miss it tees the
/// upstream SSE stream to the client live while a background task
/// (`spawn_tee`) buffers it and, on a clean finish, stores both the assembled
/// non-streaming body and the raw SSE bytes.
///
/// Takes `Arc<AppState>` (not `&AppState`) because the miss path spawns a
/// background tee that outlives this call.
#[tracing::instrument(skip_all, fields(provider = %request.provider_name))]
pub async fn complete_streaming(
    state: Arc<AppState>,
    request: CompletionStreamRequest<'_>,
) -> Result<StreamingOutcome, AppError> {
    let version = request.stream_provider.version();
    let cache_scope = request
        .stream_provider
        .cache_scope(request.model)
        .map_err(AppError::Provider)?;
    let key = derive_completion_key(
        request.owner_id,
        request.provider_name,
        &cache_scope,
        request.model,
        version,
        request.body,
    );

    let cached = {
        let store = Arc::clone(&state.completion_store);
        run_store_task(move || store.get(&key).map_err(AppError::Store))
            .instrument(tracing::info_span!("store_lookup"))
            .await?
    };

    // A stored record that no longer deserializes is a miss, not an error --
    // same posture as `complete()`.
    if let Some(record) =
        cached.and_then(|bytes| serde_json::from_slice::<CachedCompletion>(&bytes).ok())
    {
        let usage = CompletionUsage {
            prompt_tokens: record.prompt_tokens,
            completion_tokens: record.completion_tokens,
            total_tokens: record.total_tokens,
        };
        state
            .metrics
            .record_completion_hit(request.provider_name, true, &usage);
        return Ok(StreamingOutcome::Stream {
            body: replay_body(record),
            hit: true,
            hit_kind: Some(HitKind::Exact),
            semantic_score: None,
        });
    }

    #[cfg(feature = "semantic")]
    let mut semantic_ctx: Option<(zerocache_semantic::ScopeKey, [u8; 32], Vec<f32>)> = None;

    #[cfg(feature = "semantic")]
    if let Some(sem) = &state.semantic {
        if let Some((fuzzy_text, coarse_hash)) =
            crate::semantic::semantic_inputs(sem.match_unit, request.body)
        {
            let scope = crate::semantic::scope_key(
                &request.owner_id,
                request.provider_name,
                &cache_scope,
                request.model,
            );
            let embedder = Arc::clone(&sem.embedder);
            let qvec = match tokio::task::spawn_blocking(move || embedder.embed(&fuzzy_text))
                .await
                .expect("embed task panicked")
            {
                Ok(v) => Some(v),
                Err(e) => {
                    tracing::warn!("semantic: embed failed, falling back to provider: {e}");
                    None
                }
            };

            if let Some(qvec) = qvec {
                if let Some(hit) = crate::semantic::semantic_probe(
                    sem,
                    &state.completion_store,
                    scope,
                    coarse_hash,
                    &qvec,
                )
                .await?
                {
                    if let Ok(record) =
                        serde_json::from_slice::<CachedCompletion>(&hit.record_bytes)
                    {
                        let usage = CompletionUsage {
                            prompt_tokens: record.prompt_tokens,
                            completion_tokens: record.completion_tokens,
                            total_tokens: record.total_tokens,
                        };
                        state
                            .metrics
                            .record_completion_hit(request.provider_name, true, &usage);
                        state
                            .metrics
                            .record_completion_semantic_hit(request.provider_name, true);
                        return Ok(StreamingOutcome::Stream {
                            body: replay_body(record),
                            hit: true,
                            hit_kind: Some(HitKind::Semantic),
                            semantic_score: Some(hit.score),
                        });
                    }
                }
                semantic_ctx = Some((scope, coarse_hash, qvec));
            }
        }
    }

    // Miss: coalesce with any identical concurrent fetch -- in-process
    // (AppState.completion_in_flight, shared with the non-streaming path: a
    // streamed and a non-streamed miss on the same body have the same key)
    // and, on the redis backend with the flag on, across replicas
    // (state.coordinator) -- before opening the upstream stream. `patched`
    // injects stream_options.include_usage when the caller did not ask for
    // it, so the stored record carries real token counts even when the
    // client stream must not show them.
    let patched = patch_stream_options(request.body);

    match fetch_completion_coalesced_streaming(
        &state,
        &request,
        key,
        patched,
        #[cfg(feature = "semantic")]
        semantic_ctx.take(),
    )
    .await?
    {
        StreamClaim::Live(body) => Ok(StreamingOutcome::Stream {
            body,
            hit: false,
            hit_kind: None,
            semantic_score: None,
        }),
        StreamClaim::UpstreamError(resp) => Ok(StreamingOutcome::UpstreamError(resp)),
        StreamClaim::Filled {
            from_peer,
            fallback,
        } => {
            let record = match read_cached_completion(&state, key).await? {
                Some(record) => record,
                None => {
                    // The fill is not in the store: the claimer's write
                    // failed, or it was a non-2xx that is never stored.
                    // Degrade to the response the shared future resolved to
                    // rather than 502 -- "absent, never wrong".
                    let Some(resp) = fallback else {
                        return Err(AppError::Provider(ProviderError(
                            "coalesced completion fill produced no result".into(),
                        )));
                    };
                    if !(200..300).contains(&resp.status) {
                        state
                            .metrics
                            .record_completion_miss(request.provider_name, true);
                        return Ok(StreamingOutcome::UpstreamError((*resp).clone()));
                    }
                    CachedCompletion {
                        body: resp.body.clone(),
                        prompt_tokens: resp.usage.prompt_tokens,
                        completion_tokens: resp.usage.completion_tokens,
                        total_tokens: resp.usage.total_tokens,
                        // No raw SSE: replayed via `rechunk`.
                        raw_sse: None,
                    }
                }
            };
            let usage = record.usage_struct();
            if from_peer {
                state
                    .metrics
                    .record_completion_hit(request.provider_name, true, &usage);
                state
                    .metrics
                    .record_cross_replica_coalesced(request.provider_name, "completion");
            } else {
                // An in-process piggybacker counts as a miss (item 21).
                state
                    .metrics
                    .record_completion_miss(request.provider_name, true);
            }
            Ok(StreamingOutcome::Stream {
                body: replay_body(record),
                hit: from_peer,
                hit_kind: from_peer.then_some(HitKind::Exact),
                semantic_score: None,
            })
        }
    }
}

/// What `fetch_completion_coalesced_streaming` resolves to.
enum StreamClaim {
    /// This request claimed the key and is tee-ing the upstream stream live;
    /// the body is its response. Only the claimer gets this.
    Live(axum::body::Body),
    /// The entry was filled while we waited -- by the claiming request's tee
    /// on this replica (`from_peer: false`, a miss) or by a peer replica
    /// (`from_peer: true`, a cross-replica coalesced hit). The caller
    /// re-reads the store and replays it.
    ///
    /// `fallback` is the response the shared in-flight future resolved to,
    /// kept only for the degraded path: if the store read comes back empty
    /// (the claimer's write failed, or it was a non-2xx that is never
    /// stored) the caller serves this rather than failing the request. A
    /// non-2xx `fallback` is forwarded verbatim; a 2xx one is replayed via
    /// `rechunk`. `None` when the claimer produced nothing at all (an
    /// incomplete stream or a transport error).
    Filled {
        from_peer: bool,
        fallback: Option<Arc<ChatCompletionResponse>>,
    },
    /// The upstream returned a non-2xx: forward it verbatim, cache nothing.
    UpstreamError(ChatCompletionResponse),
}

/// A `run_store_task(get)` + deserialize, propagating store errors.
async fn read_cached_completion(
    state: &Arc<AppState>,
    key: CacheKey,
) -> Result<Option<CachedCompletion>, AppError> {
    let store = Arc::clone(&state.completion_store);
    let bytes = run_store_task(move || store.get(&key).map_err(AppError::Store)).await?;
    Ok(bytes.and_then(|b| serde_json::from_slice::<CachedCompletion>(&b).ok()))
}

/// Same, but any store error is folded to `None` -- for the follower poll
/// loop, where a transient inability to check must not fail the request (the
/// deadline fallback covers a persistently broken store).
async fn try_read_cached_completion(
    state: &Arc<AppState>,
    key: CacheKey,
) -> Option<CachedCompletion> {
    read_cached_completion(state, key).await.ok().flatten()
}

/// The streaming counterpart to `fetch_completion_coalesced`. Claims the key
/// or piggybacks under `state.completion_in_flight`; the claimer additionally
/// runs cross-replica single-flight (`state.coordinator`) before opening its
/// own upstream stream. On a 2xx claim it hands `spawn_tee` a oneshot that
/// resolves the shared in-flight future (for in-process piggybackers) when
/// the stream ends -- `spawn_tee` is then the single owner of the store
/// write, `coordinator.complete`, the `completion_in_flight` removal, the
/// oneshot, and the claimer's `record_completion_miss`.
async fn fetch_completion_coalesced_streaming(
    state: &Arc<AppState>,
    request: &CompletionStreamRequest<'_>,
    key: CacheKey,
    patched: serde_json::Value,
    #[cfg(feature = "semantic")] semantic_ctx: Option<(
        zerocache_semantic::ScopeKey,
        [u8; 32],
        Vec<f32>,
    )>,
) -> Result<StreamClaim, AppError> {
    enum LocalClaim {
        Piggyback(SharedCompletion),
        Claim(futures::channel::oneshot::Sender<SharedCompletionOutput>),
    }

    let claim = {
        let mut in_flight = state
            .completion_in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = in_flight.get(&key) {
            LocalClaim::Piggyback(existing.clone())
        } else {
            let (tx, rx) = futures::channel::oneshot::channel::<SharedCompletionOutput>();
            let shared: SharedCompletion = async move {
                rx.await.unwrap_or_else(|_| {
                    Err(ProviderError(
                        "tee task dropped before it resolved the streamed completion".into(),
                    ))
                })
            }
            .boxed()
            .shared();
            in_flight.insert(key, shared);
            LocalClaim::Claim(tx)
        }
    };

    let oneshot_tx = match claim {
        LocalClaim::Piggyback(shared) => {
            // The claimer's tee (or a peer) fills the store, then resolves
            // this shared future. An in-process piggybacker counts as a
            // miss (item 21) -- the caller re-reads the store and replays.
            // Keep the resolved response as a fallback: if the claimer's
            // store write failed, or it was a non-2xx (never stored), the
            // caller degrades to this instead of failing the request. A
            // resolve error (incomplete stream / transport failure) leaves
            // no fallback.
            let fallback = shared.await.ok().map(|(resp, _)| resp);
            return Ok(StreamClaim::Filled {
                from_peer: false,
                fallback,
            });
        }
        LocalClaim::Claim(tx) => tx,
    };

    // --- claimer: cross-replica single-flight, then our own upstream call ---

    if spawn_try_lead(&state.coordinator, key).await == zerocache_ports::Role::Follower {
        let deadline = tokio::time::Instant::now() + CoalesceTiming::PROD.deadline;
        let mut found: Option<CachedCompletion> = None;
        loop {
            if let Some(rec) = try_read_cached_completion(state, key).await {
                found = Some(rec);
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                break;
            }
            if spawn_follow(&state.coordinator, key, CoalesceTiming::PROD.poll).await
                == FollowSignal::Signalled
            {
                // Leader done. One more read; still absent means it stored
                // nothing (non-2xx or transport error) -- promote instead of
                // waiting out the deadline.
                found = try_read_cached_completion(state, key).await;
                break;
            }
        }

        if let Some(record) = found {
            let resp = Arc::new(ChatCompletionResponse {
                status: 200,
                body: record.body.clone(),
                usage: record.usage_struct(),
            });
            state
                .completion_in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
            let _ = oneshot_tx.send(Ok((Arc::clone(&resp), Coalesced::FromPeer)));
            spawn_complete(&state.coordinator, key).await;
            return Ok(StreamClaim::Filled {
                from_peer: true,
                fallback: Some(resp),
            });
        }

        // Deadline with no peer fill: grab the lock best-effort and fall
        // through to our own upstream call. `spawn_tee` releases the lock
        // (via coordinator.complete) when the stream ends, whether or not we
        // actually became leader here -- RedisCoordinator's release is
        // GET-guarded, so releasing a lock we do not hold is a safe no-op.
        let _ = spawn_try_lead(&state.coordinator, key).await;
    }

    // --- leader (or promoted follower): our own upstream call ---

    let injected = patched != *request.body;

    let stream_result = request
        .stream_provider
        .chat_completion_stream(request.api_key, &patched)
        .await;

    let (status, mut upstream) = match stream_result {
        Ok(v) => v,
        Err(e) => {
            // No `record_completion_miss` here: a transport failure is not a
            // billable cache miss. This matches the non-streaming path, where
            // `complete()` also surfaces a transport error as `Err` with no
            // miss recorded (only a non-2xx *response* counts as a miss).
            state
                .completion_in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
            let _ = oneshot_tx.send(Err(e.clone()));
            spawn_complete(&state.coordinator, key).await;
            return Err(AppError::Provider(e));
        }
    };

    if !(200..300).contains(&status) {
        use futures::StreamExt;
        let mut buf = Vec::new();
        while let Some(item) = upstream.next().await {
            match item {
                Ok(chunk) => buf.extend_from_slice(&chunk),
                Err(_) => break,
            }
        }
        let body = serde_json::from_slice::<serde_json::Value>(&buf).unwrap_or_else(
            |_| serde_json::json!({ "error": String::from_utf8_lossy(&buf).into_owned() }),
        );
        let error_response = ChatCompletionResponse {
            status,
            body,
            usage: CompletionUsage::default(),
        };
        state
            .completion_in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        // Hand the real non-2xx response to any in-process piggybacker (as a
        // `Filled` fallback) so it forwards the same status/body the claimer
        // does, rather than surfacing a synthetic 502. Nothing is stored.
        let _ = oneshot_tx.send(Ok((Arc::new(error_response.clone()), Coalesced::Local)));
        spawn_complete(&state.coordinator, key).await;
        // Parity with the non-streaming path: `complete()` records a miss
        // unconditionally on a non-2xx, before its store guard.
        state
            .metrics
            .record_completion_miss(request.provider_name, true);
        return Ok(StreamClaim::UpstreamError(error_response));
    }

    let (tx, rx) = futures::channel::mpsc::unbounded::<Result<axum::body::Bytes, std::io::Error>>();
    spawn_tee(
        Arc::clone(state),
        request.provider_name.to_string(),
        key,
        upstream,
        tx,
        injected,
        oneshot_tx,
        #[cfg(feature = "semantic")]
        semantic_ctx,
    );

    Ok(StreamClaim::Live(axum::body::Body::from_stream(rx)))
}

/// True when `ev` is the trailing usage-only chunk OpenAI emits when
/// `stream_options.include_usage` is set: `Data` with an empty `choices`
/// array and a `usage` key.
fn is_usage_only_data(ev: &crate::sse::SseEvent) -> bool {
    match ev {
        crate::sse::SseEvent::Data(v) => {
            v.get("choices")
                .and_then(|c| c.as_array())
                .is_some_and(|a| a.is_empty())
                && v.get("usage").is_some()
        }
        _ => false,
    }
}

/// Background task: read the upstream SSE stream to the end, forwarding each
/// chunk to the client (`tx`) while assembling the non-streaming body and
/// capturing the raw bytes. On a clean finish (`Completeness::Complete`),
/// store `{assembled body, token counts, raw SSE}`. An incomplete or
/// error-carrying stream stores nothing.
///
/// After Task 7 this task is the single owner, on stream end, of: the store
/// write, `coordinator.complete(key)`, removing `key` from
/// `completion_in_flight`, resolving the claimer's coalescing oneshot (so
/// in-process piggybackers unblock), and `record_completion_miss` for the
/// claimer.
#[allow(clippy::too_many_arguments)]
// `forward!` writes `client_gone` to short-circuit later sends; its final
// expansion (the post-loop `finish()` frame) writes it on a path with no
// subsequent read. That last dead write is intentional, not a bug.
#[allow(unused_assignments)]
fn spawn_tee(
    state: Arc<AppState>,
    provider_name: String,
    key: CacheKey,
    mut upstream: zerocache_ports::SseByteStream,
    tx: futures::channel::mpsc::UnboundedSender<Result<axum::body::Bytes, std::io::Error>>,
    injected: bool,
    completion_oneshot: futures::channel::oneshot::Sender<SharedCompletionOutput>,
    #[cfg(feature = "semantic")] semantic_ctx: Option<(
        zerocache_semantic::ScopeKey,
        [u8; 32],
        Vec<f32>,
    )>,
) {
    tokio::spawn(async move {
        use futures::StreamExt;

        use crate::sse::{Completeness, DeltaAssembler, SseFrameParser};

        let mut parser = SseFrameParser::new();
        let mut asm = DeltaAssembler::new();
        let mut raw_capture: Vec<u8> = Vec::new();
        let mut malformed: Vec<String> = Vec::new();
        let mut client_gone = false;

        // Forward one whole frame, unless it is the injected trailing usage
        // frame a client that never set `stream_options.include_usage` must
        // not see. Frame-granular so a read that splits a frame or carries
        // two -- routine on HTTP/2 -- can never leak or bisect the usage
        // frame, in the client stream or in `raw_capture`.
        macro_rules! forward {
            ($raw:expr) => {{
                let raw: &[u8] = $raw;
                if !client_gone
                    && tx
                        .unbounded_send(Ok(axum::body::Bytes::copy_from_slice(raw)))
                        .is_err()
                {
                    // Client hung up: stop forwarding, keep draining so the
                    // store still fills.
                    client_gone = true;
                }
                raw_capture.extend_from_slice(raw);
            }};
        }

        while let Some(item) = upstream.next().await {
            match item {
                Ok(chunk) => {
                    for frame in parser.feed(&chunk) {
                        if let Some(ev) = &frame.event {
                            asm.ingest(ev);
                            if let crate::sse::SseEvent::Malformed(payload) = ev {
                                malformed.push(payload.clone());
                            }
                        }
                        let suppress =
                            injected && frame.event.as_ref().is_some_and(is_usage_only_data);
                        if !suppress {
                            forward!(&frame.raw);
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!("streamed completion upstream error, not caching: {e}");
                    break;
                }
            }
        }

        if let Some(frame) = parser.finish() {
            if let Some(ev) = &frame.event {
                asm.ingest(ev);
                if let crate::sse::SseEvent::Malformed(payload) = ev {
                    malformed.push(payload.clone());
                }
            }
            // An unterminated trailing frame the chunk loop held back: still
            // forward its bytes so the client and `raw_capture` see exactly
            // what the upstream sent. Never the injected usage frame (that
            // arrives terminated, before `[DONE]`).
            forward!(&frame.raw);
        }

        let out = asm.finish();
        match out.completeness {
            Completeness::Complete => {
                let assembled_response = ChatCompletionResponse {
                    status: 200,
                    body: out.body.clone(),
                    usage: out.usage,
                };
                let record = CachedCompletion {
                    body: out.body.clone(),
                    prompt_tokens: out.usage.prompt_tokens,
                    completion_tokens: out.usage.completion_tokens,
                    total_tokens: out.usage.total_tokens,
                    raw_sse: Some(raw_capture),
                };
                match serde_json::to_vec(&record) {
                    Ok(bytes) => {
                        let store = Arc::clone(&state.completion_store);
                        match run_store_task(move || store.put(key, bytes).map_err(AppError::Store))
                            .instrument(tracing::info_span!("store_write_back"))
                            .await
                        {
                            Ok(()) => {
                                #[cfg(feature = "semantic")]
                                if let (Some(sem), Some((scope, coarse_hash, qvec))) =
                                    (&state.semantic, semantic_ctx)
                                {
                                    crate::semantic::record_vector(
                                        sem,
                                        key,
                                        scope,
                                        coarse_hash,
                                        qvec,
                                    )
                                    .await;
                                }
                            }
                            Err(e) => {
                                tracing::warn!("streamed completion store write failed: {e}")
                            }
                        }
                    }
                    Err(e) => tracing::warn!("streamed completion serialize failed: {e}"),
                }
                // Release the in-flight slot and the cross-replica lock, and
                // hand the assembled response to any in-process piggybacker
                // (it re-reads the store, but resolving unblocks it). Store
                // write is above, so `done` implies a readable entry.
                state
                    .completion_in_flight
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&key);
                let _ =
                    completion_oneshot.send(Ok((Arc::new(assembled_response), Coalesced::Local)));
                spawn_complete(&state.coordinator, key).await;
                state.metrics.record_completion_miss(&provider_name, true);
            }
            Completeness::Incomplete(reason) => {
                if malformed.is_empty() {
                    tracing::warn!("streamed completion not cached: {reason}");
                } else {
                    tracing::warn!(
                        "streamed completion not cached: {reason} (malformed frames: {malformed:?})"
                    );
                }
                state
                    .completion_in_flight
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&key);
                let _ = completion_oneshot.send(Err(ProviderError(format!(
                    "streamed completion not cached: {reason}"
                ))));
                spawn_complete(&state.coordinator, key).await;
                state.metrics.record_completion_miss(&provider_name, true);
            }
        }

        // OpenAI forwards `data: [DONE]` as a normal frame, so it is already in
        // the client stream / raw_capture -- do not synthesize another here.
        drop(tx);
    });
}

/// A clone of `body` with `stream_options.include_usage = true` merged in when
/// it is not already set. Given verbatim by the task brief.
fn patch_stream_options(body: &serde_json::Value) -> serde_json::Value {
    let mut b = body.clone();
    let already = b
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !already {
        let obj = b.as_object_mut().expect("chat body is a JSON object");
        let so = obj
            .entry("stream_options")
            .or_insert_with(|| serde_json::json!({}));
        if let Some(so) = so.as_object_mut() {
            so.insert("include_usage".into(), serde_json::json!(true));
        }
    }
    b
}

/// Replay a stored completion as a paced SSE stream: the verbatim raw SSE
/// bytes when present, else re-chunked from the assembled body. Given
/// verbatim by the task brief.
fn replay_body(record: CachedCompletion) -> axum::body::Body {
    let frames = match &record.raw_sse {
        Some(raw) => crate::sse::split_frames(raw),
        None => crate::sse::rechunk(&record.body),
    };
    let (tx, rx) = futures::channel::mpsc::unbounded::<Result<axum::body::Bytes, std::io::Error>>();
    tokio::spawn(async move {
        let ends_with_done = frames
            .last()
            .map(|f| f.windows(6).any(|w| w == b"[DONE]"))
            .unwrap_or(false);
        for frame in frames {
            if tx
                .unbounded_send(Ok(axum::body::Bytes::from(frame)))
                .is_err()
            {
                return;
            }
            tokio::time::sleep(crate::sse::SSE_REPLAY_FRAME_DELAY).await;
        }
        if !ends_with_done {
            let _ = tx.unbounded_send(Ok(axum::body::Bytes::from_static(b"data: [DONE]\n\n")));
        }
    });
    axum::body::Body::from_stream(rx)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    use serde_json::json;
    use zerocache_core::CacheKey;
    use zerocache_ports::{CompletionStore, EmbeddingStore, ProviderError, StoreError};

    use super::*;
    use crate::app::Metrics;

    #[test]
    fn a_pre_streaming_record_without_raw_sse_still_deserializes() {
        let legacy = serde_json::json!({
            "body": {"choices": []}, "prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3
        });
        let bytes = serde_json::to_vec(&legacy).unwrap();
        let rec: CachedCompletion = serde_json::from_slice(&bytes).unwrap();
        assert!(rec.raw_sse.is_none());
        assert_eq!(rec.total_tokens, 3);
    }

    struct MockCompletionStore {
        data: Mutex<HashMap<CacheKey, Vec<u8>>>,
        /// When set, every `put` errors and stores nothing -- so a claimer's
        /// write-back fails and a later `get` still misses.
        put_fails: bool,
    }

    impl MockCompletionStore {
        fn empty() -> Self {
            Self {
                data: Mutex::new(HashMap::new()),
                put_fails: false,
            }
        }
        fn put_always_fails() -> Self {
            Self {
                data: Mutex::new(HashMap::new()),
                put_fails: true,
            }
        }
    }

    impl CompletionStore for MockCompletionStore {
        fn get(&self, key: &CacheKey) -> Result<Option<Vec<u8>>, StoreError> {
            Ok(self.data.lock().unwrap().get(key).cloned())
        }
        fn put(&self, key: CacheKey, value: Vec<u8>) -> Result<(), StoreError> {
            if self.put_fails {
                return Err(StoreError("mock put failure".into()));
            }
            self.data.lock().unwrap().insert(key, value);
            Ok(())
        }
        fn delete(&self, key: &CacheKey) -> Result<(), StoreError> {
            self.data.lock().unwrap().remove(key);
            Ok(())
        }
    }

    struct NoopEmbeddingStore;

    impl EmbeddingStore for NoopEmbeddingStore {
        fn get(&self, _key: &CacheKey) -> Result<Option<Vec<f32>>, StoreError> {
            Ok(None)
        }
        fn put(&self, _key: CacheKey, _vector: Vec<f32>) -> Result<(), StoreError> {
            Ok(())
        }
        fn delete(&self, _key: &CacheKey) -> Result<(), StoreError> {
            Ok(())
        }
    }

    struct MockChatProvider {
        calls: AtomicUsize,
        status: u16,
        body: serde_json::Value,
        usage: CompletionUsage,
        delay: Option<Duration>,
        scope: String,
    }

    impl MockChatProvider {
        fn ok(body: serde_json::Value, usage: CompletionUsage) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                status: 200,
                body,
                usage,
                delay: None,
                scope: "mock-scope".to_string(),
            }
        }
        fn with_status(status: u16) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                status,
                body: json!({"error": "upstream"}),
                usage: CompletionUsage::default(),
                delay: None,
                scope: "mock-scope".to_string(),
            }
        }
        fn slow(body: serde_json::Value, delay: Duration) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                status: 200,
                body,
                usage: CompletionUsage::default(),
                delay: Some(delay),
                scope: "mock-scope".to_string(),
            }
        }
        fn with_scope(mut self, scope: &str) -> Self {
            self.scope = scope.to_string();
            self
        }
        fn with_delay(mut self, d: Duration) -> Self {
            self.delay = Some(d);
            self
        }
        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl ChatCompletionProvider for MockChatProvider {
        async fn chat_completion(
            &self,
            _api_key: &str,
            _request: &serde_json::Value,
        ) -> Result<ChatCompletionResponse, ProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(d) = self.delay {
                tokio::time::sleep(d).await;
            }
            Ok(ChatCompletionResponse {
                status: self.status,
                body: self.body.clone(),
                usage: self.usage,
            })
        }
        fn version(&self) -> &'static str {
            "mock-chat-v1"
        }
        fn cache_scope(&self, _model: &str) -> Result<String, ProviderError> {
            Ok(self.scope.clone())
        }
    }

    const OWNER_A: [u8; 32] = [1u8; 32];
    const OWNER_B: [u8; 32] = [2u8; 32];

    fn state(store: impl CompletionStore + 'static) -> AppState {
        state_with_coordinator(store, Arc::new(crate::coalesce::NoopCoordinator))
    }

    fn state_with_coordinator(
        store: impl CompletionStore + 'static,
        coordinator: Arc<dyn zerocache_ports::CoalescingCoordinator>,
    ) -> AppState {
        AppState {
            store: Arc::new(NoopEmbeddingStore),
            providers: HashMap::new(),
            image_providers: HashMap::new(),
            metrics: Metrics::new(),
            in_flight: Mutex::new(HashMap::new()),
            image_in_flight: Mutex::new(HashMap::new()),
            completion_store: Arc::new(store),
            completion_providers: HashMap::new(),
            completion_stream_providers: HashMap::new(),
            messages_providers: HashMap::new(),
            completion_in_flight: Mutex::new(HashMap::new()),
            coordinator,
            spend: crate::spend::SpendCap::off(),
            #[cfg(feature = "semantic")]
            semantic: None,
        }
    }

    fn req<'a>(
        provider: &Arc<MockChatProvider>,
        owner: [u8; 32],
        body: &'a serde_json::Value,
    ) -> CompletionRequest<'a> {
        CompletionRequest {
            provider: Arc::clone(provider) as Arc<dyn ChatCompletionProvider>,
            provider_name: "openai",
            api_key: "sk-caller",
            owner_id: owner,
            model: "gpt-4o",
            body,
        }
    }

    fn eligible_body() -> serde_json::Value {
        json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "temperature": 0})
    }

    #[tokio::test]
    async fn a_non_cacheable_streaming_request_is_piped_through_untouched() {
        // temperature 0.7 => not cacheable => the handler must passthrough,
        // storing nothing. The end-to-end passthrough assertion lives in the
        // main.rs `stream_passthrough` test; here we pin the cacheability-gate
        // classification the handler branch relies on.
        let body = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "stream": true
        });
        assert!(!zerocache_core::completion_request_is_cacheable(&body));
    }

    #[tokio::test]
    async fn an_ineligible_request_is_forwarded_and_never_cached() {
        let provider = Arc::new(MockChatProvider::ok(
            json!({"ok": true}),
            CompletionUsage::default(),
        ));
        let st = state(MockCompletionStore::empty());
        let body = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7
        });

        let out = complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
        assert!(!out.hit);
        assert_eq!(provider.call_count(), 1);

        complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
        assert_eq!(
            provider.call_count(),
            2,
            "a non-deterministic request must never be served from cache"
        );
    }

    #[tokio::test]
    async fn a_first_eligible_request_misses_calls_the_provider_and_is_stored() {
        let provider = Arc::new(MockChatProvider::ok(
            json!({"choices": [{"message": {"content": "hello"}}]}),
            CompletionUsage {
                prompt_tokens: 40,
                completion_tokens: 12,
                total_tokens: 52,
            },
        ));
        let st = state(MockCompletionStore::empty());
        let body = eligible_body();

        let out = complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
        assert!(!out.hit);
        assert_eq!(out.response.status, 200);
        assert_eq!(provider.call_count(), 1);

        let out2 = complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
        assert!(out2.hit, "an identical repeat request must be a cache hit");
        assert_eq!(
            provider.call_count(),
            1,
            "the hit must not call the provider"
        );
        assert_eq!(
            out2.response.body,
            json!({"choices": [{"message": {"content": "hello"}}]})
        );
    }

    #[tokio::test]
    async fn a_non_2xx_upstream_response_is_returned_but_not_cached() {
        let provider = Arc::new(MockChatProvider::with_status(429));
        let st = state(MockCompletionStore::empty());
        let body = eligible_body();

        let out = complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
        assert_eq!(out.response.status, 429);
        assert!(!out.hit);

        complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
        assert_eq!(
            provider.call_count(),
            2,
            "an error response must not be cached"
        );
    }

    #[tokio::test]
    async fn the_completion_cache_is_scoped_per_owner() {
        let provider = Arc::new(MockChatProvider::ok(
            json!({"x": 1}),
            CompletionUsage::default(),
        ));
        let st = state(MockCompletionStore::empty());
        let body = eligible_body();

        complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
        complete(&st, req(&provider, OWNER_B, &body)).await.unwrap();
        assert_eq!(
            provider.call_count(),
            2,
            "a different caller must not hit another caller's cached completion"
        );
    }

    #[tokio::test]
    async fn two_providers_with_different_cache_scopes_do_not_share_stored_completions() {
        let st = state(MockCompletionStore::empty());
        let body = eligible_body();

        let p_a = Arc::new(
            MockChatProvider::ok(
                json!({"choices": [{"message": {"role": "assistant", "content": "A"}}]}),
                CompletionUsage::default(),
            )
            .with_scope("https://api.openai.com/v1"),
        );
        let p_b = Arc::new(
            MockChatProvider::ok(
                json!({"choices": [{"message": {"role": "assistant", "content": "B"}}]}),
                CompletionUsage::default(),
            )
            .with_scope("https://generativelanguage.googleapis.com/v1beta/openai"),
        );

        let out_a = complete(&st, req(&p_a, OWNER_A, &body)).await.unwrap();
        assert!(!out_a.hit, "first call is a miss");

        let out_b = complete(&st, req(&p_b, OWNER_A, &body)).await.unwrap();
        assert!(
            !out_b.hit,
            "a different cache_scope must not reuse another endpoint's stored completion"
        );
        assert_eq!(out_b.response.body["choices"][0]["message"]["content"], "B");
    }

    #[tokio::test]
    async fn a_change_to_a_key_irrelevant_field_still_hits() {
        let provider = Arc::new(MockChatProvider::ok(
            json!({"x": 1}),
            CompletionUsage::default(),
        ));
        let st = state(MockCompletionStore::empty());

        let first = eligible_body();
        complete(&st, req(&provider, OWNER_A, &first))
            .await
            .unwrap();

        let second = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0,
            "user": "bob",
            "stream": false
        });
        let out = complete(&st, req(&provider, OWNER_A, &second))
            .await
            .unwrap();
        assert!(
            out.hit,
            "user/stream do not change the completion, so this must be a hit"
        );
        assert_eq!(provider.call_count(), 1);
    }

    #[tokio::test]
    async fn a_change_to_a_generation_param_causes_a_miss() {
        let provider = Arc::new(MockChatProvider::ok(
            json!({"x": 1}),
            CompletionUsage::default(),
        ));
        let st = state(MockCompletionStore::empty());

        let a = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0,
            "max_tokens": 100
        });
        let b = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0,
            "max_tokens": 200
        });
        complete(&st, req(&provider, OWNER_A, &a)).await.unwrap();
        complete(&st, req(&provider, OWNER_A, &b)).await.unwrap();
        assert_eq!(provider.call_count(), 2);
    }

    #[tokio::test]
    async fn a_hit_records_the_tokens_the_caller_was_not_billed_for() {
        let provider = Arc::new(MockChatProvider::ok(
            json!({"x": 1}),
            CompletionUsage {
                prompt_tokens: 50,
                completion_tokens: 20,
                total_tokens: 70,
            },
        ));
        let st = state(MockCompletionStore::empty());
        let body = eligible_body();

        complete(&st, req(&provider, OWNER_A, &body)).await.unwrap(); // miss, stores usage
        complete(&st, req(&provider, OWNER_A, &body)).await.unwrap(); // hit

        let dump = st.metrics.encode();
        assert!(
            dump.contains(
                "zerocache_completion_cache_hits_total{provider=\"openai\",stream=\"false\"} 1"
            ),
            "{dump}"
        );
        assert!(
            dump.contains(
                "zerocache_completion_cache_misses_total{provider=\"openai\",stream=\"false\"} 1"
            ),
            "{dump}"
        );
        assert!(
            dump.contains(
                "zerocache_completion_prompt_tokens_saved_total{provider=\"openai\",stream=\"false\"} 50"
            ),
            "{dump}"
        );
        assert!(
            dump.contains(
                "zerocache_completion_completion_tokens_saved_total{provider=\"openai\",stream=\"false\"} 20"
            ),
            "{dump}"
        );
    }

    #[tokio::test]
    async fn concurrent_identical_misses_are_coalesced_into_one_provider_call() {
        let provider = Arc::new(MockChatProvider::slow(
            json!({"x": 1}),
            Duration::from_millis(50),
        ));
        let st = Arc::new(state(MockCompletionStore::empty()));
        let body = eligible_body();

        let mut handles = Vec::new();
        for _ in 0..5 {
            let st = Arc::clone(&st);
            let provider = Arc::clone(&provider);
            let body = body.clone();
            handles.push(tokio::spawn(async move {
                complete(
                    &st,
                    CompletionRequest {
                        provider: provider as Arc<dyn ChatCompletionProvider>,
                        provider_name: "openai",
                        api_key: "sk-caller",
                        owner_id: OWNER_A,
                        model: "gpt-4o",
                        body: &body,
                    },
                )
                .await
                .unwrap()
            }));
        }

        let outs: Vec<_> = futures::future::join_all(handles)
            .await
            .into_iter()
            .map(Result::unwrap)
            .collect();

        assert_eq!(
            provider.call_count(),
            1,
            "5 concurrent identical misses must coalesce into one provider call"
        );
        for out in &outs {
            assert_eq!(out.response.body, json!({"x": 1}));
        }
    }

    struct FollowerCoordinator;
    impl zerocache_ports::CoalescingCoordinator for FollowerCoordinator {
        fn try_lead(&self, _k: &CacheKey) -> zerocache_ports::Role {
            zerocache_ports::Role::Follower
        }
        fn complete(&self, _k: &CacheKey) {}
        fn follow(&self, _k: &CacheKey, _w: Duration) -> zerocache_ports::FollowSignal {
            zerocache_ports::FollowSignal::Signalled
        }
    }

    /// Misses the exact-match lookup (`get` call #1), then hits every later
    /// `get` -- simulating a peer replica writing the entry mid-follow.
    struct PeerFillsAfterFirstGet {
        record: Vec<u8>,
        gets: AtomicUsize,
    }

    impl PeerFillsAfterFirstGet {
        fn with_body(body: serde_json::Value) -> Self {
            let rec = json!({
                "body": body, "prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14
            });
            Self {
                record: serde_json::to_vec(&rec).unwrap(),
                gets: AtomicUsize::new(0),
            }
        }

        /// Store the given already-serialized `CachedCompletion` bytes and
        /// hand them back on the 2nd+ `get` (1st `get` is a miss), so a
        /// cross-replica follower poll finds a peer fill.
        fn with_record(bytes: Vec<u8>) -> Self {
            Self {
                record: bytes,
                gets: AtomicUsize::new(0),
            }
        }
    }

    impl CompletionStore for PeerFillsAfterFirstGet {
        fn get(&self, _key: &CacheKey) -> Result<Option<Vec<u8>>, StoreError> {
            let n = self.gets.fetch_add(1, Ordering::SeqCst);
            Ok(if n == 0 {
                None
            } else {
                Some(self.record.clone())
            })
        }
        fn put(&self, _key: CacheKey, _value: Vec<u8>) -> Result<(), StoreError> {
            Ok(())
        }
        fn delete(&self, _key: &CacheKey) -> Result<(), StoreError> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_peer_filled_completion_is_served_as_a_hit_without_calling_the_provider() {
        let provider = Arc::new(MockChatProvider::ok(
            json!({"never": "called"}),
            CompletionUsage::default(),
        ));
        let body = eligible_body();
        let store = PeerFillsAfterFirstGet::with_body(json!({"peer": "value"}));

        let st = state_with_coordinator(store, Arc::new(FollowerCoordinator));
        let out = complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();

        assert!(out.hit, "a peer-filled entry is a hit");
        assert_eq!(out.hit_kind, Some(HitKind::Exact));
        assert_eq!(out.response.body, json!({"peer": "value"}));
        assert_eq!(provider.call_count(), 0, "no upstream call for a peer fill");

        let dump = st.metrics.encode();
        assert!(
            dump.contains(
                "zerocache_cross_replica_coalesced_total{kind=\"completion\",provider=\"openai\"} 1"
            ),
            "{dump}"
        );
        assert!(
            dump.contains(
                "zerocache_completion_cache_hits_total{provider=\"openai\",stream=\"false\"} 1"
            ),
            "{dump}"
        );
    }

    #[tokio::test]
    async fn noop_coordinator_leaves_the_completion_miss_store_hit_cycle_unchanged() {
        let provider = Arc::new(MockChatProvider::ok(
            json!({"choices": [{"message": {"content": "hello"}}]}),
            CompletionUsage {
                prompt_tokens: 40,
                completion_tokens: 12,
                total_tokens: 52,
            },
        ));
        let st = state(MockCompletionStore::empty());
        let body = eligible_body();

        let out = complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
        assert!(!out.hit);
        assert_eq!(provider.call_count(), 1);
        let out2 = complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
        assert!(out2.hit);
        assert_eq!(provider.call_count(), 1);
    }

    mod delete {
        use super::*;

        fn dreq<'a>(
            provider: &Arc<MockChatProvider>,
            owner: [u8; 32],
            body: &'a serde_json::Value,
        ) -> CompletionDeleteRequest<'a> {
            CompletionDeleteRequest {
                provider: Arc::clone(provider) as Arc<dyn ChatCompletionProvider>,
                provider_name: "openai",
                owner_id: owner,
                model: "gpt-4o",
                body,
            }
        }

        #[tokio::test]
        async fn delete_removes_an_entry_a_matching_request_would_hit() {
            let provider = Arc::new(MockChatProvider::ok(
                json!({"choices": [{"message": {"content": "hello"}}]}),
                CompletionUsage::default(),
            ));
            let st = state(MockCompletionStore::empty());
            let body = eligible_body();

            complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
            assert!(
                complete(&st, req(&provider, OWNER_A, &body))
                    .await
                    .unwrap()
                    .hit
            );
            assert_eq!(provider.call_count(), 1);

            delete_completion(&st, dreq(&provider, OWNER_A, &body))
                .await
                .unwrap();

            assert!(
                !complete(&st, req(&provider, OWNER_A, &body))
                    .await
                    .unwrap()
                    .hit
            );
            assert_eq!(provider.call_count(), 2, "the entry was evicted");
        }

        #[tokio::test]
        async fn delete_of_an_absent_key_succeeds() {
            let provider = Arc::new(MockChatProvider::ok(
                json!({"x": 1}),
                CompletionUsage::default(),
            ));
            let st = state(MockCompletionStore::empty());
            let body = eligible_body();

            delete_completion(&st, dreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            delete_completion(&st, dreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
        }

        #[tokio::test]
        async fn delete_is_scoped_per_owner() {
            let provider = Arc::new(MockChatProvider::ok(
                json!({"x": 1}),
                CompletionUsage::default(),
            ));
            let st = state(MockCompletionStore::empty());
            let body = eligible_body();

            complete(&st, req(&provider, OWNER_A, &body)).await.unwrap();
            complete(&st, req(&provider, OWNER_B, &body)).await.unwrap();
            assert_eq!(provider.call_count(), 2);

            delete_completion(&st, dreq(&provider, OWNER_A, &body))
                .await
                .unwrap();

            assert!(
                complete(&st, req(&provider, OWNER_B, &body))
                    .await
                    .unwrap()
                    .hit,
                "another caller's identical-body entry is untouched"
            );
            assert!(
                !complete(&st, req(&provider, OWNER_A, &body))
                    .await
                    .unwrap()
                    .hit
            );
        }

        #[tokio::test]
        async fn delete_only_touches_the_matching_cache_scope() {
            let st = state(MockCompletionStore::empty());
            let body = eligible_body();
            let p_a = Arc::new(
                MockChatProvider::ok(json!({"s": "a"}), CompletionUsage::default())
                    .with_scope("https://api.openai.com/v1"),
            );
            let p_b = Arc::new(
                MockChatProvider::ok(json!({"s": "b"}), CompletionUsage::default())
                    .with_scope("https://vllm.internal/v1"),
            );

            complete(&st, req(&p_a, OWNER_A, &body)).await.unwrap();
            complete(&st, req(&p_b, OWNER_A, &body)).await.unwrap();

            delete_completion(&st, dreq(&p_a, OWNER_A, &body))
                .await
                .unwrap();

            assert!(!complete(&st, req(&p_a, OWNER_A, &body)).await.unwrap().hit);
            assert!(
                complete(&st, req(&p_b, OWNER_A, &body)).await.unwrap().hit,
                "the same body under a different provider scope survives"
            );
        }

        #[tokio::test]
        async fn delete_ignores_stream_fields_in_the_body() {
            // `stream` / `stream_options` are on the canonicalization
            // denylist, so a delete body carrying either still targets the
            // entry a plain `POST` wrote.
            let provider = Arc::new(MockChatProvider::ok(
                json!({"x": 1}),
                CompletionUsage::default(),
            ));
            let st = state(MockCompletionStore::empty());
            let stored = eligible_body();
            complete(&st, req(&provider, OWNER_A, &stored))
                .await
                .unwrap();

            let mut delete_body = eligible_body();
            delete_body["stream"] = json!(true);
            delete_body["stream_options"] = json!({"include_usage": true});
            delete_completion(&st, dreq(&provider, OWNER_A, &delete_body))
                .await
                .unwrap();

            assert!(
                !complete(&st, req(&provider, OWNER_A, &stored))
                    .await
                    .unwrap()
                    .hit
            );
            assert_eq!(provider.call_count(), 2);
        }
    }

    mod streaming {
        use std::sync::atomic::AtomicBool;

        use super::*;

        struct MockStreamProvider {
            frames: Vec<Vec<u8>>,
            status: u16,
            error_body: Vec<u8>,
            calls: AtomicUsize,
            last_include_usage: AtomicBool,
            /// Sleep before each frame, so a claimer's tee task stays
            /// in-flight long enough for concurrent callers to piggyback
            /// deterministically. `Duration::ZERO` in `ok`/`status`.
            delay: Duration,
        }

        impl MockStreamProvider {
            fn ok(frames: Vec<Vec<u8>>) -> Self {
                Self {
                    frames,
                    status: 200,
                    error_body: Vec::new(),
                    calls: AtomicUsize::new(0),
                    last_include_usage: AtomicBool::new(false),
                    delay: Duration::ZERO,
                }
            }
            fn status(status: u16, body: Vec<u8>) -> Self {
                Self {
                    frames: Vec::new(),
                    status,
                    error_body: body,
                    calls: AtomicUsize::new(0),
                    last_include_usage: AtomicBool::new(false),
                    delay: Duration::ZERO,
                }
            }
            fn slow(frames: Vec<Vec<u8>>, delay: Duration) -> Self {
                Self {
                    frames,
                    status: 200,
                    error_body: Vec::new(),
                    calls: AtomicUsize::new(0),
                    last_include_usage: AtomicBool::new(false),
                    delay,
                }
            }
            fn calls(&self) -> usize {
                self.calls.load(Ordering::SeqCst)
            }
            fn last_request_had_include_usage(&self) -> bool {
                self.last_include_usage.load(Ordering::SeqCst)
            }
        }

        #[async_trait::async_trait]
        impl zerocache_ports::StreamingChatCompletionProvider for MockStreamProvider {
            async fn chat_completion_stream(
                &self,
                _api_key: &str,
                request: &serde_json::Value,
            ) -> Result<(u16, zerocache_ports::SseByteStream), ProviderError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let inc = request
                    .get("stream_options")
                    .and_then(|so| so.get("include_usage"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                self.last_include_usage.store(inc, Ordering::SeqCst);
                let items: Vec<Result<Vec<u8>, ProviderError>> =
                    if (200..300).contains(&self.status) {
                        self.frames.iter().cloned().map(Ok).collect()
                    } else {
                        vec![Ok(self.error_body.clone())]
                    };
                let delay = self.delay;
                let stream = futures::stream::unfold(items.into_iter(), move |mut it| async move {
                    let next = it.next()?;
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    Some((next, it))
                });
                Ok((self.status, Box::pin(stream)))
            }
            // Must match MockChatProvider's version/cache_scope so an entry
            // written by one path is found by the other.
            fn version(&self) -> &'static str {
                "mock-chat-v1"
            }
            fn cache_scope(&self, _model: &str) -> Result<String, ProviderError> {
                Ok("mock-scope".to_string())
            }
        }

        fn state_streaming(store: MockCompletionStore) -> Arc<AppState> {
            Arc::new(state(store))
        }

        fn state_streaming_with_coordinator(
            store: impl CompletionStore + 'static,
            coord: Arc<dyn zerocache_ports::CoalescingCoordinator>,
        ) -> Arc<AppState> {
            Arc::new(state_with_coordinator(store, coord))
        }

        async fn drain(body: axum::body::Body) -> String {
            use futures::StreamExt;
            let mut s = body.into_data_stream();
            let mut buf = Vec::new();
            while let Some(c) = s.next().await {
                buf.extend_from_slice(&c.unwrap());
            }
            String::from_utf8(buf).unwrap()
        }

        fn sreq<'a>(
            p: &Arc<MockStreamProvider>,
            owner: [u8; 32],
            body: &'a serde_json::Value,
        ) -> CompletionStreamRequest<'a> {
            CompletionStreamRequest {
                stream_provider: Arc::clone(p)
                    as Arc<dyn zerocache_ports::StreamingChatCompletionProvider>,
                provider_name: "openai",
                api_key: "sk-caller",
                owner_id: owner,
                model: "gpt-4o",
                body,
            }
        }

        #[tokio::test]
        async fn streamed_miss_streams_live_then_a_stream_true_hit_replays_raw_bytes() {
            let frames = vec![
                b"data: {\"id\":\"c1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hel\"}}]}\n\n".to_vec(),
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n".to_vec(),
                b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2,\"total_tokens\":11}}\n\n".to_vec(),
                b"data: [DONE]\n\n".to_vec(),
            ];
            let provider = Arc::new(MockStreamProvider::ok(frames.clone()));
            let st = state_streaming(MockCompletionStore::empty());
            let body = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true});

            let out = complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            let StreamingOutcome::Stream { body: b, hit, .. } = out else {
                panic!("expected Stream")
            };
            assert!(!hit);
            let streamed = drain(b).await;
            assert!(
                streamed.contains("hel") && streamed.contains("lo") && streamed.contains("[DONE]")
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert_eq!(provider.calls(), 1);

            let out2 = complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            let StreamingOutcome::Stream {
                body: b2,
                hit: hit2,
                hit_kind,
                ..
            } = out2
            else {
                panic!()
            };
            assert!(hit2);
            assert_eq!(hit_kind, Some(HitKind::Exact));
            assert_eq!(provider.calls(), 1, "the hit must not call upstream");
            let replayed = drain(b2).await;
            assert!(replayed.contains("\"content\":\"hel\""));
            assert!(replayed.contains("[DONE]"));
        }

        #[tokio::test]
        async fn a_stream_false_request_hits_an_entry_filled_by_a_streamed_miss() {
            let frames = vec![
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"answer\"},\"finish_reason\":\"stop\"}]}\n\n".to_vec(),
                b"data: [DONE]\n\n".to_vec(),
            ];
            let provider = Arc::new(MockStreamProvider::ok(frames));
            let st = state_streaming(MockCompletionStore::empty());
            let sbody = json!({"model":"gpt-4o","messages":[{"role":"user","content":"q"}],"temperature":0,"stream":true});
            complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &sbody))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(50)).await;

            let chat_provider = Arc::new(MockChatProvider::ok(
                json!({"never":"called"}),
                CompletionUsage::default(),
            ));
            let nbody = json!({"model":"gpt-4o","messages":[{"role":"user","content":"q"}],"temperature":0});
            let out = complete(&st, req(&chat_provider, OWNER_A, &nbody))
                .await
                .unwrap();
            assert!(
                out.hit,
                "stream:false must hit the entry a stream:true miss wrote"
            );
            assert_eq!(
                out.response.body["choices"][0]["message"]["content"],
                "answer"
            );
            assert_eq!(chat_provider.call_count(), 0);
        }

        #[tokio::test]
        async fn a_stream_true_request_hits_an_entry_filled_by_a_non_streaming_miss_via_rechunk() {
            let chat_provider = Arc::new(MockChatProvider::ok(
                json!({"id":"x","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"stored"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}),
                CompletionUsage {
                    prompt_tokens: 3,
                    completion_tokens: 1,
                    total_tokens: 4,
                },
            ));
            let st = state_streaming(MockCompletionStore::empty());
            let nbody = json!({"model":"gpt-4o","messages":[{"role":"user","content":"q"}],"temperature":0});
            complete(&st, req(&chat_provider, OWNER_A, &nbody))
                .await
                .unwrap();

            let stream_provider = Arc::new(MockStreamProvider::ok(vec![]));
            let sbody = json!({"model":"gpt-4o","messages":[{"role":"user","content":"q"}],"temperature":0,"stream":true});
            let out = complete_streaming(Arc::clone(&st), sreq(&stream_provider, OWNER_A, &sbody))
                .await
                .unwrap();
            let StreamingOutcome::Stream { body, hit, .. } = out else {
                panic!()
            };
            assert!(hit);
            assert_eq!(stream_provider.calls(), 0);
            let replayed = drain(body).await;
            assert!(replayed.contains("\"content\":\"stored\""));
            assert!(replayed.trim_end().ends_with("data: [DONE]"));
        }

        #[tokio::test]
        async fn an_incomplete_stream_is_not_stored() {
            let frames = vec![
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n"
                    .to_vec(),
            ];
            let provider = Arc::new(MockStreamProvider::ok(frames));
            let st = state_streaming(MockCompletionStore::empty());
            let body = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true});
            let out = complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            let StreamingOutcome::Stream { body: b, .. } = out else {
                panic!()
            };
            let _ = drain(b).await;
            tokio::time::sleep(Duration::from_millis(50)).await;

            complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            assert_eq!(
                provider.calls(),
                2,
                "an incomplete stream must not have been cached"
            );
        }

        #[tokio::test]
        async fn an_error_frame_prevents_caching() {
            let frames = vec![
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":\"stop\"}]}\n\n".to_vec(),
                b"data: {\"error\":{\"message\":\"boom\"}}\n\n".to_vec(),
                b"data: [DONE]\n\n".to_vec(),
            ];
            let provider = Arc::new(MockStreamProvider::ok(frames));
            let st = state_streaming(MockCompletionStore::empty());
            let body = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true});
            let out = complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            let StreamingOutcome::Stream { body: b, .. } = out else {
                panic!()
            };
            let _ = drain(b).await;
            tokio::time::sleep(Duration::from_millis(50)).await;
            complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            assert_eq!(provider.calls(), 2);
        }

        #[tokio::test]
        async fn a_non_2xx_upstream_stream_returns_an_upstream_error_and_is_not_cached() {
            let provider = Arc::new(MockStreamProvider::status(429, b"slow down".to_vec()));
            let st = state_streaming(MockCompletionStore::empty());
            let body = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true});
            let out = complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            match out {
                StreamingOutcome::UpstreamError(resp) => assert_eq!(resp.status, 429),
                _ => panic!("expected UpstreamError"),
            }
            complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            assert_eq!(provider.calls(), 2);
            let dump = st.metrics.encode();
            assert!(
                dump.contains(
                    "zerocache_completion_cache_misses_total{provider=\"openai\",stream=\"true\"} 2"
                ),
                "a non-2xx streaming response must still count as a miss: {dump}"
            );
        }

        #[tokio::test]
        async fn include_usage_is_injected_and_the_usage_chunk_is_withheld_from_a_client_that_did_not_ask(
        ) {
            let frames = vec![
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n".to_vec(),
                b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":1,\"total_tokens\":9}}\n\n".to_vec(),
                b"data: [DONE]\n\n".to_vec(),
            ];
            let provider = Arc::new(MockStreamProvider::ok(frames));
            let st = state_streaming(MockCompletionStore::empty());
            let body = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true});
            let out = complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            let StreamingOutcome::Stream { body: b, .. } = out else {
                panic!()
            };
            let streamed = drain(b).await;
            assert!(
                !streamed.contains("\"usage\""),
                "the client did not ask for usage"
            );
            assert!(
                provider.last_request_had_include_usage(),
                "we must have injected it upstream"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;

            let chat_provider =
                Arc::new(MockChatProvider::ok(json!({}), CompletionUsage::default()));
            let nbody = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0});
            complete(&st, req(&chat_provider, OWNER_A, &nbody))
                .await
                .unwrap();
            let dump = st.metrics.encode();
            assert!(
                dump.contains("zerocache_completion_prompt_tokens_saved_total{provider=\"openai\",stream=\"false\"} 8"),
                "{dump}"
            );
        }

        #[tokio::test]
        async fn five_concurrent_identical_streamed_misses_make_one_upstream_call() {
            let frames = vec![
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"x\"},\"finish_reason\":\"stop\"}]}\n\n".to_vec(),
                b"data: [DONE]\n\n".to_vec(),
            ];
            let provider = Arc::new(MockStreamProvider::slow(frames, Duration::from_millis(60)));
            let st = state_streaming(MockCompletionStore::empty());
            let body = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true});

            let mut handles = Vec::new();
            for _ in 0..5 {
                let st = Arc::clone(&st);
                let provider = Arc::clone(&provider);
                let body = body.clone();
                handles.push(tokio::spawn(async move {
                    let out = complete_streaming(
                        st,
                        CompletionStreamRequest {
                            stream_provider: provider
                                as Arc<dyn zerocache_ports::StreamingChatCompletionProvider>,
                            provider_name: "openai",
                            api_key: "sk",
                            owner_id: OWNER_A,
                            model: "gpt-4o",
                            body: &body,
                        },
                    )
                    .await
                    .unwrap();
                    let StreamingOutcome::Stream { body: b, .. } = out else {
                        panic!()
                    };
                    drain(b).await
                }));
            }
            let outs: Vec<String> = futures::future::join_all(handles)
                .await
                .into_iter()
                .map(Result::unwrap)
                .collect();
            tokio::time::sleep(Duration::from_millis(80)).await;
            assert_eq!(
                provider.calls(),
                1,
                "5 concurrent identical streamed misses coalesce to one upstream call"
            );
            for o in &outs {
                assert!(o.contains("\"content\":\"x\"") && o.contains("[DONE]"));
            }
        }

        #[tokio::test]
        async fn a_cross_replica_follower_replays_a_peer_filled_streamed_completion() {
            let provider = Arc::new(MockStreamProvider::ok(vec![])); // must never be called
            let record = json!({
                "body": {"choices":[{"index":0,"message":{"role":"assistant","content":"peer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}},
                "prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6
            });
            let store = PeerFillsAfterFirstGet::with_record(serde_json::to_vec(&record).unwrap());
            let st = state_streaming_with_coordinator(store, Arc::new(FollowerCoordinator));
            let body = json!({"model":"gpt-4o","messages":[{"role":"user","content":"q"}],"temperature":0,"stream":true});

            let out = complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body))
                .await
                .unwrap();
            let StreamingOutcome::Stream {
                body: b,
                hit,
                hit_kind,
                ..
            } = out
            else {
                panic!()
            };
            assert!(hit);
            assert_eq!(hit_kind, Some(HitKind::Exact));
            assert_eq!(provider.calls(), 0);
            let replayed = drain(b).await;
            assert!(replayed.contains("\"content\":\"peer\""));

            let dump = st.metrics.encode();
            assert!(
                dump.contains("zerocache_cross_replica_coalesced_total{kind=\"completion\",provider=\"openai\"} 1"),
                "{dump}"
            );
            assert!(
                dump.contains(
                    "zerocache_completion_cache_hits_total{provider=\"openai\",stream=\"true\"} 1"
                ),
                "{dump}"
            );
        }

        #[tokio::test]
        async fn an_in_process_streamed_piggybacker_is_counted_as_a_miss() {
            let frames = vec![
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"y\"},\"finish_reason\":\"stop\"}]}\n\n".to_vec(),
                b"data: [DONE]\n\n".to_vec(),
            ];
            let provider = Arc::new(MockStreamProvider::slow(frames, Duration::from_millis(60)));
            let st = state_streaming(MockCompletionStore::empty());
            let body = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true});

            let (a, b) = tokio::join!(
                complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body)),
                complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body)),
            );
            for out in [a.unwrap(), b.unwrap()] {
                let StreamingOutcome::Stream { body: bd, hit, .. } = out else {
                    panic!()
                };
                assert!(
                    !hit,
                    "both a claimer and an in-process piggybacker are misses for streams"
                );
                let _ = drain(bd).await;
            }
            tokio::time::sleep(Duration::from_millis(80)).await;
            let dump = st.metrics.encode();
            assert!(
                dump.contains(
                    "zerocache_completion_cache_misses_total{provider=\"openai\",stream=\"true\"} 2"
                ),
                "{dump}"
            );
            assert_eq!(provider.calls(), 1);
        }

        #[tokio::test]
        async fn a_streamed_piggybacker_forwards_a_non_streaming_claimers_non_2xx() {
            // A non-streaming claimer holds the in-flight slot with a slow
            // upstream that returns 429; a stream:true request for the same
            // deterministic body piggybacks. The claimer stores nothing (a
            // non-2xx is never cached), so the piggybacker's store read
            // misses -- it must forward the real 429, not a synthetic 502.
            let chat_provider =
                Arc::new(MockChatProvider::with_status(429).with_delay(Duration::from_millis(60)));
            let stream_provider = Arc::new(MockStreamProvider::ok(vec![])); // never called
            let st = state_streaming(MockCompletionStore::empty());
            let nbody = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0});
            let sbody = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true});

            let (claimer, piggy) =
                tokio::join!(complete(&st, req(&chat_provider, OWNER_A, &nbody)), async {
                    // Let the non-streaming claimer register first.
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    complete_streaming(Arc::clone(&st), sreq(&stream_provider, OWNER_A, &sbody))
                        .await
                },);

            assert_eq!(claimer.unwrap().response.status, 429);
            match piggy.unwrap() {
                StreamingOutcome::UpstreamError(resp) => assert_eq!(resp.status, 429),
                _ => panic!("expected UpstreamError(429), not a degraded 502"),
            }
            assert_eq!(
                stream_provider.calls(),
                0,
                "the piggybacker must not open its own upstream stream"
            );
        }

        #[tokio::test]
        async fn a_streamed_piggybacker_degrades_to_a_replay_when_the_claimers_store_write_fails() {
            // The claimer's tee assembles a complete completion but every
            // store `put` errors, so nothing is persisted. The in-process
            // piggybacker's store read misses -- it must replay the response
            // the shared future handed back rather than surface a 502.
            let frames = vec![
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"kept\"},\"finish_reason\":\"stop\"}]}\n\n".to_vec(),
                b"data: [DONE]\n\n".to_vec(),
            ];
            let provider = Arc::new(MockStreamProvider::slow(frames, Duration::from_millis(60)));
            let st = state_streaming(MockCompletionStore::put_always_fails());
            let body = json!({"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true});

            let (a, b) = tokio::join!(
                complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body)),
                complete_streaming(Arc::clone(&st), sreq(&provider, OWNER_A, &body)),
            );
            let mut bodies = Vec::new();
            for out in [a.unwrap(), b.unwrap()] {
                match out {
                    StreamingOutcome::Stream { body: bd, hit, .. } => {
                        assert!(!hit, "claimer and piggybacker are both misses");
                        bodies.push(drain(bd).await);
                    }
                    _ => panic!("expected a Stream outcome, not an error"),
                }
            }
            assert_eq!(
                provider.calls(),
                1,
                "one upstream call despite the store failure"
            );
            for body in &bodies {
                assert!(
                    body.contains("kept"),
                    "both requests still receive the completion: {body}"
                );
            }
        }
    }

    #[cfg(feature = "semantic")]
    mod semantic {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use zerocache_core::MatchUnit;
        use zerocache_ports::VectorRecord;
        use zerocache_semantic::{SemanticIndex, TextEmbed};

        use super::*;
        use crate::semantic::SemanticState;

        struct ConstEmbedder(AtomicUsize);
        impl TextEmbed for ConstEmbedder {
            fn embed(&self, _t: &str) -> Result<Vec<f32>, zerocache_semantic::SemanticError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                let mut v = vec![0f32; zerocache_semantic::EMBEDDING_DIM];
                v[0] = 1.0;
                Ok(v)
            }
        }

        struct FailEmbedder;
        impl TextEmbed for FailEmbedder {
            fn embed(&self, _t: &str) -> Result<Vec<f32>, zerocache_semantic::SemanticError> {
                Err(zerocache_semantic::SemanticError("boom".into()))
            }
        }

        struct MemVectorStore(Mutex<Vec<VectorRecord>>);
        impl zerocache_ports::CompletionVectorStore for MemVectorStore {
            fn insert(&self, r: VectorRecord) -> Result<(), StoreError> {
                self.0.lock().unwrap().push(r);
                Ok(())
            }
            fn delete(&self, k: &CacheKey, _scope: &[u8; 32]) -> Result<(), StoreError> {
                self.0.lock().unwrap().retain(|r| &r.exact_key != k);
                Ok(())
            }
            fn load_all(&self) -> Result<Vec<VectorRecord>, StoreError> {
                Ok(self.0.lock().unwrap().clone())
            }
            fn changes_since(
                &self,
                _c: Option<String>,
            ) -> Result<zerocache_ports::VectorChanges, StoreError> {
                Ok(zerocache_ports::VectorChanges::default())
            }
            fn changes_blocking(
                &self,
                _c: String,
                _t: std::time::Duration,
            ) -> Result<zerocache_ports::VectorChanges, StoreError> {
                Ok(zerocache_ports::VectorChanges::default())
            }
        }

        fn state_semantic(
            store: MockCompletionStore,
            embedder: Arc<dyn TextEmbed>,
            threshold: f32,
        ) -> AppState {
            AppState {
                store: Arc::new(NoopEmbeddingStore),
                providers: HashMap::new(),
                image_providers: HashMap::new(),
                metrics: Metrics::new(),
                in_flight: Mutex::new(HashMap::new()),
                image_in_flight: Mutex::new(HashMap::new()),
                completion_store: Arc::new(store),
                completion_providers: HashMap::new(),
                completion_stream_providers: HashMap::new(),
                messages_providers: HashMap::new(),
                completion_in_flight: Mutex::new(HashMap::new()),
                coordinator: Arc::new(crate::coalesce::NoopCoordinator),
                spend: crate::spend::SpendCap::off(),
                spend: crate::spend::SpendCap::off(),
                semantic: Some(SemanticState {
                    embedder,
                    index: Arc::new(SemanticIndex::new()),
                    vector_store: Arc::new(MemVectorStore(Mutex::new(Vec::new()))),
                    threshold,
                    match_unit: MatchUnit::LastUser,
                }),
            }
        }

        fn body(user: &str, max_tokens: u32) -> serde_json::Value {
            json!({"model":"gpt-4o","messages":[
                {"role":"system","content":"support bot"},
                {"role":"user","content": user}
            ],"temperature":0,"max_tokens": max_tokens})
        }

        /// Hands `changes_blocking` one queued batch, then parks briefly on
        /// every later call the way a real `XREAD BLOCK` would when idle.
        struct QueueVectorStore {
            batches: Mutex<std::collections::VecDeque<zerocache_ports::VectorChanges>>,
        }
        impl zerocache_ports::CompletionVectorStore for QueueVectorStore {
            fn insert(&self, _r: VectorRecord) -> Result<(), StoreError> {
                Ok(())
            }
            fn delete(&self, _k: &CacheKey, _s: &[u8; 32]) -> Result<(), StoreError> {
                Ok(())
            }
            fn load_all(&self) -> Result<Vec<VectorRecord>, StoreError> {
                Ok(vec![])
            }
            fn changes_since(
                &self,
                _c: Option<String>,
            ) -> Result<zerocache_ports::VectorChanges, StoreError> {
                Ok(zerocache_ports::VectorChanges::default())
            }
            fn changes_blocking(
                &self,
                cursor: String,
                timeout: std::time::Duration,
            ) -> Result<zerocache_ports::VectorChanges, StoreError> {
                if let Some(b) = self.batches.lock().unwrap().pop_front() {
                    return Ok(b);
                }
                std::thread::sleep(timeout.min(std::time::Duration::from_millis(30)));
                Ok(zerocache_ports::VectorChanges {
                    upserts: vec![],
                    deletes: vec![],
                    cursor: Some(cursor),
                })
            }
        }

        #[tokio::test]
        async fn the_poll_task_applies_a_batch_delivered_by_changes_blocking() {
            let scope = crate::semantic::scope_key(&[9u8; 32], "openai", "s", "gpt-4o");
            let mut qvec = vec![0f32; zerocache_semantic::EMBEDDING_DIM];
            qvec[0] = 1.0;
            let record = VectorRecord {
                exact_key: CacheKey::from_bytes([77u8; 32]),
                scope_hash: scope,
                coarse_key_hash: [7u8; 32],
                index_version: crate::semantic::SEMANTIC_INDEX_VERSION,
                vector: qvec.clone(),
            };
            let vs = Arc::new(QueueVectorStore {
                batches: Mutex::new(
                    vec![zerocache_ports::VectorChanges {
                        upserts: vec![record],
                        deletes: vec![],
                        cursor: Some("5-0".to_string()),
                    }]
                    .into(),
                ),
            });
            let state = Arc::new(AppState {
                store: Arc::new(NoopEmbeddingStore),
                providers: HashMap::new(),
                image_providers: HashMap::new(),
                metrics: Metrics::new(),
                in_flight: Mutex::new(HashMap::new()),
                image_in_flight: Mutex::new(HashMap::new()),
                completion_store: Arc::new(MockCompletionStore::empty()),
                completion_providers: HashMap::new(),
                completion_stream_providers: HashMap::new(),
                messages_providers: HashMap::new(),
                completion_in_flight: Mutex::new(HashMap::new()),
                coordinator: Arc::new(crate::coalesce::NoopCoordinator),
                spend: crate::spend::SpendCap::off(),
                spend: crate::spend::SpendCap::off(),
                semantic: Some(SemanticState {
                    embedder: Arc::new(ConstEmbedder(AtomicUsize::new(0))),
                    index: Arc::new(SemanticIndex::new()),
                    vector_store: vs,
                    threshold: 0.97,
                    match_unit: MatchUnit::LastUser,
                }),
            });

            tokio::spawn(crate::semantic::run_semantic_poll_task(
                Arc::clone(&state),
                "0-0".to_string(),
                std::time::Duration::from_millis(30),
            ));

            let index = &state.semantic.as_ref().unwrap().index;
            let mut applied = false;
            for _ in 0..100 {
                if index.len(scope) == 1 {
                    applied = true;
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            assert!(applied, "the poll task should apply the delivered upsert");
            assert!(state
                .metrics
                .encode()
                .contains("zerocache_semantic_index_events_applied_total{op=\"upsert\"} 1"));
        }

        fn sreq<'a>(
            p: &Arc<MockChatProvider>,
            owner: [u8; 32],
            body: &'a serde_json::Value,
        ) -> CompletionRequest<'a> {
            CompletionRequest {
                provider: Arc::clone(p) as Arc<dyn ChatCompletionProvider>,
                provider_name: "openai",
                api_key: "sk-caller",
                owner_id: owner,
                model: "gpt-4o",
                body,
            }
        }

        #[tokio::test]
        async fn a_paraphrase_with_the_same_coarse_key_is_a_semantic_hit() {
            let provider = Arc::new(MockChatProvider::ok(
                json!({"choices":[{"message":{"content":"A"}}]}),
                CompletionUsage {
                    prompt_tokens: 30,
                    completion_tokens: 6,
                    total_tokens: 36,
                },
            ));
            let emb = Arc::new(ConstEmbedder(AtomicUsize::new(0)));
            let st = state_semantic(MockCompletionStore::empty(), emb, 0.97);

            let first = body("how do I reset my password?", 256);
            let o1 = complete(&st, sreq(&provider, OWNER_A, &first))
                .await
                .unwrap();
            assert!(!o1.hit);
            assert_eq!(provider.call_count(), 1);

            let second = body("how can i reset the password", 256);
            let o2 = complete(&st, sreq(&provider, OWNER_A, &second))
                .await
                .unwrap();
            assert!(o2.hit, "a paraphrase must be a semantic hit");
            assert_eq!(o2.hit_kind, Some(HitKind::Semantic));
            assert!(o2.semantic_score.unwrap() > 0.99);
            assert_eq!(provider.call_count(), 1);
            assert_eq!(
                o2.response.body,
                json!({"choices":[{"message":{"content":"A"}}]})
            );

            let dump = st.metrics.encode();
            assert!(
                dump.contains(
                    "zerocache_completion_semantic_hits_total{provider=\"openai\",stream=\"false\"} 1"
                ),
                "{dump}"
            );
            assert!(
                dump.contains(
                    "zerocache_completion_prompt_tokens_saved_total{provider=\"openai\",stream=\"false\"} 30"
                ),
                "{dump}"
            );
        }

        #[tokio::test]
        async fn an_exact_hit_never_touches_the_embedder() {
            let provider = Arc::new(MockChatProvider::ok(
                json!({"x": 1}),
                CompletionUsage::default(),
            ));
            let emb = Arc::new(ConstEmbedder(AtomicUsize::new(0)));
            let calls = emb.clone();
            let st = state_semantic(MockCompletionStore::empty(), emb, 0.97);
            let b = body("identical", 256);
            complete(&st, sreq(&provider, OWNER_A, &b)).await.unwrap();
            let after_miss = calls.0.load(Ordering::SeqCst);
            complete(&st, sreq(&provider, OWNER_A, &b)).await.unwrap();
            assert_eq!(calls.0.load(Ordering::SeqCst), after_miss);
        }

        #[tokio::test]
        async fn a_different_coarse_key_is_not_a_semantic_hit() {
            let provider = Arc::new(MockChatProvider::ok(
                json!({"x": 1}),
                CompletionUsage::default(),
            ));
            let emb = Arc::new(ConstEmbedder(AtomicUsize::new(0)));
            let st = state_semantic(MockCompletionStore::empty(), emb, 0.97);
            complete(&st, sreq(&provider, OWNER_A, &body("q one", 256)))
                .await
                .unwrap();
            let o = complete(&st, sreq(&provider, OWNER_A, &body("q two", 512)))
                .await
                .unwrap();
            assert!(!o.hit);
            assert_eq!(provider.call_count(), 2);
        }

        #[tokio::test]
        async fn an_embed_failure_falls_back_to_the_provider() {
            let provider = Arc::new(MockChatProvider::ok(
                json!({"x": 1}),
                CompletionUsage::default(),
            ));
            let st = state_semantic(MockCompletionStore::empty(), Arc::new(FailEmbedder), 0.97);
            complete(&st, sreq(&provider, OWNER_A, &body("a", 256)))
                .await
                .unwrap();
            let o = complete(&st, sreq(&provider, OWNER_A, &body("b", 256)))
                .await
                .unwrap();
            assert!(!o.hit);
            assert_eq!(provider.call_count(), 2);
        }

        #[tokio::test]
        async fn below_threshold_is_not_a_hit() {
            let provider = Arc::new(MockChatProvider::ok(
                json!({"x": 1}),
                CompletionUsage::default(),
            ));
            let emb = Arc::new(ConstEmbedder(AtomicUsize::new(0)));
            let st = state_semantic(MockCompletionStore::empty(), emb, 1.0001);
            complete(&st, sreq(&provider, OWNER_A, &body("a", 256)))
                .await
                .unwrap();
            let o = complete(&st, sreq(&provider, OWNER_A, &body("b", 256)))
                .await
                .unwrap();
            assert!(!o.hit);
            assert_eq!(provider.call_count(), 2);
        }

        #[tokio::test]
        async fn delete_drops_the_semantic_vector_record_and_the_exact_entry() {
            let provider = Arc::new(MockChatProvider::ok(
                json!({"choices":[{"message":{"content":"A"}}]}),
                CompletionUsage::default(),
            ));
            let emb = Arc::new(ConstEmbedder(AtomicUsize::new(0)));
            let st = state_semantic(MockCompletionStore::empty(), emb, 0.97);
            let b = body("how do I reset my password?", 256);

            complete(&st, sreq(&provider, OWNER_A, &b)).await.unwrap();
            assert_eq!(
                st.semantic
                    .as_ref()
                    .unwrap()
                    .vector_store
                    .load_all()
                    .unwrap()
                    .len(),
                1,
                "the miss recorded a vector"
            );

            delete_completion(
                &st,
                CompletionDeleteRequest {
                    provider: Arc::clone(&provider) as Arc<dyn ChatCompletionProvider>,
                    provider_name: "openai",
                    owner_id: OWNER_A,
                    model: "gpt-4o",
                    body: &b,
                },
            )
            .await
            .unwrap();

            assert!(
                st.semantic
                    .as_ref()
                    .unwrap()
                    .vector_store
                    .load_all()
                    .unwrap()
                    .is_empty(),
                "delete dropped the vector record"
            );
            let o = complete(&st, sreq(&provider, OWNER_A, &b)).await.unwrap();
            assert!(!o.hit, "the exact entry was evicted too");
            assert_eq!(provider.call_count(), 2);
        }
    }
}
