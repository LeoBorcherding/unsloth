use super::{AgentTraceRecorder, Arc};

type ModelCatalogSource = Arc<std::sync::RwLock<mimir_provider::catalog::ModelProviderCatalog>>;

pub(super) fn model_catalog_source(session: &crate::session::SessionConfig) -> ModelCatalogSource {
    Arc::new(std::sync::RwLock::new(session.model_catalog.0.clone()))
}

pub(super) fn model_runtime_service(
    session: &crate::session::SessionConfig,
    catalog_source: ModelCatalogSource,
    memory: Arc<mimir_memory::JsonlSessionStore>,
    trace: Option<AgentTraceRecorder>,
) -> mimir_plugin::ModelRuntimeService {
    let descriptor_catalog = Arc::clone(&catalog_source);
    let inference_catalog = catalog_source;
    let workspace = session.cwd.clone();
    let workspace_id = workspace.display().to_string();
    let session_id = session.id.clone();
    mimir_plugin::ModelRuntimeService::dynamic(
        move || {
            descriptor_catalog
                .read()
                .expect("model catalog source poisoned")
                .models()
                .into_iter()
                .map(|entry| {
                    let capabilities = entry.model.capabilities;
                    mimir_plugin::ModelDescriptor {
                        id: entry.id,
                        name: entry.model.name,
                        context_window: entry.model.context_window,
                        max_output_tokens: entry.model.max_output_tokens,
                        capabilities: mimir_plugin::ModelCapabilities {
                            streaming: capabilities.streaming,
                            tool_use: capabilities.tool_use,
                            vision: capabilities.vision,
                            thinking: capabilities.thinking,
                            system_prompt: capabilities.system_prompt,
                            caching: capabilities.caching,
                        },
                    }
                })
                .collect()
        },
        move |request, context| {
            let catalog = inference_catalog
                .read()
                .expect("model catalog source poisoned")
                .clone();
            let trace = trace.clone();
            let workspace = workspace.clone();
            let workspace_id = workspace_id.clone();
            let session_id = session_id.clone();
            let memory = Arc::clone(&memory);
            async move {
                let qualified_model = request.model.clone();
                let mut request = crate::agent::guest_interception_codec::apply_model_request(
                    mimir_provider::CompletionRequest::new(&qualified_model),
                    request,
                )
                .map_err(model_runtime_failure)?;
                request.model.clone_from(&qualified_model);
                if let Some(trace) = trace {
                    trace.record_plugin_model_request(
                        &context.plugin_id,
                        &context.activation_id,
                        &context.operation_id,
                        &request,
                    );
                }
                let conversation_revision = current_revision(&memory, &session_id).await;
                let inference = catalog
                    .infer(
                        &qualified_model,
                        request,
                        mimir_provider::catalog::InvocationContext {
                            workspace,
                            workspace_id,
                            session_id: Some(session_id),
                            conversation_revision,
                            operation_id: context.operation_id,
                            deadline: context.deadline,
                            cancellation: context.cancellation,
                        },
                    )
                    .await
                    .map_err(model_runtime_provider_error)?;
                Ok(catalog_model_event_stream(inference))
            }
        },
    )
}

async fn current_revision(
    memory: &mimir_memory::JsonlSessionStore,
    session_id: &str,
) -> Option<u64> {
    let target = memory.active_leaf_target(session_id).await.ok()?;
    memory
        .project_session(session_id, target)
        .await
        .ok()
        .map(|projection| projection.generation)
}

fn catalog_model_event_stream(
    inference: mimir_provider::CompletionStream,
) -> mimir_plugin::ModelEventStream {
    // One retained owner drives and settles transport; no detached pump can
    // survive an inference resource's cancellation or activation recovery.
    let inference = Arc::new(tokio::sync::Mutex::new(Some(inference)));
    let cleanup = Arc::clone(&inference);
    mimir_plugin::ModelEventStream::new(move || {
        let inference = Arc::clone(&inference);
        async move {
            let mut slot = inference.lock().await;
            let stream = slot.as_mut()?;
            if let Some(event) = stream.recv().await {
                return Some(
                    crate::agent::guest_interception_codec::stream_event_to_wit(&event)
                        .unwrap_or_else(|_| {
                            mimir_plugin::agent_types::ModelStreamEvent::Error(
                                model_runtime_failure("provider stream conversion failed"),
                            )
                        }),
                );
            }
            let outcome = stream.finish().await;
            slot.take();
            Some(model_completion_event(outcome))
        }
    })
    .with_cleanup(move || async move {
        let mut slot = cleanup.lock().await;
        if let Some(stream) = slot.as_mut() {
            stream.cancel();
            stream.finish().await;
        }
        slot.take();
    })
}

fn model_completion_event(
    outcome: mimir_provider::CompletionOutcome,
) -> mimir_plugin::agent_types::ModelStreamEvent {
    match outcome.terminal {
        mimir_provider::CompletionTerminal::End(reason) => {
            crate::agent::guest_interception_codec::stream_event_to_wit(
                &mimir_types::StreamEvent::MessageDelta {
                    stop_reason: Some(reason),
                    usage: outcome.usage,
                },
            )
            .unwrap_or_else(|_| {
                mimir_plugin::agent_types::ModelStreamEvent::Error(model_runtime_failure(
                    "provider completion conversion failed",
                ))
            })
        }
        mimir_provider::CompletionTerminal::Cancelled => {
            mimir_plugin::agent_types::ModelStreamEvent::Error(model_runtime_failure(
                "provider request was cancelled",
            ))
        }
        mimir_provider::CompletionTerminal::Deadline => {
            mimir_plugin::agent_types::ModelStreamEvent::Error(model_runtime_failure(
                "provider request deadline expired",
            ))
        }
        mimir_provider::CompletionTerminal::Failed(failure) => {
            mimir_plugin::agent_types::ModelStreamEvent::Error(model_runtime_classified_failure(
                &failure,
            ))
        }
    }
}

pub(super) fn model_runtime_failure(
    message: impl Into<String>,
) -> mimir_plugin::agent_types::ProviderFailure {
    mimir_plugin::agent_types::ProviderFailure {
        kind: mimir_plugin::agent_types::ProviderFailureKind::Fatal,
        message: message.into(),
        retry_after_ms: None,
    }
}

pub(super) fn model_runtime_provider_error(
    error: mimir_types::MimirError,
) -> mimir_plugin::agent_types::ProviderFailure {
    if error.is_context_limit() {
        return mimir_plugin::agent_types::ProviderFailure {
            kind: mimir_plugin::agent_types::ProviderFailureKind::ContextOverflow,
            message: "model context window exceeded".to_string(),
            retry_after_ms: None,
        };
    }
    if error.is_retryable() {
        return mimir_plugin::agent_types::ProviderFailure {
            kind: mimir_plugin::agent_types::ProviderFailureKind::Retryable,
            message: "provider request temporarily failed".to_string(),
            retry_after_ms: error
                .retry_after()
                .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)),
        };
    }

    match error {
        mimir_types::MimirError::ProviderStream { failure } => {
            model_runtime_classified_failure(&failure)
        }
        mimir_types::MimirError::Auth(_) => model_runtime_failure("provider authentication failed"),
        mimir_types::MimirError::Cancelled => {
            model_runtime_failure("provider request was cancelled")
        }
        _ => model_runtime_failure("provider request failed"),
    }
}

pub(super) fn model_runtime_classified_failure(
    failure: &mimir_types::ProviderFailure,
) -> mimir_plugin::agent_types::ProviderFailure {
    let (kind, message) = if failure.is_retryable() {
        (
            mimir_plugin::agent_types::ProviderFailureKind::Retryable,
            "provider stream temporarily failed",
        )
    } else if failure.is_context_overflow() {
        (
            mimir_plugin::agent_types::ProviderFailureKind::ContextOverflow,
            "model context window exceeded",
        )
    } else {
        (
            mimir_plugin::agent_types::ProviderFailureKind::Fatal,
            "provider stream failed",
        )
    };
    mimir_plugin::agent_types::ProviderFailure {
        kind,
        message: message.to_string(),
        retry_after_ms: failure
            .retry_after()
            .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)),
    }
}

struct GuestCatalogFactory {
    models: std::sync::RwLock<Vec<mimir_provider::catalog::ModelDescriptor>>,
    provider: mimir_plugin::GuestProvider,
}

#[async_trait::async_trait]
impl mimir_provider::catalog::ProviderFactory for GuestCatalogFactory {
    async fn discover(&self) -> mimir_types::Result<Vec<mimir_provider::catalog::ModelDescriptor>> {
        Ok(self
            .models
            .read()
            .expect("guest model metadata lock poisoned")
            .clone())
    }

    async fn start(
        &self,
        request: mimir_provider::CompletionRequest,
        context: mimir_provider::catalog::InvocationContext,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let request = crate::agent::guest_interception_codec::model_request_to_wit(&request)
            .map_err(mimir_types::MimirError::Provider)?;
        let cancellation = context.cancellation.clone();
        let execution = self
            .provider
            .infer(
                request,
                mimir_plugin::ProviderCallContext {
                    workspace_id: context.workspace_id,
                    session_id: context.session_id,
                    conversation_revision: context.conversation_revision,
                    operation_id: context.operation_id,
                    deadline: context.deadline,
                    cancellation: context.cancellation,
                },
            )
            .await
            .map_err(mimir_types::MimirError::Provider)?;
        let (events, receiver) = tokio::sync::mpsc::channel(64);
        let (stream, completion) =
            mimir_provider::CompletionStream::pending(receiver, cancellation);
        tokio::spawn(async move {
            let mut source = execution.events;
            while let Some(event) = source.recv().await {
                let event =
                    match crate::agent::guest_interception_codec::stream_event_from_wit(event) {
                        Ok(event) => event,
                        Err(error) => {
                            completion.finish(mimir_provider::CompletionOutcome {
                                terminal: mimir_provider::CompletionTerminal::Failed(
                                    mimir_types::ProviderFailure::fatal(error, None),
                                ),
                                usage: None,
                            });
                            return;
                        }
                    };
                if events.send(event).await.is_err() {
                    return;
                }
            }
            let Ok(outcome) = execution.outcome.await else {
                completion.finish(mimir_provider::CompletionOutcome {
                    terminal: mimir_provider::CompletionTerminal::Failed(
                        mimir_types::ProviderFailure::fatal(
                            "guest provider dropped its outcome",
                            None,
                        ),
                    ),
                    usage: None,
                });
                return;
            };
            let usage = outcome
                .usage
                .map(crate::agent::guest_interception_codec::usage_from_wit)
                .transpose();
            let terminal = match outcome.terminal {
                mimir_plugin::ModelTerminal::End(reason) => {
                    mimir_provider::CompletionTerminal::End(
                        crate::agent::guest_interception_codec::stop_reason_from_wit(reason),
                    )
                }
                mimir_plugin::ModelTerminal::Cancelled => {
                    mimir_provider::CompletionTerminal::Cancelled
                }
                mimir_plugin::ModelTerminal::Deadline => {
                    mimir_provider::CompletionTerminal::Deadline
                }
                mimir_plugin::ModelTerminal::Failed(failure) => {
                    match crate::agent::guest_interception_codec::stream_event_from_wit(
                        mimir_plugin::agent_types::ModelStreamEvent::Error(failure),
                    ) {
                        Ok(mimir_types::StreamEvent::Error { failure }) => {
                            mimir_provider::CompletionTerminal::Failed(failure)
                        }
                        Ok(_) => unreachable!(),
                        Err(error) => mimir_provider::CompletionTerminal::Failed(
                            mimir_types::ProviderFailure::fatal(error, None),
                        ),
                    }
                }
            };
            completion.finish(match usage {
                Ok(usage) => mimir_provider::CompletionOutcome { terminal, usage },
                Err(error) => mimir_provider::CompletionOutcome {
                    terminal: mimir_provider::CompletionTerminal::Failed(
                        mimir_types::ProviderFailure::fatal(error, None),
                    ),
                    usage: None,
                },
            });
        });
        Ok(stream)
    }
}
#[derive(Clone)]
struct NativeCatalogFactory {
    provider: mimir_provider::registry::ProviderSpec,
}

#[async_trait::async_trait]
impl mimir_provider::catalog::ProviderFactory for NativeCatalogFactory {
    fn preserves_execution_of(
        &self,
        previous: &dyn mimir_provider::catalog::ProviderFactory,
    ) -> bool {
        let Some(previous) = (previous as &dyn std::any::Any).downcast_ref::<Self>() else {
            return false;
        };
        let mut spec = previous.provider.clone();
        spec.name.clone_from(&self.provider.name);
        for (old, new) in Arc::make_mut(&mut spec.models)
            .iter_mut()
            .zip(self.provider.models.iter())
        {
            old.name.clone_from(&new.name);
        }
        spec == self.provider
    }

    fn display_name(&self) -> Option<&str> {
        Some(&self.provider.name)
    }

    async fn discover(&self) -> mimir_types::Result<Vec<mimir_provider::catalog::ModelDescriptor>> {
        Ok(self
            .provider
            .models
            .iter()
            .map(|model| {
                native_model_descriptor(
                    model,
                    self.provider.effective_cache_hints(
                        model.api_format.unwrap_or(self.provider.api_format),
                    ),
                )
            })
            .collect())
    }

    async fn start(
        &self,
        request: mimir_provider::CompletionRequest,
        context: mimir_provider::catalog::InvocationContext,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let spec = &self.provider;
        let registry = mimir_provider::registry::ProviderRegistry::with_configured([spec.clone()]);
        let qualified_local_model = format!("{}/{}", spec.id, request.model);
        let resolved = registry.resolve_model(
            &spec.id,
            &qualified_local_model,
            &mimir_provider::registry::AuthStore::environment(),
        )?;
        let descriptor = native_model_descriptor(&resolved.model, resolved.cache_hints);
        let provider = Arc::from(mimir_provider::registry::ProviderRegistry::build_provider(
            &resolved,
        ));
        mimir_provider::catalog::NativeProviderFactory::from_models(vec![(descriptor, provider)])
            .start(request, context)
            .await
    }
}

fn native_model_descriptor(
    model: &mimir_provider::registry::ModelSpec,
    cache_hints: mimir_provider::ProviderCacheHintPolicy,
) -> mimir_provider::catalog::ModelDescriptor {
    mimir_provider::catalog::ModelDescriptor {
        id: model.id.clone(),
        name: model.name.clone(),
        context_window: model.context_window,
        max_output_tokens: model.max_output_tokens,
        capabilities: model.capabilities,
        thinking_level_map: model.thinking_level_map.clone(),
        thinking_toggle: model.thinking_toggle,
        cache_hints,
    }
}

pub(super) fn provider_catalog_service(
    catalog: mimir_provider::catalog::ModelProviderCatalog,
) -> mimir_plugin::ProviderCatalogService {
    let native_catalog = catalog.clone();
    mimir_plugin::ProviderCatalogService::with_native(
        move |plugin_id, activation_id, provider_id, models, provider| {
            let catalog = catalog.clone();
            async move {
                let models = models.into_iter().map(provider_model_from_wit).collect();
                let factory = Arc::new(GuestCatalogFactory {
                    models: std::sync::RwLock::new(models),
                    provider,
                });
                let registration = catalog
                    .register(
                        format!("{plugin_id}:{activation_id}"),
                        provider_id,
                        factory.clone(),
                    )
                    .await
                    .map_err(|error| error.to_string())?;
                let generation = registration.generation();
                let registration = Arc::new(tokio::sync::Mutex::new(Some(registration)));
                let replacement = Arc::clone(&registration);
                Ok(mimir_plugin::ProviderContributionRegistration::new(
                    generation,
                    move |next| {
                        let factory = Arc::clone(&factory);
                        let registration = Arc::clone(&replacement);
                        async move {
                            let models: Vec<_> =
                                next.into_iter().map(provider_model_from_wit).collect();
                            let registration = registration.lock().await;
                            let registration = registration
                                .as_ref()
                                .ok_or_else(|| "provider registration is closed".to_string())?;
                            // Keep discovery's source and publication coherent without
                            // changing the callback's executable Arc or awaiting while
                            // holding the metadata lock. Validation failure changes neither.
                            let mut source = factory
                                .models
                                .write()
                                .expect("guest model metadata lock poisoned");
                            registration
                                .replace_models(models.clone())
                                .map_err(|error| error.to_string())?;
                            *source = models;
                            Ok(())
                        }
                    },
                    move || async move {
                        if let Some(registration) = registration.lock().await.take() {
                            registration
                                .retire()
                                .await
                                .map_err(|error| error.to_string())?;
                        }
                        Ok(())
                    },
                ))
            }
        },
        move |plugin_id, activation_id, provider_id, provider| {
            let catalog = native_catalog.clone();
            async move {
                register_native_provider(
                    catalog,
                    format!("{plugin_id}:{activation_id}"),
                    provider_id,
                    provider,
                )
                .await
            }
        },
    )
}
async fn register_native_provider(
    catalog: mimir_provider::catalog::ModelProviderCatalog,
    owner: String,
    provider_id: String,
    provider: mimir_plugin::provider_catalog::NativeProvider,
) -> Result<mimir_plugin::ProviderContributionRegistration, String> {
    let provider = native_provider_from_wit(provider_id.clone(), provider)?;
    let registration = catalog
        .register(
            owner,
            provider_id.clone(),
            Arc::new(NativeCatalogFactory { provider }),
        )
        .await
        .map_err(|error| error.to_string())?;
    let generation = registration.generation();
    let registration = Arc::new(tokio::sync::Mutex::new(Some(registration)));
    let replacement = Arc::clone(&registration);
    Ok(mimir_plugin::ProviderContributionRegistration::new_native(
        generation,
        move |next| {
            let next_provider = native_provider_from_wit(provider_id.clone(), next);
            let registration = Arc::clone(&replacement);
            async move {
                let next_provider = next_provider?;
                registration
                    .lock()
                    .await
                    .as_ref()
                    .ok_or_else(|| "provider registration is closed".to_string())?
                    .replace_factory(Arc::new(NativeCatalogFactory {
                        provider: next_provider,
                    }))
                    .await
                    .map(|_| ())
                    .map_err(|error| error.to_string())
            }
        },
        move || async move {
            if let Some(registration) = registration.lock().await.take() {
                registration
                    .retire()
                    .await
                    .map_err(|error| error.to_string())?;
            }
            Ok(())
        },
    ))
}

fn native_provider_from_wit(
    provider_id: String,
    provider: mimir_plugin::provider_catalog::NativeProvider,
) -> Result<mimir_provider::registry::ProviderSpec, String> {
    use mimir_provider::registry::{ApiFormat, AuthRequirement, CredentialKind, HeaderSpec};
    let api_format = match provider.api_format {
        mimir_plugin::provider_catalog::NativeApiFormat::AnthropicMessages => {
            ApiFormat::AnthropicMessages
        }
        mimir_plugin::provider_catalog::NativeApiFormat::OpenaiChatCompletions => {
            ApiFormat::OpenAiChatCompletions
        }
        mimir_plugin::provider_catalog::NativeApiFormat::OpenaiResponses => {
            ApiFormat::OpenAiResponses
        }
        mimir_plugin::provider_catalog::NativeApiFormat::GoogleGenerativeAi => {
            ApiFormat::GoogleGenerativeAi
        }
    };
    let base_url = provider.base_url.trim();
    if base_url.is_empty() {
        return Err("native provider base URL must not be empty".into());
    }
    let base_url = if api_format == ApiFormat::OpenAiChatCompletions {
        mimir_provider::registry::normalize_openai_chat_base_url(base_url)
            .map_err(|error| error.to_string())?
    } else {
        base_url.trim_end_matches('/').to_string()
    };
    let env_keys = provider.api_key_env.into_iter().collect::<Vec<_>>();
    Ok(mimir_provider::registry::ProviderSpec {
        id: provider_id.clone(),
        name: if provider.name.trim().is_empty() {
            provider_id
        } else {
            provider.name
        },
        base_url,
        api_format,
        credential_kind: CredentialKind::ApiKey,
        auth: if env_keys.is_empty() {
            AuthRequirement::None
        } else {
            AuthRequirement::Required
        },
        env_keys,
        headers: provider
            .headers
            .into_iter()
            .map(|header| HeaderSpec {
                name: header.name,
                value: header.value,
            })
            .collect(),
        cache_hints: provider.cache_hints.map_or_else(
            || api_format.default_cache_hint_policy(),
            cache_hint_policy_from_wit,
        ),
        cache_hints_configured: provider.cache_hints.is_some(),
        default_model: provider
            .models
            .first()
            .map_or_else(String::new, |model| model.descriptor.id.clone()),
        models: provider
            .models
            .into_iter()
            .map(native_model_from_wit)
            .collect::<Result<Vec<_>, _>>()?
            .into(),
    })
}

fn cache_hint_policy_from_wit(
    hints: mimir_plugin::provider_catalog::NativeCacheHints,
) -> mimir_provider::ProviderCacheHintPolicy {
    let enabled = hints.enabled;
    mimir_provider::ProviderCacheHintPolicy {
        enabled,
        prompt_cache_key: enabled && hints.prompt_cache_key,
        session_id: enabled && hints.session_id,
        system_cache_control: enabled && hints.system_cache_control,
        local_cache_prompt: enabled && hints.local_cache_prompt,
        prompt_cache_breakpoint: enabled && hints.prompt_cache_breakpoint,
    }
}

fn native_model_from_wit(
    model: mimir_plugin::provider_catalog::NativeModel,
) -> Result<mimir_provider::registry::ModelSpec, String> {
    use mimir_provider::registry::{
        HeaderSpec, ReasoningEffort, ThinkingLevelMap, ThinkingLevelValue,
    };
    let descriptor = model.descriptor;
    let mut levels = [None, None, None, None, None, None, None];
    let has_levels = !model.thinking_levels.is_empty();
    for level in model.thinking_levels {
        let index = match level.effort {
            mimir_plugin::provider_catalog::ReasoningEffort::Off => 0,
            mimir_plugin::provider_catalog::ReasoningEffort::Minimal => 1,
            mimir_plugin::provider_catalog::ReasoningEffort::Low => 2,
            mimir_plugin::provider_catalog::ReasoningEffort::Medium => 3,
            mimir_plugin::provider_catalog::ReasoningEffort::High => 4,
            mimir_plugin::provider_catalog::ReasoningEffort::XHigh => 5,
            mimir_plugin::provider_catalog::ReasoningEffort::Max => 6,
        };
        levels[index] = level.value.map(ThinkingLevelValue::label);
    }
    let body_params = crate::agent::guest_interception_codec::json_from_wit(model.body_params)?;
    let serde_json::Value::Object(body_params) = body_params else {
        return Err("native model body parameters must be a JSON object".into());
    };
    Ok(mimir_provider::registry::ModelSpec {
        preserve_thinking_default: None,
        id: descriptor.id,
        name: descriptor.name,
        api_model_id: model.api_model_id,
        catalog_model_id: None,
        api_format: None,
        context_window: descriptor.context_window,
        max_output_tokens: descriptor.max_output_tokens,
        input_modalities: None,
        capabilities: mimir_provider::ProviderCapabilities {
            streaming: descriptor.capabilities.streaming,
            tool_use: descriptor.capabilities.tool_use,
            vision: descriptor.capabilities.vision,
            thinking: descriptor.capabilities.thinking,
            system_prompt: descriptor.capabilities.system_prompt,
            caching: descriptor.capabilities.caching,
        },
        thinking_level_map: has_levels.then(|| {
            ThinkingLevelMap::new(
                levels[ReasoningEffort::Off as usize].clone(),
                levels[ReasoningEffort::Minimal as usize].clone(),
                levels[ReasoningEffort::Low as usize].clone(),
                levels[ReasoningEffort::Medium as usize].clone(),
                levels[ReasoningEffort::High as usize].clone(),
                levels[ReasoningEffort::XHigh as usize].clone(),
                levels[ReasoningEffort::Max as usize].clone(),
            )
        }),
        thinking_toggle: model.thinking_toggle,
        headers: model
            .headers
            .into_iter()
            .map(|header| HeaderSpec {
                name: header.name,
                value: header.value,
            })
            .collect(),
        body_params,
    })
}

fn provider_model_from_wit(
    model: mimir_plugin::provider_catalog::Model,
) -> mimir_provider::catalog::ModelDescriptor {
    mimir_provider::catalog::ModelDescriptor {
        id: model.id,
        name: model.name,
        context_window: model.context_window,
        max_output_tokens: model.max_output_tokens,
        capabilities: mimir_provider::ProviderCapabilities {
            streaming: model.capabilities.streaming,
            tool_use: model.capabilities.tool_use,
            vision: model.capabilities.vision,
            thinking: model.capabilities.thinking,
            system_prompt: model.capabilities.system_prompt,
            caching: model.capabilities.caching,
        },
        thinking_level_map: None,
        thinking_toggle: false,
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
    }
}

#[cfg(test)]
mod model_runtime_adapter_tests {
    use super::{NativeCatalogFactory, model_runtime_provider_error, native_provider_from_wit};
    use mimir_plugin::{agent_types::ProviderFailureKind, provider_catalog as wit};
    use mimir_provider::catalog::ProviderFactory;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn invocation_context() -> mimir_provider::catalog::InvocationContext {
        mimir_provider::catalog::InvocationContext {
            workspace: std::path::PathBuf::from("/workspace"),
            workspace_id: "workspace".into(),
            session_id: None,
            conversation_revision: None,
            operation_id: "operation".into(),
            deadline: None,
            cancellation: tokio_util::sync::CancellationToken::new(),
        }
    }

    /// Captures `count` JSON request bodies. Connections are served concurrently
    /// so stray local probes (unused or `HEAD /` connections) cannot block them.
    async fn capture_json_requests(
        listener: tokio::net::TcpListener,
        count: usize,
    ) -> Vec<serde_json::Value> {
        let (sender, mut received) = tokio::sync::mpsc::unbounded_channel();
        let acceptor = tokio::spawn(async move {
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                let sender = sender.clone();
                tokio::spawn(async move {
                    if let Some(body) = read_json_request(socket).await {
                        let _ = sender.send(body);
                    }
                });
            }
        });
        let mut requests = Vec::new();
        while requests.len() < count {
            requests.push(received.recv().await.unwrap());
        }
        acceptor.abort();
        requests
    }

    async fn read_json_request(mut socket: tokio::net::TcpStream) -> Option<serde_json::Value> {
        let mut bytes = Vec::new();
        let body_start = loop {
            let mut chunk = [0; 1024];
            let read = socket.read(&mut chunk).await.ok()?;
            if read == 0 {
                return None;
            }
            bytes.extend_from_slice(&chunk[..read]);
            if let Some(index) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                break index + 4;
            }
        };
        let headers = String::from_utf8_lossy(&bytes[..body_start]).into_owned();
        if headers.starts_with("HEAD ") {
            // Local HTTP probes are not provider requests.
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                .await;
            return None;
        }
        let content_length = headers.lines().find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(str::trim)
                .and_then(|value| value.parse::<usize>().ok())
        })?;
        while bytes.len() - body_start < content_length {
            let mut chunk = [0; 1024];
            let read = socket.read(&mut chunk).await.ok()?;
            if read == 0 {
                return None;
            }
            bytes.extend_from_slice(&chunk[..read]);
        }
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: 14\r\nconnection: close\r\n\r\ndata: [DONE]\n\n",
            )
            .await
            .ok()?;
        serde_json::from_slice(&bytes[body_start..body_start + content_length]).ok()
    }

    #[test]
    fn startup_failures_use_body_aware_provider_classification_without_leaking_bodies() {
        let context = model_runtime_provider_error(mimir_types::MimirError::ProviderStatus {
            status: 400,
            message: "maximum context length exceeded: secret request body".to_string(),
        });
        assert!(matches!(context.kind, ProviderFailureKind::ContextOverflow));
        assert_eq!(context.message, "model context window exceeded");

        let quota = model_runtime_provider_error(mimir_types::MimirError::ProviderStatus {
            status: 429,
            message: "insufficient_quota: secret provider body".to_string(),
        });
        assert!(matches!(quota.kind, ProviderFailureKind::Fatal));
        assert_eq!(quota.message, "provider request failed");
    }

    fn native_provider(
        api_format: wit::NativeApiFormat,
        cache_hints: Option<wit::NativeCacheHints>,
    ) -> wit::NativeProvider {
        wit::NativeProvider {
            name: "Acme".into(),
            api_format,
            base_url: "https://example.invalid/v1".into(),
            api_key_env: None,
            headers: Vec::new(),
            cache_hints,
            models: Vec::new(),
        }
    }

    #[test]
    fn native_provider_cache_hints_support_defaults_override_and_disable() {
        let defaults = native_provider_from_wit(
            "acme".into(),
            native_provider(wit::NativeApiFormat::OpenaiResponses, None),
        )
        .unwrap();
        assert_eq!(
            defaults.cache_hints,
            mimir_provider::ProviderCacheHintPolicy::openai_responses()
        );
        assert!(!defaults.cache_hints_configured);

        let override_hints = wit::NativeCacheHints {
            enabled: true,
            prompt_cache_key: false,
            session_id: false,
            system_cache_control: true,
            local_cache_prompt: true,
            prompt_cache_breakpoint: true,
        };
        let overridden = native_provider_from_wit(
            "acme".into(),
            native_provider(
                wit::NativeApiFormat::OpenaiChatCompletions,
                Some(override_hints),
            ),
        )
        .unwrap();
        assert_eq!(
            overridden.cache_hints,
            mimir_provider::ProviderCacheHintPolicy {
                enabled: true,
                prompt_cache_key: false,
                session_id: false,
                system_cache_control: true,
                local_cache_prompt: true,
                prompt_cache_breakpoint: true,
            }
        );
        assert!(overridden.cache_hints_configured);

        let disabled = native_provider_from_wit(
            "acme".into(),
            native_provider(
                wit::NativeApiFormat::OpenaiResponses,
                Some(wit::NativeCacheHints {
                    enabled: false,
                    ..override_hints
                }),
            ),
        )
        .unwrap();
        assert_eq!(
            disabled.cache_hints,
            mimir_provider::ProviderCacheHintPolicy::disabled()
        );
        assert!(disabled.cache_hints_configured);
    }

    #[test]
    fn native_provider_rejects_blank_urls_for_every_format() {
        let formats = [
            wit::NativeApiFormat::AnthropicMessages,
            wit::NativeApiFormat::OpenaiChatCompletions,
            wit::NativeApiFormat::OpenaiResponses,
            wit::NativeApiFormat::GoogleGenerativeAi,
        ];
        for api_format in formats {
            let error = native_provider_from_wit(
                "acme".into(),
                wit::NativeProvider {
                    name: "Acme".into(),
                    api_format,
                    base_url: "  ".into(),
                    api_key_env: None,
                    headers: Vec::new(),
                    cache_hints: None,
                    models: Vec::new(),
                },
            )
            .unwrap_err();
            assert!(error.contains("base URL"));
        }
    }

    #[tokio::test]
    async fn connection_rename_preserves_tool_continuation_until_transport_changes() {
        let mut spec = native_provider_from_wit(
            "acme".into(),
            native_provider(wit::NativeApiFormat::OpenaiChatCompletions, None),
        )
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        spec.base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = tokio::spawn(capture_json_requests(listener, 1));
        std::sync::Arc::make_mut(&mut spec.models)
            .push(mimir_provider::registry::ModelSpec::new("m"));
        let catalog = mimir_provider::catalog::ModelProviderCatalog::new();
        let factory = |spec| std::sync::Arc::new(NativeCatalogFactory { provider: spec });
        let registration = catalog
            .register("studio", "acme", factory(spec.clone()))
            .await
            .unwrap();
        let pin = catalog.pin_model("acme/m").unwrap();
        spec.name = "Renamed".into();
        std::sync::Arc::make_mut(&mut spec.models)[0].name = Some("New label".into());
        registration
            .replace_factory(factory(spec.clone()))
            .await
            .unwrap();
        assert_eq!(
            catalog.model("acme/m").unwrap().provider_display_name,
            "Renamed"
        );
        let stream = pin
            .infer(
                mimir_provider::CompletionRequest::new("m"),
                invocation_context(),
            )
            .await
            .unwrap();
        let requests = tokio::time::timeout(std::time::Duration::from_secs(10), server)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(requests[0]["model"], "m");
        drop(stream);

        spec.base_url = "https://changed.invalid/v1".into();
        registration.replace_factory(factory(spec)).await.unwrap();
        assert!(pin.validate().is_err());
        registration.retire().await.unwrap();
    }

    #[tokio::test]
    async fn native_factory_preserves_slash_local_ids_and_sends_each_api_alias() {
        use mimir_provider::registry::{
            ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderSpec,
        };

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = tokio::spawn(capture_json_requests(listener, 2));
        let mut slash = ModelSpec::new("acme/foo");
        slash.api_model_id = Some("vendor-one".into());
        slash
            .body_params
            .insert("route".into(), serde_json::json!("one"));
        let mut plain = ModelSpec::new("plain");
        plain.api_model_id = Some("vendor-two".into());
        plain
            .body_params
            .insert("route".into(), serde_json::json!("two"));
        let factory = NativeCatalogFactory {
            provider: ProviderSpec {
                id: "acme".into(),
                name: "Acme".into(),
                base_url,
                api_format: ApiFormat::OpenAiChatCompletions,
                credential_kind: CredentialKind::ApiKey,
                auth: AuthRequirement::None,
                env_keys: Vec::new(),
                headers: Vec::new(),
                cache_hints: ApiFormat::OpenAiChatCompletions.default_cache_hint_policy(),
                cache_hints_configured: false,
                default_model: "acme/foo".into(),
                models: vec![slash, plain].into(),
            },
        };

        // Streams send from spawned tasks; keep them alive until both arrive.
        let _slash = factory
            .start(
                mimir_provider::CompletionRequest::new("acme/foo"),
                invocation_context(),
            )
            .await
            .unwrap();
        let _plain = factory
            .start(
                mimir_provider::CompletionRequest::new("plain"),
                invocation_context(),
            )
            .await
            .unwrap();
        let requests = tokio::time::timeout(std::time::Duration::from_secs(10), server)
            .await
            .expect("both provider requests arrive")
            .unwrap();
        let mut sent = requests
            .iter()
            .map(|request| (request["model"].clone(), request["route"].clone()))
            .collect::<Vec<_>>();
        sent.sort_by_key(|(model, _)| model.to_string());
        assert_eq!(
            sent,
            [
                (serde_json::json!("vendor-one"), serde_json::json!("one")),
                (serde_json::json!("vendor-two"), serde_json::json!("two")),
            ]
        );
    }
}
