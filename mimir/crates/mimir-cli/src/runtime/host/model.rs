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
    mut inference: mimir_provider::catalog::CatalogInference,
) -> mimir_plugin::ModelEventStream {
    let (sender, receiver) = tokio::sync::mpsc::channel(64);
    tokio::spawn(async move {
        while let Some(event) = inference.events.recv().await {
            let event = crate::agent::guest_interception_codec::stream_event_to_wit(&event)
                .map_or_else(
                    |_| {
                        mimir_plugin::agent_types::ModelStreamEvent::Error(model_runtime_failure(
                            "provider stream conversion failed",
                        ))
                    },
                    sanitize_model_runtime_event,
                );
            if sender.send(event).await.is_err() {
                return;
            }
        }
        let terminal = (&mut inference.outcome).await;
        let failure = match terminal {
            Ok(Ok(mimir_provider::catalog::ProviderTerminal::End(_))) => None,
            Ok(Ok(mimir_provider::catalog::ProviderTerminal::Cancelled)) => {
                Some(model_runtime_failure("provider request was cancelled"))
            }
            Ok(Ok(mimir_provider::catalog::ProviderTerminal::Deadline)) => {
                Some(model_runtime_failure("provider request deadline expired"))
            }
            Ok(Ok(mimir_provider::catalog::ProviderTerminal::Failed(failure))) => {
                Some(model_runtime_classified_failure(&failure))
            }
            Ok(Err(error)) => Some(model_runtime_provider_error(error)),
            Err(_) => Some(model_runtime_failure(
                "provider ended without a terminal outcome",
            )),
        };
        if let Some(failure) = failure {
            let _ = sender
                .send(mimir_plugin::agent_types::ModelStreamEvent::Error(failure))
                .await;
        }
    });
    let receiver = Arc::new(tokio::sync::Mutex::new(receiver));
    mimir_plugin::ModelEventStream::new(move || {
        let receiver = Arc::clone(&receiver);
        async move { receiver.lock().await.recv().await }
    })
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

pub(super) fn sanitize_model_runtime_event(
    event: mimir_plugin::agent_types::ModelStreamEvent,
) -> mimir_plugin::agent_types::ModelStreamEvent {
    match event {
        mimir_plugin::agent_types::ModelStreamEvent::Error(mut failure) => {
            failure.message = match failure.kind {
                mimir_plugin::agent_types::ProviderFailureKind::Retryable => {
                    "provider stream temporarily failed"
                }
                mimir_plugin::agent_types::ProviderFailureKind::ContextOverflow => {
                    "model context window exceeded"
                }
                mimir_plugin::agent_types::ProviderFailureKind::Fatal => "provider stream failed",
            }
            .to_string();
            mimir_plugin::agent_types::ModelStreamEvent::Error(failure)
        }
        event => event,
    }
}

#[derive(Clone)]
struct GuestCatalogFactory {
    models: Arc<std::sync::RwLock<Vec<mimir_provider::catalog::ModelDescriptor>>>,
    provider: mimir_plugin::GuestProvider,
}

#[async_trait::async_trait]
impl mimir_provider::catalog::ProviderFactory for GuestCatalogFactory {
    async fn discover(&self) -> mimir_types::Result<Vec<mimir_provider::catalog::ModelDescriptor>> {
        Ok(self
            .models
            .read()
            .expect("guest model catalog poisoned")
            .clone())
    }

    async fn start(
        &self,
        request: mimir_provider::CompletionRequest,
        context: mimir_provider::catalog::InvocationContext,
    ) -> mimir_types::Result<mimir_provider::catalog::ProviderExecution> {
        let request = crate::agent::guest_interception_codec::model_request_to_wit(&request)
            .map_err(mimir_types::MimirError::Provider)?;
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
        let (finished, outcome) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let mut source = execution.events;
            while let Some(event) = source.recv().await {
                let event =
                    match crate::agent::guest_interception_codec::stream_event_from_wit(event) {
                        Ok(event) => event,
                        Err(error) => {
                            let _ = finished.send(Err(mimir_types::MimirError::Provider(error)));
                            return;
                        }
                    };
                if events.send(event).await.is_err() {
                    return;
                }
            }
            let terminal = execution
                .outcome
                .await
                .map_err(|_| {
                    mimir_types::MimirError::Provider("guest provider dropped its outcome".into())
                })
                .and_then(|outcome| match outcome.terminal {
                    mimir_plugin::ModelTerminal::End(reason) => {
                        Ok(mimir_provider::catalog::ProviderTerminal::End(
                            crate::agent::guest_interception_codec::stop_reason_from_wit(reason),
                        ))
                    }
                    mimir_plugin::ModelTerminal::Cancelled => {
                        Ok(mimir_provider::catalog::ProviderTerminal::Cancelled)
                    }
                    mimir_plugin::ModelTerminal::Deadline => {
                        Ok(mimir_provider::catalog::ProviderTerminal::Deadline)
                    }
                    mimir_plugin::ModelTerminal::Failed(failure) => {
                        match crate::agent::guest_interception_codec::stream_event_from_wit(
                            mimir_plugin::agent_types::ModelStreamEvent::Error(failure),
                        ) {
                            Ok(mimir_types::StreamEvent::Error { failure }) => {
                                Ok(mimir_provider::catalog::ProviderTerminal::Failed(failure))
                            }
                            Ok(_) => unreachable!(),
                            Err(error) => Err(mimir_types::MimirError::Provider(error)),
                        }
                    }
                });
            let _ = finished.send(terminal);
        });
        Ok(mimir_provider::catalog::ProviderExecution::new(
            receiver, outcome,
        ))
    }
}

pub(super) fn provider_catalog_service(
    catalog: mimir_provider::catalog::ModelProviderCatalog,
) -> mimir_plugin::ProviderCatalogService {
    mimir_plugin::ProviderCatalogService::new(
        move |plugin_id, activation_id, provider_id, models, provider| {
            let catalog = catalog.clone();
            async move {
                let models = Arc::new(std::sync::RwLock::new(
                    models.into_iter().map(provider_model_from_wit).collect(),
                ));
                let factory = Arc::new(GuestCatalogFactory {
                    models: Arc::clone(&models),
                    provider,
                });
                let registration = catalog
                    .register(format!("{plugin_id}:{activation_id}"), provider_id, factory)
                    .await
                    .map_err(|error| error.to_string())?;
                let generation = registration.generation();
                let registration = Arc::new(tokio::sync::Mutex::new(Some(registration)));
                let replacement = Arc::clone(&registration);
                Ok(mimir_plugin::ProviderContributionRegistration::new(
                    generation,
                    move |next| {
                        let models = Arc::clone(&models);
                        let registration = Arc::clone(&replacement);
                        async move {
                            let next = next.into_iter().map(provider_model_from_wit).collect();
                            let previous = std::mem::replace(
                                &mut *models.write().expect("guest model catalog poisoned"),
                                next,
                            );
                            let result = registration
                                .lock()
                                .await
                                .as_ref()
                                .ok_or_else(|| "provider registration is closed".to_string())?
                                .refresh()
                                .await
                                .map(|_| ())
                                .map_err(|error| error.to_string());
                            if result.is_err() {
                                *models.write().expect("guest model catalog poisoned") = previous;
                            }
                            result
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
    )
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
    }
}

#[cfg(test)]
mod model_runtime_adapter_tests {
    use super::model_runtime_provider_error;
    use mimir_plugin::agent_types::ProviderFailureKind;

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
}
