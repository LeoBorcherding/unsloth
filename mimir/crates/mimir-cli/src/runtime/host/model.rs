use super::{AgentTraceRecorder, Arc, Connection};

pub(super) fn model_runtime_service(
    connection: Option<&Connection>,
    trace: Option<AgentTraceRecorder>,
) -> mimir_plugin::ModelRuntimeService {
    let catalog = connection
        .map(|connection| {
            let provider = connection.build_provider();
            let capabilities = provider.capabilities(connection.model());
            vec![mimir_plugin::ModelDescriptor {
                id: connection.model().to_string(),
                name: Some(connection.display_label()),
                context_window: Some(connection.context_window()),
                max_output_tokens: connection.max_output_tokens(),
                capabilities: mimir_plugin::ModelCapabilities {
                    streaming: capabilities.streaming,
                    tool_use: capabilities.tool_use,
                    vision: capabilities.vision,
                    thinking: capabilities.thinking,
                    system_prompt: capabilities.system_prompt,
                    caching: capabilities.caching,
                },
            }]
        })
        .unwrap_or_default();
    let connection = connection.cloned();
    mimir_plugin::ModelRuntimeService::new(catalog, move |request, context| {
        let connection = connection.clone();
        let trace = trace.clone();
        async move {
            let Some(connection) = connection else {
                return Err(model_runtime_failure("no model provider is connected"));
            };
            let request = crate::agent::guest_interception_codec::apply_model_request(
                mimir_provider::CompletionRequest::new(connection.model()),
                request,
            )
            .map_err(model_runtime_failure)?;
            if let Some(trace) = trace {
                trace.record_plugin_model_request(
                    &context.plugin_id,
                    &context.activation_id,
                    &context.operation_id,
                    &request,
                );
            }
            let stream = connection
                .build_provider()
                .complete(request)
                .await
                .map_err(model_runtime_provider_error)?;
            let stream = Arc::new(tokio::sync::Mutex::new(stream));
            Ok(mimir_plugin::ModelEventStream::new(move || {
                let stream = Arc::clone(&stream);
                async move {
                    stream.lock().await.recv().await.map(|event| {
                        crate::agent::guest_interception_codec::stream_event_to_wit(&event)
                            .map_or_else(
                                |_| {
                                    mimir_plugin::agent_types::ModelStreamEvent::Error(
                                        model_runtime_failure("provider stream conversion failed"),
                                    )
                                },
                                sanitize_model_runtime_event,
                            )
                    })
                }
            }))
        }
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
