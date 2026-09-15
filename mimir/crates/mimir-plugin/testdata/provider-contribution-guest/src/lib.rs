use mimir_plugin_sdk::{
    CallContext, ModelProvider, Plugin, export,
    exports::provider_handler,
    raw::{agent_types as ai, model_runtime, provider_catalog},
    wit_future, wit_stream,
};

struct ProviderGuest {
    _registration: provider_catalog::Registration,
}

fn capabilities() -> model_runtime::Capabilities {
    model_runtime::Capabilities {
        streaming: true,
        tool_use: true,
        vision: false,
        thinking: false,
        system_prompt: true,
        caching: false,
    }
}

fn cancelled_outcome() -> model_runtime::Outcome {
    model_runtime::Outcome {
        terminal: model_runtime::Terminal::Cancelled,
        usage: None,
    }
}

impl Plugin for ProviderGuest {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let registration = provider_catalog::add(
            "fixture".to_string(),
            vec![model_runtime::Model {
                id: "org/model".into(),
                name: Some("Fixture Provider".into()),
                context_window: Some(4096),
                max_output_tokens: Some(256),
                capabilities: capabilities(),
            }],
        )
        .await?;
        Ok(Self {
            _registration: registration,
        })
    }
}

impl ModelProvider for ProviderGuest {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn infer(
        &self,
        context: &CallContext,
        invocation: provider_handler::Invocation,
        request: ai::ModelRequest,
    ) -> Result<provider_handler::Response, String> {
        if invocation.workspace_id.is_empty() || invocation.operation_id.is_empty() {
            return Err("missing invocation identity".into());
        }
        if request.model != "org/model" {
            return Err(format!("unexpected model {}", request.model));
        }
        let (mut event_writer, events) = wit_stream::new();
        let (outcome_writer, completion) = wit_future::new(cancelled_outcome);
        let cancelled = context.is_cancelled();
        mimir_plugin_sdk::wit_bindgen::spawn_local(async move {
            if cancelled {
                let _ = outcome_writer.write(cancelled_outcome()).await;
                return;
            }
            let _ = event_writer
                .write_all(vec![
                    ai::ModelStreamEvent::TextDelta(ai::TextDelta {
                        index: 0,
                        text: "provider-guest".into(),
                    }),
                    ai::ModelStreamEvent::MessageDelta(ai::MessageDelta {
                        stop_reason: Some(ai::StopReason::EndTurn),
                        usage: None,
                    }),
                    ai::ModelStreamEvent::MessageStop,
                ])
                .await;
            drop(event_writer);
            let _ = outcome_writer
                .write(model_runtime::Outcome {
                    terminal: model_runtime::Terminal::End(ai::StopReason::EndTurn),
                    usage: None,
                })
                .await;
        });
        Ok(provider_handler::Response { events, completion })
    }
}

export!(ProviderGuest, provider);
