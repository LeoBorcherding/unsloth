#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            import mimir:plugin-runtime/model-runtime@3.0.0;
            export run: interface {
                use mimir:plugin-runtime/plugin-runtime@3.0.0.{call-context};
                run: async func(context: borrow<call-context>) -> result<string, string>;
            }
        }"#,
    world: "fixture",
    generate_all,
});

use mimir::plugin_runtime::{agent_types as ai, model_runtime};

struct ModelRuntimeGuest;

impl exports::run::Guest for ModelRuntimeGuest {
    async fn run(
        context: &mimir::plugin_runtime::plugin_runtime::CallContext,
    ) -> Result<String, String> {
        let model = model_runtime::catalog()
            .into_iter()
            .next()
            .ok_or_else(|| "empty-catalog".to_string())?;
        let request = ai::ModelRequest {
            model: model.id,
            messages: Vec::new(),
            stable_instructions: None,
            request_local_instructions: None,
            tools: Vec::new(),
            max_tokens: 16,
            temperature: None,
            stop_sequences: Vec::new(),
            options: ai::ProviderOptions {
                provider_turn_id: None,
                thinking_budget: None,
                reasoning_effort: None,
                cache_affinity: ai::CacheAffinity {
                    prompt_cache_key: None,
                    provider_session_id: None,
                },
                prompt_cache_breakpoint: false,
                local_cache_prompt: false,
                tool_choice: ai::ToolChoice::None,
                openai: ai::OpenaiOptions {
                    reasoning_summary: None,
                    text_verbosity: None,
                    service_tier: None,
                    oauth_transport: None,
                },
            },
        };
        let mut response = model_runtime::infer(context, &request)?;
        let mut text = String::new();
        while let Some(event) = response.events.next().await {
            if let ai::ModelStreamEvent::TextDelta(delta) = event {
                text.push_str(&delta.text);
            }
        }
        let outcome = response.completion.await;
        assert!(matches!(
            outcome.terminal,
            model_runtime::Terminal::End(ai::StopReason::EndTurn)
        ));
        assert_eq!(outcome.usage.unwrap().input_tokens, 11);
        assert_eq!(text, "complete");
        drop(response.inference);

        let mut cancelled = model_runtime::infer(context, &request)?;
        assert!(cancelled.events.next().await.is_some());
        cancelled.inference.cancel();
        drop(cancelled.events);
        assert!(matches!(
            cancelled.completion.await.terminal,
            model_runtime::Terminal::Cancelled
        ));
        drop(cancelled.inference);

        let mut dropped = model_runtime::infer(context, &request)?;
        assert!(dropped.events.next().await.is_some());
        drop(dropped.inference);
        drop(dropped.events);
        assert!(matches!(
            dropped.completion.await.terminal,
            model_runtime::Terminal::Cancelled
        ));
        Ok("model-runtime:complete".into())
    }
}
export!(ModelRuntimeGuest);
