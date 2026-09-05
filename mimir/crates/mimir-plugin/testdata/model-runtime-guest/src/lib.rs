#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    world: "model-runtime-test",
});

use mimir::plugin_runtime::{agent_types as ai, model_runtime};

struct ModelRuntimeGuest;

impl Guest for ModelRuntimeGuest {
    fn run() -> Result<String, String> {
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
        let inference = model_runtime::infer(&request)?;
        let poll = inference.pull(32)?;
        let usage = inference.usage();
        inference.cancel();
        drop(inference);
        Ok(format!(
            "model-runtime:{}:{}:{}",
            model.name.unwrap_or_default(),
            matches!(poll, model_runtime::StreamPoll::Pending),
            usage.is_none()
        ))
    }
}

export!(ModelRuntimeGuest);
