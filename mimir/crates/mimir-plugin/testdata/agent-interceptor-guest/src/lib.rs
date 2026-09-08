#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            include mimir:plugin-runtime/component@6.0.0;
            export mimir:plugin-runtime/turn-input-handler@6.0.0;
            export mimir:plugin-runtime/model-request-handler@6.0.0;
            export mimir:plugin-runtime/model-response-stream-handler@6.0.0;
            export mimir:plugin-runtime/tool-pre-execution-handler@6.0.0;
            export mimir:plugin-runtime/tool-execution-handler@6.0.0;
            export mimir:plugin-runtime/tool-post-execution-handler@6.0.0;
            export mimir:plugin-runtime/turn-stopping-handler@6.0.0;
        }
    "#,
    world: "fixture",
    generate_all,
});

use mimir::plugin_runtime::agent_types as ai;
use mimir::plugin_runtime::callback_handlers;
use mimir::plugin_runtime::{agent_interception, plugin_runtime as runtime};

struct AgentInterceptorGuest;

fn callback(id: &str) -> callback_handlers::AgentInterceptor {
    callback_handlers::AgentInterceptor::new(id)
}

fn null_json() -> ai::JsonValue {
    ai::JsonValue {
        root: 0,
        nodes: vec![ai::JsonNode::Null],
    }
}

impl exports::mimir::plugin_runtime::lifecycle::Guest for AgentInterceptorGuest {
    async fn activate(_context: &runtime::CallContext) {
        use ai::{Placement::Normal, Point};
        for (id, point) in [
            ("turn-input", Point::TurnInput),
            ("model-request", Point::ModelRequest),
            ("model-response-stream", Point::ModelResponseStream),
            ("model-response-stream-inner", Point::ModelResponseStream),
            ("tool-pre-execution", Point::ToolPreExecution),
            ("tool-execution", Point::ToolExecution),
            ("tool-execution-inner", Point::ToolExecution),
            ("tool-post-execution", Point::ToolPostExecution),
            ("turn-stopping", Point::TurnStopping),
        ] {
            agent_interception::register(callback(id), point, Normal)
                .expect("fixture registration should succeed");
        }
        if runtime::configuration().contains("catchReusedModelNext") {
            agent_interception::register(
                callback("reused-continuation"),
                Point::ModelResponseStream,
                Normal,
            )
            .expect("continuation misuse fixture should register");
        }
    }
}

impl exports::mimir::plugin_runtime::turn_input_handler::Guest for AgentInterceptorGuest {
    async fn intercept_turn_input(
        _handler: &callback_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        input: ai::TurnInput,
    ) -> Result<ai::TurnInputOutcome, String> {
        if input.visible_text == "spin" {
            loop {
                core::hint::spin_loop();
            }
        }
        Ok(ai::TurnInputOutcome::Continue(input))
    }
}

impl exports::mimir::plugin_runtime::model_request_handler::Guest for AgentInterceptorGuest {
    async fn intercept_model_request(
        _handler: &callback_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        input: ai::ModelRequest,
    ) -> Result<ai::ModelRequestOutcome, String> {
        Ok(ai::ModelRequestOutcome::Continue(input))
    }
}

impl exports::mimir::plugin_runtime::model_response_stream_handler::Guest
    for AgentInterceptorGuest
{
    async fn intercept_model_response_stream(
        handler: &callback_handlers::AgentInterceptor,
        context: &runtime::CallContext,
    ) -> Result<ai::ModelResponseStream, String> {
        let response = agent_interception::run_next_model_response_stream(context).await?;
        if handler.id() == "reused-continuation" {
            assert!(
                agent_interception::run_next_model_response_stream(context)
                    .await
                    .is_err()
            );
        }
        Ok(response)
    }
}

impl exports::mimir::plugin_runtime::tool_pre_execution_handler::Guest for AgentInterceptorGuest {
    async fn intercept_tool_pre_execution(
        _handler: &callback_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        mut input: ai::ToolPreExecution,
    ) -> Result<ai::ToolPreExecutionOutcome, String> {
        match input.tool_name.as_str() {
            "ask" => {
                input.context.push("guest-ask-context".into());
                Ok(ai::ToolPreExecutionOutcome::Ask(
                    ai::ToolPreExecutionDecision {
                        value: input,
                        reason: "guest asks".into(),
                    },
                ))
            }
            "deny" => {
                input.context.push("guest-deny-context".into());
                Ok(ai::ToolPreExecutionOutcome::Deny(
                    ai::ToolPreExecutionDecision {
                        value: input,
                        reason: "guest denies".into(),
                    },
                ))
            }
            _ => Ok(ai::ToolPreExecutionOutcome::Continue(input)),
        }
    }
}

impl exports::mimir::plugin_runtime::tool_execution_handler::Guest for AgentInterceptorGuest {
    async fn intercept_tool_execution(
        _handler: &callback_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        _input: ai::ToolExecution,
    ) -> Result<ai::ToolResult, String> {
        Ok(ai::ToolResult {
            content: "guest-tool-execution".into(),
            model_content: None,
            is_error: false,
            metadata: None,
            output_profile: null_json(),
            presentation: None,
            display_content: vec![],
            retry_policy: ai::ToolRetryPolicy::Retryable,
            model_guidance: None,
        })
    }
}

impl exports::mimir::plugin_runtime::tool_post_execution_handler::Guest for AgentInterceptorGuest {
    async fn intercept_tool_post_execution(
        _handler: &callback_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        input: ai::ToolPostExecution,
    ) -> Result<ai::ToolPostExecution, String> {
        Ok(input)
    }
}

impl exports::mimir::plugin_runtime::turn_stopping_handler::Guest for AgentInterceptorGuest {
    async fn intercept_turn_stopping(
        _handler: &callback_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        _input: ai::TurnStopping,
    ) -> Result<ai::TurnStoppingOutcome, String> {
        Ok(ai::TurnStoppingOutcome::Continue)
    }
}

export!(AgentInterceptorGuest);
