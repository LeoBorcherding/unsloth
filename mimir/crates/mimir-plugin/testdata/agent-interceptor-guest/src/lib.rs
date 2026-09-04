wit_bindgen::generate!({
    path: "../../wit",
    world: "component-interceptor",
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

impl Guest for AgentInterceptorGuest {
    fn activate() {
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

impl exports::mimir::plugin_runtime::agent_interceptor::Guest for AgentInterceptorGuest {
    fn intercept_turn_input(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::TurnInput,
    ) -> Result<ai::TurnInputOutcome, String> {
        if input.visible_text == "spin" {
            loop {
                core::hint::spin_loop();
            }
        }
        Ok(ai::TurnInputOutcome::Continue(input))
    }

    fn intercept_model_request(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::ModelRequest,
    ) -> Result<ai::ModelRequestOutcome, String> {
        Ok(ai::ModelRequestOutcome::Continue(input))
    }

    fn intercept_model_response_stream(
        handler: &callback_handlers::AgentInterceptor,
    ) -> Result<ai::ModelStreamPoll, String> {
        {
            let poll = agent_interception::run_next_model_response_stream()?;
            if handler.id() == "reused-continuation" {
                let _caught = agent_interception::run_next_model_response_stream();
            }
            match poll {
                mimir::plugin_runtime::agent_types::ModelStreamPoll::End => {
                    Ok(ai::ModelStreamPoll::End)
                }
                mimir::plugin_runtime::agent_types::ModelStreamPoll::Events(events) => events
                    .into_iter()
                    .map(|event| match event {
                        mimir::plugin_runtime::agent_types::ModelStreamEvent::MessageStop => {
                            Ok(ai::ModelStreamEvent::MessageStop)
                        }
                        mimir::plugin_runtime::agent_types::ModelStreamEvent::Ping => {
                            Ok(ai::ModelStreamEvent::Ping)
                        }
                        _ => {
                            Err("fixture only projects message-stop and ping stream events".into())
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map(ai::ModelStreamPoll::Events),
            }
        }
    }

    fn intercept_tool_pre_execution(
        _handler: &callback_handlers::AgentInterceptor,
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

    fn intercept_tool_execution(
        _handler: &callback_handlers::AgentInterceptor,
        _input: ai::ToolExecution,
    ) -> Result<ai::ToolResult, String> {
        Ok(ai::ToolResult {
            content: "guest-tool-execution".into(),
            model_content: None,
            is_error: false,
            metadata: None,
            output_profile: null_json(),
            presentation: None,
            retry_policy: ai::ToolRetryPolicy::Retryable,
            model_guidance: None,
        })
    }

    fn intercept_tool_post_execution(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::ToolPostExecution,
    ) -> Result<ai::ToolPostExecution, String> {
        Ok(input)
    }

    fn intercept_turn_stopping(
        _handler: &callback_handlers::AgentInterceptor,
        _input: ai::TurnStopping,
    ) -> Result<ai::TurnStoppingOutcome, String> {
        Ok(ai::TurnStoppingOutcome::Continue)
    }
}

export!(AgentInterceptorGuest);
