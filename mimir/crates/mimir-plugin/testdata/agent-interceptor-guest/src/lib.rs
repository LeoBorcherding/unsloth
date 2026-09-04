#[cfg(not(feature = "callback-stub"))]
wit_bindgen::generate!({
    path: "../../wit",
    world: "component",
});

#[cfg(feature = "callback-stub")]
wit_bindgen::generate!({
    path: "../../wit",
    world: "callback-stub",
});

use exports::mimir::plugin_runtime::{agent_interceptor as ai, contributions};
use mimir::plugin_runtime::callback_handlers;
#[cfg(not(feature = "callback-stub"))]
use mimir::plugin_runtime::{agent_interception, plugin_runtime as runtime};

struct AgentInterceptorGuest;

#[cfg(not(feature = "callback-stub"))]

fn callback(id: &str) -> callback_handlers::AgentInterceptor {
    callback_handlers::AgentInterceptor::new(id)
}

fn null_json() -> ai::JsonValue {
    ai::JsonValue {
        root: 0,
        nodes: vec![ai::JsonNode::Null],
    }
}

#[cfg(not(feature = "callback-stub"))]

impl Guest for AgentInterceptorGuest {
    fn activate() {
        use agent_interception::{Placement::Normal, Point};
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

    fn observe() {}
}

impl ai::Guest for AgentInterceptorGuest {
    fn intercept_turn_input(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::TurnInput,
    ) -> Result<ai::TurnInputOutcome, String> {
        #[cfg(not(feature = "callback-stub"))]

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
        #[cfg(feature = "callback-stub")]
        {
            Ok(ai::ModelStreamPoll::End)
        }
        #[cfg(not(feature = "callback-stub"))]
        {
            let poll = agent_interception::run_next_model_response_stream()?;
            if handler.id() == "reused-continuation" {
                let _caught = agent_interception::run_next_model_response_stream();
            }
            match poll {
                mimir::plugin_runtime::agent_interceptor::ModelStreamPoll::End => {
                    Ok(ai::ModelStreamPoll::End)
                }
                mimir::plugin_runtime::agent_interceptor::ModelStreamPoll::Events(events) => events
                    .into_iter()
                    .map(|event| match event {
                        mimir::plugin_runtime::agent_interceptor::ModelStreamEvent::MessageStop => {
                            Ok(ai::ModelStreamEvent::MessageStop)
                        }
                        mimir::plugin_runtime::agent_interceptor::ModelStreamEvent::Ping => {
                            Ok(ai::ModelStreamEvent::Ping)
                        }
                        _ => Err(
                            "fixture only projects message-stop and ping stream events".into(),
                        ),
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

impl contributions::Guest for AgentInterceptorGuest {
    fn get_handlers() -> contributions::Handlers {
        contributions::Handlers {
            lazy_skill: None,
            human_command: None,
        }
    }

    fn execute_command(
        _handler: &callback_handlers::HumanCommand,
        _request: contributions::CommandRequest,
    ) -> Result<contributions::CommandOutcome, String> {
        Err("fixture contributes no Human Command".into())
    }

    fn load_skill(
        _handler: &callback_handlers::LazySkill,
        _request: contributions::PromptRequest,
    ) -> Result<String, String> {
        Err("fixture contributes no lazy skill".into())
    }
}



export!(AgentInterceptorGuest);
