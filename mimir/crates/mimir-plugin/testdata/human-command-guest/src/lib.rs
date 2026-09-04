wit_bindgen::generate!({
    path: "../../wit",
    world: "component",
});

use std::sync::atomic::{AtomicBool, Ordering};

use exports::mimir::plugin_runtime::{agent_interceptor as interceptor, contributions};
use mimir::plugin_runtime::{callback_handlers, human_commands, plugin_runtime as runtime};

struct HumanCommandGuest;

static COMMAND_TRAPPED: AtomicBool = AtomicBool::new(false);

impl Guest for HumanCommandGuest {
    fn activate() {
        human_commands::add(&human_commands::Descriptor {
            name: "echo".into(),
            description: "Display guest command input".into(),
            aliases: vec!["say".into()],
            argument: human_commands::Argument::Optional("text".into()),
            order: 20,
        })
        .expect("display command should register");
        human_commands::add(&human_commands::Descriptor {
            name: "ask".into(),
            description: "Submit guest command input as a prompt".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::Optional("text".into()),
            order: 21,
        })
        .expect("prompt command should register");
        human_commands::add(&human_commands::Descriptor {
            name: "context".into(),
            description: "Display the mediated operation frontend".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::None,
            order: 22,
        })
        .expect("context command should register");

        human_commands::add(&human_commands::Descriptor {
            name: "operation".into(),
            description: "Display mediated command operation context".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::None,
            order: 23,
        })
        .expect("operation command should register");
    }

    fn observe() {}
}

impl contributions::Guest for HumanCommandGuest {
    fn get_handlers() -> contributions::Handlers {
        contributions::Handlers {
            lazy_skill: None,
            human_command: Some(callback_handlers::HumanCommand::new()),
        }
    }

    fn execute_command(
        _handler: &callback_handlers::HumanCommand,
        request: contributions::CommandRequest,
    ) -> Result<contributions::CommandOutcome, String> {
        match (request.name.as_str(), request.tail.as_str()) {
            (_, "trap-once") if !COMMAND_TRAPPED.swap(true, Ordering::SeqCst) => {
                panic!("requested one-shot command trap");
            }
            (_, "spin") => loop {
                core::hint::spin_loop();
            },
            (_, "fail") => Err("requested command failure".into()),
            ("echo", _) => Ok(contributions::CommandOutcome::Display(format!(
                "guest:{}",
                request.tail
            ))),
            ("ask", _) => Ok(contributions::CommandOutcome::Prompt(format!(
                "prompt:{}",
                request.tail
            ))),
            ("context", _) => {
                let frontend = match runtime::current_operation().frontend {
                    runtime::Frontend::Tui => "tui",
                    runtime::Frontend::Headless => "headless",
                    runtime::Frontend::Acp => "acp",
                };
                Ok(contributions::CommandOutcome::Display(format!(
                    "frontend:{frontend}"
                )))
            }
            ("operation", _) => {
                let snapshot = runtime::current_operation();
                Ok(contributions::CommandOutcome::Display(format!(
                    "operation:{}:deadline:{}:cancelled:{}",
                    snapshot.operation_id,
                    snapshot.deadline_remaining_ms.is_some(),
                    snapshot.cancelled
                )))
            }
            _ => Err(format!("unknown command {}", request.name)),
        }
    }

    fn load_skill(
        _handler: &callback_handlers::LazySkill,
        _request: contributions::PromptRequest,
    ) -> Result<String, String> {
        Err("fixture contributes no lazy skill".into())
    }
}



impl interceptor::Guest for HumanCommandGuest {
    fn intercept_turn_input(
        _handler: &callback_handlers::AgentInterceptor,
        input: interceptor::TurnInput,
    ) -> Result<interceptor::TurnInputOutcome, String> {
        Ok(interceptor::TurnInputOutcome::Continue(input))
    }

    fn intercept_model_request(
        _handler: &callback_handlers::AgentInterceptor,
        input: interceptor::ModelRequest,
    ) -> Result<interceptor::ModelRequestOutcome, String> {
        Ok(interceptor::ModelRequestOutcome::Continue(input))
    }

    fn intercept_model_response_stream(
        _handler: &callback_handlers::AgentInterceptor,
    ) -> Result<interceptor::ModelStreamPoll, String> {
        Ok(interceptor::ModelStreamPoll::End)
    }

    fn intercept_tool_pre_execution(
        _handler: &callback_handlers::AgentInterceptor,
        input: interceptor::ToolPreExecution,
    ) -> Result<interceptor::ToolPreExecutionOutcome, String> {
        Ok(interceptor::ToolPreExecutionOutcome::Continue(input))
    }

    fn intercept_tool_execution(
        _handler: &callback_handlers::AgentInterceptor,
        _input: interceptor::ToolExecution,
    ) -> Result<interceptor::ToolResult, String> {
        Ok(interceptor::ToolResult {
            content: String::new(),
            model_content: None,
            is_error: false,
            metadata: None,
            output_profile: interceptor::JsonValue {
                root: 0,
                nodes: vec![interceptor::JsonNode::Null],
            },
            presentation: None,
            retry_policy: interceptor::ToolRetryPolicy::Retryable,
            model_guidance: None,
        })
    }

    fn intercept_tool_post_execution(
        _handler: &callback_handlers::AgentInterceptor,
        input: interceptor::ToolPostExecution,
    ) -> Result<interceptor::ToolPostExecution, String> {
        Ok(input)
    }

    fn intercept_turn_stopping(
        _handler: &callback_handlers::AgentInterceptor,
        _input: interceptor::TurnStopping,
    ) -> Result<interceptor::TurnStoppingOutcome, String> {
        Ok(interceptor::TurnStoppingOutcome::Continue)
    }
}

export!(HumanCommandGuest);
