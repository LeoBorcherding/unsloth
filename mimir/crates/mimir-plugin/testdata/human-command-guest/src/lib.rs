wit_bindgen::generate!({
    path: "../../wit",
    world: "component",
});

use std::sync::atomic::{AtomicBool, Ordering};

use exports::mimir::plugin_runtime::{
    agent_interceptor as interceptor, human_command_handler as command,
};
use mimir::plugin_runtime::{callback_handlers, human_commands, operation_context};

struct HumanCommandGuest;

static COMMAND_TRAPPED: AtomicBool = AtomicBool::new(false);

impl Guest for HumanCommandGuest {
    fn activate() {
        human_commands::add(
            callback_handlers::HumanCommand::new("display"),
            &human_commands::Descriptor {
                name: "echo".into(),
                description: "Display guest command input".into(),
                aliases: vec!["say".into()],
                argument: human_commands::Argument::Optional("text".into()),
                order: 20,
            },
        )
        .expect("display command should register");
        human_commands::add(
            callback_handlers::HumanCommand::new("prompt"),
            &human_commands::Descriptor {
                name: "ask".into(),
                description: "Submit guest command input as a prompt".into(),
                aliases: Vec::new(),
                argument: human_commands::Argument::Optional("text".into()),
                order: 21,
            },
        )
        .expect("prompt command should register");
        human_commands::add(
            callback_handlers::HumanCommand::new("context"),
            &human_commands::Descriptor {
                name: "context".into(),
                description: "Display the mediated operation frontend".into(),
                aliases: Vec::new(),
                argument: human_commands::Argument::None,
                order: 22,
            },
        )
        .expect("context command should register");

        human_commands::add(
            callback_handlers::HumanCommand::new("operation"),
            &human_commands::Descriptor {
                name: "operation".into(),
                description: "Display mediated command operation context".into(),
                aliases: Vec::new(),
                argument: human_commands::Argument::None,
                order: 23,
            },
        )
        .expect("operation command should register");
    }

    fn observe() {}
}

impl command::Guest for HumanCommandGuest {
    fn execute(
        handler: &callback_handlers::HumanCommand,
        tail: String,
    ) -> Result<command::Outcome, String> {
        let handler_id = handler.id();
        match (handler_id.as_str(), tail.as_str()) {
            (_, "trap-once") if !COMMAND_TRAPPED.swap(true, Ordering::SeqCst) => {
                panic!("requested one-shot command trap");
            }
            (_, "fail") => Err("requested command failure".into()),
            ("display", _) => Ok(command::Outcome::Display(format!("guest:{tail}"))),
            ("prompt", _) => Ok(command::Outcome::Prompt(format!("prompt:{tail}"))),
            ("context", _) => {
                let frontend = match operation_context::current().frontend {
                    operation_context::Frontend::Tui => "tui",
                    operation_context::Frontend::Headless => "headless",
                    operation_context::Frontend::Acp => "acp",
                };
                Ok(command::Outcome::Display(format!("frontend:{frontend}")))
            }

            ("operation", _) => {
                let snapshot = operation_context::current();
                Ok(command::Outcome::Display(format!(
                    "operation:{}:deadline:{}:cancelled:{}",
                    snapshot.operation_id,
                    snapshot.deadline_remaining_ms.is_some(),
                    snapshot.cancelled
                )))
            }
            _ => Err(format!("unknown command handler {handler_id}")),
        }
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
