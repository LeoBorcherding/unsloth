wit_bindgen::generate!({
    path: "../../wit",
    world: "component",
});

use exports::mimir::plugin_runtime::{agent_interceptor as ai, contributions};
use mimir::plugin_runtime::{callback_handlers, prompt_context};

struct PromptContextGuest;

impl Guest for PromptContextGuest {
    fn activate() {
        let original = prompt_context::add_section(
            "rules",
            "guest rules",
            prompt_context::SectionStability::RequestLocal,
            7,
        )
        .unwrap();
        prompt_context::replace_section(
            original,
            "rules",
            "guest rules replaced",
            prompt_context::SectionStability::RequestLocal,
            7,
        )
        .unwrap();
        let temporary = prompt_context::add_section(
            "temporary",
            "drop me",
            prompt_context::SectionStability::Stable,
            99,
        )
        .unwrap();
        prompt_context::withdraw(temporary).unwrap();

        let skill = prompt_context::add_skill("deploy", "guest deploy", 9)
        .unwrap();
        prompt_context::replace_skill(skill, "deploy", "guest deploy replaced", 9)
        .unwrap();
    }

    fn observe() {}
}

impl contributions::Guest for PromptContextGuest {
    fn get_handlers() -> contributions::Handlers {
        contributions::Handlers {
            lazy_skill: Some(callback_handlers::LazySkill::new()),
            human_command: None,
        }
    }

    fn load_skill(
        _handler: &callback_handlers::LazySkill,
        request: contributions::PromptRequest,
    ) -> Result<String, String> {
        if request.name != "deploy" {
            return Err(format!("unknown skill {}", request.name));
        }
        if request.path.as_deref() == Some("spin") {
            loop {
                core::hint::spin_loop();
            }
        }

        if request.path.as_deref() == Some("trap") {
            panic!("requested lazy-skill trap");
        }

        match request.path {
            None => Ok("new guest body".into()),
            Some(path) => Err(format!("deploy has no related file {path}")),
        }
    }

    fn execute_command(
        _handler: &callback_handlers::HumanCommand,
        _request: contributions::CommandRequest,
    ) -> Result<contributions::CommandOutcome, String> {
        Err("fixture contributes no Human Command".into())
    }
}

impl ai::Guest for PromptContextGuest {
    fn intercept_turn_input(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::TurnInput,
    ) -> Result<ai::TurnInputOutcome, String> {
        Ok(ai::TurnInputOutcome::Continue(input))
    }

    fn intercept_model_request(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::ModelRequest,
    ) -> Result<ai::ModelRequestOutcome, String> {
        Ok(ai::ModelRequestOutcome::Continue(input))
    }

    fn intercept_model_response_stream(
        _handler: &callback_handlers::AgentInterceptor,
    ) -> Result<ai::ModelStreamPoll, String> {
        Ok(ai::ModelStreamPoll::End)
    }

    fn intercept_tool_pre_execution(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::ToolPreExecution,
    ) -> Result<ai::ToolPreExecutionOutcome, String> {
        Ok(ai::ToolPreExecutionOutcome::Continue(input))
    }

    fn intercept_tool_execution(
        _handler: &callback_handlers::AgentInterceptor,
        _input: ai::ToolExecution,
    ) -> Result<ai::ToolResult, String> {
        Err("fixture contributes no tool".into())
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

export!(PromptContextGuest);
