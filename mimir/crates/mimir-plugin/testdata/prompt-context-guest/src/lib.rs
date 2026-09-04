wit_bindgen::generate!({
    path: "../../wit",
    world: "component-contributions",
});

use exports::mimir::plugin_runtime::contributions;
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

        let skill = prompt_context::add_skill("deploy", "guest deploy", 9).unwrap();
        prompt_context::replace_skill(skill, "deploy", "guest deploy replaced", 9).unwrap();
    }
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

export!(PromptContextGuest);
