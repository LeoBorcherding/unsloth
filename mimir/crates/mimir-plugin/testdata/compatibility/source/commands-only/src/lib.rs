wit_bindgen::generate!({ path: "wit", world: "fixture", generate_all });

use exports::mimir::commands::human_command_handler;
use mimir::commands::{command_handlers, human_commands};

struct Guest;

thread_local! {
    static REGISTRATION: std::cell::OnceCell<human_commands::Registration> = const { std::cell::OnceCell::new() };
}

impl exports::mimir::plugin_core::lifecycle::Guest for Guest {
    async fn activate(_: &mimir::plugin_core::plugin_runtime::CallContext) {
        let registration = human_commands::add(&human_commands::Descriptor {
            name: "frozen".into(),
            description: "Frozen compatibility command".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::Optional("text".into()),
            order: 0,
        })
        .expect("frozen command registers");
        REGISTRATION.with(|slot| assert!(slot.set(registration).is_ok()));
    }
}

impl human_command_handler::Guest for Guest {
    fn get_handler() -> command_handlers::HumanCommand {
        command_handlers::HumanCommand::new()
    }

    async fn execute_command(
        _: &command_handlers::HumanCommand,
        _: &mimir::plugin_core::plugin_runtime::CallContext,
        request: human_command_handler::CommandRequest,
    ) -> Result<human_command_handler::CommandOutcome, String> {
        Ok(human_command_handler::CommandOutcome::Display(format!(
            "frozen:{}",
            request.tail
        )))
    }
}

export!(Guest);
