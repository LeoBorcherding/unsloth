use mimir_plugin_sdk::{
    CallContext, Commands, Plugin,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    raw::human_commands,
};
use std::cell::Cell;

struct Counter {
    count: Cell<u64>,
    _command: human_commands::Registration,
}

impl Plugin for Counter {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let command = human_commands::add(&human_commands::Descriptor {
            name: "counter".into(),
            description: "Count calls in this session".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::None,
            availability: human_commands::Availability::IdleOnly,
            order: 0,
        })?;
        Ok(Self {
            count: Cell::new(0),
            _command: command,
        })
    }
}

impl Commands for Counter {
    async fn command(&self, _: &CallContext, _: CommandRequest) -> Result<CommandOutcome, String> {
        self.count.set(self.count.get() + 1);
        Ok(CommandOutcome::Display(format!(
            "Count: {}",
            self.count.get()
        )))
    }
}

mimir_plugin_sdk::export!(Counter, commands);
