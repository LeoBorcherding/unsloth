use mimir_plugin_sdk::{
    Commands, Context, Plugin,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    raw::human_commands,
};
use std::cell::Cell;

struct Counter(Cell<u64>);

impl Plugin for Counter {
    async fn activate(_: &Context) -> Result<Self, String> {
        human_commands::add(&human_commands::Descriptor {
            name: "counter".into(),
            description: "Count calls in this session".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::None,
            order: 0,
        })?;
        Ok(Self(Cell::new(0)))
    }
}

impl Commands for Counter {
    async fn command(&self, _: &Context, _: CommandRequest) -> Result<CommandOutcome, String> {
        self.0.set(self.0.get() + 1);
        Ok(CommandOutcome::Display(format!("Count: {}", self.0.get())))
    }
}

mimir_plugin_sdk::export!(Counter, commands);
