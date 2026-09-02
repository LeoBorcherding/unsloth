mod core;

mod guest;
mod registry;
mod tui;

pub(crate) use guest::service as guest_service;

pub(crate) use core::{GoalCommand, SessionCommand, init_run_input};
pub(crate) use registry::{
    AcceptedCommand, CommandArgument, CommandDescriptor, CommandGeneration, CommandOutcome,
    CommandOwner, CommandRegistryError, CommandSnapshot, HumanCommandRegistry,
};
pub(crate) use tui::{
    CommandItem, CommandPalette, McpCommand, TuiCommand, register_native_commands,
};

#[cfg(test)]
pub(crate) use tui::test_command_snapshot;
