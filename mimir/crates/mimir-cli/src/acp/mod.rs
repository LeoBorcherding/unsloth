//! Stable ACP v1 stdio frontend.

mod actor;

mod commands;

mod config;

mod content;
mod elicitation;
mod error;
mod events;
mod extensions;
mod mcp;
mod plans;

mod server;
mod sessions;
mod terminal;

mod tools;

pub(crate) use elicitation::QuestionPolicy;
pub(crate) use server::run;
