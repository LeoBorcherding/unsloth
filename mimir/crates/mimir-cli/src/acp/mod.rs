//! Stable ACP v1 stdio frontend.

mod actor;

mod commands;

mod config;

mod content;
mod error;
mod events;
mod mcp;
mod plans;

mod lifecycle;

mod server;
mod sessions;
mod terminal;

mod tools;

pub(crate) use server::run;
