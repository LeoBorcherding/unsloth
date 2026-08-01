//! Stable ACP v1 stdio frontend.

mod actor;

mod config;

mod content;
mod error;
mod events;
mod mcp;
mod plans;

mod lifecycle;

mod permissions;
mod server;
mod sessions;
mod tools;

pub(crate) use server::run;
