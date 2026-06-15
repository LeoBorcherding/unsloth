//! Curated adapters for codebase-memory MCP tools.

mod args;
mod client;
mod execution;
mod format;
mod kind;
mod project;
pub mod protocol;
mod schema;
mod toolset;

#[cfg(test)]
mod tests;

pub use project::project_name_for_path;
pub use toolset::{FindCodeTool, OpenSymbolTool, SearchTextTool, TraceSymbolTool, tools};
