//! Curated adapters for codebase-memory MCP tools.

mod args;
mod client;
mod composite;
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
pub use toolset::{
    CheckCodeImpactTool, FindCallersTool, FindCodeContextTool, FindCodeTool, ReadCodeContextTool,
    OpenSymbolTool, SearchTextTool, TraceSymbolTool, plan_context_tools, raw_tools, tools,
};
