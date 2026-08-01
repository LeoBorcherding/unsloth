mod config;
mod runtime;
mod tool;

pub(crate) use config::SessionMcpServer;
#[cfg(test)]
pub(crate) use runtime::McpConnectionState;
pub(crate) use runtime::{McpRuntime, McpServerStatus};
pub(crate) use tool::McpTool;

pub(crate) const TOOL_NAME: &str = "mcp";
