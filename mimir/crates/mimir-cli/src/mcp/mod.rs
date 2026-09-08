mod config;
mod runtime;
mod sse;
mod tool;

pub(crate) use config::{SessionMcpServer, SessionMcpTransport};
#[cfg(test)]
pub(crate) use runtime::McpConnectionState;
pub(crate) use runtime::{McpRuntime, McpServerStatus};
pub(crate) use tool::{McpTool, McpToolAccess};

pub(crate) const TOOL_NAME: &str = "mcp";
