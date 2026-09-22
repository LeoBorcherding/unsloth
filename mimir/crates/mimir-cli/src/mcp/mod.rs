mod config;
mod runtime;
mod sse;
mod tool;

pub(crate) use config::{McpEdit, SessionMcpServer, SessionMcpTransport, inventory};
#[cfg(test)]
pub(crate) use runtime::McpConnectionState;
pub(crate) use runtime::{McpManagementSnapshot, McpManagementSource, McpRuntime, McpServerStatus};
pub(crate) use tool::{McpTool, McpToolAccess};

pub(crate) const TOOL_NAME: &str = "mcp";
