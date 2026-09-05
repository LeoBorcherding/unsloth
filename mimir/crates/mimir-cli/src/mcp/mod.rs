mod config;
mod runtime;
mod sse;
mod tool;

pub(crate) use config::{SessionMcpServer, SessionMcpTransport};
#[cfg(test)]
pub(crate) use runtime::McpConnectionState;
pub(crate) use runtime::{McpRuntime, McpServerStatus};
pub(crate) use tool::{McpTool, McpToolAccess, diagnostic_details, display_content_from_details};

pub(crate) const TOOL_NAME: &str = "mcp";
