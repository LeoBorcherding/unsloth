use crate::{ToolContext, ToolResult, ToolRetryPolicy};
use serde_json::Value;

use super::args;
use super::client::CodebaseMemoryClient;
use super::kind::CodebaseToolKind;

pub(super) async fn execute_codebase_tool(
    kind: CodebaseToolKind,
    input: Value,
    ctx: &ToolContext,
) -> ToolResult {
    let client = match CodebaseMemoryClient::for_context(ctx).await {
        Ok(client) => client,
        Err(error) => return ToolResult::error(error),
    };
    let args = match args::build_args(kind, &client, input) {
        Ok(args) => args,
        Err(error) => return codebase_contract_error(error),
    };

    client.call(kind.name(), kind.mcp_name(), args).await
}

fn codebase_contract_error(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message).with_retry_policy(ToolRetryPolicy::ContractRejected)
}
