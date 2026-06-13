//! Curated codebase-memory tools.

use crate::tool_primitives::git;
use crate::{PermissionLevel, Tool, ToolCategory, ToolContext, ToolResult, tool_names};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const DEFAULT_SEARCH_LIMIT: u64 = 20;
const DEFAULT_TRACE_DEPTH: u64 = 3;

/// Searches indexed code symbols and text.
pub struct CodebaseSearchTool;

/// Traces callers, callees, and related code paths.
pub struct CodebaseTraceTool;

/// Opens indexed source for a symbol.
pub struct CodebaseOpenTool;

struct CodebaseMemoryClient<'a> {
    ctx: &'a ToolContext,
    project: String,
}

impl<'a> CodebaseMemoryClient<'a> {
    async fn for_context(ctx: &'a ToolContext) -> Result<Self, String> {
        if ctx.mcp_manager.is_none() {
            return Err(
                "Codebase Mode is enabled, but the codebase sidecar is not connected".into(),
            );
        }

        let root = git::repo_root(&ctx.working_dir)
            .await
            .unwrap_or_else(|| ctx.working_dir.clone());
        Ok(Self {
            ctx,
            project: project_name_for_path(&root),
        })
    }

    async fn call(&self, tool_name: &str, args: Value) -> ToolResult {
        let Some(manager) = &self.ctx.mcp_manager else {
            return ToolResult::error(
                "Codebase Mode is enabled, but the codebase sidecar is not connected",
            );
        };

        match manager.call_tool(tool_name, Some(args.clone())).await {
            Ok(output) => ToolResult::success(output).with_metadata(json!({
                "source": "codebase_memory",
                "mcp_tool": tool_name,
                "project": self.project,
                "arguments": args,
            })),
            Err(error) => ToolResult::error(format!("Codebase tool failed: {error}")),
        }
    }
}

#[derive(Debug, Deserialize)]
struct SearchInput {
    query: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    limit: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct TraceInput {
    name: String,
    #[serde(default)]
    direction: Option<String>,
    #[serde(default)]
    depth: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct OpenInput {
    name: String,
    #[serde(default)]
    include_neighbors: Option<bool>,
}

#[async_trait]
impl Tool for CodebaseSearchTool {
    fn name(&self) -> &str {
        tool_names::CODEBASE_SEARCH
    }

    fn description(&self) -> &str {
        "Search indexed code symbols and text. Use this first for finding implementations, files, types, or concepts."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language or symbol text to search for"
                },
                "path": {
                    "type": "string",
                    "description": "Optional file path or glob to narrow the search"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Maximum number of results"
                }
            },
            "required": ["query"]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Mcp
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: SearchInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        if input.query.trim().is_empty() {
            return ToolResult::error("query is required");
        }

        let client = match CodebaseMemoryClient::for_context(ctx).await {
            Ok(client) => client,
            Err(error) => return ToolResult::error(error),
        };
        let args = search_args(&client.project, input);

        client.call("search_graph", args).await
    }
}

#[async_trait]
impl Tool for CodebaseTraceTool {
    fn name(&self) -> &str {
        tool_names::CODEBASE_TRACE
    }

    fn description(&self) -> &str {
        "Trace callers, callees, and related code paths for a function or symbol."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Function, method, or symbol name to trace"
                },
                "direction": {
                    "type": "string",
                    "enum": ["inbound", "outbound", "both"],
                    "description": "Trace callers, callees, or both"
                },
                "depth": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Maximum trace depth"
                }
            },
            "required": ["name"]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Mcp
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: TraceInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        if input.name.trim().is_empty() {
            return ToolResult::error("name is required");
        }

        let client = match CodebaseMemoryClient::for_context(ctx).await {
            Ok(client) => client,
            Err(error) => return ToolResult::error(error),
        };
        let direction = input.direction.unwrap_or_else(|| "both".to_string());
        if !matches!(direction.as_str(), "inbound" | "outbound" | "both") {
            return ToolResult::error("direction must be inbound, outbound, or both");
        }

        let args = trace_args(&client.project, input.name, direction, input.depth);

        client.call("trace_path", args).await
    }
}

#[async_trait]
impl Tool for CodebaseOpenTool {
    fn name(&self) -> &str {
        tool_names::CODEBASE_OPEN
    }

    fn description(&self) -> &str {
        "Open the source for an indexed symbol by qualified name. Use Read afterward before editing exact file contents."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Qualified symbol name to open"
                },
                "include_neighbors": {
                    "type": "boolean",
                    "description": "Include nearby graph context"
                }
            },
            "required": ["name"]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Mcp
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: OpenInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        if input.name.trim().is_empty() {
            return ToolResult::error("name is required");
        }

        let client = match CodebaseMemoryClient::for_context(ctx).await {
            Ok(client) => client,
            Err(error) => return ToolResult::error(error),
        };
        let args = open_args(&client.project, input.name, input.include_neighbors);

        client.call("get_code_snippet", args).await
    }
}

fn search_args(project: &str, input: SearchInput) -> Value {
    let mut args = json!({
        "project": project,
        "query": input.query,
        "limit": input.limit.unwrap_or(DEFAULT_SEARCH_LIMIT),
    });
    if let Some(path) = input.path.filter(|path| !path.trim().is_empty()) {
        args["file_pattern"] = Value::String(path);
    }
    args
}

fn trace_args(project: &str, name: String, direction: String, depth: Option<u64>) -> Value {
    json!({
        "project": project,
        "function_name": name,
        "mode": "calls",
        "direction": direction,
        "depth": depth.unwrap_or(DEFAULT_TRACE_DEPTH),
    })
}

fn open_args(project: &str, name: String, include_neighbors: Option<bool>) -> Value {
    json!({
        "project": project,
        "qualified_name": name,
        "include_neighbors": include_neighbors.unwrap_or(false),
    })
}

/// Builds the codebase-memory project name for a repository path.
pub fn project_name_for_path(path: &Path) -> String {
    let path = absolute_display_path(path);
    let name = path
        .to_string_lossy()
        .trim_start_matches(&['/', '\\'][..])
        .replace(['/', '\\'], "-");

    if name.is_empty() {
        "root".to_string()
    } else {
        name
    }
}

fn absolute_display_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tool;

    #[test]
    fn curated_tools_use_distinct_names_and_read_only_permissions() {
        let tools: Vec<Box<dyn Tool>> = vec![
            Box::new(CodebaseSearchTool),
            Box::new(CodebaseTraceTool),
            Box::new(CodebaseOpenTool),
        ];

        assert_eq!(tools[0].name(), tool_names::CODEBASE_SEARCH);
        assert_eq!(tools[1].name(), tool_names::CODEBASE_TRACE);
        assert_eq!(tools[2].name(), tool_names::CODEBASE_OPEN);
        assert!(
            tools
                .iter()
                .all(|tool| tool.permission_level() == PermissionLevel::ReadOnly)
        );
    }

    #[test]
    fn curated_tool_schemas_are_compact() {
        let search_schema = CodebaseSearchTool.input_schema();
        let trace_schema = CodebaseTraceTool.input_schema();
        let open_schema = CodebaseOpenTool.input_schema();

        assert!(search_schema["properties"]["query"].is_object());
        assert!(search_schema["properties"]["limit"].is_object());
        assert!(trace_schema["properties"]["name"].is_object());
        assert!(trace_schema["properties"]["depth"].is_object());
        assert!(open_schema["properties"]["name"].is_object());
    }

    #[test]
    fn project_name_matches_codebase_memory_path_slug() {
        assert_eq!(
            project_name_for_path(Path::new("/home/alice/code/cersei")),
            "home-alice-code-cersei"
        );
        assert_eq!(
            project_name_for_path(Path::new("/tmp/my.repo")),
            "tmp-my.repo"
        );
    }

    #[test]
    fn search_maps_to_search_graph_arguments() {
        let args = search_args(
            "home-alice-code-cersei",
            SearchInput {
                query: "tool registry".into(),
                path: Some("crates/cersei-tools".into()),
                limit: Some(7),
            },
        );

        assert_eq!(args["project"], "home-alice-code-cersei");
        assert_eq!(args["query"], "tool registry");
        assert_eq!(args["file_pattern"], "crates/cersei-tools");
        assert_eq!(args["limit"], 7);
    }

    #[test]
    fn trace_maps_to_trace_path_arguments() {
        let args = trace_args(
            "home-alice-code-cersei",
            "build_agent".into(),
            "outbound".into(),
            Some(4),
        );

        assert_eq!(args["project"], "home-alice-code-cersei");
        assert_eq!(args["function_name"], "build_agent");
        assert_eq!(args["mode"], "calls");
        assert_eq!(args["direction"], "outbound");
        assert_eq!(args["depth"], 4);
    }

    #[test]
    fn open_maps_to_get_code_snippet_arguments() {
        let args = open_args(
            "home-alice-code-cersei",
            "home-alice-code-cersei.crates.mimir-cli.src.agent.mod.build_agent".into(),
            Some(true),
        );

        assert_eq!(args["project"], "home-alice-code-cersei");
        assert_eq!(
            args["qualified_name"],
            "home-alice-code-cersei.crates.mimir-cli.src.agent.mod.build_agent"
        );
        assert_eq!(args["include_neighbors"], true);
    }
}
