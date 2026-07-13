use std::collections::BTreeSet;

use async_trait::async_trait;
use cersei_tools::{
    PermissionLevel, Tool, ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolPresentation,
    ToolResult, ToolRetryPolicy, ToolUseScope,
};
use cersei_types::{ContentBlock as ModelContentBlock, ImageSource, ProviderMetadata};
use rmcp::model::{
    CallToolResult, ContentBlock, ListResourceTemplatesResult, ListResourcesResult,
    ResourceContents, Tool as RemoteTool,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::runtime::{McpRuntime, McpServerStatus, resource_contents_text};

const DEFAULT_LIMIT: usize = 25;
const MAX_LIMIT: usize = 100;

pub(crate) struct McpTool {
    runtime: McpRuntime,
    servers: Option<BTreeSet<String>>,
    model_supports_vision: bool,
}

impl McpTool {
    #[must_use]
    pub(crate) fn new(runtime: McpRuntime) -> Self {
        Self {
            runtime,
            servers: None,
            model_supports_vision: false,
        }
    }

    pub(crate) fn presentation_for_input(input: &Value) -> ToolPresentation {
        let action = input
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("request");
        let server = input.get("server").and_then(Value::as_str);
        let tool = input.get("tool").and_then(Value::as_str);
        let summary = match (server, tool) {
            (Some(server), Some(tool)) => format!("{server}.{tool}"),
            (Some(server), None) => format!("{server}: {action}"),
            _ => action.to_string(),
        };
        ToolPresentation::new(ToolDisplayKind::Mcp)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Called MCP")
                    .error("MCP call failed"),
            )
            .with_summary(summary)
    }

    #[must_use]
    pub(crate) fn with_servers(mut self, servers: BTreeSet<String>) -> Self {
        self.servers = Some(servers);
        self
    }

    #[must_use]
    pub(crate) fn with_vision_support(mut self, supported: bool) -> Self {
        self.model_supports_vision = supported;
        self
    }

    fn allows_server(&self, name: &str) -> bool {
        self.servers
            .as_ref()
            .is_none_or(|servers| servers.contains(name))
    }

    fn require_server<'a>(&self, input: &'a GatewayInput) -> Result<&'a str, String> {
        let name = input
            .server
            .as_deref()
            .filter(|name| !name.trim().is_empty())
            .ok_or_else(|| "`server` is required for this action".to_string())?;
        if !self.allows_server(name) {
            return Err(format!(
                "MCP server `{name}` is outside this agent's configured scope"
            ));
        }
        if !self.runtime.server_exists(name) {
            return Err(format!("Unknown MCP server `{name}`"));
        }
        Ok(name)
    }

    async fn execute_action(&self, input: GatewayInput, ctx: &ToolContext) -> ToolResult {
        match input.action {
            Action::Status => self.status(),
            Action::Connect => {
                let server = match self.require_server(&input) {
                    Ok(server) => server,
                    Err(error) => return contract_error(error),
                };
                match self.runtime.connect_for_tool(server, ctx).await {
                    Ok(status) => json_success(&status_json(&status)),
                    Err(error) => runtime_error(error),
                }
            }
            Action::ListTools => self.list_tools(&input, ctx, None).await,
            Action::SearchTools => {
                let Some(query) = input
                    .query
                    .as_deref()
                    .filter(|query| !query.trim().is_empty())
                else {
                    return contract_error("`query` is required for search_tools");
                };
                self.list_tools(&input, ctx, Some(query)).await
            }
            Action::DescribeTool => self.describe_tool(&input, ctx).await,
            Action::CallTool => self.call_tool(&input, ctx).await,
            Action::ListResources => self.list_resources(&input, ctx).await,
            Action::ListResourceTemplates => self.list_resource_templates(&input, ctx).await,
            Action::ReadResource => self.read_resource(&input, ctx).await,
        }
    }

    fn status(&self) -> ToolResult {
        let statuses = self
            .runtime
            .status()
            .into_iter()
            .filter(|status| self.allows_server(&status.name))
            .map(|status| status_json(&status))
            .collect::<Vec<_>>();
        json_success(&json!({ "servers": statuses }))
    }

    async fn list_tools(
        &self,
        input: &GatewayInput,
        ctx: &ToolContext,
        query: Option<&str>,
    ) -> ToolResult {
        let server = match self.require_server(input) {
            Ok(server) => server,
            Err(error) => return contract_error(error),
        };
        let tools = match self.runtime.tools(server, ctx).await {
            Ok(tools) => tools,
            Err(error) => return runtime_error(error),
        };
        let mut tools = tools
            .into_iter()
            .filter_map(|tool| {
                query
                    .map_or(Some(0), |query| search_score(&tool, query))
                    .map(|score| (score, tool))
            })
            .collect::<Vec<_>>();
        tools.sort_by(|(left_score, left), (right_score, right)| {
            right_score
                .cmp(left_score)
                .then_with(|| left.name.cmp(&right.name))
        });
        let offset = input.offset.unwrap_or_default();
        let limit = bounded_limit(input.limit);
        let total = tools.len();
        let tools = tools
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|(_, tool)| remote_tool_json(&tool, false))
            .collect::<Vec<_>>();
        let instructions = self.runtime.instructions(server).await;
        json_success(&json!({
            "server": server,
            "server_instructions": instructions,
            "tools": tools,
            "total": total,
            "offset": offset,
            "has_more": offset.saturating_add(limit) < total,
        }))
    }

    async fn describe_tool(&self, input: &GatewayInput, ctx: &ToolContext) -> ToolResult {
        let server = match self.require_server(input) {
            Ok(server) => server,
            Err(error) => return contract_error(error),
        };
        let Some(tool_name) = input.tool.as_deref().filter(|name| !name.trim().is_empty()) else {
            return contract_error("`tool` is required for describe_tool");
        };
        let tools = match self.runtime.tools(server, ctx).await {
            Ok(tools) => tools,
            Err(error) => return runtime_error(error),
        };
        let Some(tool) = tools.into_iter().find(|tool| tool.name == tool_name) else {
            return contract_error(format!(
                "MCP server `{server}` does not advertise tool `{tool_name}`"
            ));
        };
        let instructions = self.runtime.instructions(server).await;
        json_success(&json!({
            "server": server,
            "server_instructions": instructions,
            "tool": remote_tool_json(&tool, true),
        }))
    }

    async fn call_tool(&self, input: &GatewayInput, ctx: &ToolContext) -> ToolResult {
        let server = match self.require_server(input) {
            Ok(server) => server,
            Err(error) => return contract_error(error),
        };
        let Some(tool) = input.tool.as_deref().filter(|name| !name.trim().is_empty()) else {
            return contract_error("`tool` is required for call_tool");
        };
        if ctx.tool_runtime.is_plan_mode(&ctx.session_id) {
            let server_opt_in = self.runtime.allow_in_plan_mode(server);
            let read_only = if server_opt_in {
                false
            } else {
                let tools = match self.runtime.tools(server, ctx).await {
                    Ok(tools) => tools,
                    Err(error) => return runtime_error(error),
                };
                advertised_read_only(&tools, tool)
            };
            if !plan_mode_call_allowed(server_opt_in, read_only) {
                return contract_error(format!(
                    "MCP tool `{server}.{tool}` is not advertised as read-only and cannot run in Plan Mode"
                ));
            }
        }
        let arguments = input.arguments.clone().unwrap_or_default();
        match self
            .runtime
            .call_tool(server, tool.to_string(), arguments, ctx)
            .await
        {
            Ok(result) => call_result(server, tool, result, self.model_supports_vision),
            Err(error) => runtime_error(error),
        }
    }

    async fn list_resources(&self, input: &GatewayInput, ctx: &ToolContext) -> ToolResult {
        let server = match self.require_server(input) {
            Ok(server) => server,
            Err(error) => return contract_error(error),
        };
        match self
            .runtime
            .list_resources(server, input.cursor.clone(), ctx)
            .await
        {
            Ok(result) => json_success(&resource_page_json(server, &result)),
            Err(error) => runtime_error(error),
        }
    }

    async fn list_resource_templates(&self, input: &GatewayInput, ctx: &ToolContext) -> ToolResult {
        let server = match self.require_server(input) {
            Ok(server) => server,
            Err(error) => return contract_error(error),
        };
        match self
            .runtime
            .list_resource_templates(server, input.cursor.clone(), ctx)
            .await
        {
            Ok(result) => json_success(&resource_template_page_json(server, &result)),
            Err(error) => runtime_error(error),
        }
    }

    async fn read_resource(&self, input: &GatewayInput, ctx: &ToolContext) -> ToolResult {
        let server = match self.require_server(input) {
            Ok(server) => server,
            Err(error) => return contract_error(error),
        };
        let Some(uri) = input.uri.as_deref().filter(|uri| !uri.trim().is_empty()) else {
            return contract_error("`uri` is required for read_resource");
        };
        match self
            .runtime
            .read_resource(server, uri.to_string(), ctx)
            .await
        {
            Ok(result) => ToolResult::success(resource_contents_text(&result.contents))
                .with_metadata(
                    json!({ "server": server, "uri": uri, "content_count": result.contents.len() }),
                ),
            Err(error) => runtime_error(error),
        }
    }
}

#[async_trait]
impl Tool for McpTool {
    fn name(&self) -> &str {
        super::TOOL_NAME
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Mcp
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        Self::presentation_for_input(input)
    }

    fn description(&self) -> &'static str {
        "Discover and call configured Model Context Protocol servers through one lazy gateway."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "status", "connect", "list_tools", "search_tools", "describe_tool",
                        "call_tool", "list_resources", "list_resource_templates", "read_resource"
                    ]
                },
                "server": { "type": "string", "description": "Configured MCP server name." },
                "tool": { "type": "string", "description": "Remote tool name." },
                "arguments": {
                    "type": "object",
                    "description": "Native JSON arguments for the remote tool.",
                    "additionalProperties": true
                },
                "query": { "type": "string", "description": "Lexical tool-search query." },
                "uri": { "type": "string", "description": "Resource URI to read." },
                "cursor": { "type": "string", "description": "Opaque server pagination cursor." },
                "offset": { "type": "integer", "minimum": 0 },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "description": "Local result limit for list_tools and search_tools. Resource pages are returned intact."
                }
            },
            "required": ["action"]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::AllModes
    }

    fn is_available(&self) -> bool {
        let configured = self.runtime.configured_names();
        self.servers.as_ref().map_or_else(
            || !configured.is_empty(),
            |servers| servers.iter().any(|server| configured.contains(server)),
        )
    }

    fn contract(&self) -> cersei_tools::ToolContract {
        cersei_tools::explicit_contract(
            self,
            "Discover and call configured MCP servers through one lazy gateway.",
            "Start with status, list_tools, or search_tools; use describe_tool before complex calls. Pass call_tool arguments as a native JSON object. Connections start only when needed and are shared by the current Mimir session. Plan Mode calls require either the remote read-only annotation or an explicit trusted-server opt-in.",
            &[
                r#"{"action":"status"}"#,
                r#"{"action":"search_tools","server":"github","query":"pull request"}"#,
                r#"{"action":"call_tool","server":"github","tool":"get_issue","arguments":{"number":42}}"#,
            ],
            "For an unknown tool, refresh with list_tools or search_tools. Connection and transport failures are terminal for the invocation; inspect status or reconnect before retrying a state-changing call.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input = match serde_json::from_value::<GatewayInput>(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid MCP input: {error}")),
        };
        self.execute_action(input, ctx).await
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GatewayInput {
    action: Action,
    #[serde(default)]
    server: Option<String>,
    #[serde(default)]
    tool: Option<String>,
    #[serde(default)]
    arguments: Option<Map<String, Value>>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    uri: Option<String>,
    #[serde(default)]
    cursor: Option<String>,
    #[serde(default)]
    offset: Option<usize>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Action {
    Status,
    Connect,
    ListTools,
    SearchTools,
    DescribeTool,
    CallTool,
    ListResources,
    ListResourceTemplates,
    ReadResource,
}

fn bounded_limit(limit: Option<usize>) -> usize {
    limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT)
}

fn search_score(tool: &RemoteTool, query: &str) -> Option<usize> {
    let query = query.trim().to_ascii_lowercase();
    let name = tool.name.to_ascii_lowercase();
    let description = tool
        .description
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let haystack = format!("{name} {description}");
    let terms = query.split_whitespace().collect::<Vec<_>>();
    if terms.is_empty() || !terms.iter().all(|term| haystack.contains(term)) {
        return None;
    }
    let score = usize::from(name == query) * 100
        + usize::from(name.starts_with(&query)) * 50
        + terms.iter().filter(|term| name.contains(**term)).count() * 10;
    Some(score)
}

fn advertised_read_only(tools: &[RemoteTool], name: &str) -> bool {
    tools.iter().any(|tool| {
        tool.name == name
            && tool
                .annotations
                .as_ref()
                .is_some_and(|annotations| annotations.read_only_hint == Some(true))
    })
}

const fn plan_mode_call_allowed(server_opt_in: bool, read_only: bool) -> bool {
    server_opt_in || read_only
}

fn resource_page_json(server: &str, result: &ListResourcesResult) -> Value {
    json!({
        "server": server,
        "resources": result.resources,
        "next_cursor": result.next_cursor,
    })
}

fn resource_template_page_json(server: &str, result: &ListResourceTemplatesResult) -> Value {
    json!({
        "server": server,
        "resource_templates": result.resource_templates,
        "next_cursor": result.next_cursor,
    })
}

fn remote_tool_json(tool: &RemoteTool, include_schema: bool) -> Value {
    let mut value = json!({
        "name": tool.name,
        "title": tool.title,
        "description": tool.description,
        "annotations": tool.annotations,
    });
    if include_schema && let Some(object) = value.as_object_mut() {
        object.insert(
            "input_schema".to_string(),
            Value::Object((*tool.input_schema).clone()),
        );
        if let Some(schema) = &tool.output_schema {
            object.insert(
                "output_schema".to_string(),
                Value::Object((**schema).clone()),
            );
        }
    }
    value
}

fn call_result(
    server: &str,
    tool: &str,
    result: CallToolResult,
    model_supports_vision: bool,
) -> ToolResult {
    let mut text = Vec::new();
    let mut model_content = Vec::new();
    for block in result.content {
        match block {
            ContentBlock::Text(content) => {
                text.push(content.text.clone());
                model_content.push(ModelContentBlock::Text {
                    text: content.text,
                    provider_metadata: ProviderMetadata::default(),
                });
            }
            ContentBlock::Image(image) => {
                text.push(format!("[image: {}]", image.mime_type));
                if model_supports_vision {
                    model_content.push(ModelContentBlock::Image {
                        source: ImageSource::base64(image.mime_type, image.data, None),
                    });
                }
            }
            ContentBlock::Audio(audio) => text.push(format!(
                "[audio content: {}, {} base64 characters]",
                audio.mime_type,
                audio.data.len()
            )),
            ContentBlock::Resource(resource) => {
                text.push(resource_contents_text(std::slice::from_ref(
                    &resource.resource,
                )));
                if let ResourceContents::TextResourceContents { text: content, .. } =
                    resource.resource
                {
                    model_content.push(ModelContentBlock::Text {
                        text: content,
                        provider_metadata: ProviderMetadata::default(),
                    });
                }
            }
            ContentBlock::ResourceLink(resource) => text.push(format!(
                "Resource: {}\nName: {}\n{}",
                resource.uri,
                resource.name,
                resource.description.unwrap_or_default()
            )),
            _ => text.push("[unsupported MCP content block]".to_string()),
        }
    }
    if let Some(structured) = &result.structured_content {
        let rendered =
            serde_json::to_string_pretty(structured).unwrap_or_else(|_| structured.to_string());
        text.push(format!("Structured result:\n{rendered}"));
        model_content.push(ModelContentBlock::Text {
            text: rendered,
            provider_metadata: ProviderMetadata::default(),
        });
    }
    if text.is_empty() {
        text.push("MCP tool completed without content.".to_string());
    }
    let content = text.join("\n\n");
    let mut tool_result = if result.is_error == Some(true) {
        ToolResult::error(content)
    } else {
        ToolResult::success(content)
    };
    tool_result = tool_result.with_metadata(json!({
        "mcp_server": server,
        "mcp_tool": tool,
        "structured_content": result.structured_content.as_ref().map(structured_content_shape),
    }));
    if !model_content.is_empty() {
        tool_result = tool_result.with_model_content(model_content);
    }
    tool_result
}

fn structured_content_shape(value: &Value) -> Value {
    match value {
        Value::Object(object) => json!({ "type": "object", "key_count": object.len() }),
        Value::Array(array) => json!({ "type": "array", "length": array.len() }),
        Value::String(_) => json!({ "type": "string" }),
        Value::Number(_) => json!({ "type": "number" }),
        Value::Bool(_) => json!({ "type": "boolean" }),
        Value::Null => json!({ "type": "null" }),
    }
}

fn status_json(status: &McpServerStatus) -> Value {
    json!({
        "name": status.name,
        "transport": status.transport,
        "state": status.state.as_str(),
        "tool_count": status.tool_count,
        "error": status.error,
    })
}

fn json_success(value: &Value) -> ToolResult {
    ToolResult::success(serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string()))
}

fn runtime_error(error: impl Into<String>) -> ToolResult {
    ToolResult::error(error.into())
}

fn contract_error(error: impl Into<String>) -> ToolResult {
    ToolResult::error(error.into()).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gateway_schema_keeps_native_arguments_open_and_envelope_closed() {
        let tool = McpTool::new(McpRuntime::empty());
        let schema = tool.input_schema();
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(
            schema["properties"]["arguments"]["additionalProperties"],
            true
        );
    }

    #[test]
    fn tool_search_requires_every_term_and_prefers_name_matches() {
        let issue = RemoteTool::new(
            "get_issue",
            "Read a GitHub issue",
            Map::<String, Value>::new(),
        );
        assert!(search_score(&issue, "github issue").is_some());
        assert!(search_score(&issue, "github pull request").is_none());
        assert!(search_score(&issue, "get_issue").unwrap_or_default() >= 100);
    }

    #[test]
    fn plan_mode_gate_requires_exact_read_only_annotation() {
        let read_only = RemoteTool::new("read", "Read", Map::<String, Value>::new())
            .with_annotations(rmcp::model::ToolAnnotations::new().read_only(true));
        let mutating = RemoteTool::new("write", "Write", Map::<String, Value>::new())
            .with_annotations(rmcp::model::ToolAnnotations::new().read_only(false));
        assert!(advertised_read_only(&[read_only, mutating], "read"));
        assert!(!advertised_read_only(&[], "read"));
        assert!(!advertised_read_only(
            &[RemoteTool::new(
                "read",
                "Unannotated",
                Map::<String, Value>::new()
            )],
            "read"
        ));
    }

    #[test]
    fn plan_mode_server_opt_in_allows_unannotated_tools() {
        assert!(plan_mode_call_allowed(true, false));
        assert!(plan_mode_call_allowed(false, true));
        assert!(!plan_mode_call_allowed(false, false));
    }

    #[test]
    fn structured_metadata_records_shape_without_values() {
        let shape = structured_content_shape(&json!({
            "token": "secret-value",
            "items": [1, 2, 3]
        }));
        assert_eq!(shape["type"], "object");
        assert_eq!(shape["key_count"], 2);
        assert!(!shape.to_string().contains("secret-value"));
    }

    #[test]
    fn gateway_identity_and_presentation_round_trip_in_tool_result_message() {
        let tool = McpTool::new(McpRuntime::empty());
        let input = json!({
            "action": "call_tool",
            "server": "ue",
            "tool": "blueprint"
        });
        let result = call_result(
            "ue",
            "blueprint",
            CallToolResult::success(vec![ContentBlock::text("compiled")]),
            false,
        )
        .with_default_presentation(tool.presentation(&input));
        let message = cersei_types::Message::tool_result_with_details(
            "call-1",
            "mcp",
            cersei_types::ToolResultContent::Text(result.content.clone()),
            result.is_error,
            result.details(),
        );

        let encoded = serde_json::to_string(&message).expect("message should serialize");
        let restored: cersei_types::Message =
            serde_json::from_str(&encoded).expect("message should deserialize");
        let restored = restored
            .as_tool_result()
            .expect("tool result should restore");
        let presentation =
            ToolPresentation::from_details(&restored.details).expect("presentation should restore");

        assert_eq!(restored.details["mcp_server"], "ue");
        assert_eq!(restored.details["mcp_tool"], "blueprint");
        assert_eq!(presentation.summary.as_deref(), Some("ue.blueprint"));
        assert_eq!(restored.display_content_text(), "compiled");
    }

    #[test]
    fn resource_page_preserves_all_records_when_returning_server_cursor() {
        let mut page = ListResourcesResult::with_all_items(vec![
            rmcp::model::Resource::new("file:///one", "one"),
            rmcp::model::Resource::new("file:///two", "two"),
        ]);
        page.next_cursor = Some("server-cursor".to_string());
        let value = resource_page_json("docs", &page);
        assert_eq!(value["resources"].as_array().map(Vec::len), Some(2));
        assert_eq!(value["next_cursor"], "server-cursor");
    }

    #[test]
    fn image_results_are_model_visible_only_for_vision_models() {
        let result = || CallToolResult::success(vec![ContentBlock::image("aGVsbG8=", "image/png")]);

        let text_only = call_result("images", "render", result(), false);
        assert!(text_only.content.contains("[image: image/png]"));
        assert!(text_only.model_content().is_none());

        let vision = call_result("images", "render", result(), true);
        assert!(vision.model_content().is_some_and(|blocks| {
            blocks
                .iter()
                .any(|block| matches!(block, ModelContentBlock::Image { .. }))
        }));
    }

    #[test]
    fn empty_runtime_status_is_terminal_and_does_not_connect() {
        let tool = McpTool::new(McpRuntime::empty());
        let result = tool.status();
        assert!(!result.is_error);
        assert!(result.content.contains("\"servers\": []"));
    }
}
