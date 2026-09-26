use std::collections::BTreeSet;

use base64::Engine as _;

use async_trait::async_trait;
use mimir_tools::{
    PermissionLevel, Tool, ToolContext, ToolDisplayKind, ToolPresentation, ToolResult,
    ToolRetryPolicy, ToolUseScope,
};
use mimir_types::{
    ContentBlock as ModelContentBlock, DisplayContent, ImageSource, bounded_display_content,
};
use rmcp::model::{
    CallToolResult, ContentBlock, EmbeddedResource, ListResourceTemplatesResult,
    ListResourcesResult, ResourceContents, Tool as RemoteTool,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::observability::{redact_text, redact_value};

use super::runtime::{McpRuntime, McpServerStatus};

const DEFAULT_LIMIT: usize = 25;
const MAX_LIMIT: usize = 100;

const MAX_DISPLAY_BINARY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug)]
pub(crate) struct McpToolAccess {
    servers: Option<BTreeSet<String>>,
    model_supports_vision: bool,
}

impl McpToolAccess {
    #[must_use]
    pub(crate) const fn all(model_supports_vision: bool) -> Self {
        Self {
            servers: None,
            model_supports_vision,
        }
    }

    #[must_use]
    pub(crate) fn named(servers: BTreeSet<String>, model_supports_vision: bool) -> Self {
        Self {
            servers: Some(servers),
            model_supports_vision,
        }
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
}

pub(crate) struct McpTool {
    runtime: McpRuntime,
}

impl McpTool {
    #[must_use]
    pub(crate) fn new(runtime: McpRuntime) -> Self {
        Self { runtime }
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
        let title = match action {
            "call_tool" => format!("MCP {summary}"),
            "read_resource" => format!(
                "Read MCP resource: {}",
                input.get("uri").and_then(Value::as_str).unwrap_or(&summary)
            ),
            "status" => "Check MCP status".into(),
            "search_tools" => "Search MCP tools".into(),
            "describe_tool" => format!("Describe MCP {summary}"),
            "list_resources" => "List MCP resources".into(),
            "list_resource_templates" => "List MCP resource templates".into(),
            _ => "List MCP tools".into(),
        };
        ToolPresentation::new(ToolDisplayKind::Mcp, title).with_summary(summary)
    }

    fn access(ctx: &ToolContext) -> Result<std::sync::Arc<McpToolAccess>, String> {
        ctx.extensions
            .get::<McpToolAccess>()
            .ok_or_else(|| "MCP access is not enabled for this agent".to_string())
    }

    fn require_server<'a>(
        &self,
        input: &'a GatewayInput,
        ctx: &ToolContext,
    ) -> Result<&'a str, String> {
        let access = Self::access(ctx)?;
        let name = input
            .server
            .as_deref()
            .filter(|name| !name.trim().is_empty())
            .ok_or_else(|| "`server` is required for this action".to_string())?;
        if !access.allows_server(name) {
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
            Action::Status => self.status(ctx),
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

    fn status(&self, ctx: &ToolContext) -> ToolResult {
        let access = match Self::access(ctx) {
            Ok(access) => access,
            Err(error) => return contract_error(error),
        };
        self.status_for_access(&access)
    }

    fn status_for_access(&self, access: &McpToolAccess) -> ToolResult {
        let statuses = self
            .runtime
            .status()
            .into_iter()
            .filter(|status| access.allows_server(&status.name))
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
        let server = match self.require_server(input, ctx) {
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
        let server = match self.require_server(input, ctx) {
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
        let server = match self.require_server(input, ctx) {
            Ok(server) => server,
            Err(error) => return contract_error(error),
        };
        let Some(tool) = input.tool.as_deref().filter(|name| !name.trim().is_empty()) else {
            return contract_error("`tool` is required for call_tool");
        };
        let arguments = input.arguments.clone().unwrap_or_default();
        match self
            .runtime
            .call_tool(server, tool.to_string(), arguments, ctx)
            .await
        {
            Ok(result) => call_result(
                server,
                tool,
                result,
                Self::access(ctx).is_ok_and(|access| access.model_supports_vision),
            ),
            Err(error) => runtime_error(error),
        }
    }

    async fn list_resources(&self, input: &GatewayInput, ctx: &ToolContext) -> ToolResult {
        let server = match self.require_server(input, ctx) {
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
        let server = match self.require_server(input, ctx) {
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
        let server = match self.require_server(input, ctx) {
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
            Ok(result) => call_result(
                server,
                "read_resource",
                CallToolResult::success(
                    result
                        .contents
                        .into_iter()
                        .map(|resource| ContentBlock::Resource(EmbeddedResource::new(resource)))
                        .collect(),
                ),
                Self::access(ctx).is_ok_and(|access| access.model_supports_vision),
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

    fn presentation(&self, input: &Value) -> ToolPresentation {
        Self::presentation_for_input(input)
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "status", "list_tools", "search_tools", "describe_tool",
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
        !self.runtime.configured_names().is_empty()
    }

    fn contract(&self) -> mimir_tools::ToolContract {
        mimir_tools::explicit_contract(
            self,
            "Discover and call configured MCP servers through one shared gateway.",
            "Configured servers begin connecting when Mimir starts, and gateway actions join or recover the shared session as needed. Start with status, list_tools, or search_tools; use describe_tool before complex calls. Pass call_tool arguments as a native JSON object. MCP calls are unrestricted by Plan Mode; review configured servers and remote tools before invoking them.",
            &[
                r#"{"action":"status"}"#,
                r#"{"action":"search_tools","server":"github","query":"pull request"}"#,
                r#"{"action":"call_tool","server":"github","tool":"get_issue","arguments":{"number":42}}"#,
            ],
            "For an unknown tool, refresh with list_tools or search_tools. Connection and transport failures are terminal for the invocation; inspect status before retrying a state-changing call. Later gateway actions re-establish a closed session automatically, and the user can force replacement with /mcp reconnect [server].",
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
    let mut display = Vec::new();
    for block in result.content {
        match block {
            ContentBlock::Text(content) => {
                display.push(DisplayContent::text(redact_text(&content.text)));
                text.push(content.text);
            }
            ContentBlock::Image(image) => {
                text.push(format!("[image: {}]", image.mime_type));
                if valid_binary(&image.data, Some(&image.mime_type), true).is_some() {
                    let source = ImageSource::base64(image.mime_type, image.data, None);
                    if model_supports_vision {
                        model_content.push(ModelContentBlock::Image {
                            source: source.clone(),
                        });
                    }
                    display.push(DisplayContent::Image { source });
                } else {
                    display.push(DisplayContent::text("[invalid or oversized MCP image]"));
                }
            }
            ContentBlock::Audio(audio) => {
                text.push(format!(
                    "[audio content: {}, {} base64 characters]",
                    audio.mime_type,
                    audio.data.len()
                ));
                if valid_binary(&audio.data, Some(&audio.mime_type), false).is_some() {
                    display.push(DisplayContent::Audio {
                        data: audio.data,
                        mime_type: redact_text(&audio.mime_type),
                    });
                } else {
                    display.push(DisplayContent::text("[invalid or oversized MCP audio]"));
                }
            }
            ContentBlock::Resource(resource) => match resource.resource {
                ResourceContents::TextResourceContents {
                    uri,
                    mime_type,
                    text: resource_text,
                    ..
                } => {
                    text.push(format!(
                        "Resource: {uri}\nContent-Type: {}\n\n{resource_text}",
                        mime_type.as_deref().unwrap_or("text/plain")
                    ));
                    display.push(DisplayContent::ResourceText {
                        uri: redact_text(&uri),
                        mime_type: mime_type.map(|value| redact_text(&value)),
                        text: redact_text(&resource_text),
                    });
                }
                ResourceContents::BlobResourceContents {
                    uri,
                    mime_type,
                    blob,
                    ..
                } => {
                    text.push(format!(
                        "Resource: {uri}\nContent-Type: {}\n\n[base64 data: {} characters]",
                        mime_type.as_deref().unwrap_or("application/octet-stream"),
                        blob.len()
                    ));
                    if valid_binary(&blob, mime_type.as_deref(), false).is_some() {
                        if model_supports_vision
                            && mime_type
                                .as_deref()
                                .is_some_and(|value| value.starts_with("image/"))
                        {
                            model_content.push(ModelContentBlock::Image {
                                source: ImageSource::base64(
                                    mime_type.clone().unwrap_or_default(),
                                    blob.clone(),
                                    None,
                                ),
                            });
                        }
                        display.push(DisplayContent::ResourceBlob {
                            uri: redact_text(&uri),
                            mime_type: mime_type.map(|value| redact_text(&value)),
                            blob,
                        });
                    } else {
                        display.push(DisplayContent::text(format!(
                            "[invalid or oversized binary MCP resource: {}]",
                            redact_text(&uri)
                        )));
                    }
                }
                _ => {
                    text.push("[unsupported MCP resource content]".into());
                    display.push(DisplayContent::text("[unsupported MCP resource content]"));
                }
            },
            ContentBlock::ResourceLink(resource) => {
                text.push(format!(
                    "Resource: {}\nName: {}\n{}",
                    resource.uri,
                    resource.name,
                    resource.description.as_deref().unwrap_or_default()
                ));
                display.push(DisplayContent::ResourceLink {
                    uri: redact_text(&resource.uri),
                    name: redact_text(&resource.name),
                    title: resource.title.map(|value| redact_text(&value)),
                    description: resource.description.map(|value| redact_text(&value)),
                    mime_type: resource.mime_type.map(|value| redact_text(&value)),
                    size: resource.size,
                });
            }
            _ => {
                text.push("[unsupported MCP content block]".into());
                display.push(DisplayContent::text("[unsupported MCP content block]"));
            }
        }
    }
    if let Some(structured) = &result.structured_content {
        let rendered =
            serde_json::to_string_pretty(structured).unwrap_or_else(|_| structured.to_string());
        text.push(format!("Structured result:\n{rendered}"));
        let safe = redact_value(structured);
        let safe = serde_json::to_string_pretty(&safe).unwrap_or_else(|_| safe.to_string());
        display.push(DisplayContent::text(format!("Structured result:\n{safe}")));
    }
    if text.is_empty() {
        text.push("MCP tool completed without content.".into());
    }
    let content = text.join("\n\n");
    let mut tool_result = if result.is_error == Some(true) {
        ToolResult::error(content)
    } else {
        ToolResult::success(content)
    }
    .with_metadata(json!({
        "mcp_server": server, "mcp_tool": tool,
        "structured_content": result.structured_content.as_ref().map(structured_content_shape),
    }))
    .with_display_content(bounded_display_content(display));
    if !model_content.is_empty() {
        tool_result = tool_result.with_model_content(model_content);
    }
    tool_result
}

fn valid_binary(data: &str, mime_type: Option<&str>, require_image: bool) -> Option<usize> {
    let is_image = mime_type.is_some_and(|value| value.starts_with("image/"));
    if require_image && !is_image {
        return None;
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(data)
        .ok()?;
    if decoded.is_empty() || decoded.len() > MAX_DISPLAY_BINARY_BYTES {
        return None;
    }
    if is_image && !valid_image(&decoded, mime_type?) {
        return None;
    }
    Some(decoded.len())
}

fn valid_image(bytes: &[u8], mime_type: &str) -> bool {
    let expected = match mime_type {
        "image/png" => image::ImageFormat::Png,
        "image/jpeg" => image::ImageFormat::Jpeg,
        "image/webp" => image::ImageFormat::WebP,
        _ => return false,
    };
    image::guess_format(bytes).is_ok_and(|format| format == expected)
        && image::load_from_memory_with_format(bytes, expected).is_ok()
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

    fn test_png_base64() -> String {
        let image = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([0, 0, 0, 255]),
        ));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image
            .write_to(&mut bytes, image::ImageFormat::Png)
            .expect("test PNG should encode");
        base64::engine::general_purpose::STANDARD.encode(bytes.into_inner())
    }

    #[test]
    fn gateway_schema_keeps_native_arguments_open_and_envelope_closed() {
        let tool = McpTool::new(McpRuntime::empty());
        let schema = tool.input_schema();
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(
            schema["properties"]["arguments"]["additionalProperties"],
            true
        );
        assert!(
            !schema["properties"]["action"]["enum"]
                .as_array()
                .is_some_and(|actions| actions.iter().any(|action| action == "connect"))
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
    fn gateway_remains_execute_classified_and_available_in_all_modes() {
        let tool = McpTool::new(McpRuntime::empty());

        assert_eq!(tool.permission_level(), PermissionLevel::Execute);
        assert_eq!(tool.use_scope(), ToolUseScope::AllModes);
        assert!(tool.contract().usage.contains("unrestricted by Plan Mode"));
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
        );
        let presentation = result.presentation.as_ref().map_or_else(
            || tool.presentation(&input),
            |overrides| overrides.resolve(tool.presentation(&input)),
        );
        let message = mimir_types::Message::ToolResult(mimir_types::ToolResultMessage {
            tool_call_id: "call-1".into(),
            tool_name: "mcp".into(),
            invocation_id: Some("invocation-1".into()),
            presentation: Some(presentation),
            display_content: result.display_content.clone(),
            content: mimir_types::ToolResultContent::Text(result.content.clone()),
            is_error: result.is_error,
            details: result.details(),
        });

        let encoded = serde_json::to_string(&message).expect("message should serialize");
        let restored: mimir_types::Message =
            serde_json::from_str(&encoded).expect("message should deserialize");
        let restored = restored
            .as_tool_result()
            .expect("tool result should restore");
        let presentation = restored
            .presentation
            .as_ref()
            .expect("presentation should restore");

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
        let result =
            || CallToolResult::success(vec![ContentBlock::image(test_png_base64(), "image/png")]);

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
    fn rich_result_projection_keeps_each_typed_public_block_once() {
        let mut remote = CallToolResult::success(vec![
            ContentBlock::text("PUBLIC_MCP_SENTINEL"),
            ContentBlock::image(test_png_base64(), "image/png"),
            ContentBlock::Resource(EmbeddedResource::new(
                ResourceContents::TextResourceContents {
                    uri: "memory://fixture".to_string(),
                    mime_type: Some("text/plain".to_string()),
                    text: "embedded fixture".to_string(),
                    meta: None,
                },
            )),
            ContentBlock::ResourceLink(
                rmcp::model::Resource::new("memory://linked", "linked")
                    .with_description("linked fixture"),
            ),
        ]);
        remote.structured_content = Some(json!({
            "password": "structured-secret-value",
            "count": 2,
        }));

        let result = call_result("fixture", "rich", remote, false);
        let details = result.details();
        let serialized_details = serde_json::to_string(&details).expect("details should serialize");
        assert!(!serialized_details.contains("structured-secret-value"));
        let serialized_display = serde_json::to_string(&result.display_content)
            .expect("public content should serialize");
        assert!(!serialized_display.contains("structured-secret-value"));
        assert!(serialized_display.contains("[redacted]"));

        let display = &result.display_content;
        assert_eq!(
            display
                .iter()
                .filter(|block| matches!(block, DisplayContent::Text { text } if text == "PUBLIC_MCP_SENTINEL"))
                .count(),
            1
        );
        assert!(
            display
                .iter()
                .any(|block| matches!(block, DisplayContent::Image { .. }))
        );
        assert!(
            display
                .iter()
                .any(|block| matches!(block, DisplayContent::ResourceText { .. }))
        );
        assert!(
            display
                .iter()
                .any(|block| matches!(block, DisplayContent::ResourceLink { .. }))
        );
        let diagnostic = &details;
        assert!(
            !serde_json::to_string(&diagnostic)
                .expect("diagnostic output should serialize")
                .contains("aGVsbG8=")
        );
    }

    #[test]
    fn empty_runtime_status_is_terminal_and_does_not_connect() {
        let tool = McpTool::new(McpRuntime::empty());
        let result = tool.status_for_access(&McpToolAccess::all(false));
        assert!(!result.is_error);
        assert!(result.content.contains("\"servers\": []"));
    }

    #[test]
    fn malformed_mcp_image_is_not_attached_to_model_content() {
        let result = call_result(
            "images",
            "broken",
            CallToolResult::success(vec![ContentBlock::image("aGVsbG8=", "image/png")]),
            true,
        );

        assert!(result.model_content().is_none());
        assert!(result.display_content.iter().any(
            |block| matches!(block, DisplayContent::Text { text } if text == "[invalid or oversized MCP image]")
        ));
    }
}
