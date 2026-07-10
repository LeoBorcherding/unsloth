//! `fetch_url` tool: fetch and parse web page content.

use crate::tool_primitives::http as phttp;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolContract, ToolDisplayKind,
    ToolDisplayLabels, ToolPresentation, ToolResult,
};

pub struct WebFetchTool;

#[async_trait]
impl Tool for WebFetchTool {
    fn name(&self) -> &str {
        crate::tool_names::WEB_FETCH
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Web
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success("Fetched URL")
                .error("Fetch failed"),
        )
    }

    fn description(&self) -> &str {
        "Fetch a URL and return its content as readable text. HTML is converted to markdown."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Web
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "url": { "type": "string", "description": "The URL to fetch" },
                "max_chars": { "type": "integer", "description": "Max characters to return (default 50000)" }
            },
            "required": ["url"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Fetch a URL as readable text.",
            "Capability: fetches a URL and returns readable text for a specific page, including pages supplied by the user or URLs discovered elsewhere. Input is a URL plus optional max_chars to bound large pages. Output is page text or an HTTP/network error.",
            &[r#"{"url":"https://example.com/docs","max_chars":20000}"#],
            "If fetching fails, report the HTTP/network error or try a smaller max_chars when the page is large. Do not include credentials in URLs.",
        )
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            url: String,
            max_chars: Option<usize>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {}", e)),
        };

        let max_chars = input.max_chars.unwrap_or(50_000);

        match phttp::fetch_html(&input.url, max_chars, phttp::HttpOptions::default()).await {
            Ok(text) => {
                if text.len() >= max_chars {
                    ToolResult::success(format!(
                        "{}\n\n[Truncated: showing first {} chars]",
                        text, max_chars
                    ))
                } else {
                    ToolResult::success(text)
                }
            }
            Err(e) => ToolResult::error(format!("Fetch failed: {}", e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_schema() {
        let tool = WebFetchTool;
        let schema = tool.input_schema();
        assert!(schema["properties"]["url"].is_object());
        assert_eq!(tool.permission_level(), PermissionLevel::ReadOnly);
        assert_eq!(tool.category(), ToolCategory::Web);
    }
}
