//! `search_exa` tool: AI-powered web search via the Exa API (https://exa.ai).

use super::*;
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};

/// Environment variable for the Exa API key.
const EXA_API_KEY_ENV: &str = "EXA_API_KEY";
/// Exa search endpoint.
const EXA_SEARCH_URL: &str = "https://api.exa.ai/search";
/// Default number of Exa results when the model does not request a count.
const DEFAULT_NUM_RESULTS: usize = 10;
/// Exa's documented maximum result count for `/search`.
const MAX_NUM_RESULTS: usize = 100;
/// Exa's high-quality default search mode.
const DEFAULT_SEARCH_TYPE: &str = "auto";
/// Token-efficient default content for result previews.
const DEFAULT_CONTENT_MODE: &str = "highlights";

pub struct ExaSearchTool;

// ─── Request types ──────────────────────────────────────────────────────────

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ExaSearchRequest {
    query: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    r#type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_results: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    category: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    contents: Option<ExaContents>,
    #[serde(skip_serializing_if = "Option::is_none")]
    include_domains: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exclude_domains: Option<Vec<String>>,
    #[serde(rename = "startPublishedDate", skip_serializing_if = "Option::is_none")]
    published_after: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ExaContents {
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<ExaTextOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    highlights: Option<ExaHighlightsOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: Option<ExaSummaryOptions>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ExaTextOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    max_characters: Option<usize>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ExaHighlightsOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    max_characters: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    query: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ExaSummaryOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    query: Option<String>,
}

// ─── Response types ─────────────────────────────────────────────────────────

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExaSearchResponse {
    results: Vec<ExaResult>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExaResult {
    title: Option<String>,
    url: String,
    published_date: Option<String>,
    author: Option<String>,
    text: Option<String>,
    highlights: Option<Vec<String>>,
    summary: Option<String>,
}

// ─── Tool input ─────────────────────────────────────────────────────────────

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    query: String,
    search_type: Option<String>,
    num_results: Option<usize>,
    category: Option<String>,
    content_mode: Option<String>,
    max_characters: Option<usize>,
    include_domains: Option<Vec<String>>,
    exclude_domains: Option<Vec<String>>,
    published_after: Option<String>,
}

// ─── Tool implementation ────────────────────────────────────────────────────

#[async_trait]
impl Tool for ExaSearchTool {
    fn name(&self) -> &str {
        crate::tool_names::EXA_SEARCH
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Web
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Searching web for")
                .success("Searched web for")
                .no_matches("No web results for")
                .error("Web search failed"),
        )
    }

    fn description(&self) -> &str {
        "AI-powered web search using Exa (https://exa.ai). Use precise queries first; add \
         filters only when they directly match the request. Requires EXA_API_KEY environment variable."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn is_available(&self) -> bool {
        exa_api_key_from_env().is_some()
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Web
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query"
                },
                "search_type": {
                    "type": "string",
                    "description": "Search method. Use auto by default; use fast only when latency matters.",
                    "enum": ["auto", "neural", "fast"]
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 10, max 100)",
                    "minimum": 1,
                    "maximum": 100
                },
                "category": {
                    "type": "string",
                    "description": "Optional vertical search category. Use only for company, news, or people searches; omit for normal web searches, docs, code, products, or libraries.",
                    "enum": ["company", "news", "people"]
                },
                "content_mode": {
                    "type": "string",
                    "description": "Content to retrieve: text, highlights, summary, or all (default: highlights)",
                    "enum": ["text", "highlights", "summary", "all"]
                },
                "max_characters": {
                    "type": "integer",
                    "description": "Max characters for text/highlight content per result"
                },
                "include_domains": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Only include results from these domains"
                },
                "exclude_domains": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Exclude results from these domains"
                },
                "published_after": {
                    "type": "string",
                    "description": "Optional published-on-or-after cutoff for news or recent-content searches. YYYY-MM-DD is accepted. Omit for company searches."
                }
            },
            "required": ["query"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Search the web with Exa.",
            "Use search_exa for current public web information when EXA_API_KEY is configured. Start with query, num_results, and content_mode; add filters only when the user explicitly asks for a domain, recent/news cutoff, or company/news/people vertical. Do not set category for ordinary docs/code/library searches. Omit published_after for company searches.",
            &[
                r#"{"query":"Rust async cancellation patterns","num_results":5,"content_mode":"summary"}"#,
                r#"{"query":"Ratatui Termina backend","num_results":5,"content_mode":"summary"}"#,
                r#"{"query":"AI regulation news","category":"news","published_after":"2026-06-01","num_results":5,"content_mode":"summary"}"#,
                r#"{"query":"OpenAI company profile","category":"company","num_results":5,"content_mode":"summary"}"#,
            ],
            "If unavailable, EXA_API_KEY is not configured; use search_web if configured or fetch_url for a known URL. If Exa rejects filters, retry once with the same query and fewer optional filters instead of changing the user's question.",
        )
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        execute_exa_search(input, exa_api_key_from_env()).await
    }
}

async fn execute_exa_search(input: Value, api_key: Option<String>) -> ToolResult {
    let input: Input = match serde_json::from_value(input) {
        Ok(i) => i,
        Err(e) => return ToolResult::error(format!("Invalid input: {}", e)),
    };

    let api_key = match api_key {
        Some(k) if !k.is_empty() => k,
        _ => {
            return ToolResult::error(format!(
                "Exa search requires {}. Get a key at https://dashboard.exa.ai/api-keys",
                EXA_API_KEY_ENV
            ));
        }
    };

    let (request_body, num_results) = build_request_body(input);

    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
    {
        Ok(c) => c,
        Err(e) => return ToolResult::error(format!("HTTP client error: {}", e)),
    };

    let response = match client
        .post(EXA_SEARCH_URL)
        .header("x-api-key", &api_key)
        .header("x-exa-integration", "cersei")
        .header("Content-Type", "application/json")
        .json(&request_body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return ToolResult::error(format!("Exa search request failed: {}", e)),
    };

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return ToolResult::error(format!("Exa API error ({}): {}", status, body));
    }

    let exa_response: ExaSearchResponse = match response.json().await {
        Ok(r) => r,
        Err(e) => return ToolResult::error(format!("Failed to parse Exa response: {}", e)),
    };

    let output = format_results(&exa_response.results, num_results);

    if output.is_empty() {
        ToolResult::success(format!("No results found for: {}", request_body.query))
    } else {
        ToolResult::success(output)
    }
}

fn exa_api_key_from_env() -> Option<String> {
    std::env::var(EXA_API_KEY_ENV)
        .ok()
        .filter(|key| !key.is_empty())
}

fn build_request_body(input: Input) -> (ExaSearchRequest, usize) {
    let num_results = input
        .num_results
        .unwrap_or(DEFAULT_NUM_RESULTS)
        .clamp(1, MAX_NUM_RESULTS);
    let category = normalize_category(input.category);
    let published_after = if category.as_deref() == Some("company") {
        None
    } else {
        normalize_published_after(input.published_after)
    };

    (
        ExaSearchRequest {
            query: input.query,
            r#type: Some(normalize_search_type(input.search_type)),
            num_results: Some(num_results),
            category,
            contents: Some(build_contents(
                normalize_content_mode(input.content_mode.as_deref()),
                input.max_characters,
            )),
            include_domains: input.include_domains,
            exclude_domains: input.exclude_domains,
            published_after,
        },
        num_results,
    )
}

fn normalize_search_type(search_type: Option<String>) -> String {
    let normalized = search_type
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| DEFAULT_SEARCH_TYPE.to_string());
    if matches!(normalized.as_str(), "auto" | "neural" | "fast") {
        normalized
    } else {
        DEFAULT_SEARCH_TYPE.to_string()
    }
}

fn normalize_content_mode(content_mode: Option<&str>) -> &'static str {
    match content_mode.map(str::trim) {
        Some("text") => "text",
        Some("summary") => "summary",
        Some("all") => "all",
        _ => DEFAULT_CONTENT_MODE,
    }
}

fn normalize_category(category: Option<String>) -> Option<String> {
    let category = category?.trim().to_ascii_lowercase();
    matches!(category.as_str(), "company" | "news" | "people").then_some(category)
}

fn normalize_published_after(date: Option<String>) -> Option<String> {
    let date = date?;
    let date = date.trim();
    if date.is_empty() {
        return None;
    }

    if let Ok(parsed) = DateTime::parse_from_rfc3339(date) {
        return Some(format_exa_datetime(parsed.with_timezone(&Utc)));
    }

    let parsed = NaiveDate::parse_from_str(date, "%Y-%m-%d").ok()?;
    let datetime = parsed.and_hms_milli_opt(0, 0, 0, 0)?;
    Some(format_exa_datetime(DateTime::from_naive_utc_and_offset(
        datetime, Utc,
    )))
}

fn format_exa_datetime(datetime: DateTime<Utc>) -> String {
    datetime.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string()
}

/// Build the `contents` object based on the requested content mode.
fn build_contents(mode: &str, max_characters: Option<usize>) -> ExaContents {
    match mode {
        "text" => ExaContents {
            text: Some(ExaTextOptions { max_characters }),
            highlights: None,
            summary: None,
        },
        "highlights" => ExaContents {
            text: None,
            highlights: Some(ExaHighlightsOptions {
                max_characters,
                query: None,
            }),
            summary: None,
        },
        "summary" => ExaContents {
            text: None,
            highlights: None,
            summary: Some(ExaSummaryOptions { query: None }),
        },
        // "all" — request text, highlights, and summary together
        _ => ExaContents {
            text: Some(ExaTextOptions { max_characters }),
            highlights: Some(ExaHighlightsOptions {
                max_characters,
                query: None,
            }),
            summary: Some(ExaSummaryOptions { query: None }),
        },
    }
}

/// Format search results into readable markdown text.
fn format_results(results: &[ExaResult], limit: usize) -> String {
    let mut output = String::new();
    for (i, result) in results.iter().enumerate().take(limit) {
        let title = result.title.as_deref().unwrap_or("(no title)");
        output.push_str(&format!("{}. **{}**\n", i + 1, title));
        output.push_str(&format!("   {}\n", result.url));

        if let Some(author) = &result.author
            && !author.is_empty()
        {
            output.push_str(&format!("   Author: {}\n", author));
        }
        if let Some(date) = &result.published_date
            && !date.is_empty()
        {
            output.push_str(&format!("   Published: {}\n", date));
        }

        // Content: cascade through summary -> highlights -> text
        let snippet = extract_snippet(result);
        if !snippet.is_empty() {
            output.push_str(&format!("   {}\n", snippet));
        }

        output.push('\n');
    }
    output
}

/// Extract the best available snippet from a result, cascading through
/// summary, highlights, and text fields.
fn extract_snippet(result: &ExaResult) -> String {
    if let Some(summary) = &result.summary
        && !summary.is_empty()
    {
        return summary.clone();
    }
    if let Some(highlights) = &result.highlights {
        let joined = highlights.join(" ... ");
        if !joined.is_empty() {
            return joined;
        }
    }
    if let Some(text) = &result.text
        && !text.is_empty()
    {
        // Truncate long text to a reasonable snippet length
        let max_snippet = 500;
        if text.len() > max_snippet {
            return format!("{}...", &text[..max_snippet]);
        }
        return text.clone();
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_schema() {
        let tool = ExaSearchTool;
        assert!(tool.input_schema()["properties"]["query"].is_object());
        assert_eq!(tool.category(), ToolCategory::Web);
        assert_eq!(tool.permission_level(), PermissionLevel::ReadOnly);
        assert_eq!(tool.name(), crate::tool_names::EXA_SEARCH);
    }

    #[test]
    fn contract_describes_safe_filter_usage() {
        let tool = ExaSearchTool;
        let contract = tool.contract();
        let documentation = contract.render_documentation();
        let provider_description = contract.to_definition().description;

        for text in [&documentation, &provider_description] {
            assert!(text.contains("published_after"));
            assert!(text.contains("Do not set category for ordinary docs/code/library searches"));
            assert!(text.contains("Omit published_after for company searches"));
        }
        assert!(
            contract
                .examples
                .iter()
                .any(|example| example.contains("Ratatui Termina backend"))
        );

        let schema = tool.input_schema();
        assert_eq!(schema["additionalProperties"].as_bool(), Some(false));
        let properties = schema["properties"]
            .as_object()
            .expect("schema properties should be an object");
        let mut property_names = properties.keys().map(String::as_str).collect::<Vec<_>>();
        property_names.sort_unstable();
        assert_eq!(
            property_names,
            vec![
                "category",
                "content_mode",
                "exclude_domains",
                "include_domains",
                "max_characters",
                "num_results",
                "published_after",
                "query",
                "search_type",
            ]
        );

        let categories = schema["properties"]["category"]["enum"]
            .as_array()
            .expect("category enum should be an array")
            .iter()
            .map(|value| value.as_str().expect("category values should be strings"))
            .collect::<Vec<_>>();
        assert_eq!(categories, vec!["company", "news", "people"]);
    }

    #[test]
    fn request_body_uses_defaults_and_published_after() {
        let (request, count) = build_request_body(Input {
            query: "ai regulation news".to_string(),
            search_type: Some("invalid".to_string()),
            num_results: Some(0),
            category: Some("news".to_string()),
            content_mode: Some("bad".to_string()),
            max_characters: None,
            include_domains: None,
            exclude_domains: None,
            published_after: Some("2026-06-01".to_string()),
        });
        let request = serde_json::to_value(request).expect("request should serialize");

        assert_eq!(count, 1);
        assert_eq!(
            request["startPublishedDate"].as_str(),
            Some("2026-06-01T00:00:00.000Z")
        );
        assert_eq!(request["type"].as_str(), Some("auto"));
        assert_eq!(request["category"].as_str(), Some("news"));
    }

    #[test]
    fn company_request_omits_published_after() {
        let (request, count) = build_request_body(Input {
            query: "OpenAI company profile".to_string(),
            search_type: None,
            num_results: Some(5),
            category: Some("company".to_string()),
            content_mode: Some("summary".to_string()),
            max_characters: None,
            include_domains: None,
            exclude_domains: None,
            published_after: Some("2026-06-01".to_string()),
        });
        let request = serde_json::to_value(request).expect("request should serialize");

        assert_eq!(count, 5);
        assert_eq!(request["category"].as_str(), Some("company"));
        assert!(request.get("startPublishedDate").is_none());
    }

    #[test]
    fn removed_filter_fields_are_rejected() {
        let removed_filter_error = serde_json::from_value::<Input>(serde_json::json!({
            "query": "rust",
            "removed_filter": true
        }))
        .err()
        .expect("removed field should be rejected")
        .to_string();

        assert!(removed_filter_error.contains("unknown field `removed_filter`"));
    }

    #[test]
    fn availability_tracks_exa_api_key() {
        let _guard = ENV_LOCK.lock().expect("env lock should not be poisoned");
        let previous = std::env::var_os(EXA_API_KEY_ENV);
        let tool = ExaSearchTool;

        // SAFETY: This test serializes environment mutation and restores the
        // original value before releasing the lock.
        unsafe {
            std::env::remove_var(EXA_API_KEY_ENV);
            assert!(!tool.is_available());

            std::env::set_var(EXA_API_KEY_ENV, "key");
            assert!(tool.is_available());

            match previous {
                Some(value) => std::env::set_var(EXA_API_KEY_ENV, value),
                None => std::env::remove_var(EXA_API_KEY_ENV),
            }
        }
    }

    #[test]
    fn test_parse_response() {
        let json = serde_json::json!({
            "requestId": "test-123",
            "results": [
                {
                    "title": "Rust Programming Language",
                    "url": "https://www.rust-lang.org",
                    "publishedDate": "2024-01-15",
                    "author": "Rust Team",
                    "text": "Rust is a systems programming language focused on safety.",
                    "highlights": ["Rust is focused on safety", "zero-cost abstractions"],
                    "summary": "Overview of the Rust programming language."
                },
                {
                    "title": "Learn Rust",
                    "url": "https://doc.rust-lang.org/book/",
                    "publishedDate": null,
                    "author": null,
                    "text": null,
                    "highlights": null,
                    "summary": null
                }
            ]
        });

        let response: ExaSearchResponse = serde_json::from_value(json).unwrap();
        assert_eq!(response.results.len(), 2);

        let first = &response.results[0];
        assert_eq!(first.title.as_deref(), Some("Rust Programming Language"));
        assert_eq!(first.url, "https://www.rust-lang.org");
        assert_eq!(first.author.as_deref(), Some("Rust Team"));
        assert!(first.highlights.is_some());
        assert_eq!(first.highlights.as_ref().unwrap().len(), 2);
        assert_eq!(
            first.summary.as_deref(),
            Some("Overview of the Rust programming language.")
        );

        // Second result has all optional fields as None
        let second = &response.results[1];
        assert_eq!(second.title.as_deref(), Some("Learn Rust"));
        assert!(second.text.is_none());
        assert!(second.highlights.is_none());
        assert!(second.summary.is_none());
    }

    #[test]
    fn test_snippet_fallback_summary_first() {
        let result = ExaResult {
            title: Some("Test".into()),
            url: "https://example.com".into(),
            published_date: None,
            author: None,
            text: Some("Full text here".into()),
            highlights: Some(vec!["A highlight".into()]),
            summary: Some("A summary".into()),
        };
        assert_eq!(extract_snippet(&result), "A summary");
    }

    #[test]
    fn test_snippet_fallback_highlights_second() {
        let result = ExaResult {
            title: Some("Test".into()),
            url: "https://example.com".into(),
            published_date: None,
            author: None,
            text: Some("Full text here".into()),
            highlights: Some(vec!["First highlight".into(), "Second highlight".into()]),
            summary: None,
        };
        assert_eq!(
            extract_snippet(&result),
            "First highlight ... Second highlight"
        );
    }

    #[test]
    fn test_snippet_fallback_text_last() {
        let result = ExaResult {
            title: Some("Test".into()),
            url: "https://example.com".into(),
            published_date: None,
            author: None,
            text: Some("Only text available".into()),
            highlights: None,
            summary: None,
        };
        assert_eq!(extract_snippet(&result), "Only text available");
    }

    #[test]
    fn test_snippet_empty_when_nothing() {
        let result = ExaResult {
            title: Some("Test".into()),
            url: "https://example.com".into(),
            published_date: None,
            author: None,
            text: None,
            highlights: None,
            summary: None,
        };
        assert_eq!(extract_snippet(&result), "");
    }

    #[test]
    fn test_snippet_text_truncation() {
        let long_text = "a".repeat(600);
        let result = ExaResult {
            title: Some("Test".into()),
            url: "https://example.com".into(),
            published_date: None,
            author: None,
            text: Some(long_text),
            highlights: None,
            summary: None,
        };
        let snippet = extract_snippet(&result);
        assert!(snippet.ends_with("..."));
        assert_eq!(snippet.len(), 503); // 500 chars + "..."
    }

    #[test]
    fn test_build_contents_text_mode() {
        let contents = build_contents("text", Some(1000));
        assert!(contents.text.is_some());
        assert!(contents.highlights.is_none());
        assert!(contents.summary.is_none());
        assert_eq!(contents.text.unwrap().max_characters, Some(1000));
    }

    #[test]
    fn test_build_contents_highlights_mode() {
        let contents = build_contents("highlights", None);
        assert!(contents.text.is_none());
        assert!(contents.highlights.is_some());
        assert!(contents.summary.is_none());
    }

    #[test]
    fn test_build_contents_summary_mode() {
        let contents = build_contents("summary", None);
        assert!(contents.text.is_none());
        assert!(contents.highlights.is_none());
        assert!(contents.summary.is_some());
    }

    #[test]
    fn test_build_contents_all_mode() {
        let contents = build_contents("all", Some(500));
        assert!(contents.text.is_some());
        assert!(contents.highlights.is_some());
        assert!(contents.summary.is_some());
    }

    #[test]
    fn test_format_results_empty() {
        let results: Vec<ExaResult> = vec![];
        assert_eq!(format_results(&results, 10), "");
    }

    #[test]
    fn test_format_results_with_metadata() {
        let results = vec![ExaResult {
            title: Some("Test Page".into()),
            url: "https://example.com".into(),
            published_date: Some("2024-06-01".into()),
            author: Some("Jane Doe".into()),
            text: None,
            highlights: Some(vec!["key insight".into()]),
            summary: None,
        }];
        let output = format_results(&results, 10);
        assert!(output.contains("**Test Page**"));
        assert!(output.contains("https://example.com"));
        assert!(output.contains("Author: Jane Doe"));
        assert!(output.contains("Published: 2024-06-01"));
        assert!(output.contains("key insight"));
    }

    #[tokio::test]
    async fn test_disabled_without_api_key() {
        let result = execute_exa_search(serde_json::json!({"query": "test"}), None).await;
        assert!(result.is_error);
        assert!(result.content.contains("EXA_API_KEY"));
    }
}
