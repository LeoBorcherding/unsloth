//! `web_search` tool backed by Perplexity, Exa, or a Brave-compatible API.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolDisplayLabels,
    ToolPresentation, ToolResult,
};

/// Environment variable for the Perplexity Search API key.
const PERPLEXITY_API_KEY_ENV: &str = "PERPLEXITY_API_KEY";
/// Environment variable for the preferred Exa API key.
const EXA_API_KEY_ENV: &str = "EXA_API_KEY";
/// Environment variable for the fallback Brave-compatible API key.
const SEARCH_API_KEY_ENV: &str = "CERSEI_SEARCH_API_KEY";
/// Environment variable for overriding the fallback search endpoint.
const SEARCH_API_URL_ENV: &str = "CERSEI_SEARCH_API_URL";
/// Default fallback search endpoint.
const DEFAULT_SEARCH_URL: &str = "https://api.search.brave.com/res/v1/web/search";
/// Perplexity Search API endpoint.
const PERPLEXITY_SEARCH_URL: &str = "https://api.perplexity.ai/search";
/// Exa search endpoint.
const EXA_API_SEARCH_URL: &str = "https://api.exa.ai/search";
/// Default result count.
const DEFAULT_NUM_RESULTS: usize = 10;
/// Model-facing maximum result count.
const MAX_NUM_RESULTS: usize = 10;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WebSearchProvider {
    #[default]
    Auto,
    Perplexity,
    Exa,
    Brave,
}

impl WebSearchProvider {
    const VALUES: [Self; 4] = [Self::Auto, Self::Perplexity, Self::Exa, Self::Brave];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Perplexity => "perplexity",
            Self::Exa => "exa",
            Self::Brave => "brave",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "perplexity" => Some(Self::Perplexity),
            "exa" => Some(Self::Exa),
            "brave" => Some(Self::Brave),
            _ => None,
        }
    }

    #[must_use]
    pub fn previous(self) -> Self {
        let index = Self::VALUES
            .iter()
            .position(|provider| *provider == self)
            .unwrap_or_default();
        let previous = index.checked_sub(1).unwrap_or(Self::VALUES.len() - 1);
        Self::VALUES[previous]
    }

    #[must_use]
    pub fn next(self) -> Self {
        let index = Self::VALUES
            .iter()
            .position(|provider| *provider == self)
            .unwrap_or_default();
        Self::VALUES[(index + 1) % Self::VALUES.len()]
    }
}

impl std::fmt::Display for WebSearchProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WebSearchTool {
    provider: WebSearchProvider,
}

impl WebSearchTool {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            provider: WebSearchProvider::Auto,
        }
    }

    #[must_use]
    pub const fn with_provider(provider: WebSearchProvider) -> Self {
        Self { provider }
    }

    #[must_use]
    pub const fn provider(&self) -> WebSearchProvider {
        self.provider
    }
}

impl Default for WebSearchTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SearchMode {
    #[default]
    General,
    Recent,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolInput {
    query: String,
    num_results: Option<usize>,
    mode: Option<SearchMode>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SearchRequest {
    query: String,
    num_results: usize,
    mode: SearchMode,
}

impl SearchRequest {
    fn from_input(input: ToolInput) -> Result<Self, String> {
        let query = input.query.trim().to_string();
        if query.is_empty() {
            return Err("query must not be empty".to_string());
        }
        Ok(Self {
            query,
            num_results: input
                .num_results
                .unwrap_or(DEFAULT_NUM_RESULTS)
                .clamp(1, MAX_NUM_RESULTS),
            mode: input.mode.unwrap_or_default(),
        })
    }
}

#[async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &str {
        crate::tool_names::WEB_SEARCH
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Web
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success("Searched web for")
                .no_matches("No web results for")
                .error("Web search failed"),
        )
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn is_available(&self) -> bool {
        resolve_provider(self.provider).is_ok()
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
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 10, max 10)",
                    "minimum": 1,
                    "maximum": 10
                },
                "mode": {
                    "type": "string",
                    "description": "Search mode. Use recent for current news or fresh public updates.",
                    "enum": ["general", "recent"],
                    "default": "general"
                }
            },
            "required": ["query"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Search current public web information. Use recent mode only for fresh updates; availability requires a configured provider API key.",
        )
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let input: ToolInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        let request = match SearchRequest::from_input(input) {
            Ok(request) => request,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };

        match resolve_provider(self.provider) {
            Ok(ResolvedSearchProvider::Perplexity(api_key)) => {
                execute_perplexity_search(&request, &api_key).await
            }
            Ok(ResolvedSearchProvider::Exa(api_key)) => {
                execute_exa_provider(&request, &api_key).await
            }
            Ok(ResolvedSearchProvider::Brave(api_key)) => {
                execute_brave_search(&request, &api_key).await
            }
            Err(error) => ToolResult::error(error.message()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ResolvedSearchProvider {
    Perplexity(String),
    Exa(String),
    Brave(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProviderResolveError {
    NoAutoProvider,
    MissingKey {
        provider: WebSearchProvider,
        env_var: &'static str,
    },
}

impl ProviderResolveError {
    fn message(self) -> String {
        match self {
            Self::NoAutoProvider => format!(
                "web_search requires one of {PERPLEXITY_API_KEY_ENV}, {EXA_API_KEY_ENV}, or {SEARCH_API_KEY_ENV}."
            ),
            Self::MissingKey { provider, env_var } => format!(
                "web_search provider \"{provider}\" requires {env_var}. Change /settings to another provider or set the key."
            ),
        }
    }
}

fn resolve_provider(
    provider: WebSearchProvider,
) -> Result<ResolvedSearchProvider, ProviderResolveError> {
    match provider {
        WebSearchProvider::Auto => {
            if let Some(api_key) = perplexity_api_key_from_env() {
                return Ok(ResolvedSearchProvider::Perplexity(api_key));
            }
            if let Some(api_key) = exa_api_key_from_env() {
                return Ok(ResolvedSearchProvider::Exa(api_key));
            }
            if let Some(api_key) = search_api_key_from_env() {
                return Ok(ResolvedSearchProvider::Brave(api_key));
            }
            Err(ProviderResolveError::NoAutoProvider)
        }
        WebSearchProvider::Perplexity => perplexity_api_key_from_env()
            .map(ResolvedSearchProvider::Perplexity)
            .ok_or(ProviderResolveError::MissingKey {
                provider,
                env_var: PERPLEXITY_API_KEY_ENV,
            }),
        WebSearchProvider::Exa => exa_api_key_from_env()
            .map(ResolvedSearchProvider::Exa)
            .ok_or(ProviderResolveError::MissingKey {
                provider,
                env_var: EXA_API_KEY_ENV,
            }),
        WebSearchProvider::Brave => search_api_key_from_env()
            .map(ResolvedSearchProvider::Brave)
            .ok_or(ProviderResolveError::MissingKey {
                provider,
                env_var: SEARCH_API_KEY_ENV,
            }),
    }
}

#[derive(Serialize)]
struct PerplexitySearchRequest {
    query: String,
    max_results: usize,
}

#[derive(Deserialize)]
struct PerplexitySearchResponse {
    results: Vec<PerplexityResult>,
}

#[derive(Deserialize)]
struct PerplexityResult {
    title: Option<String>,
    url: String,
    snippet: Option<String>,
    date: Option<String>,
    last_updated: Option<String>,
}

fn perplexity_request_body(request: &SearchRequest) -> PerplexitySearchRequest {
    PerplexitySearchRequest {
        query: request.query.clone(),
        max_results: request.num_results,
    }
}

async fn execute_perplexity_search(request: &SearchRequest, api_key: &str) -> ToolResult {
    let request_body = perplexity_request_body(request);
    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
    {
        Ok(client) => client,
        Err(error) => return ToolResult::error(format!("HTTP client error: {error}")),
    };

    let response = match client
        .post(PERPLEXITY_SEARCH_URL)
        .bearer_auth(api_key)
        .header("Content-Type", "application/json")
        .json(&request_body)
        .send()
        .await
    {
        Ok(response) => response,
        Err(error) => {
            return ToolResult::error(format!("Perplexity search request failed: {error}"));
        }
    };

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return ToolResult::error(format!("Perplexity API error ({status}): {body}"));
    }

    let search_response: PerplexitySearchResponse = match response.json().await {
        Ok(response) => response,
        Err(error) => {
            return ToolResult::error(format!("Failed to parse Perplexity response: {error}"));
        }
    };

    finish_results(
        &request.query,
        format_perplexity_results(&search_response.results, request.num_results),
        None,
    )
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ExaSearchRequest {
    query: String,
    r#type: &'static str,
    num_results: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    category: Option<&'static str>,
    contents: ExaContents,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ExaContents {
    highlights: ExaHighlightsOptions,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ExaHighlightsOptions {
    max_characters: usize,
}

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

fn exa_request_body(request: &SearchRequest) -> ExaSearchRequest {
    ExaSearchRequest {
        query: request.query.clone(),
        r#type: "auto",
        num_results: request.num_results,
        category: matches!(request.mode, SearchMode::Recent).then_some("news"),
        contents: ExaContents {
            highlights: ExaHighlightsOptions {
                max_characters: 500,
            },
        },
    }
}

async fn execute_exa_provider(request: &SearchRequest, api_key: &str) -> ToolResult {
    let request_body = exa_request_body(request);
    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
    {
        Ok(client) => client,
        Err(error) => return ToolResult::error(format!("HTTP client error: {error}")),
    };

    let response = match client
        .post(EXA_API_SEARCH_URL)
        .header("x-api-key", api_key)
        .header("x-exa-integration", "cersei")
        .header("Content-Type", "application/json")
        .json(&request_body)
        .send()
        .await
    {
        Ok(response) => response,
        Err(error) => return ToolResult::error(format!("Exa search request failed: {error}")),
    };

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return ToolResult::error(format!("Exa API error ({status}): {body}"));
    }

    let exa_response: ExaSearchResponse = match response.json().await {
        Ok(response) => response,
        Err(error) => return ToolResult::error(format!("Failed to parse Exa response: {error}")),
    };

    finish_results(
        &request.query,
        format_exa_results(&exa_response.results, request.num_results),
        None,
    )
}

async fn execute_brave_search(request: &SearchRequest, api_key: &str) -> ToolResult {
    let search_url =
        std::env::var(SEARCH_API_URL_ENV).unwrap_or_else(|_| DEFAULT_SEARCH_URL.to_string());
    let supports_recent = brave_supports_recent(&search_url);
    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()
    {
        Ok(client) => client,
        Err(error) => return ToolResult::error(format!("HTTP client error: {error}")),
    };

    let params = brave_query_params(request, supports_recent);
    let response = match client
        .get(&search_url)
        .header("X-Subscription-Token", api_key)
        .header("Accept", "application/json")
        .query(&params)
        .send()
        .await
    {
        Ok(response) => response,
        Err(error) => return ToolResult::error(format!("Search request failed: {error}")),
    };

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return ToolResult::error(format!("Search API error ({status}): {body}"));
    }

    let json: Value = match response.json().await {
        Ok(json) => json,
        Err(error) => return ToolResult::error(format!("Failed to parse response: {error}")),
    };
    finish_results(
        &request.query,
        format_brave_results(&json, request.num_results),
        recent_degrade_note(request.mode, supports_recent),
    )
}

fn brave_supports_recent(search_url: &str) -> bool {
    search_url == DEFAULT_SEARCH_URL || search_url.contains("api.search.brave.com")
}

fn brave_query_params(request: &SearchRequest, supports_recent: bool) -> Vec<(String, String)> {
    let mut params = vec![
        ("q".to_string(), request.query.clone()),
        ("count".to_string(), request.num_results.to_string()),
    ];
    if matches!(request.mode, SearchMode::Recent) && supports_recent {
        params.push(("freshness".to_string(), "pd".to_string()));
    }
    params
}

fn recent_degrade_note(mode: SearchMode, supports_recent: bool) -> Option<&'static str> {
    (matches!(mode, SearchMode::Recent) && !supports_recent).then_some(
        "Recent mode requested, but the configured search endpoint does not advertise freshness support; returned general web results.",
    )
}

fn finish_results(query: &str, output: String, note: Option<&str>) -> ToolResult {
    if output.is_empty() {
        let mut text = String::new();
        if let Some(note) = note {
            text.push_str(note);
            text.push_str("\n\n");
        }
        text.push_str(&format!("No results found for: {query}"));
        return ToolResult::success(text);
    }

    if let Some(note) = note {
        ToolResult::success(format!("{note}\n\n{output}"))
    } else {
        ToolResult::success(output)
    }
}

fn format_brave_results(json: &Value, limit: usize) -> String {
    let mut output = String::new();
    if let Some(results) = json["web"]["results"].as_array() {
        for (index, result) in results.iter().enumerate().take(limit) {
            let title = result["title"].as_str().unwrap_or("(no title)");
            let url = result["url"].as_str().unwrap_or("");
            let description = result["description"].as_str().unwrap_or("");
            output.push_str(&format!(
                "{}. **{}**\n   {}\n   {}\n\n",
                index + 1,
                title,
                url,
                description
            ));
        }
    }
    output
}

fn format_perplexity_results(results: &[PerplexityResult], limit: usize) -> String {
    let mut output = String::new();
    for (index, result) in results.iter().enumerate().take(limit) {
        let title = result.title.as_deref().unwrap_or("(no title)");
        output.push_str(&format!("{}. **{}**\n", index + 1, title));
        output.push_str(&format!("   {}\n", result.url));

        if let Some(date) = &result.date
            && !date.is_empty()
        {
            output.push_str(&format!("   Date: {date}\n"));
        }
        if let Some(updated) = &result.last_updated
            && !updated.is_empty()
        {
            output.push_str(&format!("   Updated: {updated}\n"));
        }
        if let Some(snippet) = &result.snippet
            && !snippet.is_empty()
        {
            output.push_str("   Snippet:\n");
            push_indented_lines(&mut output, snippet, "     ");
        }
        output.push('\n');
    }
    output
}

fn push_indented_lines(output: &mut String, text: &str, indent: &str) {
    for line in text.lines() {
        output.push_str(indent);
        output.push_str(line);
        output.push('\n');
    }
}

fn format_exa_results(results: &[ExaResult], limit: usize) -> String {
    let mut output = String::new();
    for (index, result) in results.iter().enumerate().take(limit) {
        let title = result.title.as_deref().unwrap_or("(no title)");
        output.push_str(&format!("{}. **{}**\n", index + 1, title));
        output.push_str(&format!("   {}\n", result.url));

        if let Some(author) = &result.author
            && !author.is_empty()
        {
            output.push_str(&format!("   Author: {author}\n"));
        }
        if let Some(date) = &result.published_date
            && !date.is_empty()
        {
            output.push_str(&format!("   Published: {date}\n"));
        }

        let snippet = exa_snippet(result);
        if !snippet.is_empty() {
            output.push_str(&format!("   {snippet}\n"));
        }
        output.push('\n');
    }
    output
}

fn exa_snippet(result: &ExaResult) -> String {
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
        const MAX_SNIPPET: usize = 500;
        if text.chars().count() > MAX_SNIPPET {
            let snippet = text.chars().take(MAX_SNIPPET).collect::<String>();
            return format!("{snippet}...");
        }
        return text.clone();
    }
    String::new()
}

fn perplexity_api_key_from_env() -> Option<String> {
    env_api_key(PERPLEXITY_API_KEY_ENV)
}

fn exa_api_key_from_env() -> Option<String> {
    env_api_key(EXA_API_KEY_ENV)
}

fn search_api_key_from_env() -> Option<String> {
    env_api_key(SEARCH_API_KEY_ENV)
}

fn env_api_key(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|key| !key.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn schema_is_minimal() {
        let tool = WebSearchTool::default();
        let schema = tool.input_schema();
        assert!(schema["properties"]["query"].is_object());
        assert_eq!(schema["additionalProperties"].as_bool(), Some(false));
        assert_eq!(tool.permission_level(), PermissionLevel::ReadOnly);
        assert_eq!(tool.name(), "web_search");

        let properties = schema["properties"]
            .as_object()
            .expect("schema properties should be an object");
        let mut property_names = properties.keys().map(String::as_str).collect::<Vec<_>>();
        property_names.sort_unstable();
        assert_eq!(property_names, vec!["mode", "num_results", "query"]);
        assert_eq!(
            schema["properties"]["num_results"]["maximum"].as_u64(),
            Some(10)
        );
    }
    #[test]
    fn search_request_defaults_and_bounds_matrix() {
        let cases = [
            (
                "request_defaults_and_clamps_count::maximum",
                "  rust news  ",
                Some(99),
                None,
                "rust news",
                MAX_NUM_RESULTS,
                SearchMode::General,
            ),
            (
                "request_defaults_and_clamps_count::minimum",
                "rust",
                Some(0),
                Some(SearchMode::Recent),
                "rust",
                1,
                SearchMode::Recent,
            ),
            (
                "request_uses_default_result_count",
                "rust",
                None,
                None,
                "rust",
                DEFAULT_NUM_RESULTS,
                SearchMode::General,
            ),
        ];

        for (label, query, num_results, mode, expected_query, expected_count, expected_mode) in
            cases
        {
            let request = SearchRequest::from_input(ToolInput {
                query: query.to_string(),
                num_results,
                mode,
            })
            .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(request.query, expected_query, "{label}: query");
            assert_eq!(request.num_results, expected_count, "{label}: count");
            assert_eq!(request.mode, expected_mode, "{label}: mode");
        }
    }

    #[test]
    fn provider_parser_normalizes_all_values_and_rejects_unknowns() {
        let cases = [
            ("auto", " auto ", Some(WebSearchProvider::Auto)),
            (
                "perplexity",
                " Perplexity ",
                Some(WebSearchProvider::Perplexity),
            ),
            ("exa", "EXA", Some(WebSearchProvider::Exa)),
            ("brave", " brave", Some(WebSearchProvider::Brave)),
            ("unknown-provider", "missing", None),
        ];
        for (label, input, expected) in cases {
            assert_eq!(WebSearchProvider::parse(input), expected, "{label}");
        }
    }

    #[test]
    fn provider_selector_cycles_in_documented_order() {
        let cases = [
            (
                "auto",
                WebSearchProvider::Auto,
                WebSearchProvider::Brave,
                WebSearchProvider::Perplexity,
            ),
            (
                "perplexity",
                WebSearchProvider::Perplexity,
                WebSearchProvider::Auto,
                WebSearchProvider::Exa,
            ),
            (
                "exa",
                WebSearchProvider::Exa,
                WebSearchProvider::Perplexity,
                WebSearchProvider::Brave,
            ),
            (
                "brave",
                WebSearchProvider::Brave,
                WebSearchProvider::Exa,
                WebSearchProvider::Auto,
            ),
        ];
        for (label, provider, expected_previous, expected_next) in cases {
            assert_eq!(provider.previous(), expected_previous, "{label}: previous");
            assert_eq!(provider.next(), expected_next, "{label}: next");
            assert_eq!(provider.to_string(), label, "{label}: display");
        }
    }

    #[test]
    fn perplexity_request_bodies_are_minimal_for_all_modes_matrix() {
        let cases = [
            (
                "perplexity_adapter_uses_minimal_search_body_for_recent_mode",
                SearchRequest {
                    query: "ai regulation".to_string(),
                    num_results: 4,
                    mode: SearchMode::Recent,
                },
                serde_json::json!({"query": "ai regulation", "max_results": 4}),
            ),
            (
                "perplexity_adapter_uses_minimal_search_body_for_general_mode",
                SearchRequest {
                    query: "rust async".to_string(),
                    num_results: 5,
                    mode: SearchMode::General,
                },
                serde_json::json!({"query": "rust async", "max_results": 5}),
            ),
        ];
        for (label, request, expected_body) in cases {
            let body = serde_json::to_value(perplexity_request_body(&request))
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(body, expected_body, "{label}");
        }
    }

    #[test]
    fn exa_request_bodies_map_mode_matrix() {
        let cases = [
            (
                "exa_adapter_maps_recent_to_news_mode",
                SearchRequest {
                    query: "ai regulation".to_string(),
                    num_results: 4,
                    mode: SearchMode::Recent,
                },
                serde_json::json!({
                    "query": "ai regulation",
                    "type": "auto",
                    "numResults": 4,
                    "category": "news",
                    "contents": {"highlights": {"maxCharacters": 500}}
                }),
            ),
            (
                "exa_adapter_omits_category_for_general_mode",
                SearchRequest {
                    query: "rust async".to_string(),
                    num_results: 5,
                    mode: SearchMode::General,
                },
                serde_json::json!({
                    "query": "rust async",
                    "type": "auto",
                    "numResults": 5,
                    "contents": {"highlights": {"maxCharacters": 500}}
                }),
            ),
        ];
        for (label, request, expected_body) in cases {
            let body = serde_json::to_value(exa_request_body(&request))
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(body, expected_body, "{label}: complete request JSON");
        }
    }

    #[test]
    fn brave_recent_mode_support_matrix() {
        let request = SearchRequest {
            query: "rust async".to_string(),
            num_results: 3,
            mode: SearchMode::Recent,
        };
        let cases = [
            (
                "brave_adapter_maps_recent_when_supported",
                true,
                vec![
                    ("q".to_string(), "rust async".to_string()),
                    ("count".to_string(), "3".to_string()),
                    ("freshness".to_string(), "pd".to_string()),
                ],
                None,
            ),
            (
                "brave_adapter_degrades_recent_for_unknown_endpoint",
                false,
                vec![
                    ("q".to_string(), "rust async".to_string()),
                    ("count".to_string(), "3".to_string()),
                ],
                Some(
                    "Recent mode requested, but the configured search endpoint does not advertise freshness support; returned general web results.",
                ),
            ),
        ];
        for (label, supports_recent, expected_params, expected_note) in cases {
            assert_eq!(
                brave_query_params(&request, supports_recent),
                expected_params,
                "{label}: params"
            );
            assert_eq!(
                recent_degrade_note(request.mode, supports_recent),
                expected_note,
                "{label}: note"
            );
        }
    }

    #[test]
    fn perplexity_results_keep_standard_heading_shape() {
        let results = vec![
            PerplexityResult {
                title: Some("Rust async cancellation".to_string()),
                url: "https://example.com/rust".to_string(),
                snippet: Some(
                    "### Day by day forecast\n4. **Nested heading from source**\n|Time|Weather|"
                        .to_string(),
                ),
                date: Some("2026-06-30".to_string()),
                last_updated: None,
            },
            PerplexityResult {
                title: None,
                url: "https://example.com/untitled".to_string(),
                snippet: None,
                date: None,
                last_updated: Some("2026-06-29".to_string()),
            },
        ];

        let output = format_perplexity_results(&results, 10);

        assert!(output.contains("1. **Rust async cancellation**"));
        assert!(output.contains("https://example.com/rust"));
        assert!(output.contains("Date: 2026-06-30"));
        assert!(output.contains("Snippet:\n     ### Day by day forecast"));
        assert!(output.contains("     4. **Nested heading from source**"));
        assert!(output.contains("     |Time|Weather|"));
        assert!(output.contains("2. **(no title)**"));
        assert!(output.contains("Updated: 2026-06-29"));
    }

    #[test]
    fn exa_snippet_truncates_on_char_boundaries() {
        let result = ExaResult {
            title: None,
            url: "https://example.com".to_string(),
            published_date: None,
            author: None,
            text: Some("å".repeat(501)),
            highlights: None,
            summary: None,
        };

        let snippet = exa_snippet(&result);

        assert_eq!(snippet.chars().count(), 503);
        assert!(snippet.ends_with("..."));
    }

    #[test]
    fn availability_tracks_either_api_key() {
        let _guard = ENV_LOCK.lock().expect("env lock should not be poisoned");
        let previous_perplexity = std::env::var_os(PERPLEXITY_API_KEY_ENV);
        let previous_exa = std::env::var_os(EXA_API_KEY_ENV);
        let previous_search = std::env::var_os(SEARCH_API_KEY_ENV);
        let tool = WebSearchTool::default();

        // SAFETY: This test serializes environment mutation and restores the
        // original values before releasing the lock.
        unsafe {
            std::env::remove_var(PERPLEXITY_API_KEY_ENV);
            std::env::remove_var(EXA_API_KEY_ENV);
            std::env::remove_var(SEARCH_API_KEY_ENV);
            assert!(!tool.is_available());

            std::env::set_var(PERPLEXITY_API_KEY_ENV, "perplexity-key");
            assert!(tool.is_available());

            std::env::remove_var(PERPLEXITY_API_KEY_ENV);
            std::env::set_var(EXA_API_KEY_ENV, "exa-key");
            assert!(tool.is_available());

            std::env::remove_var(EXA_API_KEY_ENV);
            std::env::set_var(SEARCH_API_KEY_ENV, "search-key");
            assert!(tool.is_available());

            restore_env(PERPLEXITY_API_KEY_ENV, previous_perplexity);
            restore_env(EXA_API_KEY_ENV, previous_exa);
            restore_env(SEARCH_API_KEY_ENV, previous_search);
        }
    }

    #[test]
    fn explicit_provider_requires_its_own_key() {
        let _guard = ENV_LOCK.lock().expect("env lock should not be poisoned");
        let previous_perplexity = std::env::var_os(PERPLEXITY_API_KEY_ENV);
        let previous_exa = std::env::var_os(EXA_API_KEY_ENV);
        let previous_search = std::env::var_os(SEARCH_API_KEY_ENV);

        // SAFETY: This test serializes environment mutation and restores the
        // original values before releasing the lock.
        unsafe {
            std::env::remove_var(PERPLEXITY_API_KEY_ENV);
            std::env::remove_var(EXA_API_KEY_ENV);
            std::env::set_var(SEARCH_API_KEY_ENV, "search-key");

            assert!(WebSearchTool::with_provider(WebSearchProvider::Brave).is_available());
            assert!(!WebSearchTool::with_provider(WebSearchProvider::Perplexity).is_available());
            assert_eq!(
                resolve_provider(WebSearchProvider::Perplexity)
                    .expect_err("missing key should be reported")
                    .message(),
                "web_search provider \"perplexity\" requires PERPLEXITY_API_KEY. Change /settings to another provider or set the key."
            );

            restore_env(PERPLEXITY_API_KEY_ENV, previous_perplexity);
            restore_env(EXA_API_KEY_ENV, previous_exa);
            restore_env(SEARCH_API_KEY_ENV, previous_search);
        }
    }

    unsafe fn restore_env(name: &str, value: Option<OsString>) {
        match value {
            Some(value) => unsafe { std::env::set_var(name, value) },
            None => unsafe { std::env::remove_var(name) },
        }
    }
}
