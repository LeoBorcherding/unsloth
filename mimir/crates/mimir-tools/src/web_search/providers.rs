//! Explicit opt-in search API boundaries.

use chrono::{Duration, Utc};
use reqwest::header::{HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    SearchMode, SearchRequest, SearchResult, WebSearchProvider, bounded_text, validated_url,
};

#[derive(Clone)]
pub(super) struct SearchBatch {
    pub results: Vec<SearchResult>,
    pub warnings: Vec<String>,
}
use crate::ToolContext;
use crate::tool_primitives::http::{NetworkPolicy, request};

pub(super) async fn search(
    provider: WebSearchProvider,
    api_key: Option<&str>,
    query: &str,
    options: &SearchRequest,
    ctx: &ToolContext,
) -> Result<SearchBatch, String> {
    let mut headers = HeaderMap::new();
    let (method, url, body) = match provider {
        WebSearchProvider::Keyless => return super::cache::search(query, options, ctx).await,
        WebSearchProvider::Exa => {
            headers.insert("x-api-key", secret_header(api_key.unwrap_or_default())?);
            (
                reqwest::Method::POST,
                "https://api.exa.ai/search",
                Some(exa_body(query, options)),
            )
        }
        WebSearchProvider::Firecrawl => {
            headers.insert(
                "authorization",
                secret_header(&format!("Bearer {}", api_key.unwrap_or_default()))?,
            );
            (
                reqwest::Method::POST,
                "https://api.firecrawl.dev/v2/search",
                Some(firecrawl_body(query, options)),
            )
        }
    };
    let response = request(method, url, headers, body, NetworkPolicy::PublicOnly, ctx).await?;
    if !(200..300).contains(&response.status) {
        // Do not echo provider response bodies: they can contain reflected credentials.
        return Err(format!("{provider} returned HTTP {}", response.status));
    }
    let results = match provider {
        WebSearchProvider::Keyless => unreachable!("keyless handled before API request"),
        WebSearchProvider::Exa => parse_exa(&response.body),
        WebSearchProvider::Firecrawl => parse_firecrawl(&response.body),
    }?;
    let mut warnings = Vec::new();
    if results
        .iter()
        .any(|result| validated_url(&result.url).is_none())
    {
        warnings.push("Invalid or oversized result URLs were omitted".into());
    }
    Ok(SearchBatch {
        results: results
            .into_iter()
            .filter(|result| validated_url(&result.url).is_some())
            .take(options.num_results)
            .collect(),
        warnings,
    })
}

fn secret_header(value: &str) -> Result<HeaderValue, String> {
    let mut header =
        HeaderValue::from_str(value).map_err(|_| "Invalid search API key header".to_string())?;
    header.set_sensitive(true);
    Ok(header)
}

fn exa_body(query: &str, options: &SearchRequest) -> Value {
    let mut body = json!({"query": query, "type": "auto", "numResults": options.num_results,
        "contents": {"highlights": {"maxCharacters": 1200}}});
    if options.mode == SearchMode::Recent {
        body["startPublishedDate"] = (Utc::now() - Duration::days(7)).to_rfc3339().into();
    }
    body
}

fn firecrawl_body(query: &str, options: &SearchRequest) -> Value {
    let mut body =
        json!({"query": query, "limit": options.num_results, "sources": ["web"], "timeout": 20000});
    if options.mode == SearchMode::Recent {
        body["tbs"] = "qdr:w".into();
    }
    body
}

#[derive(Deserialize)]
struct ExaResponse {
    results: Vec<ExaResult>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExaResult {
    url: String,
    title: Option<String>,
    #[serde(default)]
    highlights: Vec<String>,
    text: Option<String>,
    published_date: Option<String>,
}

fn parse_exa(body: &[u8]) -> Result<Vec<SearchResult>, String> {
    let response: ExaResponse =
        serde_json::from_slice(body).map_err(|_| "Invalid Exa search response".to_string())?;
    Ok(response
        .results
        .into_iter()
        .take(20)
        .map(|result| {
            let snippet = if result.highlights.is_empty() {
                result.text.unwrap_or_default()
            } else {
                result.highlights.join(" … ")
            };
            result_record(result.url, result.title, snippet, result.published_date)
        })
        .collect())
}

#[derive(Deserialize)]
struct FirecrawlResponse {
    success: bool,
    data: Option<FirecrawlData>,
}
#[derive(Deserialize)]
struct FirecrawlData {
    web: Vec<FirecrawlResult>,
}
#[derive(Deserialize)]
struct FirecrawlResult {
    url: String,
    title: Option<String>,
    description: Option<String>,
}

fn parse_firecrawl(body: &[u8]) -> Result<Vec<SearchResult>, String> {
    let response: FirecrawlResponse = serde_json::from_slice(body)
        .map_err(|_| "Invalid Firecrawl search response".to_string())?;
    if !response.success {
        return Err("Firecrawl search was unsuccessful".into());
    }
    let data = response
        .data
        .ok_or("Firecrawl response omitted search data")?;
    Ok(data
        .web
        .into_iter()
        .take(20)
        .map(|result| {
            result_record(
                result.url,
                result.title,
                result.description.unwrap_or_default(),
                None,
            )
        })
        .collect())
}

pub(super) fn result_record(
    url: String,
    title: Option<String>,
    snippet: String,
    published: Option<String>,
) -> SearchResult {
    SearchResult {
        title: bounded_text(
            &title
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "(no title)".into()),
            300,
        ),
        url,
        snippet: bounded_text(&snippet, 1200),
        published,
        query_indexes: Vec::new(),
        source: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_api_payloads_and_typed_responses() {
        let options =
            SearchRequest::parse(json!({"queries":["rust"],"mode":"recent","num_results":20}))
                .unwrap();
        let exa = exa_body("rust", &options);
        assert_eq!(exa["numResults"], 20);
        assert!(
            chrono::DateTime::parse_from_rfc3339(exa["startPublishedDate"].as_str().unwrap())
                .is_ok()
        );
        assert!(exa.get("category").is_none());
        let firecrawl = firecrawl_body("rust", &options);
        assert_eq!(firecrawl["tbs"], "qdr:w");
        assert_eq!(firecrawl["sources"], json!(["web"]));
        assert!(firecrawl.get("scrapeOptions").is_none());
        let exa = parse_exa(br#"{"results":[{"title":"Rust","url":"https://rust-lang.org","highlights":["one","two"],"publishedDate":"2026-09-19"}]}"#).unwrap();
        assert_eq!(exa[0].snippet, "one … two");
        assert_eq!(exa[0].published.as_deref(), Some("2026-09-19"));
        let fc = parse_firecrawl(br#"{"success":true,"data":{"web":[{"url":"https://rust-lang.org","description":"Rust"}]}}"#).unwrap();
        assert_eq!(fc[0].title, "(no title)");
        assert_eq!(fc[0].snippet, "Rust");
        assert!(
            parse_firecrawl(br#"{"success":false,"error":"secret"}"#)
                .unwrap_err()
                .contains("unsuccessful")
        );
        assert!(parse_firecrawl(br#"{"success":true,"data":{}}"#).is_err());
        assert!(parse_exa(b"{}").is_err());
    }
}
