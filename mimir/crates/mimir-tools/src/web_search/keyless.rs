//! Google's lightweight public search representation. No pagination or identity rotation.

use std::collections::HashSet;
use std::time::Duration;

use reqwest::{Method, Url, header::HeaderMap};
use scraper::{ElementRef, Html, Selector};
use tokio::time::Instant;

use super::providers::{SearchBatch, result_record};
use super::{
    SearchMode, SearchRequest, SearchResult, bounded_context, canonical_url, check_context,
};
use crate::ToolContext;
use crate::tool_primitives::http::{NetworkPolicy, request};

const ENDPOINT: &str = "https://www.google.com/wml/search";
const PACE: Duration = Duration::from_secs(4);
const COOLDOWN: Duration = Duration::from_secs(60);
// A single fixed compatibility header selects the no-JavaScript representation.
// Never rotate profiles or retry a challenge using a different identity.
const USER_AGENT: &str = "Nokia6230/2.0 (03.15) Profile/MIDP-2.0 Configuration/CLDC-1.1";

/// Owned by the raw-result cache gate; no persistent health or scheduling system.
#[derive(Default)]
pub(super) struct EngineState {
    next_allowed: Option<Instant>,
    cooldown: Option<Instant>,
}

pub(super) async fn search(
    query: &str,
    options: &SearchRequest,
    ctx: &ToolContext,
    state: &mut EngineState,
) -> Result<SearchBatch, String> {
    check_context(ctx)?;
    if state.cooldown.is_some_and(|until| until > Instant::now()) {
        return Err("Google is temporarily cooling down after a failed request; retry later or explicitly select Exa/Firecrawl".into());
    }
    if let Some(until) = state.next_allowed {
        // The cache gate owns cancellation/deadlines while waiting, without spawning.
        tokio::time::sleep_until(until).await;
    }
    check_context(ctx)?;
    state.next_allowed = Some(Instant::now() + PACE);
    let result = fetch(query, options.mode, ctx).await;
    check_context(ctx)?;
    match result {
        Ok(mut results) => {
            let mut seen = HashSet::new();
            results.retain(|row| canonical_url(&row.url).is_some_and(|url| seen.insert(url)));
            results.truncate(options.num_results);
            Ok(SearchBatch {
                results,
                warnings: vec!["Search engine: Google (first results page only).".into()],
            })
        }
        Err(error) => {
            state.cooldown = Some(Instant::now() + COOLDOWN);
            Err(format!("Google search: {error}"))
        }
    }
}

fn search_url(query: &str, mode: SearchMode) -> Url {
    let mut url = Url::parse(ENDPOINT).expect("static search URL");
    url.query_pairs_mut().extend_pairs([
        ("q", query),
        ("sca_esv", "1"),
        ("hl", "en"),
        ("ie", "utf-8"),
        ("oe", "utf-8"),
    ]);
    if mode == SearchMode::Recent {
        url.query_pairs_mut().append_pair("tbs", "qdr:w");
    }
    url
}

async fn fetch(
    query: &str,
    mode: SearchMode,
    ctx: &ToolContext,
) -> Result<Vec<SearchResult>, String> {
    let url = search_url(query, mode);
    let mut headers = HeaderMap::new();
    headers.insert("user-agent", USER_AGENT.parse().expect("static user agent"));
    let context = bounded_context(ctx, Duration::from_secs(8));
    let response = request(
        Method::GET,
        url.as_str(),
        headers,
        None,
        NetworkPolicy::PublicOnly,
        &context,
    )
    .await?;
    if response.status != 200 {
        return Err(format!("HTTP {}", response.status));
    }
    // Consent/challenge redirects are failures, not routes to retry or crawl.
    if response.final_url != url.as_str() {
        return Err("Search redirected outside the requested endpoint".into());
    }
    parse(&response.text(), mode)
}

fn selector(css: &str) -> Selector {
    Selector::parse(css).expect("static search selector")
}

fn text(element: ElementRef<'_>) -> String {
    element
        .text()
        .collect::<Vec<_>>()
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse(body: &str, mode: SearchMode) -> Result<Vec<SearchResult>, String> {
    let html = Html::parse_document(body);
    if mode == SearchMode::Recent
        && !html
            .select(&selector("input[name='tbs']"))
            .any(|input| input.value().attr("value") == Some("qdr:w"))
    {
        return Err("Search did not confirm the requested past-week filter".into());
    }
    let links = selector("a.fuLhoc[href]");
    let titles = selector("span.CVA68e");
    let snippets = selector("div.taTFJ span.FrIlee");
    let mut results = Vec::new();
    for block in html.select(&selector("div.zMzFAb")) {
        let Some(link) = block.select(&links).next() else {
            continue;
        };
        let Some(title) = link
            .select(&titles)
            .next()
            .map(text)
            .filter(|t| !t.is_empty())
        else {
            continue;
        };
        let Some(url) = link.value().attr("href").and_then(destination) else {
            continue;
        };
        let snippet = block.select(&snippets).next().map(text).unwrap_or_default();
        results.push(result_record(url, Some(title), snippet, None));
        if results.len() == 20 {
            break;
        }
    }
    if results.is_empty() {
        let page = text(html.root_element()).to_ascii_lowercase();
        if [
            "captcha",
            "unusual traffic",
            "verify you are",
            "enable javascript",
            "consent",
        ]
        .iter()
        .any(|s| page.contains(s))
        {
            return Err("Search returned a challenge or interstitial, not results".into());
        }
        if !page.contains("did not match any documents") {
            return Err(
                "Search returned no recognizable results (blocked or changed layout)".into(),
            );
        }
    }
    Ok(results)
}

fn destination(href: &str) -> Option<String> {
    let mut url = Url::parse(ENDPOINT).ok()?.join(href).ok()?;
    if url.host_str() == Some("www.google.com") && url.path() == "/url" {
        let target = url
            .query_pairs()
            .find(|(key, _)| key == "q" || key == "url")?
            .1
            .into_owned();
        url = Url::parse(&target).ok()?;
    }
    let host = url.host_str()?;
    if host == "google.com" || host.ends_with(".google.com") {
        return None;
    }
    super::validated_url(url.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn organic_results_preserve_titles_snippets_and_encoded_destinations() {
        let html = r#"<div class="zMzFAb"><a class="fuLhoc" href="/url?q=https%3A%2F%2Fdocs.rs%2Ftokio%3Fx%3Da%252Fb"><span class="CVA68e">Tokio &amp; Rust</span></a><div class="taTFJ"><span class="FrIlee">Spawn <b>Send</b> futures</span></div></div>"#;
        let rows = parse(html, SearchMode::General).unwrap();
        assert_eq!(rows[0].title, "Tokio & Rust");
        assert_eq!(rows[0].snippet, "Spawn Send futures");
        assert_eq!(rows[0].url, "https://docs.rs/tokio?x=a%2Fb");
        for href in [
            "javascript:alert(1)",
            "https://user:pass@example.org",
            "/search?q=next",
            "/url?q=https://google.com/search",
        ] {
            assert!(destination(href).is_none(), "{href}");
        }
        assert!(parse("<p>Enable JavaScript</p>", SearchMode::General).is_err());
        assert!(parse("<p>Service unavailable</p>", SearchMode::General).is_err());
        assert!(
            parse(
                "<p>Your search did not match any documents</p>",
                SearchMode::General
            )
            .unwrap()
            .is_empty()
        );
        assert!(parse(html, SearchMode::Recent).is_err());
        assert_eq!(
            parse(
                &format!("<input name='tbs' value='qdr:w'>{html}"),
                SearchMode::Recent
            )
            .unwrap()
            .len(),
            1
        );
        let url = search_url("C++ site:docs.rs", SearchMode::Recent);
        assert!(
            url.query_pairs()
                .any(|(key, value)| key == "q" && value == "C++ site:docs.rs")
        );
        assert!(
            url.query_pairs()
                .any(|(key, value)| key == "tbs" && value == "qdr:w")
        );
    }

    #[tokio::test]
    async fn cooldown_and_cancellation_skip_network() {
        let options = SearchRequest::parse(json!({"queries":["rust"]})).unwrap();
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let mut state = EngineState {
            cooldown: Some(Instant::now() + COOLDOWN),
            ..EngineState::default()
        };
        let error = search("rust", &options, &ctx, &mut state)
            .await
            .err()
            .unwrap();
        assert!(error.contains("cooling down"));
        ctx.cancel_token.cancel();
        let error = search("rust", &options, &ctx, &mut state)
            .await
            .err()
            .unwrap();
        assert!(error.contains("cancelled"));
    }
}
