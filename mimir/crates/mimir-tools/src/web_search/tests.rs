use super::*;
use serde_json::json;

fn result(url: &str, snippet: &str) -> SearchResult {
    SearchResult {
        title: "Title".into(),
        url: url.into(),
        snippet: snippet.into(),
        published: None,
        query_indexes: Vec::new(),
        source: None,
    }
}

#[test]
fn signed_result_urls_are_preserved_byte_for_byte() {
    let url = "https://example.org/file?path=a%2Fb&space=a%20b&sig=x%2by&utm_source=signed#section";
    let merged = merge_results(vec![(0, vec![result(url, "signed")])], 1);
    assert_eq!(merged[0].url, url);
}

#[test]
fn combined_output_budget_bounds_dates_urls_warnings_and_metadata() {
    let mut response = SearchResponse {
        provider: WebSearchProvider::Keyless,
        queries: vec!["\u{0001}".repeat(2000); 3],
        mode: SearchMode::General,
        depth: SearchDepth::Snippets,
        results: (0..20)
            .map(|index| {
                let mut item = result(
                    &format!("https://example.org/{index}?sig={}", "a".repeat(3900)),
                    &"界".repeat(1300),
                );
                item.title = "界".repeat(500);
                item.published = Some("x".repeat(100_000));
                item
            })
            .collect(),
        warnings: vec!["\u{0001}".repeat(100_000); 20],
    };
    response.results.push(result(
        &format!("https://example.org/{}", "x".repeat(5000)),
        "oversized URL",
    ));
    response.bound();
    assert!(
        serde_json::to_vec(&response).unwrap().len() + format_response(&response).len()
            <= MAX_OUTPUT_BYTES
    );
    assert!(
        response
            .warnings
            .iter()
            .any(|warning| warning.contains("truncated"))
    );
    assert!(
        response
            .results
            .iter()
            .all(|item| item.url.len() <= MAX_URL_BYTES)
    );
    assert!(
        response
            .results
            .iter()
            .all(|item| item.published.as_ref().unwrap().chars().count() <= 80)
    );
    assert!(response.results.len() < 20);
}

#[tokio::test]
async fn deadlines_only_narrow_and_expired_enrichment_keeps_completed_results() {
    let ctx = crate::test_support::tool_context(std::env::temp_dir());
    let search_ctx = bounded_context(&ctx, Duration::from_secs(30));
    let source_ctx = bounded_context(&search_ctx, Duration::from_secs(8));
    assert!(
        source_ctx.invocation_deadline.unwrap().instant()
            <= search_ctx.invocation_deadline.unwrap().instant()
    );
    let mut expired = search_ctx;
    expired.invocation_deadline = Some(crate::InvocationDeadline::new(
        tokio::time::Instant::now() - Duration::from_secs(1),
    ));
    assert_eq!(
        bounded_context(&expired, Duration::from_secs(8)).invocation_deadline,
        expired.invocation_deadline
    );
    let mut response = SearchResponse {
        provider: WebSearchProvider::Keyless,
        queries: vec!["rust".into()],
        mode: SearchMode::General,
        depth: SearchDepth::Sources,
        results: vec![result("https://example.org/", "completed search")],
        warnings: Vec::new(),
    };
    sources::enrich(&mut response, &expired).await;
    assert_eq!(response.results[0].snippet, "completed search");
    assert!(response.results[0].source.is_none());
    assert!(
        response
            .warnings
            .iter()
            .any(|warning| warning.contains("Partial") && warning.contains("deadline"))
    );
    expired.cancel_token.cancel();
    assert!(check_context(&expired).unwrap_err().contains("cancelled"));
}

#[test]
fn defaults_schema_validation_and_breaking_contract() {
    let tool = WebSearchTool::new();
    assert_eq!(tool.provider(), WebSearchProvider::Keyless);
    assert!(tool.is_available());
    let schema = tool.input_schema();
    assert_eq!(schema["required"], json!(["queries"]));
    assert_eq!(schema["properties"]["num_results"]["maximum"], 20);
    let request = SearchRequest::parse(json!({"queries":[" rust ", "rust"]})).unwrap();
    assert_eq!(request.queries, ["rust"]);
    assert_eq!(request.num_results, 10);
    assert_eq!(request.depth, SearchDepth::Sources);
    assert_eq!(request.mode, SearchMode::General);
    for input in [
        json!({"query":"rust"}),
        json!({"queries":[]}),
        json!({"queries":["a","b","c","d"]}),
        json!({"queries":[" "]}),
        json!({"queries":["a"],"num_results":0}),
        json!({"queries":["a"],"num_results":21}),
        json!({"queries":["a"],"depth":"full"}),
        json!({"queries":["a"],"mode":"news"}),
        json!({"queries":["a"],"unknown":true}),
        json!({"queries":["x".repeat(2001)]}),
    ] {
        assert!(SearchRequest::parse(input.clone()).is_err(), "{input}");
    }
    assert_eq!(
        tool.presentation(&json!({"queries":["rust","tokio"]}))
            .summary
            .as_deref(),
        Some("rust; tokio")
    );
}

#[test]
fn provider_selection_has_no_legacy_aliases_or_automatic_key_fallback() {
    for provider in [
        WebSearchProvider::Keyless,
        WebSearchProvider::Exa,
        WebSearchProvider::Firecrawl,
    ] {
        assert_eq!(WebSearchProvider::parse(provider.as_str()), Some(provider));
        assert_eq!(provider.next().previous(), provider);
        assert_eq!(provider.previous().next(), provider);
    }
    for removed in ["auto", "brave", "perplexity"] {
        assert_eq!(WebSearchProvider::parse(removed), None);
    }
    assert_eq!(WebSearchProvider::Keyless.api_key().unwrap(), None);
}

#[test]
fn reciprocal_rank_fusion_deduplicates_per_query_and_preserves_distinct_urls() {
    let merged = merge_results(
        vec![
            (
                0,
                vec![
                    result("https://example.org/a?utm_source=x#heading", "short"),
                    result("https://example.org/a", "duplicate must not boost score"),
                    result("https://example.org/shared", "first query"),
                ],
            ),
            (
                1,
                vec![
                    result("https://example.org/shared", "longer second query snippet"),
                    result("https://example.org/b", "other"),
                ],
            ),
        ],
        20,
    );
    assert_eq!(merged.len(), 3);
    assert_eq!(merged[0].url, "https://example.org/shared");
    assert_eq!(merged[0].query_indexes, [0, 1]);
    assert_eq!(merged[0].snippet, "longer second query snippet");
    assert_eq!(merged[1].url, "https://example.org/a?utm_source=x#heading");
    assert_eq!(merged[1].query_indexes, [0]);
    assert_eq!(
        merge_results(
            vec![(
                0,
                vec![
                    result("https://example.org/a", "é".repeat(1300).as_str()),
                    result("https://example.org/b", "x")
                ]
            )],
            1
        )[0]
        .snippet
        .chars()
        .count(),
        1200
    );
    assert_eq!(
        canonical_url("https://EXAMPLE.org:443/a?x=1&utm_source=a&y=2#x").as_deref(),
        Some("https://example.org/a?x=1&y=2")
    );
    assert_ne!(
        canonical_url("https://example.org/a"),
        canonical_url("https://example.org/a/")
    );
    assert!(canonical_url("file:///etc/passwd").is_none());
    assert!(canonical_url("https://user:secret@example.org").is_none());
}

#[tokio::test]
async fn source_enrichment_blocks_private_targets_and_preserves_search_results() {
    let ctx = crate::test_support::tool_context(std::env::temp_dir());
    let mut response = SearchResponse {
        provider: WebSearchProvider::Keyless,
        queries: vec!["rust".into()],
        mode: SearchMode::General,
        depth: SearchDepth::Sources,
        results: (0..4)
            .map(|index| result(&format!("http://127.0.0.1/{index}"), "snippet"))
            .collect(),
        warnings: Vec::new(),
    };
    tokio::time::timeout(Duration::from_secs(2), sources::enrich(&mut response, &ctx))
        .await
        .expect("private targets must be rejected immediately");
    assert_eq!(response.results.len(), 4);
    assert_eq!(response.warnings.len(), 3);
    assert!(
        response
            .results
            .iter()
            .all(|result| result.source.is_none())
    );
    assert!(
        response
            .results
            .iter()
            .all(|result| result.snippet == "snippet")
    );
}

#[tokio::test]
async fn cancelled_and_expired_invocations_do_not_start_network_work() {
    let mut ctx = crate::test_support::tool_context(std::env::temp_dir());
    ctx.cancel_token.cancel();
    let result = WebSearchTool::new()
        .execute(json!({"queries":["rust"]}), &ctx)
        .await;
    assert!(result.is_error);
    assert!(result.content.contains("cancelled"));
    ctx.cancel_token = tokio_util::sync::CancellationToken::new();
    ctx.invocation_deadline = Some(crate::InvocationDeadline::new(
        tokio::time::Instant::now() - Duration::from_secs(1),
    ));
    let result = WebSearchTool::new()
        .execute(json!({"queries":["rust"]}), &ctx)
        .await;
    assert!(result.is_error);
    assert!(result.content.contains("deadline"), "{}", result.content);
}
