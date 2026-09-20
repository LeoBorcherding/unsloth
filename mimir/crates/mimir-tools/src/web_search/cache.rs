//! Runtime-local raw search reuse; the gate also owns engine pacing state.

use std::collections::VecDeque;
use std::time::Duration;

use tokio::sync::Mutex;
use tokio::time::Instant;

use super::providers::SearchBatch;
use super::{
    SearchMode, SearchRequest, bounded_context, bounded_text, check_context, keyless, validated_url,
};
use crate::ToolContext;

const TTL: Duration = Duration::from_secs(60);
const CAPACITY: usize = 32;

#[derive(Default)]
pub(crate) struct SearchCache(Mutex<State>);

#[derive(Default)]
struct State {
    entries: VecDeque<Entry>,
    engines: keyless::EngineState,
}

struct Entry {
    query: String,
    mode: SearchMode,
    num_results: usize,
    inserted: Instant,
    batch: SearchBatch,
}

pub(super) async fn search(
    query: &str,
    options: &SearchRequest,
    ctx: &ToolContext,
) -> Result<SearchBatch, String> {
    search_inner(
        query,
        options,
        ctx,
        #[cfg(test)]
        None,
    )
    .await
}

async fn search_inner(
    query: &str,
    options: &SearchRequest,
    ctx: &ToolContext,
    #[cfg(test)] fetch: Option<TestFetch<'_>>,
) -> Result<SearchBatch, String> {
    // One deadline covers admission and network work, even without a caller budget.
    let context = bounded_context(ctx, Duration::from_secs(30));
    let deadline = context
        .invocation_deadline
        .expect("search deadline")
        .instant();
    let work = async {
        let mut state = ctx.tool_runtime.web.search.0.lock().await;
        check_context(&context)?;
        let now = Instant::now();
        state
            .entries
            .retain(|entry| now.duration_since(entry.inserted) < TTL);
        if let Some(entry) = state.entries.iter().find(|entry| {
            entry.query == query
                && entry.mode == options.mode
                && entry.num_results == options.num_results
        }) {
            let mut batch = entry.batch.clone();
            batch.warnings.insert(
                0,
                format!(
                    "Keyless search cache hit (age {}s); results were not refreshed.",
                    now.duration_since(entry.inserted).as_secs()
                ),
            );
            batch.warnings.truncate(8);
            return Ok(batch);
        }
        // Holding the gate through the owned future coalesces duplicate callers.
        #[cfg(test)]
        let mut batch = match fetch {
            Some(fetch) => fetch.await?,
            None => keyless::search(query, options, &context, &mut state.engines).await?,
        };
        #[cfg(not(test))]
        let mut batch = keyless::search(query, options, &context, &mut state.engines).await?;
        check_context(&context)?;
        bound(&mut batch, options.num_results);
        if !batch.results.is_empty() {
            if state.entries.len() == CAPACITY {
                state.entries.pop_front();
            }
            state.entries.push_back(Entry {
                query: query.to_string(),
                mode: options.mode,
                num_results: options.num_results,
                inserted: Instant::now(),
                batch: batch.clone(),
            });
        }
        Ok(batch)
    };
    // Keyless work is HTTP-only: dropping it owns cancellation, with no subprocess
    // teardown or detached tasks to await.
    tokio::select! {
        biased;
        () = ctx.cancel_token.cancelled() => Err("web_search cancelled".into()),
        () = tokio::time::sleep_until(deadline) => Err("web_search deadline exceeded".into()),
        result = work => result,
    }
}

fn bound(batch: &mut SearchBatch, count: usize) {
    batch
        .results
        .retain(|result| validated_url(&result.url).is_some());
    batch.results.truncate(count.min(20));
    for result in &mut batch.results {
        result.title = bounded_text(&result.title, 300);
        result.snippet = bounded_text(&result.snippet, 1200);
        result.published = result
            .published
            .as_ref()
            .map(|value| bounded_text(value, 80));
        // Only raw engine results belong here, never enriched documents or indexes.
        result.source = None;
        result.query_indexes.clear();
    }
    batch.warnings.truncate(8);
    for warning in &mut batch.warnings {
        *warning = bounded_text(warning, 240);
    }
}

#[cfg(test)]
type TestFetch<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<SearchBatch, String>> + Send + 'a>>;

#[cfg(test)]
mod tests {
    use super::super::{SearchDepth, SearchResult};
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    async fn search_with<F>(
        query: &str,
        options: &SearchRequest,
        ctx: &ToolContext,
        fetch: impl FnOnce() -> F,
    ) -> Result<SearchBatch, String>
    where
        F: std::future::Future<Output = Result<SearchBatch, String>> + Send,
    {
        search_inner(query, options, ctx, Some(Box::pin(fetch()))).await
    }

    fn options() -> SearchRequest {
        SearchRequest {
            queries: vec!["Rust".into()],
            num_results: 2,
            mode: SearchMode::General,
            depth: SearchDepth::Snippets,
        }
    }

    fn batch() -> SearchBatch {
        SearchBatch {
            results: vec![SearchResult {
                title: "Rust".into(),
                url: "https://example.org/rust?sig=a%2Fb".into(),
                snippet: "Result".into(),
                published: None,
                query_indexes: vec![],
                source: None,
            }],
            warnings: vec![],
        }
    }

    #[tokio::test]
    async fn exact_keys_ignore_depth_and_expire() {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let mut options = options();
        let calls = AtomicUsize::new(0);
        for query in ["Rust", "rust", "Rust "] {
            search_with(query, &options, &ctx, async || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(batch())
            })
            .await
            .unwrap();
        }
        options.depth = SearchDepth::Sources;
        let hit = search_with("Rust", &options, &ctx, async || panic!("cache miss"))
            .await
            .unwrap();
        assert!(
            hit.warnings
                .iter()
                .any(|warning| warning.contains("cache hit (age"))
        );
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        options.mode = SearchMode::Recent;
        search_with("Rust", &options, &ctx, async || Ok(batch()))
            .await
            .unwrap();
        options.num_results = 1;
        search_with("Rust", &options, &ctx, async || Ok(batch()))
            .await
            .unwrap();
        assert_eq!(ctx.tool_runtime.web.search.0.lock().await.entries.len(), 5);
        for entry in &mut ctx.tool_runtime.web.search.0.lock().await.entries {
            entry.inserted = Instant::now() - TTL;
        }
        search_with("Rust", &options, &ctx, async || Ok(batch()))
            .await
            .unwrap();
        assert_eq!(ctx.tool_runtime.web.search.0.lock().await.entries.len(), 1);
    }

    #[tokio::test]
    async fn capacity_is_fifo_and_failures_and_empty_batches_are_not_stored() {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let options = options();
        for index in 0..CAPACITY {
            search_with(&index.to_string(), &options, &ctx, async || Ok(batch()))
                .await
                .unwrap();
        }
        search_with("0", &options, &ctx, async || panic!("cache miss"))
            .await
            .unwrap();
        search_with("new", &options, &ctx, async || Ok(batch()))
            .await
            .unwrap();
        {
            let state = ctx.tool_runtime.web.search.0.lock().await;
            assert_eq!(state.entries.len(), CAPACITY);
            assert_eq!(state.entries.front().unwrap().query, "1");
        }
        for _ in 0..2 {
            assert!(
                search_with("error", &options, &ctx, async || Err("failure".into()))
                    .await
                    .is_err()
            );
            let empty = search_with("empty", &options, &ctx, async || {
                Ok(SearchBatch {
                    results: vec![],
                    warnings: vec![],
                })
            })
            .await
            .unwrap();
            assert!(empty.results.is_empty());
        }
        assert_eq!(
            ctx.tool_runtime.web.search.0.lock().await.entries.len(),
            CAPACITY
        );
    }

    #[tokio::test]
    async fn concurrent_duplicates_share_one_search() {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let options = options();
        let calls = AtomicUsize::new(0);
        let first = search_with("Rust", &options, &ctx, async || {
            calls.fetch_add(1, Ordering::SeqCst);
            tokio::task::yield_now().await;
            Ok(batch())
        });
        let second = search_with("Rust", &options, &ctx, async || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(batch())
        });
        let (first, second) = tokio::join!(first, second);
        assert!(first.unwrap().warnings.is_empty());
        assert!(second.unwrap().warnings[0].contains("cache hit"));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancellation_drops_active_work_and_releases_gate() {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let options = options();
        let started = tokio::sync::Notify::new();
        let work = search_with("Rust", &options, &ctx, async || {
            started.notify_one();
            std::future::pending().await
        });
        let cancel = async {
            started.notified().await;
            ctx.cancel_token.cancel();
        };
        let (result, ()) = tokio::join!(work, cancel);
        assert_eq!(result.err().unwrap(), "web_search cancelled");
        assert!(
            ctx.tool_runtime
                .web
                .search
                .0
                .try_lock()
                .unwrap()
                .entries
                .is_empty()
        );
    }

    #[tokio::test]
    async fn cancellation_and_deadlines_bound_gate_waits_and_work() {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let options = options();
        let guard = ctx.tool_runtime.web.search.0.lock().await;
        let waiting = search_with("Rust", &options, &ctx, async || panic!("gate held"));
        let cancel = async {
            tokio::task::yield_now().await;
            ctx.cancel_token.cancel();
        };
        let (result, ()) = tokio::join!(waiting, cancel);
        assert_eq!(result.err().unwrap(), "web_search cancelled");
        drop(guard);

        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let timed = bounded_context(&ctx, Duration::from_millis(10));
        let guard = ctx.tool_runtime.web.search.0.lock().await;
        assert_eq!(
            search_with("Rust", &options, &timed, async || panic!("gate held"))
                .await
                .err()
                .unwrap(),
            "web_search deadline exceeded"
        );
        drop(guard);
        let timed = bounded_context(&ctx, Duration::from_millis(10));
        assert_eq!(
            search_with("Rust", &options, &timed, async || std::future::pending()
                .await)
            .await
            .err()
            .unwrap(),
            "web_search deadline exceeded"
        );
        assert!(
            ctx.tool_runtime
                .web
                .search
                .0
                .try_lock()
                .unwrap()
                .entries
                .is_empty()
        );
        search_with("Rust", &options, &ctx, async || Ok(batch()))
            .await
            .unwrap();
    }

    #[test]
    fn stored_fields_are_bounded_without_shortening_urls() {
        let mut batch = batch();
        let url = batch.results[0].url.clone();
        batch.results[0].title = "界".repeat(400);
        batch.results[0].snippet = "界".repeat(1300);
        batch.results[0].published = Some("x".repeat(100));
        batch.warnings = vec!["x".repeat(300); 10];
        let mut invalid = batch.results[0].clone();
        invalid.url = format!("https://example.org/{}", "x".repeat(4096));
        batch.results.push(invalid);
        bound(&mut batch, 20);
        assert_eq!(batch.results.len(), 1);
        assert_eq!(batch.results[0].url, url);
        assert_eq!(batch.results[0].title.chars().count(), 300);
        assert_eq!(batch.results[0].snippet.chars().count(), 1200);
        assert_eq!(batch.results[0].published.as_ref().unwrap().len(), 82);
        assert_eq!(batch.warnings.len(), 8);
        assert!(
            batch
                .warnings
                .iter()
                .all(|warning| warning.chars().count() == 240)
        );
    }
}
