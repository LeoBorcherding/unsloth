//! Shared document pipeline for search enrichment and explicit URL fetching.

mod document;
pub(crate) mod render;
mod store;

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use serde::Deserialize;
use tokio::sync::Semaphore;

use crate::ToolContext;
use crate::tool_primitives::http::{self, NetworkPolicy};
pub(crate) use document::Document;

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RenderMode {
    #[default]
    Auto,
    Never,
    Browser,
}

pub(crate) struct WebState {
    documents: Mutex<store::DocumentStore>,
    pub(crate) requests: Semaphore,
    pub(crate) search: crate::web_search::SearchCache,
}

impl Default for WebState {
    fn default() -> Self {
        Self {
            documents: Mutex::new(store::DocumentStore::default()),
            requests: Semaphore::new(4),
            search: crate::web_search::SearchCache::default(),
        }
    }
}

pub(crate) fn retain(document: Document, ctx: &ToolContext) -> String {
    ctx.tool_runtime.web.documents.lock().insert(document)
}

pub(crate) fn recall(id: &str, ctx: &ToolContext) -> Result<Arc<Document>, String> {
    ctx.tool_runtime.web.documents.lock().get(id)
}

pub(crate) async fn fetch(
    url: &str,
    ctx: &ToolContext,
    public_only: bool,
    render_mode: RenderMode,
) -> Result<Document, String> {
    http::validate_url(url)?;
    let mut context = ctx.clone();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    context.invocation_deadline = Some(crate::InvocationDeadline::new(
        ctx.invocation_deadline
            .map_or(deadline, |old| old.instant().min(deadline)),
    ));
    // Do not timeout/drop the complete pipeline: subprocess adapters must await
    // teardown themselves. Each stage observes the shared absolute deadline.
    let result = fetch_inner(url, &context, public_only, render_mode).await;
    if context.cancel_token.is_cancelled() {
        return Err("Fetch cancelled".into());
    }
    if context
        .invocation_deadline
        .is_some_and(|deadline| deadline.remaining().is_zero())
    {
        return Err("Fetch deadline exceeded".into());
    }
    result
}

async fn fetch_inner(
    url: &str,
    ctx: &ToolContext,
    public_only: bool,
    mode: RenderMode,
) -> Result<Document, String> {
    if mode == RenderMode::Browser {
        return browser_document(url, ctx).await;
    }
    let response = http::request(
        reqwest::Method::GET,
        url,
        reqwest::header::HeaderMap::new(),
        None,
        if public_only {
            NetworkPolicy::PublicOnly
        } else {
            NetworkPolicy::Any
        },
        ctx,
    )
    .await?;
    if !(200..300).contains(&response.status) {
        return Err(format!("HTTP status {} fetching source", response.status));
    }
    let mime = response
        .content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let mut document = if mime == "application/pdf" || response.body.starts_with(b"%PDF-") {
        let text = render::pdf(&response.body, ctx).await?;
        Document {
            final_url: response.final_url,
            title: None,
            content_type: response.content_type,
            text,
            warnings: vec![],
            method: "pdf".into(),
        }
    } else {
        let text = response.text();
        let looks_html = text
            .trim_start()
            .get(..15)
            .is_some_and(|prefix| prefix.to_ascii_lowercase().starts_with("<!doctype html"))
            || text.trim_start().to_ascii_lowercase().starts_with("<html");
        if mime.contains("html") || (mime.is_empty() && looks_html) {
            match document::html_document(&text, &response.final_url, ctx) {
                Ok(document) => document,
                Err(error) if mode == RenderMode::Auto && error.contains("JavaScript") => {
                    return browser_document(&response.final_url, ctx).await.map_err(
                        |browser_error| format!("{error}. Browser fallback: {browser_error}"),
                    );
                }
                Err(error) => return Err(error),
            }
        } else {
            let textual = mime.starts_with("text/")
                || mime.contains("json")
                || mime.contains("xml")
                || mime.contains("javascript")
                || mime == "application/yaml"
                || mime.is_empty();
            if !textual || response.body.contains(&0) {
                return Err(format!("Unsupported binary content type: {mime}"));
            }
            if text.trim().is_empty() {
                return Err("Source returned an empty document".into());
            }
            Document {
                final_url: response.final_url,
                title: None,
                content_type: response.content_type,
                text,
                warnings: vec![],
                method: "text".into(),
            }
        }
    };
    document.bound();
    Ok(document)
}

async fn browser_document(url: &str, ctx: &ToolContext) -> Result<Document, String> {
    let _permit = tokio::select! {
        biased;
        () = ctx.cancel_token.cancelled() => return Err("Fetch cancelled".into()),
        result = tokio::time::timeout_at(ctx.invocation_deadline.expect("fetch deadline").instant(), ctx.tool_runtime.web.requests.acquire()) => {
            result.map_err(|_| "Fetch deadline exceeded")?.map_err(|_| "Web runtime closed")?
        }
    };
    let page = render::render(url, ctx).await?;
    let mut document = document::html_document(&page.html, &page.final_url, ctx)?;
    document.title = page.title.or(document.title);
    document.warnings.extend(page.warnings);
    document.method = "moli".into();
    Ok(document)
}
