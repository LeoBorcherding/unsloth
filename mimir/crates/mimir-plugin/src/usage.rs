use std::{future::Future, pin::Pin, sync::Arc};

use mimir_runtime::ServiceKey;

pub const USAGE_QUERY_SERVICE: ServiceKey<UsageQueryService> = ServiceKey::new("mimir.usage-query");

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UsageScope {
    CurrentRoot,
    Global,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UsageQueryRequest {
    pub scope: UsageScope,
    pub start_date: Option<String>,
    pub end_date: String,
    pub as_of: String,
    pub timezone_offset_minutes: i16,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct UsageTotals {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub requests: u64,
    pub sessions: u64,
    pub active_days: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct UsageModel {
    pub provider: String,
    pub model: String,
    pub totals: UsageTotals,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct UsageDay {
    pub date: String,
    pub tokens: u64,
    pub requests: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct UsageQueryResponse {
    pub totals: UsageTotals,
    pub models: Vec<UsageModel>,
    pub daily: Vec<UsageDay>,
}

type QueryFuture = Pin<Box<dyn Future<Output = Result<UsageQueryResponse, String>> + Send>>;
type QueryFn = dyn Fn(String, UsageQueryRequest) -> QueryFuture + Send + Sync;

/// Host-owned, read-only aggregate usage capability. Authorization is checked by
/// plugin identity on every query.
#[derive(Clone)]
pub struct UsageQueryService {
    query: Arc<QueryFn>,
}

impl UsageQueryService {
    pub fn new<F, Fut>(query: F) -> Self
    where
        F: Fn(String, UsageQueryRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<UsageQueryResponse, String>> + Send + 'static,
    {
        Self {
            query: Arc::new(move |plugin_id, request| Box::pin(query(plugin_id, request))),
        }
    }

    /// Queries usage visible to one plugin.
    ///
    /// # Errors
    /// Returns the configured query service error.
    pub async fn query(
        &self,
        plugin_id: String,
        request: UsageQueryRequest,
    ) -> Result<UsageQueryResponse, String> {
        (self.query)(plugin_id, request).await
    }
}
