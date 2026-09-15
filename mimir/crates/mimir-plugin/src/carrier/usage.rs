use super::{GuestStore, bindings};
use crate::{UsageDay, UsageModel, UsageQueryRequest, UsageQueryResponse, UsageScope, UsageTotals};

use bindings::mimir::usage::aggregate_usage as wit;

impl wit::Host for GuestStore {}

impl wit::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn query(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        request: wit::QueryRequest,
    ) -> Result<wit::Snapshot, String> {
        let (service, plugin_id) = accessor.with(|mut access| {
            let store = access.get();
            let service = store
                .activation()
                .usage_query
                .clone()
                .ok_or_else(|| "Usage query service unavailable".to_string())?;
            Ok::<_, String>((service, store.plugin_id.clone()))
        })?;
        service
            .query(
                plugin_id,
                UsageQueryRequest {
                    scope: match request.scope {
                        wit::Scope::CurrentRoot => UsageScope::CurrentRoot,
                        wit::Scope::Global => UsageScope::Global,
                    },
                    start_date: request.start_date,
                    end_date: request.end_date,
                    as_of: request.as_of,
                    timezone_offset_minutes: request.timezone_offset_minutes,
                },
            )
            .await
            .map(snapshot)
    }
}

fn snapshot(value: UsageQueryResponse) -> wit::Snapshot {
    wit::Snapshot {
        totals: totals(&value.totals),
        models: value
            .models
            .into_iter()
            .map(|model: UsageModel| wit::ModelUsage {
                provider: model.provider,
                model: model.model,
                totals: totals(&model.totals),
            })
            .collect(),
        daily: value
            .daily
            .into_iter()
            .map(|day: UsageDay| wit::DailyUsage {
                date: day.date,
                tokens: day.tokens,
                requests: day.requests,
            })
            .collect(),
    }
}

fn totals(value: &UsageTotals) -> wit::Totals {
    wit::Totals {
        input_tokens: value.input_tokens,
        output_tokens: value.output_tokens,
        reasoning_tokens: value.reasoning_tokens,
        cache_read_tokens: value.cache_read_tokens,
        cache_write_tokens: value.cache_write_tokens,
        requests: value.requests,
        sessions: value.sessions,
        active_days: value.active_days,
    }
}
