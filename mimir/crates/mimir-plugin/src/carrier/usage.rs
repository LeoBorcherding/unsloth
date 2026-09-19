use super::{GuestStore, bindings};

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
        service.query(plugin_id, request).await
    }
}
