//! Activation-owned model-provider contributions.

use super::{
    Arc, Future, GuestInterceptor, GuestStore, Pin, Resource, ServiceKey, agent_types, bindings,
};
use futures::{
    FutureExt,
    future::{BoxFuture, Shared},
};
use tokio_util::sync::CancellationToken;

use bindings::exports::mimir::model_provider::provider_handler;
pub(crate) use bindings::mimir::model_provider::provider_catalog as wit;

pub const PROVIDER_CATALOG_SERVICE: ServiceKey<ProviderCatalogService> =
    ServiceKey::new("mimir.model-provider-catalog");

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct GuestProviderCallback(pub u32);

/// Exact host invocation metadata for a guest provider callback.
#[derive(Clone, Debug)]
pub struct ProviderCallContext {
    pub workspace_id: String,
    pub session_id: Option<String>,
    pub conversation_revision: Option<u64>,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub cancellation: CancellationToken,
}

/// Guest provider stream and its independent terminal outcome.
pub struct GuestProviderExecution {
    pub events: tokio::sync::mpsc::Receiver<agent_types::ModelStreamEvent>,
    pub outcome: tokio::sync::oneshot::Receiver<provider_handler::Outcome>,
}

/// Executable callback for one contributed provider generation.
#[derive(Clone)]
pub struct GuestProvider {
    callback: GuestProviderCallback,
    interceptor: GuestInterceptor,
}

impl GuestProvider {
    #[must_use]
    pub fn new(callback: GuestProviderCallback, interceptor: GuestInterceptor) -> Self {
        Self {
            callback,
            interceptor,
        }
    }

    /// Invoke the exact guest callback without consulting any other provider.
    ///
    /// # Errors
    /// Returns an error when the guest endpoint is unavailable or the callback fails.
    pub async fn infer(
        &self,
        request: agent_types::ModelRequest,
        context: ProviderCallContext,
    ) -> Result<GuestProviderExecution, String> {
        let endpoint = self.interceptor.endpoint()?;
        let callback = self.callback;
        let cancellation = context.cancellation.clone();
        endpoint
            .call(
                super::driver::Invocation {
                    point: "model-provider",
                    session_id: context.session_id.clone().map(Into::into),
                    deadline: context.deadline,
                    cancel: context.cancellation,
                    ..Default::default()
                },
                move |bindings, accessor, call_context| {
                    Box::pin(async move {
                        let response = bindings
                            .callbacks
                            .provider()?
                            .call_infer(
                                accessor,
                                Resource::new_borrow(callback.0),
                                call_context,
                                provider_handler::Invocation {
                                    workspace_id: context.workspace_id,
                                    session_id: context.session_id,
                                    conversation_revision: context.conversation_revision,
                                    operation_id: context.operation_id,
                                },
                                request,
                            )
                            .await?
                            .map_err(wasmtime::Error::msg)?;
                        let (events, receiver) = tokio::sync::mpsc::channel(64);
                        let (closed, _stream_closed) = tokio::sync::oneshot::channel();
                        let (finished, outcome) = tokio::sync::oneshot::channel();
                        accessor.with(|mut access| {
                            response
                                .events
                                .pipe(&mut access, super::stream::EventSink::new(events, closed))?;
                            response
                                .completion
                                .pipe(&mut access, super::stream::Completion(Some(finished)))
                        })?;
                        Ok(Ok(GuestProviderExecution {
                            events: receiver,
                            outcome,
                        }))
                    })
                },
            )
            .await
            .inspect_err(|_| cancellation.cancel())
    }
}

type RegistrationFuture =
    Pin<Box<dyn Future<Output = Result<ProviderContributionRegistration, String>> + Send>>;
type ProviderRegistrar = Arc<
    dyn Fn(String, String, String, Vec<wit::Model>, GuestProvider) -> RegistrationFuture
        + Send
        + Sync,
>;
type NativeProviderRegistrar =
    Arc<dyn Fn(String, String, String, wit::NativeProvider) -> RegistrationFuture + Send + Sync>;

/// Runtime service that connects guest contributions to the host's sole model catalog.
#[derive(Clone)]
pub struct ProviderCatalogService {
    register: ProviderRegistrar,
    register_native: NativeProviderRegistrar,
}

impl std::fmt::Debug for ProviderCatalogService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProviderCatalogService")
            .finish_non_exhaustive()
    }
}

impl ProviderCatalogService {
    #[must_use]
    pub fn new<F, Fut>(register: F) -> Self
    where
        F: Fn(String, String, String, Vec<wit::Model>, GuestProvider) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<ProviderContributionRegistration, String>> + Send + 'static,
    {
        Self {
            register: Arc::new(move |plugin, activation, provider, models, callback| {
                Box::pin(register(plugin, activation, provider, models, callback))
            }),
            register_native: Arc::new(|_, _, _, _| {
                Box::pin(async { Err("native provider registration is unavailable".into()) })
            }),
        }
    }

    #[must_use]
    pub fn with_native<F, Fut, N, NFut>(register: F, register_native: N) -> Self
    where
        F: Fn(String, String, String, Vec<wit::Model>, GuestProvider) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<ProviderContributionRegistration, String>> + Send + 'static,
        N: Fn(String, String, String, wit::NativeProvider) -> NFut + Send + Sync + 'static,
        NFut: Future<Output = Result<ProviderContributionRegistration, String>> + Send + 'static,
    {
        Self {
            register: Arc::new(move |plugin, activation, provider, models, callback| {
                Box::pin(register(plugin, activation, provider, models, callback))
            }),
            register_native: Arc::new(move |plugin, activation, provider, spec| {
                Box::pin(register_native(plugin, activation, provider, spec))
            }),
        }
    }
}

type MutationFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;
type ProviderMutation = Arc<dyn Fn(Vec<wit::Model>) -> MutationFuture + Send + Sync>;
type NativeProviderMutation = Arc<dyn Fn(Vec<wit::NativeModel>) -> MutationFuture + Send + Sync>;
type ProviderRetirement = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;

/// Exact inverse and update authority returned by the host catalog adapter.
pub struct ProviderContributionRegistration {
    generation: u64,
    replace_models: ProviderMutation,
    replace_native_models: NativeProviderMutation,
    retire: Option<Box<dyn FnOnce() -> ProviderRetirement + Send>>,
}

impl ProviderContributionRegistration {
    #[must_use]
    pub fn new<R, RFut, U, UFut>(generation: u64, replace_models: U, retire: R) -> Self
    where
        R: FnOnce() -> RFut + Send + 'static,
        RFut: Future<Output = Result<(), String>> + Send + 'static,
        U: Fn(Vec<wit::Model>) -> UFut + Send + Sync + 'static,
        UFut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            generation,
            replace_models: Arc::new(move |models| Box::pin(replace_models(models))),
            replace_native_models: Arc::new(|_| {
                Box::pin(async { Err("registration is not native-backed".into()) })
            }),
            retire: Some(Box::new(move || Box::pin(retire()))),
        }
    }

    #[must_use]
    pub fn new_native<R, RFut, U, UFut>(
        generation: u64,
        replace_native_models: U,
        retire: R,
    ) -> Self
    where
        R: FnOnce() -> RFut + Send + 'static,
        RFut: Future<Output = Result<(), String>> + Send + 'static,
        U: Fn(Vec<wit::NativeModel>) -> UFut + Send + Sync + 'static,
        UFut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            generation,
            replace_models: Arc::new(|_| {
                Box::pin(async { Err("registration is not callback-backed".into()) })
            }),
            replace_native_models: Arc::new(move |models| Box::pin(replace_native_models(models))),
            retire: Some(Box::new(move || Box::pin(retire()))),
        }
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn retire(mut self) -> ProviderRetirement {
        self.retire.take().expect("provider retirement used once")()
    }
}

impl Drop for ProviderContributionRegistration {
    fn drop(&mut self) {
        if let Some(retire) = self.retire.take()
            && let Ok(runtime) = tokio::runtime::Handle::try_current()
        {
            runtime.spawn(retire());
        }
    }
}

type Completion = Shared<BoxFuture<'static, Result<(), String>>>;

pub(super) struct RegisteredProvider {
    replace_models: ProviderMutation,
    replace_native_models: NativeProviderMutation,
    recovery_id: u64,
    closing: Option<Completion>,
}

impl GuestStore {
    fn begin_provider_close(&mut self, rep: u32) -> Result<Completion, String> {
        if let Some(closing) = self
            .provider_registrations
            .get(&rep)
            .ok_or("unknown provider registration")?
            .closing
            .clone()
        {
            return Ok(closing);
        }
        let recovery_id = self.provider_registrations[&rep].recovery_id;
        let recovery = self
            .activation()
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable")?
            .remove(recovery_id)
            .ok_or("provider registration has no recovery")?;
        let completion = recovery.recover().boxed().shared();
        self.track_retirement(completion.clone());
        self.provider_registrations
            .get_mut(&rep)
            .expect("checked provider registration")
            .closing = Some(completion.clone());
        Ok(completion)
    }
}

impl wit::Host for GuestStore {}

impl wit::HostRegistration for GuestStore {
    fn drop(&mut self, handle: Resource<wit::Registration>) -> wasmtime::Result<()> {
        drop(
            self.begin_provider_close(handle.rep())
                .map_err(wasmtime::Error::msg)?,
        );
        self.provider_registrations.remove(&handle.rep());
        Ok(())
    }
}

impl wit::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn add(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        provider_id: String,
        models: Vec<wit::Model>,
    ) -> Result<Resource<wit::Registration>, String> {
        let (service, plugin_id, activation_id, callback, interceptor) =
            accessor.with(|mut access| {
                let store = access.get();
                let activation = store.activation();
                let callback = activation
                    .contribution_handlers
                    .lock()
                    .map_err(|_| "guest contribution handlers are unavailable")?
                    .model_provider
                    .ok_or("guest did not export a Model Provider handler")?;
                Ok::<_, String>((
                    activation
                        .provider_catalog
                        .clone()
                        .ok_or("Model Provider Catalog service is unavailable")?,
                    store.plugin_id.clone(),
                    activation.activation_id.clone(),
                    callback,
                    activation.interceptor(),
                ))
            })?;
        let registration = (service.register)(
            plugin_id,
            activation_id,
            provider_id,
            models,
            GuestProvider::new(callback, interceptor),
        )
        .await?;
        accessor.with(|mut access| {
            let store = access.get();
            let generation = registration.generation();
            let replace_models = Arc::clone(&registration.replace_models);

            let replace_native_models = Arc::clone(&registration.replace_native_models);
            let recovery_id = store
                .activation()
                .recovery_ledger
                .lock()
                .map_err(|_| "guest recovery ledger is unavailable")?
                .push(
                    format!("guest provider generation {generation}"),
                    move || registration.retire(),
                );
            let rep = store.next_callback_rep();
            store.provider_registrations.insert(
                rep,
                RegisteredProvider {
                    replace_models,
                    replace_native_models,
                    recovery_id,
                    closing: None,
                },
            );
            Ok(Resource::new_own(rep))
        })
    }

    async fn add_native(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        provider_id: String,
        provider: wit::NativeProvider,
    ) -> Result<Resource<wit::Registration>, String> {
        let (service, plugin_id, activation_id) = accessor.with(|mut access| {
            let store = access.get();
            let activation = store.activation();
            Ok::<_, String>((
                activation
                    .provider_catalog
                    .clone()
                    .ok_or("Model Provider Catalog service is unavailable")?,
                store.plugin_id.clone(),
                activation.activation_id.clone(),
            ))
        })?;
        let registration =
            (service.register_native)(plugin_id, activation_id, provider_id, provider).await?;
        accessor.with(|mut access| {
            let store = access.get();
            let generation = registration.generation();
            let replace_models = Arc::clone(&registration.replace_models);
            let replace_native_models = Arc::clone(&registration.replace_native_models);
            let recovery_id = store
                .activation()
                .recovery_ledger
                .lock()
                .map_err(|_| "guest recovery ledger is unavailable")?
                .push(
                    format!("guest provider generation {generation}"),
                    move || registration.retire(),
                );
            let rep = store.next_callback_rep();
            store.provider_registrations.insert(
                rep,
                RegisteredProvider {
                    replace_models,
                    replace_native_models,
                    recovery_id,
                    closing: None,
                },
            );
            Ok(Resource::new_own(rep))
        })
    }
}

impl wit::HostRegistrationWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn replace_models(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        handle: Resource<wit::Registration>,
        models: Vec<wit::Model>,
    ) -> Result<(), String> {
        let mutation = accessor.with(|mut access| {
            let registration = access
                .get()
                .provider_registrations
                .get(&handle.rep())
                .ok_or("unknown provider registration")?;
            if registration.closing.is_some() {
                return Err("provider registration is closed".to_string());
            }
            Ok::<_, String>(Arc::clone(&registration.replace_models))
        })?;
        mutation(models).await
    }

    async fn replace_native_models(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        handle: Resource<wit::Registration>,
        models: Vec<wit::NativeModel>,
    ) -> Result<(), String> {
        let mutation = accessor.with(|mut access| {
            let registration = access
                .get()
                .provider_registrations
                .get(&handle.rep())
                .ok_or("unknown provider registration")?;
            if registration.closing.is_some() {
                return Err("provider registration is closed".to_string());
            }
            Ok::<_, String>(Arc::clone(&registration.replace_native_models))
        })?;
        mutation(models).await
    }

    async fn close(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        handle: Resource<wit::Registration>,
        context: super::CallContext,
    ) -> Result<(), String> {
        let (completion, operation) = accessor.with(|mut access| {
            let store = access.get();
            let operation = store.call_context(&context)?.operation.clone();
            Ok::<_, String>((store.begin_provider_close(handle.rep())?, operation))
        })?;
        tokio::select! {
            result = completion => result,
            () = operation.cancelled() => Err("provider close wait cancelled".into()),
        }
    }
}
