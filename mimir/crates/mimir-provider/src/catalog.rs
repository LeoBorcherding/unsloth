//! Lifecycle-owned catalog for native and component model-provider factories.
//!
//! One admitted inference is pinned to the exact provider generation it resolved.
//! Catalog mutation never holds a lock while discovering models or invoking a provider.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use mimir_types::{MimirError, ProviderFailure, Result, StopReason, StreamEvent};
use tokio::sync::{Notify, mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::{
    CompletionRequest, CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
};

const EVENT_CAPACITY: usize = 64;

/// Stable model metadata published by one provider generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDescriptor {
    /// Provider-local model identity. Qualified catalog identities are `provider/model`.
    pub id: String,
    pub name: Option<String>,
    pub context_window: Option<u64>,
    pub max_output_tokens: Option<u32>,
    pub capabilities: ProviderCapabilities,
    /// Automatic request cache hints safe for this model's exact provider generation.
    pub cache_hints: ProviderCacheHintPolicy,
}

/// A discoverable model with its stable qualified identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogModel {
    pub id: String,
    pub provider_id: String,
    pub owner: String,
    pub generation: u64,
    pub revision: u64,
    pub model: ModelDescriptor,
}

/// Host-only authority for one provider invocation.
///
/// This value is deliberately separate from [`CompletionRequest`], so native HTTP
/// request serializers cannot accidentally put workspace or session identity on the wire.
#[derive(Clone, Debug)]
pub struct InvocationContext {
    pub workspace: PathBuf,
    pub workspace_id: String,
    pub session_id: Option<String>,
    pub conversation_revision: Option<u64>,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub cancellation: CancellationToken,
}

/// The independently reported terminal state of a provider stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProviderTerminal {
    End(StopReason),
    Cancelled,
    Deadline,
    Failed(ProviderFailure),
}

/// A factory-owned stream. EOF has no terminal meaning; consumers must await `outcome`.
pub struct ProviderExecution {
    pub events: mpsc::Receiver<StreamEvent>,
    pub outcome: oneshot::Receiver<Result<ProviderTerminal>>,
}

impl ProviderExecution {
    #[must_use]
    pub fn new(
        events: mpsc::Receiver<StreamEvent>,
        outcome: oneshot::Receiver<Result<ProviderTerminal>>,
    ) -> Self {
        Self { events, outcome }
    }
}

/// Native and guest providers share this one factory boundary.
#[async_trait]
pub trait ProviderFactory: Send + Sync {
    /// Refresh the complete provider-local model snapshot.
    async fn discover(&self) -> Result<Vec<ModelDescriptor>>;

    /// Start exactly one inference. Implementations must observe context cancellation.
    async fn start(
        &self,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<ProviderExecution>;
}

/// Adapts an existing native [`Provider`] without changing its request wire format.
pub struct NativeProviderFactory {
    models: Vec<(ModelDescriptor, Arc<dyn Provider>)>,
}

impl NativeProviderFactory {
    #[must_use]
    pub fn new(provider: Arc<dyn Provider>, models: Vec<String>) -> Self {
        let models = models
            .into_iter()
            .map(|id| {
                let descriptor = ModelDescriptor {
                    context_window: Some(provider.context_window(&id)),
                    capabilities: provider.capabilities(&id),
                    id,
                    name: None,
                    max_output_tokens: None,
                    cache_hints: provider.cache_hint_policy(),
                };
                (descriptor, Arc::clone(&provider))
            })
            .collect();
        Self { models }
    }

    #[must_use]
    pub fn from_models(models: Vec<(ModelDescriptor, Arc<dyn Provider>)>) -> Self {
        Self { models }
    }
}

#[async_trait]
impl ProviderFactory for NativeProviderFactory {
    async fn discover(&self) -> Result<Vec<ModelDescriptor>> {
        Ok(self
            .models
            .iter()
            .map(|(descriptor, _)| descriptor.clone())
            .collect())
    }

    async fn start(
        &self,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<ProviderExecution> {
        let provider = self
            .models
            .iter()
            .find(|(descriptor, _)| descriptor.id == request.model)
            .map(|(_, provider)| provider)
            .ok_or_else(|| {
                MimirError::Provider(format!("model `{}` is unavailable", request.model))
            })?;
        let completion = provider.complete(request);
        tokio::pin!(completion);
        let stream = if let Some(deadline) = context.deadline {
            tokio::select! {
                biased;
                () = context.cancellation.cancelled() => return Err(MimirError::Cancelled),
                () = tokio::time::sleep_until(deadline) => {
                    return Err(MimirError::Provider("provider request deadline expired".into()));
                }
                result = &mut completion => result?,
            }
        } else {
            tokio::select! {
                biased;
                () = context.cancellation.cancelled() => return Err(MimirError::Cancelled),
                result = &mut completion => result?,
            }
        };
        Ok(normalize_native_stream(stream, context))
    }
}

fn normalize_native_stream(
    mut stream: CompletionStream,
    context: InvocationContext,
) -> ProviderExecution {
    let (events, receiver) = mpsc::channel(EVENT_CAPACITY);
    let (finished, outcome) = oneshot::channel();
    tokio::spawn(async move {
        let mut stop_reason = None;
        let terminal = loop {
            let next = if let Some(deadline) = context.deadline {
                tokio::select! {
                    biased;
                    () = context.cancellation.cancelled() => break ProviderTerminal::Cancelled,
                    () = tokio::time::sleep_until(deadline) => break ProviderTerminal::Deadline,
                    event = stream.recv() => event,
                }
            } else {
                tokio::select! {
                    biased;
                    () = context.cancellation.cancelled() => break ProviderTerminal::Cancelled,
                    event = stream.recv() => event,
                }
            };
            let Some(event) = next else {
                let _ = finished.send(Err(MimirError::ProviderStream {
                    failure: ProviderFailure::retryable(
                        "provider stream ended without a terminal event",
                        None,
                    ),
                }));
                return;
            };
            let failure = match &event {
                StreamEvent::Error { failure } => Some(ProviderTerminal::Failed(failure.clone())),
                StreamEvent::MessageDelta {
                    stop_reason: Some(reason),
                    ..
                } => {
                    stop_reason = Some(reason.clone());
                    None
                }
                _ => None,
            };
            let stopped = matches!(event, StreamEvent::MessageStop);
            let sent = if let Some(deadline) = context.deadline {
                tokio::select! {
                    biased;
                    () = context.cancellation.cancelled() => break ProviderTerminal::Cancelled,
                    () = tokio::time::sleep_until(deadline) => break ProviderTerminal::Deadline,
                    result = events.send(event) => result,
                }
            } else {
                tokio::select! {
                    biased;
                    () = context.cancellation.cancelled() => break ProviderTerminal::Cancelled,
                    result = events.send(event) => result,
                }
            };
            if sent.is_err() {
                break ProviderTerminal::Cancelled;
            }
            if let Some(failure) = failure {
                break failure;
            }
            if stopped {
                break ProviderTerminal::End(stop_reason.unwrap_or(StopReason::EndTurn));
            }
        };
        let _ = finished.send(Ok(terminal));
    });
    ProviderExecution::new(receiver, outcome)
}
async fn relay_execution(
    execution: ProviderExecution,
    events: mpsc::Sender<StreamEvent>,
    finished: oneshot::Sender<Result<ProviderTerminal>>,
    cancellation: CancellationToken,
    forwarding_done: CancellationToken,
    _lease: Lease,
) {
    let ProviderExecution {
        events: mut source_events,
        outcome: mut source_outcome,
    } = execution;
    loop {
        let event = tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                drop(source_events);
                let _ = tokio::time::timeout(Duration::from_secs(1), &mut source_outcome).await;
                let _ = finished.send(Ok(ProviderTerminal::Cancelled));
                forwarding_done.cancel();
                return;
            }
            event = source_events.recv() => event,
        };
        let Some(event) = event else { break };
        let sent = tokio::select! {
            biased;
            () = cancellation.cancelled() => false,
            result = events.send(event) => result.is_ok(),
        };
        if !sent {
            cancellation.cancel();
            drop(source_events);
            let _ = tokio::time::timeout(Duration::from_secs(1), &mut source_outcome).await;
            let _ = finished.send(Ok(ProviderTerminal::Cancelled));
            forwarding_done.cancel();
            return;
        }
    }
    let outcome = tokio::select! {
        biased;
        () = cancellation.cancelled() => {
            let _ = tokio::time::timeout(Duration::from_secs(1), &mut source_outcome).await;
            Ok(ProviderTerminal::Cancelled)
        }
        outcome = &mut source_outcome => outcome.unwrap_or_else(|_| {
            Err(MimirError::Provider(
                "provider dropped its terminal outcome".to_string(),
            ))
        }),
    };
    let _ = finished.send(outcome);
    forwarding_done.cancel();
}

#[derive(Default)]
struct CatalogState {
    providers: BTreeMap<String, Arc<Generation>>,
}

struct FactorySnapshot {
    factory: Arc<dyn ProviderFactory>,
    models: Vec<ModelDescriptor>,
    revision: u64,
}

struct Generation {
    provider_id: String,
    owner: String,
    generation: u64,
    snapshot: RwLock<FactorySnapshot>,
    accepting: AtomicBool,
    cancellation: CancellationToken,
    active: AtomicUsize,
    drained: Notify,
}

impl Generation {
    fn admit(self: &Arc<Self>) -> Option<Lease> {
        if !self.accepting.load(Ordering::Acquire) {
            return None;
        }
        self.active.fetch_add(1, Ordering::AcqRel);
        if !self.accepting.load(Ordering::Acquire) {
            self.release();
            return None;
        }
        Some(Lease(Arc::clone(self)))
    }

    fn release(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.drained.notify_waiters();
        }
    }

    async fn wait_drained(&self) {
        loop {
            let notified = self.drained.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

struct Lease(Arc<Generation>);
impl Drop for Lease {
    fn drop(&mut self) {
        self.0.release();
    }
}

/// The process/runtime-owned provider catalog used by built-ins and guest contributions.
#[derive(Clone, Default)]
pub struct ModelProviderCatalog {
    state: Arc<Mutex<CatalogState>>,
    next_generation: Arc<AtomicU64>,

    parent: Option<Arc<ModelProviderCatalog>>,
}

impl std::fmt::Debug for ModelProviderCatalog {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelProviderCatalog")
            .field("models", &self.models().len())
            .finish_non_exhaustive()
    }
}

impl ModelProviderCatalog {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(CatalogState::default())),
            next_generation: Arc::new(AtomicU64::new(1)),

            parent: None,
        }
    }

    /// Create a session-scoped catalog that dynamically projects runtime providers
    /// while keeping native configuration local to this session.
    #[must_use]
    pub fn scoped(parent: Self) -> Self {
        Self {
            state: Arc::new(Mutex::new(CatalogState::default())),
            next_generation: Arc::clone(&parent.next_generation),
            parent: Some(Arc::new(parent)),
        }
    }

    /// Register a provider identity. Identity collisions are always rejected.
    pub async fn register(
        &self,
        owner: impl Into<String>,
        provider_id: impl Into<String>,
        factory: Arc<dyn ProviderFactory>,
    ) -> Result<ProviderRegistration> {
        let models = factory.discover().await?;
        self.register_models(owner, provider_id, factory, models)
    }

    /// Register a factory with an already discovered model snapshot.
    ///
    /// Native composition uses this synchronous boundary because its registry has
    /// already resolved the complete metadata. Inference is still admitted and
    /// executed exclusively through this catalog.
    pub fn register_models(
        &self,
        owner: impl Into<String>,
        provider_id: impl Into<String>,
        factory: Arc<dyn ProviderFactory>,
        models: Vec<ModelDescriptor>,
    ) -> Result<ProviderRegistration> {
        let owner = owner.into();
        let provider_id = provider_id.into();
        validate_provider_id(&provider_id)?;

        if self.parent.as_ref().is_some_and(|parent| {
            parent
                .models()
                .iter()
                .any(|model| model.provider_id == provider_id)
        }) {
            return Err(MimirError::Provider(format!(
                "provider identity `{provider_id}` is already registered"
            )));
        }
        let models = validate_models(models)?;
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let entry = Arc::new(Generation {
            provider_id: provider_id.clone(),
            owner,
            generation,
            snapshot: RwLock::new(FactorySnapshot {
                factory,
                models,
                revision: generation,
            }),
            accepting: AtomicBool::new(true),
            cancellation: CancellationToken::new(),
            active: AtomicUsize::new(0),
            drained: Notify::new(),
        });
        let mut state = self.state.lock().expect("provider catalog lock poisoned");
        if state.providers.contains_key(&provider_id) {
            return Err(MimirError::Provider(format!(
                "provider identity `{provider_id}` is already registered"
            )));
        }
        state
            .providers
            .insert(provider_id.clone(), Arc::clone(&entry));
        Ok(ProviderRegistration {
            catalog: self.clone(),
            provider_id,
            generation,
            retired: false,
        })
    }

    #[must_use]
    pub fn models(&self) -> Vec<CatalogModel> {
        let mut models = self
            .parent
            .as_ref()
            .map_or_else(Vec::new, |parent| parent.models());
        let providers = self
            .state
            .lock()
            .expect("provider catalog lock poisoned")
            .providers
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for provider in providers {
            let snapshot = provider
                .snapshot
                .read()
                .expect("provider snapshot lock poisoned");
            let revision = snapshot.revision;
            let provider_models = snapshot.models.clone();
            drop(snapshot);
            models.extend(provider_models.into_iter().map(|model| CatalogModel {
                id: format!("{}/{}", provider.provider_id, model.id),
                provider_id: provider.provider_id.clone(),
                owner: provider.owner.clone(),
                generation: provider.generation,
                revision,
                model,
            }));
        }
        models
    }

    /// Resolve the current metadata and exact generation for one qualified model.
    #[must_use]
    pub fn model(&self, qualified_model: &str) -> Option<CatalogModel> {
        self.models()
            .into_iter()
            .find(|model| model.id == qualified_model)
    }

    /// Resolve and admit the current provider generation, with no fallback.
    pub async fn infer(
        &self,
        qualified_model: &str,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CatalogInference> {
        self.infer_generation(qualified_model, None, request, context)
            .await
    }

    /// Resolve and admit only the expected provider generation.
    pub async fn infer_exact(
        &self,
        qualified_model: &str,
        generation: u64,
        revision: u64,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CatalogInference> {
        self.infer_generation(
            qualified_model,
            Some((generation, revision)),
            request,
            context,
        )
        .await
    }

    async fn infer_generation(
        &self,
        qualified_model: &str,
        expected_snapshot: Option<(u64, u64)>,
        mut request: CompletionRequest,
        mut context: InvocationContext,
    ) -> Result<CatalogInference> {
        let (provider_id, model_id) = split_qualified_model(qualified_model)?;
        let local = self
            .state
            .lock()
            .expect("provider catalog lock poisoned")
            .providers
            .contains_key(provider_id);
        if !local {
            if let Some(parent) = &self.parent {
                return Box::pin(parent.infer_generation(
                    qualified_model,
                    expected_snapshot,
                    request,
                    context,
                ))
                .await;
            }
        }
        let (entry, lease) = {
            let state = self.state.lock().expect("provider catalog lock poisoned");
            let entry = state.providers.get(provider_id).cloned().ok_or_else(|| {
                MimirError::Provider(format!("provider `{provider_id}` is unavailable"))
            })?;
            if expected_snapshot.is_some_and(|(generation, _)| generation != entry.generation) {
                return Err(MimirError::Provider(format!(
                    "provider `{provider_id}` generation {} is stale",
                    expected_snapshot.expect("checked").0
                )));
            }
            let lease = entry.admit().ok_or_else(|| {
                MimirError::Provider(format!("provider `{provider_id}` is retiring"))
            })?;
            (entry, lease)
        };
        let factory = {
            let snapshot = entry
                .snapshot
                .read()
                .expect("provider snapshot lock poisoned");
            if expected_snapshot.is_some_and(|(_, revision)| revision != snapshot.revision) {
                return Err(MimirError::Provider(format!(
                    "provider `{provider_id}` snapshot revision {} is stale",
                    expected_snapshot.expect("checked").1
                )));
            }
            if !snapshot.models.iter().any(|model| model.id == model_id) {
                return Err(MimirError::Provider(format!(
                    "model `{qualified_model}` is unavailable"
                )));
            }
            Arc::clone(&snapshot.factory)
        };
        request.model = model_id.to_string();
        let caller_cancel = context.cancellation.clone();
        let call_cancel = CancellationToken::new();
        context.cancellation = call_cancel.clone();
        let retirement = entry.cancellation.clone();
        let forwarding_done = CancellationToken::new();
        let cancellation = call_cancel.clone();
        let done = forwarding_done.clone();
        tokio::spawn(async move {
            tokio::select! {
                () = caller_cancel.cancelled() => cancellation.cancel(),
                () = retirement.cancelled() => cancellation.cancel(),
                () = done.cancelled() => {},
            }
        });
        let execution = match factory.start(request, context).await {
            Ok(execution) => execution,
            Err(error) => {
                forwarding_done.cancel();
                return Err(error);
            }
        };
        let (events, receiver) = mpsc::channel(EVENT_CAPACITY);
        let (finished, outcome) = oneshot::channel();
        let provider_id = entry.provider_id.clone();
        let generation = entry.generation;
        let task_cancel = call_cancel.clone();
        tokio::spawn(relay_execution(
            execution,
            events,
            finished,
            task_cancel,
            forwarding_done,
            lease,
        ));
        Ok(CatalogInference {
            events: receiver,
            outcome,
            cancellation: call_cancel,
            provider_id,
            generation,
        })
    }

    async fn refresh(&self, provider_id: &str, generation: u64) -> Result<Vec<CatalogModel>> {
        let entry = self.exact(provider_id, generation)?;
        let (factory, revision) = {
            let snapshot = entry
                .snapshot
                .read()
                .expect("provider snapshot lock poisoned");
            (Arc::clone(&snapshot.factory), snapshot.revision)
        };
        let models = validate_models(factory.discover().await?)?;
        let current = self.exact(provider_id, generation)?;
        let next_revision = self.next_generation.fetch_add(1, Ordering::Relaxed);
        {
            let mut snapshot = current
                .snapshot
                .write()
                .expect("provider snapshot lock poisoned");
            if snapshot.revision != revision {
                return Err(MimirError::Provider(format!(
                    "provider `{provider_id}` snapshot revision {revision} is stale"
                )));
            }
            snapshot.models = models;
            snapshot.revision = next_revision;
        }
        Ok(self
            .models()
            .into_iter()
            .filter(|model| model.provider_id == provider_id)
            .collect())
    }

    async fn replace_factory(
        &self,
        provider_id: &str,
        generation: u64,
        factory: Arc<dyn ProviderFactory>,
    ) -> Result<Vec<CatalogModel>> {
        let current = self.exact(provider_id, generation)?;
        let revision = current
            .snapshot
            .read()
            .expect("provider snapshot lock poisoned")
            .revision;
        let models = validate_models(factory.discover().await?)?;
        let current = self.exact(provider_id, generation)?;
        let next_revision = self.next_generation.fetch_add(1, Ordering::Relaxed);
        {
            let mut snapshot = current
                .snapshot
                .write()
                .expect("provider snapshot lock poisoned");
            if snapshot.revision != revision {
                return Err(MimirError::Provider(format!(
                    "provider `{provider_id}` snapshot revision {revision} is stale"
                )));
            }
            *snapshot = FactorySnapshot {
                factory,
                models: models.clone(),
                revision: next_revision,
            };
        }
        Ok(models
            .into_iter()
            .map(|model| CatalogModel {
                id: format!("{provider_id}/{}", model.id),
                provider_id: provider_id.to_string(),
                owner: current.owner.clone(),
                generation,
                revision: next_revision,
                model,
            })
            .collect())
    }

    fn exact(&self, provider_id: &str, generation: u64) -> Result<Arc<Generation>> {
        let state = self.state.lock().expect("provider catalog lock poisoned");
        let entry = state.providers.get(provider_id).cloned().ok_or_else(|| {
            MimirError::Provider(format!("provider `{provider_id}` is unavailable"))
        })?;
        if entry.generation != generation {
            return Err(MimirError::Provider(format!(
                "provider `{provider_id}` generation {generation} is stale"
            )));
        }
        Ok(entry)
    }

    fn begin_retire(&self, provider_id: &str, generation: u64) -> Result<Option<Arc<Generation>>> {
        let mut state = self.state.lock().expect("provider catalog lock poisoned");
        let Some(entry) = state.providers.get(provider_id) else {
            return Ok(None);
        };
        if entry.generation != generation {
            return Err(MimirError::Provider(format!(
                "provider `{provider_id}` generation {generation} is stale"
            )));
        }
        let entry = state
            .providers
            .remove(provider_id)
            .expect("checked provider");
        entry.accepting.store(false, Ordering::Release);
        entry.cancellation.cancel();
        Ok(Some(entry))
    }

    async fn retire(&self, provider_id: &str, generation: u64) -> Result<()> {
        if let Some(entry) = self.begin_retire(provider_id, generation)? {
            entry.wait_drained().await;
        }
        Ok(())
    }
}

/// Exact inverse for one catalog contribution.
pub struct ProviderRegistration {
    catalog: ModelProviderCatalog,
    provider_id: String,
    generation: u64,
    retired: bool,
}

impl ProviderRegistration {
    #[must_use]
    pub fn provider_id(&self) -> &str {
        &self.provider_id
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Atomically replace model metadata after successful discovery and validation.
    /// A failed refresh leaves the prior snapshot visible.
    pub async fn refresh(&self) -> Result<Vec<CatalogModel>> {
        self.catalog
            .refresh(&self.provider_id, self.generation)
            .await
    }

    /// Atomically replace a provider's model snapshot and factory after successful discovery.
    /// Calls admitted before the swap remain pinned to the previous factory.
    pub async fn replace_factory(
        &self,
        factory: Arc<dyn ProviderFactory>,
    ) -> Result<Vec<CatalogModel>> {
        self.catalog
            .replace_factory(&self.provider_id, self.generation, factory)
            .await
    }

    /// Close admission, cancel admitted calls, and await their cleanup.
    pub async fn retire(mut self) -> Result<()> {
        self.retired = true;
        self.catalog
            .retire(&self.provider_id, self.generation)
            .await
    }
}

impl Drop for ProviderRegistration {
    fn drop(&mut self) {
        if self.retired {
            return;
        }
        let entry = self
            .catalog
            .begin_retire(&self.provider_id, self.generation)
            .ok()
            .flatten();
        if let (Some(entry), Ok(runtime)) = (entry, tokio::runtime::Handle::try_current()) {
            runtime.spawn(async move { entry.wait_drained().await });
        }
    }
}

/// One admitted exact-generation inference.
pub struct CatalogInference {
    pub events: mpsc::Receiver<StreamEvent>,
    pub outcome: oneshot::Receiver<Result<ProviderTerminal>>,
    cancellation: CancellationToken,
    provider_id: String,
    generation: u64,
}

impl CatalogInference {
    #[must_use]
    pub fn provider_id(&self) -> &str {
        &self.provider_id
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn cancel(&self) {
        self.cancellation.cancel();
    }
}

impl Drop for CatalogInference {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

fn validate_provider_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.contains('/')
        || !id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
    {
        return Err(MimirError::Provider(format!(
            "invalid provider identity `{id}`"
        )));
    }
    Ok(())
}

fn validate_models(models: Vec<ModelDescriptor>) -> Result<Vec<ModelDescriptor>> {
    let mut ids = BTreeSet::new();
    for model in &models {
        if model.id.is_empty() {
            return Err(MimirError::Provider(format!(
                "invalid provider-local model identity `{}`",
                model.id
            )));
        }
        if !ids.insert(model.id.clone()) {
            return Err(MimirError::Provider(format!(
                "provider publishes model `{}` more than once",
                model.id
            )));
        }
    }
    Ok(models)
}

fn split_qualified_model(id: &str) -> Result<(&str, &str)> {
    let Some((provider, model)) = id.split_once('/') else {
        return Err(MimirError::Provider(format!(
            "model identity `{id}` must be qualified as provider/model"
        )));
    };
    if provider.is_empty() || model.is_empty() {
        return Err(MimirError::Provider(format!(
            "invalid qualified model identity `{id}`"
        )));
    }
    Ok((provider, model))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct Factory {
        models: Mutex<std::result::Result<Vec<ModelDescriptor>, String>>,
        starts: AtomicUsize,
        unrelated: Option<Arc<AtomicUsize>>,
    }

    fn model(id: &str) -> ModelDescriptor {
        ModelDescriptor {
            id: id.into(),
            name: None,
            context_window: Some(1024),
            max_output_tokens: Some(64),
            capabilities: ProviderCapabilities {
                streaming: true,
                ..ProviderCapabilities::default()
            },
            cache_hints: ProviderCacheHintPolicy::disabled(),
        }
    }

    fn context() -> InvocationContext {
        InvocationContext {
            workspace: PathBuf::from("/workspace"),
            workspace_id: "workspace-1".into(),
            session_id: Some("session-1".into()),
            conversation_revision: Some(7),
            operation_id: "operation-1".into(),
            deadline: None,
            cancellation: CancellationToken::new(),
        }
    }

    #[async_trait]
    impl ProviderFactory for Factory {
        async fn discover(&self) -> Result<Vec<ModelDescriptor>> {
            self.models
                .lock()
                .unwrap()
                .clone()
                .map_err(MimirError::Provider)
        }

        async fn start(
            &self,
            request: CompletionRequest,
            context: InvocationContext,
        ) -> Result<ProviderExecution> {
            self.starts.fetch_add(1, Ordering::SeqCst);
            if let Some(unrelated) = &self.unrelated {
                unrelated.fetch_add(1, Ordering::SeqCst);
            }
            assert_eq!(request.model, "m");
            assert_eq!(context.workspace, PathBuf::from("/workspace"));
            assert_eq!(context.session_id.as_deref(), Some("session-1"));
            assert_eq!(context.conversation_revision, Some(7));
            let (tx, rx) = mpsc::channel(1);
            let (done, outcome) = oneshot::channel();
            tokio::spawn(async move {
                tx.send(StreamEvent::MessageStop).await.unwrap();
                let _ = done.send(Ok(ProviderTerminal::End(StopReason::EndTurn)));
            });
            Ok(ProviderExecution::new(rx, outcome))
        }
    }

    fn factory(models: Vec<ModelDescriptor>) -> Arc<Factory> {
        Arc::new(Factory {
            models: Mutex::new(Ok(models)),
            starts: AtomicUsize::new(0),
            unrelated: None,
        })
    }

    #[tokio::test]
    async fn registration_collision_resolution_and_explicit_terminal() {
        let catalog = ModelProviderCatalog::new();
        let selected = factory(vec![model("m")]);
        let unrelated = factory(vec![model("other")]);
        let first = catalog
            .register("native", "selected", selected.clone())
            .await
            .unwrap();
        let _other = catalog
            .register("native", "other", unrelated.clone())
            .await
            .unwrap();
        assert!(
            catalog
                .register("guest", "selected", factory(vec![]))
                .await
                .is_err()
        );
        assert_eq!(catalog.models().len(), 2);

        let mut inference = catalog
            .infer("selected/m", CompletionRequest::new("ignored"), context())
            .await
            .unwrap();
        assert_eq!(inference.generation(), first.generation());
        assert!(matches!(
            inference.events.recv().await,
            Some(StreamEvent::MessageStop)
        ));
        assert_eq!(
            (&mut inference.outcome).await.unwrap().unwrap(),
            ProviderTerminal::End(StopReason::EndTurn)
        );
        assert_eq!(selected.starts.load(Ordering::SeqCst), 1);
        assert_eq!(unrelated.starts.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn native_stream_eof_before_terminal_is_retryable_failure() {
        let (sender, receiver) = mpsc::channel(1);
        drop(sender);
        let mut execution = normalize_native_stream(CompletionStream::new(receiver), context());

        assert!(execution.events.recv().await.is_none());
        let error = execution
            .outcome
            .await
            .expect("normalizer must report an outcome")
            .expect_err("EOF without MessageStop or Error must not succeed");
        assert!(matches!(
            error,
            MimirError::ProviderStream { failure }
                if failure.is_retryable()
                    && failure.message.contains("without a terminal event")
        ));
    }

    #[tokio::test]
    async fn scoped_catalog_tracks_runtime_models_and_rejects_stale_generations() {
        let runtime = ModelProviderCatalog::new();
        let scoped = ModelProviderCatalog::scoped(runtime.clone());
        let first = runtime
            .register("guest", "bridge", factory(vec![model("m")]))
            .await
            .unwrap();
        let first_generation = first.generation();
        assert_eq!(scoped.models()[0].id, "bridge/m");
        first.retire().await.unwrap();

        let replacement = runtime
            .register("guest", "bridge", factory(vec![model("m")]))
            .await
            .unwrap();
        assert_ne!(replacement.generation(), first_generation);
        let error = match scoped
            .infer_exact(
                "bridge/m",
                first_generation,
                first_generation,
                CompletionRequest::new("ignored"),
                context(),
            )
            .await
        {
            Ok(_) => panic!("stale connection must not switch generations"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("stale"));

        let mut inference = scoped
            .infer_exact(
                "bridge/m",
                replacement.generation(),
                scoped.model("bridge/m").unwrap().revision,
                CompletionRequest::new("ignored"),
                context(),
            )
            .await
            .unwrap();
        assert!(matches!(
            inference.events.recv().await,
            Some(StreamEvent::MessageStop)
        ));
    }

    #[tokio::test]
    async fn failed_refresh_preserves_last_good_snapshot() {
        let catalog = ModelProviderCatalog::new();
        let factory = factory(vec![model("old")]);
        let registration = catalog
            .register("guest", "bridge", factory.clone())
            .await
            .unwrap();
        *factory.models.lock().unwrap() = Err("offline".into());
        assert!(registration.refresh().await.is_err());
        assert_eq!(catalog.models()[0].id, "bridge/old");
        *factory.models.lock().unwrap() = Ok(vec![model("new")]);
        registration.refresh().await.unwrap();
        assert_eq!(catalog.models()[0].id, "bridge/new");
    }

    struct HangingNativeProvider {
        started: Arc<Notify>,
    }

    #[async_trait]
    impl Provider for HangingNativeProvider {
        fn name(&self) -> &str {
            "hanging-native"
        }

        fn context_window(&self, _model: &str) -> u64 {
            1024
        }

        fn capabilities(&self, _model: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
            self.started.notify_one();
            std::future::pending().await
        }
    }

    #[tokio::test]
    async fn native_start_observes_deadline_and_retirement_cancellation() {
        let catalog = ModelProviderCatalog::new();
        let started = Arc::new(Notify::new());
        let registration = catalog
            .register(
                "native",
                "hanging",
                Arc::new(NativeProviderFactory::new(
                    Arc::new(HangingNativeProvider {
                        started: started.clone(),
                    }),
                    vec!["m".into()],
                )),
            )
            .await
            .unwrap();

        let mut deadline_context = context();
        deadline_context.deadline = Some(tokio::time::Instant::now() + Duration::from_millis(10));
        let error = catalog
            .infer(
                "hanging/m",
                CompletionRequest::new("ignored"),
                deadline_context,
            )
            .await
            .err()
            .expect("blocked native startup should reach its deadline");
        assert!(error.to_string().contains("deadline"));

        let started_wait = started.notified();
        let catalog_for_infer = catalog.clone();
        let inference = tokio::spawn(async move {
            catalog_for_infer
                .infer("hanging/m", CompletionRequest::new("ignored"), context())
                .await
        });
        started_wait.await;
        let retirement = tokio::spawn(registration.retire());
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(1), inference)
                .await
                .unwrap()
                .unwrap(),
            Err(MimirError::Cancelled)
        ));
        tokio::time::timeout(Duration::from_secs(1), retirement)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    struct BlockingFactory {
        started: Arc<Notify>,
        cancelled: Arc<Notify>,
    }

    #[async_trait]
    impl ProviderFactory for BlockingFactory {
        async fn discover(&self) -> Result<Vec<ModelDescriptor>> {
            Ok(vec![model("m")])
        }

        async fn start(
            &self,
            _request: CompletionRequest,
            context: InvocationContext,
        ) -> Result<ProviderExecution> {
            let (tx, rx) = mpsc::channel(1);
            let (done, outcome) = oneshot::channel();
            let started = self.started.clone();
            let cancelled = self.cancelled.clone();
            tokio::spawn(async move {
                started.notify_waiters();
                context.cancellation.cancelled().await;
                cancelled.notify_waiters();
                drop(tx);
                let _ = done.send(Ok(ProviderTerminal::Cancelled));
            });
            Ok(ProviderExecution::new(rx, outcome))
        }
    }

    #[tokio::test]
    async fn retirement_closes_admission_cancels_and_drains_exact_generation() {
        let catalog = ModelProviderCatalog::new();
        let started = Arc::new(Notify::new());
        let cancelled = Arc::new(Notify::new());
        let registration = catalog
            .register(
                "guest",
                "bridge",
                Arc::new(BlockingFactory {
                    started: started.clone(),
                    cancelled: cancelled.clone(),
                }),
            )
            .await
            .unwrap();
        let mut inference = catalog
            .infer("bridge/m", CompletionRequest::new("ignored"), context())
            .await
            .unwrap();
        let generation = inference.generation();
        let retire = tokio::spawn(registration.retire());
        cancelled.notified().await;
        assert!(
            catalog
                .infer("bridge/m", CompletionRequest::new("ignored"), context())
                .await
                .is_err()
        );
        assert_eq!(
            (&mut inference.outcome).await.unwrap().unwrap(),
            ProviderTerminal::Cancelled
        );
        drop(inference);
        retire.await.unwrap().unwrap();
        let replacement = catalog
            .register("guest", "bridge", factory(vec![model("m")]))
            .await
            .unwrap();
        assert_ne!(replacement.generation(), generation);
    }

    #[tokio::test]
    async fn factory_replacement_is_atomic_and_retirement_covers_admitted_calls() {
        let catalog = ModelProviderCatalog::new();
        let started = Arc::new(Notify::new());
        let cancelled = Arc::new(Notify::new());
        let registration = catalog
            .register(
                "guest",
                "bridge",
                Arc::new(BlockingFactory {
                    started: started.clone(),
                    cancelled: cancelled.clone(),
                }),
            )
            .await
            .unwrap();

        let mut inference = catalog
            .infer("bridge/m", CompletionRequest::new("ignored"), context())
            .await
            .unwrap();

        let invalid = factory(vec![model("duplicate"), model("duplicate")]);
        assert!(registration.replace_factory(invalid).await.is_err());
        assert_eq!(catalog.models()[0].id, "bridge/m");

        registration
            .replace_factory(factory(vec![model("new")]))
            .await
            .unwrap();
        assert_eq!(catalog.models()[0].id, "bridge/new");
        assert!(
            catalog
                .infer("bridge/m", CompletionRequest::new("ignored"), context())
                .await
                .is_err()
        );

        let cancelled_wait = cancelled.notified();
        let retirement = tokio::spawn(registration.retire());
        cancelled_wait.await;
        assert_eq!(
            (&mut inference.outcome).await.unwrap().unwrap(),
            ProviderTerminal::Cancelled
        );
        drop(inference);
        retirement.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn resolved_snapshot_is_rejected_after_factory_replacement() {
        let catalog = ModelProviderCatalog::new();
        let first = factory(vec![model("m")]);
        let replacement = factory(vec![model("m")]);
        let registration = catalog
            .register("guest", "bridge", first.clone())
            .await
            .unwrap();
        let selected = catalog.model("bridge/m").unwrap();

        registration
            .replace_factory(replacement.clone())
            .await
            .unwrap();
        let Err(error) = catalog
            .infer_exact(
                &selected.id,
                selected.generation,
                selected.revision,
                CompletionRequest::new("ignored"),
                context(),
            )
            .await
        else {
            panic!("selection resolved before replacement must be stale");
        };

        assert!(error.to_string().contains("stale"));
        assert_eq!(first.starts.load(Ordering::SeqCst), 0);
        assert_eq!(replacement.starts.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn early_drop_cancels_provider_and_slow_consumer_is_backpressured() {
        let catalog = ModelProviderCatalog::new();
        let cancelled = Arc::new(Notify::new());
        let registration = catalog
            .register(
                "guest",
                "bridge",
                Arc::new(BlockingFactory {
                    started: Arc::new(Notify::new()),
                    cancelled: cancelled.clone(),
                }),
            )
            .await
            .unwrap();
        let inference = catalog
            .infer("bridge/m", CompletionRequest::new("ignored"), context())
            .await
            .unwrap();
        drop(inference);
        tokio::time::timeout(Duration::from_secs(1), cancelled.notified())
            .await
            .unwrap();
        registration.retire().await.unwrap();
    }
}
