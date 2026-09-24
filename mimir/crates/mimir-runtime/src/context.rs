use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::ops::Deref;
use std::panic::AssertUnwindSafe;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures::FutureExt;
use thiserror::Error;
use tokio::sync::{Mutex, Notify, watch};
use tokio::time::Instant;

use crate::effect::Recovery;
use crate::service::{ComponentSpec, ServiceId, ServiceValue};
use crate::{Effect, ServiceKey};

pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;
pub type ComponentResult<T = ()> = Result<T, BoxError>;

const DEFAULT_RETIREMENT_TIMEOUT: Duration = Duration::from_secs(30);

/// A reusable native component definition.
///
/// Each mount is durable across dependency changes. Every dependency-satisfied
/// activation receives a fresh owner-bound scope and recovery ledger.
#[async_trait]
pub trait Component: Send + Sync + 'static {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult;
}

#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MountId(u64);

impl fmt::Debug for MountId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "MountId({})", self.0)
    }
}

impl fmt::Display for MountId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticStage {
    Activation,
    Carrier,
    Recovery,
}

/// One attributed lifecycle failure retained by the Context.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContextDiagnostic {
    mount: MountId,
    stage: DiagnosticStage,
    message: String,
}

impl ContextDiagnostic {
    const fn new(mount: MountId, stage: DiagnosticStage, message: String) -> Self {
        Self {
            mount,
            stage,
            message,
        }
    }

    #[must_use]
    ///
    /// # Errors
    ///
    /// Returns an error if the context or parent scope is closed, or the component specification cannot be admitted.
    pub const fn mount(&self) -> MountId {
        self.mount
    }

    #[must_use]
    pub const fn stage(&self) -> DiagnosticStage {
        self.stage
    }

    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ContextDiagnostic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "mount {} {:?} failure: {}",
            self.mount, self.stage, self.message
        )
    }
}

/// A currently unresolved dependency cycle among durable mounts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DependencyCycle {
    mounts: Vec<MountId>,
}

impl DependencyCycle {
    #[must_use]
    pub fn mounts(&self) -> &[MountId] {
        &self.mounts
    }
}

impl fmt::Display for DependencyCycle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "dependency cycle prevents activation: ")?;
        for (index, mount) in self.mounts.iter().enumerate() {
            if index > 0 {
                write!(formatter, " -> ")?;
            }
            write!(formatter, "{mount}")?;
        }
        if let Some(first) = self.mounts.first() {
            write!(formatter, " -> {first}")?;
        }
        Ok(())
    }
}

#[derive(Debug, Error)]
pub enum ContextError {
    #[error("composition Context is shutting down")]
    ShuttingDown,
    #[error("service `{name}` already has a mounted provider")]
    DuplicateService { name: &'static str },
    #[error("mount {mount} did not declare requirement `{name}`")]
    UndeclaredService { mount: MountId, name: &'static str },
    #[error("optional service `{name}` is not available to mount {mount}")]
    ServiceUnavailable { mount: MountId, name: &'static str },
    #[error("mount {mount} did not declare provision `{name}`")]
    UndeclaredProvision { mount: MountId, name: &'static str },
    #[error("mount {mount} provided service `{name}` more than once in one activation")]
    DuplicateProvision { mount: MountId, name: &'static str },
    #[error("activation scope for mount {mount} is no longer accepting work")]
    ScopeClosed { mount: MountId },
    #[error("effect installation for mount {mount} failed: {source}")]
    Effect {
        mount: MountId,
        #[source]
        source: BoxError,
    },
    #[error("mount {mount} did not finish retirement before its deadline")]
    RetirementIncomplete { mount: MountId },
}

/// Admission gate shared by every borrow, callback, stream, and carrier call
/// that may continue observing one activation.
///
/// Retirement closes the gate before withdrawing providers and waits for all
/// admitted [`UseLease`] values to drop before beginning recovery.
#[derive(Clone)]
pub struct UseGate {
    inner: Arc<UseState>,
}

struct UseState {
    accepting: AtomicBool,
    active: AtomicUsize,
    changed: Notify,
}

impl UseGate {
    fn new() -> Self {
        Self {
            inner: Arc::new(UseState {
                accepting: AtomicBool::new(true),
                active: AtomicUsize::new(0),
                changed: Notify::new(),
            }),
        }
    }

    /// Pins this activation for one in-flight operation.
    ///
    /// # Errors
    ///
    /// Returns `UseRejected` after this activation stops accepting new uses.
    pub fn acquire(&self) -> Result<UseLease, UseRejected> {
        if !self.inner.accepting.load(Ordering::SeqCst) {
            return Err(UseRejected);
        }
        self.inner.active.fetch_add(1, Ordering::SeqCst);
        if self.inner.accepting.load(Ordering::SeqCst) {
            Ok(UseLease {
                inner: self.inner.clone(),
            })
        } else {
            release_use(&self.inner);
            Err(UseRejected)
        }
    }

    #[must_use]
    pub fn is_accepting(&self) -> bool {
        self.inner.accepting.load(Ordering::SeqCst)
    }

    /// Waits until retirement or fatal carrier loss stops new work.
    pub async fn closed(&self) {
        while self.is_accepting() {
            let changed = self.inner.changed.notified();
            if !self.is_accepting() {
                break;
            }
            changed.await;
        }
    }

    fn close(&self) {
        if self.inner.accepting.swap(false, Ordering::SeqCst) {
            self.inner.changed.notify_waiters();
        }
    }

    fn is_quiescent(&self) -> bool {
        self.inner.active.load(Ordering::SeqCst) == 0
    }

    async fn wait_for_quiescence(&self) {
        while !self.is_quiescent() {
            let changed = self.inner.changed.notified();
            if self.is_quiescent() {
                break;
            }
            changed.await;
        }
    }
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[error("activation is no longer accepting work")]
pub struct UseRejected;

/// An admitted operation that keeps its activation and provider lineage alive.
pub struct UseLease {
    inner: Arc<UseState>,
}

impl Drop for UseLease {
    fn drop(&mut self) {
        release_use(&self.inner);
    }
}

fn release_use(state: &UseState) {
    let previous = state.active.fetch_sub(1, Ordering::SeqCst);
    debug_assert!(previous > 0, "a use lease is released exactly once");
    if previous == 1 {
        state.changed.notify_waiters();
    }
}

/// A typed service value pinned to the provider activation from which it was
/// borrowed.
pub struct ServiceBorrow<T> {
    value: T,
    _lease: UseLease,
}

impl<T> Deref for ServiceBorrow<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

/// A host-owned mediated composition environment.
///
/// Root components enter through the host. Descendants can enter only through
/// their owner's [`ActivationScope`].
#[derive(Clone)]
pub struct Context {
    inner: Arc<ContextInner>,
}

impl Context {
    #[must_use]
    pub fn new() -> Self {
        Self::with_retirement_timeout(DEFAULT_RETIREMENT_TIMEOUT)
    }

    /// Creates a Context with one host-wide outer deadline for retirement.
    #[must_use]
    pub fn with_retirement_timeout(retirement_timeout: Duration) -> Self {
        Self {
            inner: Arc::new(ContextInner {
                state: Mutex::new(ContextState {
                    next_mount_id: 1,
                    mounts: HashMap::new(),
                    published: HashMap::new(),
                    diagnostics: Vec::new(),
                    closing: false,
                }),
                changed: Notify::new(),
                retirement_timeout,
            }),
        }
    }

    /// Inserts a durable mount.
    ///
    /// Missing requirements leave the mount ordinarily inactive. When it is
    /// ready, this call drives all immediately available lifecycle work before
    /// returning.
    ///
    /// # Errors
    ///
    /// Returns an error if the context or parent scope is closed, or the component specification cannot be admitted.
    pub async fn mount(&self, component: Arc<dyn Component>) -> Result<MountHandle, ContextError> {
        self.inner.clone().insert(None, component).await
    }

    /// Retires a mount by identity. This host-facing entry point permits a
    /// carrier or parent coordinator to withdraw an activation still in flight.
    pub async fn retire(&self, id: MountId) {
        self.inner.clone().retire(id).await;
    }

    /// Reports fatal carrier loss, withdraws all live work, and leaves the
    /// mount failed for inspection until it is restarted or retired.
    pub async fn carrier_failed(&self, id: MountId, message: impl Into<String>) {
        self.inner.clone().carrier_failed(id, message.into()).await;
    }

    /// Retires every mount and returns only after all observers have drained
    /// and all recoveries have been attempted.
    pub async fn shutdown(&self) {
        let deadline = Instant::now() + self.inner.retirement_timeout;
        let completions = {
            let mut state = self.inner.state.lock().await;
            state.closing = true;
            let completions = state
                .mounts
                .iter()
                .map(|(id, record)| (*id, record.completion.clone()))
                .collect::<Vec<_>>();
            let ids = state.mounts.keys().copied().collect::<Vec<_>>();
            for id in ids {
                state.request_retirement(id);
            }
            state.reconcile_withdrawals();
            completions
        };
        self.inner.changed.notify_waiters();
        self.inner.kick();
        for (id, completion) in completions {
            if tokio::time::timeout_at(deadline, completion.wait())
                .await
                .is_err()
            {
                self.inner.mark_stuck_retiring(id).await;
            }
        }
    }

    /// Completed lifecycle diagnostics, including every failed recovery
    /// inverse rather than only the first one.
    pub async fn diagnostics(&self) -> Vec<ContextDiagnostic> {
        self.inner.state.lock().await.diagnostics.clone()
    }

    /// Reports dependency cycles that currently prevent otherwise fully
    /// declared inactive mounts from activating.
    pub async fn dependency_cycles(&self) -> Vec<DependencyCycle> {
        self.inner.state.lock().await.dependency_cycles()
    }
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

struct ScopedService {
    value: ServiceValue,
    provider_uses: UseGate,
}

/// The only component-facing composition capability.
///
/// Its provider snapshot belongs to one activation generation and cannot be
/// rebound by component code.
pub struct ActivationScope {
    context: Arc<ContextInner>,
    owner: MountId,
    parent: Option<MountId>,
    generation: u64,
    declared_requirements: HashSet<ServiceId>,
    declared_provisions: HashSet<ServiceId>,
    services: HashMap<ServiceId, ScopedService>,
    uses: UseGate,
}

impl ActivationScope {
    #[must_use]
    pub const fn owner(&self) -> MountId {
        self.owner
    }

    /// Returns the host-assigned generation of this activation.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub const fn parent(&self) -> Option<MountId> {
        self.parent
    }

    /// Borrows a declared service and pins its exact provider activation until
    /// the returned value is dropped.
    ///
    /// # Errors
    ///
    /// Returns an error for an undeclared service, an absent optional service
    /// (use [`Self::try_require`] for those), or a scope/provider that has
    /// stopped accepting uses.
    ///
    /// # Panics
    ///
    /// Panics if an admitted activation has an incorrectly typed service snapshot, indicating a runtime invariant violation.
    pub async fn require<T>(&self, key: ServiceKey<T>) -> Result<ServiceBorrow<T>, ContextError>
    where
        T: Clone + Send + Sync + 'static,
    {
        self.try_require(key)
            .await?
            .ok_or(ContextError::ServiceUnavailable {
                mount: self.owner,
                name: key.name(),
            })
    }

    /// Borrows a declared service like [`Self::require`]; `None` when an
    /// optional service has no provider in this activation.
    ///
    /// # Errors
    ///
    /// Returns an error for an undeclared service or a scope/provider that has stopped accepting uses.
    ///
    /// # Panics
    ///
    /// Panics if an admitted activation has an incorrectly typed service snapshot, indicating a runtime invariant violation.
    pub async fn try_require<T>(
        &self,
        key: ServiceKey<T>,
    ) -> Result<Option<ServiceBorrow<T>>, ContextError>
    where
        T: Clone + Send + Sync + 'static,
    {
        let id = ServiceId::of(key);
        if !self.declared_requirements.contains(&id) {
            return Err(ContextError::UndeclaredService {
                mount: self.owner,
                name: id.name(),
            });
        }
        self.ensure_open().await?;

        let Some(service) = self.services.get(&id) else {
            return Ok(None);
        };
        let lease = service
            .provider_uses
            .acquire()
            .map_err(|_| ContextError::ScopeClosed { mount: self.owner })?;
        let value = service
            .value
            .downcast_ref::<T>()
            .expect("declared service snapshots are type-checked when activation begins")
            .clone();
        Ok(Some(ServiceBorrow {
            value,
            _lease: lease,
        }))
    }

    /// Returns the activation's common admission gate. Domain services retain
    /// this gate beside owner-attributed callbacks, streams, and carrier calls.
    ///
    /// # Errors
    ///
    /// Returns an error if this activation scope has closed.
    pub async fn use_gate(&self) -> Result<UseGate, ContextError> {
        self.ensure_open().await?;
        Ok(self.uses.clone())
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        !self.uses.is_accepting()
    }

    pub async fn cancelled(&self) {
        self.uses.closed().await;
    }

    /// Stages one declared provision for this activation.
    ///
    /// Staged values do not resolve for consumers until activation completes.
    ///
    /// # Errors
    ///
    /// Returns an error for an undeclared or duplicate provision, or a closed activation scope.
    pub async fn provide<T>(&self, key: ServiceKey<T>, value: T) -> Result<(), ContextError>
    where
        T: Clone + Send + Sync + 'static,
    {
        let id = ServiceId::of(key);
        if !self.declared_provisions.contains(&id) {
            return Err(ContextError::UndeclaredProvision {
                mount: self.owner,
                name: id.name(),
            });
        }

        let mut state = self.context.state.lock().await;
        state.reconcile_withdrawals();
        let is_open = state.activation_is_open(self.owner, self.generation);
        if !is_open {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        }
        let Some(record) = state.mounts.get_mut(&self.owner) else {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        };
        let MountState::Activating(activation) = &mut record.state else {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        };
        if activation.provisions.contains_key(&id) {
            return Err(ContextError::DuplicateProvision {
                mount: self.owner,
                name: id.name(),
            });
        }
        activation.provisions.insert(id, Arc::new(value));
        Ok(())
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the effect fails or the activation closes before its output is admitted. Applied effects remain owned for recovery.
    pub async fn install<T>(&self, effect: Effect<T>) -> Result<T, ContextError>
    where
        T: Send + 'static,
    {
        self.ensure_open().await?;
        let applied = effect
            .apply(self.owner)
            .await
            .map_err(|source| ContextError::Effect {
                mount: self.owner,
                source,
            })?;

        let mut state = self.context.state.lock().await;
        state.reconcile_withdrawals();
        let is_open = state.activation_is_open(self.owner, self.generation);
        let accepted = state.mounts.get_mut(&self.owner).and_then(|record| {
            let retiring = record.retiring;
            match &mut record.state {
                MountState::Activating(activation) if activation.generation == self.generation => {
                    Some((activation, retiring))
                }
                _ => None,
            }
        });

        let Some((activation, retiring)) = accepted else {
            drop(state);
            let errors = run_recoveries(vec![applied.recovery]).await;
            if !errors.is_empty() {
                let mut state = self.context.state.lock().await;
                state.record_recovery_errors(self.owner, errors);
            }
            return Err(ContextError::ScopeClosed { mount: self.owner });
        };

        activation.recoveries.push(applied.recovery);
        if !is_open || retiring {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        }
        Ok(applied.output)
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the context or parent scope is closed, or the component specification cannot be admitted.
    pub async fn mount(&self, component: Arc<dyn Component>) -> Result<MountHandle, ContextError> {
        self.ensure_open().await?;
        self.context
            .clone()
            .insert(Some((self.owner, self.generation)), component)
            .await
    }

    async fn ensure_open(&self) -> Result<(), ContextError> {
        let mut state = self.context.state.lock().await;
        state.reconcile_withdrawals();
        if state.activation_is_open(self.owner, self.generation) {
            Ok(())
        } else {
            Err(ContextError::ScopeClosed { mount: self.owner })
        }
    }
}

/// Durable identity and retirement capability for one mounted instance.
pub struct MountHandle {
    component: Arc<dyn Component>,
    context: Arc<ContextInner>,
    id: MountId,
}

impl MountHandle {
    #[must_use]
    pub const fn id(&self) -> MountId {
        self.id
    }

    /// Withdraws dependents, descendants, and uses before recovering this mount.
    pub async fn retire(&self) {
        self.context.clone().retire(self.id).await;
    }

    /// Retires this Mount completely, then inserts its Component as a fresh
    /// Mount. The old instance and Effects are gone before replacement begins.
    ///
    /// # Errors
    ///
    /// Returns an error if retirement remains incomplete or the replacement cannot be admitted.
    pub async fn revise(&self) -> Result<MountHandle, ContextError> {
        self.context.clone().retire(self.id).await;
        if self.stuck_retiring().await.is_some() {
            return Err(ContextError::RetirementIncomplete { mount: self.id });
        }
        self.context
            .clone()
            .insert(None, Arc::clone(&self.component))
            .await
    }

    /// Reports why the Mount remains retained after its outer retirement deadline.
    pub async fn stuck_retiring(&self) -> Option<String> {
        self.context
            .state
            .lock()
            .await
            .mounts
            .get(&self.id)
            .and_then(|record| record.stuck_retiring.clone())
    }

    /// Reports whether this mount is still present and retiring.
    /// `None` means retirement already removed the mount from its Context.
    pub async fn is_retiring(&self) -> Option<bool> {
        self.context
            .state
            .lock()
            .await
            .mounts
            .get(&self.id)
            .map(|record| record.retiring)
    }

    /// Handles fatal loss of the carrier backing this mount. Unlike retirement,
    /// the withdrawn mount remains failed until it is restarted or retired.
    pub async fn carrier_failed(&self, message: impl Into<String>) {
        self.context
            .clone()
            .carrier_failed(self.id, message.into())
            .await;
    }

    /// Returns a failed mount to inactive, so it activates again once its
    /// requirements resolve, and waits until that settles. The failed
    /// activation was recovered before the mount became failed. Returns
    /// `false`, changing nothing, unless the mount is failed and not retiring.
    pub async fn restart(&self) -> bool {
        self.context.clone().restart(self.id).await
    }

    /// Returns the mount's sticky failure after activation recovery settles.
    pub async fn failure(&self) -> Option<Vec<ContextDiagnostic>> {
        self.context
            .state
            .lock()
            .await
            .mounts
            .get(&self.id)
            .and_then(|record| match &record.state {
                MountState::Failed(failures) => Some(failures.clone()),
                _ => None,
            })
    }

    /// Returns semantic Service names that currently keep this mount inactive.
    /// The list is stable and empty once all declared requirements resolve.
    pub async fn missing_requirements(&self) -> Vec<&'static str> {
        let state = self.context.state.lock().await;
        let providers = &state.published;
        let mut missing = state
            .mounts
            .get(&self.id)
            .map(|record| {
                record
                    .spec
                    .requirements()
                    .iter()
                    .filter(|requirement| !providers.contains_key(requirement))
                    .map(|requirement| requirement.name())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        missing.sort_unstable();
        missing
    }
}

struct ContextInner {
    state: Mutex<ContextState>,
    changed: Notify,

    retirement_timeout: Duration,
}

struct ContextState {
    next_mount_id: u64,
    mounts: HashMap<MountId, MountRecord>,
    published: HashMap<ServiceId, ProviderBinding>,
    diagnostics: Vec<ContextDiagnostic>,
    closing: bool,
}

struct MountRecord {
    parent: Option<MountId>,
    component: Arc<dyn Component>,
    spec: ComponentSpec,
    state: MountState,
    next_activation_generation: u64,
    retiring: bool,
    stuck_retiring: Option<String>,
    completion: Arc<Completion>,
}

enum MountState {
    Inactive,
    Activating(ActivationRecord),
    Active(ActivationRecord),
    Draining(ActivationRecord),
    RecoveryRunning(ActivationRecord),
    Failed(Vec<ContextDiagnostic>),
}

impl MountState {
    fn activation(&self) -> Option<&ActivationRecord> {
        match self {
            Self::Activating(activation)
            | Self::Active(activation)
            | Self::Draining(activation)
            | Self::RecoveryRunning(activation) => Some(activation),
            Self::Inactive | Self::Failed(_) => None,
        }
    }
}

struct ActivationRecord {
    generation: u64,
    target: ActivationTarget,
    provisions: HashMap<ServiceId, ServiceValue>,
    recoveries: Vec<Recovery>,
    uses: UseGate,
    failures: Vec<ContextDiagnostic>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ProviderGeneration {
    mount: MountId,
    activation: u64,
}

#[derive(Clone)]
struct ProviderBinding {
    generation: ProviderGeneration,
    value: ServiceValue,
    uses: UseGate,
}

/// The provider generation of every declared service at activation; `None`
/// records an absent optional service, so its appearance also reactivates.
#[derive(Clone, Debug, Eq, PartialEq)]
struct ActivationTarget(Vec<(ServiceId, Option<ProviderGeneration>)>);

impl ActivationTarget {
    fn matches(&self, providers: &HashMap<ServiceId, ProviderBinding>) -> bool {
        self.0.iter().all(|(key, generation)| {
            providers.get(key).map(|provider| provider.generation) == *generation
        })
    }

    fn depends_on(&self, generation: ProviderGeneration) -> bool {
        self.providers().any(|provider| provider == generation)
    }

    fn providers(&self) -> impl Iterator<Item = ProviderGeneration> + '_ {
        self.0.iter().filter_map(|(_, provider)| *provider)
    }
}

struct ResolvedTarget {
    target: ActivationTarget,
    services: HashMap<ServiceId, ScopedService>,
}

struct Completion {
    done: watch::Sender<bool>,
}

impl Completion {
    fn new() -> Self {
        let (done, _) = watch::channel(false);
        Self { done }
    }

    async fn wait(&self) {
        let mut done = self.done.subscribe();
        if *done.borrow() {
            return;
        }
        let _ = done.wait_for(|done| *done).await;
    }

    fn finish(&self) {
        self.done.send_replace(true);
    }
}

struct ActivationStart {
    id: MountId,
    parent: Option<MountId>,
    generation: u64,
    component: Arc<dyn Component>,
    declared_requirements: HashSet<ServiceId>,
    declared_provisions: HashSet<ServiceId>,
    services: HashMap<ServiceId, ScopedService>,
    uses: UseGate,
}

enum ActivationOutcome {
    Success,
    Error(String),
    Panic(String),
}

enum Action {
    Activate(ActivationStart),
    Recover {
        id: MountId,
        generation: u64,
        recoveries: Vec<Recovery>,
    },
    WaitForUses(Vec<UseGate>),
    Continue,
    Done,
}

impl ContextInner {
    async fn insert(
        self: Arc<Self>,
        parent: Option<(MountId, u64)>,
        component: Arc<dyn Component>,
    ) -> Result<MountHandle, ContextError> {
        let spec = component.spec();
        let id =
            {
                let mut state = self.state.lock().await;

                if state.closing {
                    return Err(ContextError::ShuttingDown);
                }
                state.reconcile_withdrawals();

                for provision in spec.provisions() {
                    if state.mounts.values().any(|record| {
                        !record.retiring && record.spec.provisions().contains(provision)
                    }) {
                        return Err(ContextError::DuplicateService {
                            name: provision.name(),
                        });
                    }
                }

                if let Some((parent_id, generation)) = parent
                    && !state.activation_is_open(parent_id, generation)
                {
                    return Err(ContextError::ScopeClosed { mount: parent_id });
                }

                let id = MountId(state.next_mount_id);
                state.next_mount_id += 1;
                let completion = Arc::new(Completion::new());
                state.mounts.insert(
                    id,
                    MountRecord {
                        parent: parent.map(|(id, _)| id),
                        component: Arc::clone(&component),
                        spec,
                        state: MountState::Inactive,
                        next_activation_generation: 1,
                        retiring: false,

                        stuck_retiring: None,
                        completion: completion.clone(),
                    },
                );
                id
            };

        self.changed.notify_waiters();
        self.kick();
        self.wait_until_settled_for(id).await;
        Ok(MountHandle {
            context: self,
            id,
            component,
        })
    }

    fn kick(self: &Arc<Self>) {
        let context = self.clone();
        tokio::spawn(async move { context.drive().await });
    }

    async fn wait_until_settled_for(&self, id: MountId) {
        loop {
            let changed = self.changed.notified();
            let settled = self.state.lock().await.settled_for(id);
            if settled {
                return;
            }
            changed.await;
        }
    }

    async fn retire(self: Arc<Self>, id: MountId) {
        let completion = {
            let mut state = self.state.lock().await;
            let completion = state
                .mounts
                .get(&id)
                .map(|record| record.completion.clone());
            state.request_retirement(id);
            state.reconcile_withdrawals();
            completion
        };
        self.changed.notify_waiters();
        self.kick();
        if let Some(completion) = completion {
            let deadline = Instant::now() + self.retirement_timeout;
            if tokio::time::timeout_at(deadline, completion.wait())
                .await
                .is_err()
            {
                self.mark_stuck_retiring(id).await;
            }
        }
    }

    async fn carrier_failed(self: Arc<Self>, id: MountId, message: String) {
        {
            let mut state = self.state.lock().await;
            state.request_carrier_failure(id, message);
            state.reconcile_withdrawals();
        }
        self.changed.notify_waiters();
        self.kick();
        let deadline = Instant::now() + self.retirement_timeout;
        if tokio::time::timeout_at(deadline, self.wait_until_failed_or_removed(id))
            .await
            .is_err()
        {
            self.mark_stuck_retiring(id).await;
        }
    }

    async fn restart(self: Arc<Self>, id: MountId) -> bool {
        let restarted = self.state.lock().await.restart(id);
        if restarted {
            self.changed.notify_waiters();
            self.kick();
            self.wait_until_settled_for(id).await;
        }
        restarted
    }

    async fn mark_stuck_retiring(&self, id: MountId) {
        let mut state = self.state.lock().await;
        if let Some(record) = state.mounts.get_mut(&id) {
            record.stuck_retiring = Some(
                "retirement deadline expired while waiting for admitted work or recovery"
                    .to_string(),
            );
        }
        drop(state);
        self.changed.notify_waiters();
    }

    async fn wait_until_failed_or_removed(&self, id: MountId) {
        loop {
            let changed = self.changed.notified();
            let settled = self
                .state
                .lock()
                .await
                .mounts
                .get(&id)
                .is_none_or(|record| matches!(record.state, MountState::Failed(_)));
            if settled {
                return;
            }
            changed.await;
        }
    }

    async fn drive(self: Arc<Self>) {
        loop {
            let action = {
                let mut state = self.state.lock().await;
                state.next_action()
            };
            self.changed.notify_waiters();

            match action {
                Action::Activate(start) => {
                    let scope = ActivationScope {
                        context: self.clone(),
                        owner: start.id,
                        parent: start.parent,
                        generation: start.generation,
                        declared_requirements: start.declared_requirements,
                        declared_provisions: start.declared_provisions,
                        services: start.services,
                        uses: start.uses,
                    };
                    let outcome = match AssertUnwindSafe(start.component.activate(scope))
                        .catch_unwind()
                        .await
                    {
                        Ok(Ok(())) => ActivationOutcome::Success,
                        Ok(Err(error)) => ActivationOutcome::Error(error.to_string()),
                        Err(payload) => ActivationOutcome::Panic(panic_message(payload)),
                    };
                    let mut state = self.state.lock().await;
                    state.finish_activation(start.id, start.generation, outcome);
                    drop(state);
                    self.changed.notify_waiters();
                }
                Action::Recover {
                    id,
                    generation,
                    recoveries,
                } => {
                    let errors = run_recoveries(recoveries).await;
                    let mut state = self.state.lock().await;
                    state.finish_recovery(id, generation, errors);
                    drop(state);
                    self.changed.notify_waiters();
                }
                Action::WaitForUses(uses) => {
                    let waits = uses
                        .into_iter()
                        .map(|uses| Box::pin(async move { uses.wait_for_quiescence().await }))
                        .collect::<Vec<_>>();
                    let _ = futures::future::select_all(waits).await;
                }
                Action::Continue => {}
                Action::Done => return,
            }
        }
    }
}

async fn run_recoveries(mut recoveries: Vec<Recovery>) -> Vec<String> {
    let mut errors = Vec::new();
    while let Some(recovery) = recoveries.pop() {
        match AssertUnwindSafe(recovery.run()).catch_unwind().await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => errors.push(error.to_string()),
            Err(payload) => errors.push(format!("recovery panicked: {}", panic_message(payload))),
        }
    }
    errors
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the unwind adapter consumes the caught panic payload after rendering its diagnostic"
)]
fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

impl ContextState {
    fn activation_is_open(&self, id: MountId, generation: u64) -> bool {
        self.mounts.get(&id).is_some_and(|record| {
            !record.retiring
                && matches!(
                    &record.state,
                    MountState::Activating(activation)
                        if activation.generation == generation
                            && activation.failures.is_empty()
                            && activation.target.matches(&self.published)
                )
        })
    }

    fn settled_for(&self, id: MountId) -> bool {
        let Some(record) = self.mounts.get(&id) else {
            return true;
        };
        let mut ancestors = HashSet::new();
        let mut parent = record.parent;
        while let Some(parent_id) = parent {
            ancestors.insert(parent_id);
            parent = self.mounts.get(&parent_id).and_then(|record| record.parent);
        }

        let mut relevant = HashSet::from([id]);
        loop {
            let mut changed = false;
            for (mount, record) in &self.mounts {
                if relevant.contains(mount) || ancestors.contains(mount) {
                    continue;
                }
                let target_depends_on_relevant = |target: &ActivationTarget| {
                    target
                        .providers()
                        .any(|provider| relevant.contains(&provider.mount))
                };
                // Consumers of a newly optional-provided service reactivate
                // after this returns; only current dependents are awaited.
                let depends_on_relevant = if let Some(activation) = record.state.activation() {
                    target_depends_on_relevant(&activation.target)
                } else if matches!(record.state, MountState::Inactive) {
                    Self::resolve_target(&record.spec, &self.published)
                        .is_some_and(|resolved| target_depends_on_relevant(&resolved.target))
                } else {
                    false
                };
                if depends_on_relevant
                    || record
                        .parent
                        .is_some_and(|parent| relevant.contains(&parent))
                {
                    relevant.insert(*mount);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        relevant.into_iter().all(|mount| {
            let Some(record) = self.mounts.get(&mount) else {
                return true;
            };
            match record.state {
                MountState::Active(_) | MountState::Failed(_) => !record.retiring,
                MountState::Inactive => {
                    !record.retiring
                        && Self::resolve_target(&record.spec, &self.published).is_none()
                }
                MountState::Activating(_)
                | MountState::Draining(_)
                | MountState::RecoveryRunning(_) => false,
            }
        })
    }

    fn next_action(&mut self) -> Action {
        self.reconcile_withdrawals();
        let mut ids = self.mounts.keys().copied().collect::<Vec<_>>();
        ids.sort_unstable();

        if let Some(id) = ids.iter().copied().find(|id| {
            self.mounts.get(id).is_some_and(|record| {
                record.retiring
                    && matches!(record.state, MountState::Inactive | MountState::Failed(_))
            })
        }) {
            self.remove_mount(id);
            return Action::Continue;
        }

        let mut waiting_uses = Vec::new();
        for id in ids.iter().copied() {
            let Some(record) = self.mounts.get(&id) else {
                continue;
            };
            let MountState::Draining(activation) = &record.state else {
                continue;
            };
            let generation = ProviderGeneration {
                mount: id,
                activation: activation.generation,
            };
            let has_dependents = self.mounts.iter().any(|(other_id, other)| {
                other_id != &id
                    && other
                        .state
                        .activation()
                        .is_some_and(|activation| activation.target.depends_on(generation))
            });
            let has_children = self
                .mounts
                .iter()
                .any(|(child, record)| child != &id && record.parent == Some(id));
            if has_dependents || has_children {
                continue;
            }
            if !activation.uses.is_quiescent() {
                waiting_uses.push(activation.uses.clone());
                continue;
            }

            let record = self
                .mounts
                .get_mut(&id)
                .expect("selected recovery mount remains under the same lock");
            let state = std::mem::replace(&mut record.state, MountState::Inactive);
            let MountState::Draining(mut activation) = state else {
                unreachable!("selected mount remains draining under the same lock")
            };
            let generation = activation.generation;
            let recoveries = std::mem::take(&mut activation.recoveries);
            record.state = MountState::RecoveryRunning(activation);
            return Action::Recover {
                id,
                generation,
                recoveries,
            };
        }

        for id in ids {
            let Some(record) = self.mounts.get(&id) else {
                continue;
            };
            if !matches!(record.state, MountState::Inactive) || record.retiring {
                continue;
            }
            let Some(resolved) = Self::resolve_target(&record.spec, &self.published) else {
                continue;
            };

            let record = self
                .mounts
                .get_mut(&id)
                .expect("selected inactive mount remains under the same lock");
            let generation = record.next_activation_generation;
            record.next_activation_generation += 1;
            let uses = UseGate::new();
            record.state = MountState::Activating(ActivationRecord {
                generation,
                target: resolved.target,
                provisions: HashMap::new(),
                recoveries: Vec::new(),
                uses: uses.clone(),
                failures: Vec::new(),
            });
            return Action::Activate(ActivationStart {
                id,
                parent: record.parent,
                generation,
                component: record.component.clone(),
                declared_requirements: record.spec.requirement_set(),
                declared_provisions: record.spec.provision_set(),
                services: resolved.services,
                uses,
            });
        }

        if waiting_uses.is_empty() {
            Action::Done
        } else {
            Action::WaitForUses(waiting_uses)
        }
    }

    fn finish_activation(&mut self, id: MountId, generation: u64, outcome: ActivationOutcome) {
        self.reconcile_withdrawals();
        let Some(record) = self.mounts.get_mut(&id) else {
            return;
        };
        let state = std::mem::replace(&mut record.state, MountState::Inactive);
        let MountState::Activating(mut activation) = state else {
            record.state = state;
            return;
        };
        if activation.generation != generation {
            record.state = MountState::Activating(activation);
            return;
        }
        let retiring = record.retiring;
        let spec = record.spec.clone();

        let target_is_current = !retiring
            && activation.failures.is_empty()
            && activation.target.matches(&self.published);
        let missing_provision = spec
            .provisions()
            .iter()
            .find(|provision| !activation.provisions.contains_key(provision))
            .map(|provision| provision.name());
        if target_is_current {
            match outcome {
                ActivationOutcome::Success => {
                    if let Some(name) = missing_provision {
                        activation.failures.push(ContextDiagnostic::new(
                            id,
                            DiagnosticStage::Activation,
                            format!("activation did not provide declared service `{name}`"),
                        ));
                    }
                }
                ActivationOutcome::Error(message) => activation.failures.push(
                    ContextDiagnostic::new(id, DiagnosticStage::Activation, message),
                ),
                ActivationOutcome::Panic(message) => {
                    activation.failures.push(ContextDiagnostic::new(
                        id,
                        DiagnosticStage::Activation,
                        format!("activation panicked: {message}"),
                    ));
                }
            }
        }

        if target_is_current && activation.failures.is_empty() && missing_provision.is_none() {
            let provider = ProviderGeneration {
                mount: id,
                activation: generation,
            };
            for (key, value) in std::mem::take(&mut activation.provisions) {
                self.published.insert(
                    key,
                    ProviderBinding {
                        generation: provider,
                        value,
                        uses: activation.uses.clone(),
                    },
                );
            }
            self.mounts
                .get_mut(&id)
                .expect("activating mount remains present")
                .state = MountState::Active(activation);
        } else {
            activation.uses.close();
            self.mounts
                .get_mut(&id)
                .expect("activating mount remains present")
                .state = MountState::Draining(activation);
            self.retire_children(id);
        }
    }

    fn finish_recovery(&mut self, id: MountId, generation: u64, errors: Vec<String>) {
        let Some(record) = self.mounts.get_mut(&id) else {
            return;
        };
        let state = std::mem::replace(&mut record.state, MountState::Inactive);
        let MountState::RecoveryRunning(mut activation) = state else {
            record.state = state;
            return;
        };
        if activation.generation != generation {
            record.state = MountState::RecoveryRunning(activation);
            return;
        }
        activation.failures.extend(
            errors
                .into_iter()
                .map(|message| ContextDiagnostic::new(id, DiagnosticStage::Recovery, message)),
        );
        let failures = activation.failures;
        let retiring = record.retiring;

        if retiring {
            self.diagnostics.extend(failures);
            self.remove_mount(id);
        } else if failures.is_empty() {
            self.mounts
                .get_mut(&id)
                .expect("recovered mount remains present")
                .state = MountState::Inactive;
        } else {
            self.diagnostics.extend(failures.iter().cloned());
            let record = self
                .mounts
                .get_mut(&id)
                .expect("failed mount remains present");
            record.state = MountState::Failed(failures);
            record.stuck_retiring = None;
        }
    }

    fn request_retirement(&mut self, id: MountId) {
        let active = {
            let Some(record) = self.mounts.get_mut(&id) else {
                return;
            };
            record.retiring = true;
            record.stuck_retiring = None;
            if let Some(activation) = record.state.activation() {
                activation.uses.close();
            }
            matches!(record.state, MountState::Active(_))
        };
        if active {
            self.begin_draining(id);
        } else {
            self.retire_children(id);
        }
    }

    fn request_carrier_failure(&mut self, id: MountId, message: String) {
        let diagnostic = ContextDiagnostic::new(id, DiagnosticStage::Carrier, message);
        let Some(record) = self.mounts.get_mut(&id) else {
            return;
        };
        if record.retiring {
            self.diagnostics.push(diagnostic);
            return;
        }
        let state = std::mem::replace(&mut record.state, MountState::Inactive);
        match state {
            MountState::Inactive => {
                record.state = MountState::Failed(vec![diagnostic.clone()]);
                self.diagnostics.push(diagnostic);
            }
            MountState::Activating(mut activation) => {
                activation.failures.push(diagnostic);
                activation.uses.close();
                record.state = MountState::Activating(activation);
                self.retire_children(id);
            }
            MountState::Active(mut activation) => {
                activation.failures.push(diagnostic);
                activation.uses.close();
                let generation = ProviderGeneration {
                    mount: id,
                    activation: activation.generation,
                };
                record.state = MountState::Draining(activation);
                self.unpublish(generation);
                self.retire_children(id);
            }
            MountState::Draining(mut activation) => {
                activation.failures.push(diagnostic);
                activation.uses.close();
                record.state = MountState::Draining(activation);
            }
            MountState::RecoveryRunning(mut activation) => {
                activation.failures.push(diagnostic);
                activation.uses.close();
                record.state = MountState::RecoveryRunning(activation);
            }
            MountState::Failed(mut failures) => {
                failures.push(diagnostic.clone());
                record.state = MountState::Failed(failures);
                self.diagnostics.push(diagnostic);
            }
        }
    }

    fn restart(&mut self, id: MountId) -> bool {
        let Some(record) = self.mounts.get_mut(&id) else {
            return false;
        };
        if self.closing || record.retiring || !matches!(record.state, MountState::Failed(_)) {
            return false;
        }
        record.state = MountState::Inactive;
        true
    }

    fn record_recovery_errors(&mut self, id: MountId, errors: Vec<String>) {
        self.diagnostics.extend(
            errors
                .into_iter()
                .map(|message| ContextDiagnostic::new(id, DiagnosticStage::Recovery, message)),
        );
    }

    fn reconcile_withdrawals(&mut self) {
        loop {
            let invalid_activating = self
                .mounts
                .iter()
                .filter_map(|(id, record)| match &record.state {
                    MountState::Activating(activation)
                        if record.retiring
                            || !activation.failures.is_empty()
                            || !activation.target.matches(&self.published) =>
                    {
                        Some(*id)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            for id in invalid_activating {
                if let Some(activation) = self
                    .mounts
                    .get(&id)
                    .and_then(|record| record.state.activation())
                {
                    activation.uses.close();
                }
                self.retire_children(id);
            }

            let invalid_active = self.mounts.iter().find_map(|(id, record)| {
                let MountState::Active(activation) = &record.state else {
                    return None;
                };
                (record.retiring || !activation.target.matches(&self.published)).then_some(*id)
            });
            let Some(id) = invalid_active else {
                return;
            };
            self.begin_draining(id);
        }
    }

    fn begin_draining(&mut self, id: MountId) {
        let generation = {
            let Some(record) = self.mounts.get_mut(&id) else {
                return;
            };
            let state = std::mem::replace(&mut record.state, MountState::Inactive);
            let MountState::Active(activation) = state else {
                record.state = state;
                return;
            };
            activation.uses.close();
            let generation = ProviderGeneration {
                mount: id,
                activation: activation.generation,
            };
            record.state = MountState::Draining(activation);
            generation
        };
        self.unpublish(generation);
        self.retire_children(id);
    }

    fn unpublish(&mut self, generation: ProviderGeneration) {
        self.published
            .retain(|_, binding| binding.generation != generation);
    }

    fn retire_children(&mut self, id: MountId) {
        let children = self
            .mounts
            .iter()
            .filter_map(|(child, record)| (record.parent == Some(id)).then_some(*child))
            .collect::<Vec<_>>();
        for child in children {
            self.request_retirement(child);
        }
    }

    fn resolve_target(
        spec: &ComponentSpec,
        providers: &HashMap<ServiceId, ProviderBinding>,
    ) -> Option<ResolvedTarget> {
        let mut target = Vec::with_capacity(spec.requirements().len());
        let mut services = HashMap::with_capacity(spec.requirements().len());
        for requirement in spec.requirements() {
            let provider = providers.get(requirement)?;
            target.push((*requirement, Some(provider.generation)));
            services.insert(
                *requirement,
                ScopedService {
                    value: provider.value.clone(),
                    provider_uses: provider.uses.clone(),
                },
            );
        }
        for optional in spec.optional_requirements() {
            let provider = providers.get(optional);
            target.push((*optional, provider.map(|provider| provider.generation)));
            if let Some(provider) = provider {
                services.insert(
                    *optional,
                    ScopedService {
                        value: provider.value.clone(),
                        provider_uses: provider.uses.clone(),
                    },
                );
            }
        }
        Some(ResolvedTarget {
            target: ActivationTarget(target),
            services,
        })
    }

    fn dependency_cycles(&self) -> Vec<DependencyCycle> {
        let mut declared = HashMap::new();
        for (mount, record) in &self.mounts {
            if record.retiring {
                continue;
            }
            for provision in record.spec.provisions() {
                declared.insert(*provision, *mount);
            }
        }

        let mut graph = HashMap::<MountId, Vec<MountId>>::new();
        for (mount, record) in &self.mounts {
            if record.retiring || !matches!(record.state, MountState::Inactive) {
                continue;
            }
            for requirement in record.spec.requirements() {
                if self.published.contains_key(requirement) {
                    continue;
                }
                if let Some(provider) = declared.get(requirement) {
                    graph.entry(*mount).or_default().push(*provider);
                }
            }
        }
        for edges in graph.values_mut() {
            edges.sort_unstable();
            edges.dedup();
        }

        let mut cycles = BTreeSet::new();
        let mut stack = Vec::new();
        let mut positions = HashMap::new();
        let mut visited = HashSet::new();
        let mut nodes = graph.keys().copied().collect::<Vec<_>>();
        nodes.sort_unstable();
        for node in nodes {
            collect_cycles(
                node,
                &graph,
                &mut stack,
                &mut positions,
                &mut visited,
                &mut cycles,
            );
        }
        cycles
            .into_iter()
            .map(|mounts| DependencyCycle { mounts })
            .collect()
    }

    fn remove_mount(&mut self, id: MountId) {
        if let Some(record) = self.mounts.remove(&id) {
            record.completion.finish();
        }
    }
}

fn collect_cycles(
    node: MountId,
    graph: &HashMap<MountId, Vec<MountId>>,
    stack: &mut Vec<MountId>,
    positions: &mut HashMap<MountId, usize>,
    visited: &mut HashSet<MountId>,
    cycles: &mut BTreeSet<Vec<MountId>>,
) {
    if let Some(position) = positions.get(&node).copied() {
        let mut cycle = stack[position..].to_vec();
        if let Some((minimum, _)) = cycle.iter().enumerate().min_by_key(|(_, mount)| **mount) {
            cycle.rotate_left(minimum);
        }
        cycles.insert(cycle);
        return;
    }
    if !visited.insert(node) {
        return;
    }

    positions.insert(node, stack.len());
    stack.push(node);
    if let Some(edges) = graph.get(&node) {
        for next in edges {
            collect_cycles(*next, graph, stack, positions, visited, cycles);
        }
    }
    stack.pop();
    positions.remove(&node);
}
