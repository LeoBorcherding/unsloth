use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use thiserror::Error;
use tokio::sync::{Mutex, watch};

use crate::effect::Recovery;
use crate::service::{ComponentSpec, ServiceId, ServiceValue};
use crate::{Effect, ServiceKey};

pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;
pub type ComponentResult<T = ()> = Result<T, BoxError>;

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

#[derive(Debug, Error)]
pub enum ContextError {
    #[error("service `{name}` already has a mounted provider")]
    DuplicateService { name: &'static str },
    #[error("mount {mount} did not declare requirement `{name}`")]
    UndeclaredService { mount: MountId, name: &'static str },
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
    pub fn new() -> Self {
        Self {
            inner: Arc::new(ContextInner {
                state: Mutex::new(ContextState {
                    next_mount_id: 1,
                    mounts: HashMap::new(),
                }),
            }),
        }
    }

    /// Inserts a durable mount.
    ///
    /// Missing requirements leave the mount ordinarily inactive. When it is
    /// ready, this call drives all immediately available lifecycle work before
    /// returning.
    pub async fn mount(&self, component: Arc<dyn Component>) -> Result<MountHandle, ContextError> {
        self.inner.clone().insert(None, component).await
    }
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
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
    services: HashMap<ServiceId, ServiceValue>,
}

impl ActivationScope {
    pub const fn owner(&self) -> MountId {
        self.owner
    }

    pub const fn parent(&self) -> Option<MountId> {
        self.parent
    }

    pub async fn require<T>(&self, key: ServiceKey<T>) -> Result<T, ContextError>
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

        let value = self
            .services
            .get(&id)
            .and_then(|value| value.downcast_ref::<T>())
            .expect("declared service snapshots are type-checked when activation begins");
        Ok(value.clone())
    }

    /// Stages one declared provision for this activation.
    ///
    /// Staged values do not resolve for consumers until activation completes.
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
        state.prepare_transitions();
        let Some(record) = state.mounts.get_mut(&self.owner) else {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        };
        let Some(activation) = record.activation.as_mut() else {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        };
        if record.phase != MountPhase::Activating
            || activation.generation != self.generation
            || activation.stale
            || record.retiring
        {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        }
        if activation.provisions.contains_key(&id) {
            return Err(ContextError::DuplicateProvision {
                mount: self.owner,
                name: id.name(),
            });
        }
        activation.provisions.insert(id, Arc::new(value));
        Ok(())
    }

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
        state.prepare_transitions();
        let accepted = state.mounts.get_mut(&self.owner).and_then(|record| {
            let activation = record.activation.as_mut()?;
            (record.phase == MountPhase::Activating && activation.generation == self.generation)
                .then_some((activation, record.retiring))
        });

        let Some((activation, retiring)) = accepted else {
            drop(state);
            applied.recovery.run().await;
            return Err(ContextError::ScopeClosed { mount: self.owner });
        };

        activation.recoveries.push(applied.recovery);
        if activation.stale || retiring {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        }
        Ok(applied.output)
    }

    pub async fn mount(&self, component: Arc<dyn Component>) -> Result<MountHandle, ContextError> {
        self.ensure_open().await?;
        self.context
            .clone()
            .insert(Some((self.owner, self.generation)), component)
            .await
    }

    async fn ensure_open(&self) -> Result<(), ContextError> {
        let mut state = self.context.state.lock().await;
        state.prepare_transitions();
        let is_open = state.mounts.get(&self.owner).is_some_and(|record| {
            record.phase == MountPhase::Activating
                && !record.retiring
                && record.activation.as_ref().is_some_and(|activation| {
                    activation.generation == self.generation && !activation.stale
                })
        });
        if is_open {
            Ok(())
        } else {
            Err(ContextError::ScopeClosed { mount: self.owner })
        }
    }
}

/// Durable identity and retirement capability for one mounted instance.
pub struct MountHandle {
    context: Arc<ContextInner>,
    id: MountId,
    completion: Arc<Completion>,
}

impl MountHandle {
    pub const fn id(&self) -> MountId {
        self.id
    }

    /// Withdraws dependents and children before recovering this mount.
    pub async fn retire(&self) {
        {
            let mut state = self.context.state.lock().await;
            if let Some(record) = state.mounts.get_mut(&self.id) {
                record.retiring = true;
            }
            state.prepare_transitions();
        }
        self.context.clone().drive().await;
        self.completion.wait().await;
    }
}

struct ContextInner {
    state: Mutex<ContextState>,
}

struct ContextState {
    next_mount_id: u64,
    mounts: HashMap<MountId, MountRecord>,
}

struct MountRecord {
    parent: Option<MountId>,
    component: Arc<dyn Component>,
    spec: ComponentSpec,
    phase: MountPhase,
    next_activation_generation: u64,
    activation: Option<ActivationRecord>,
    retiring: bool,
    completion: Arc<Completion>,
}

struct ActivationRecord {
    generation: u64,
    target: ActivationTarget,
    provisions: HashMap<ServiceId, ServiceValue>,
    recoveries: Vec<Recovery>,
    children: Vec<MountId>,
    stale: bool,
    failed: bool,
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
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ActivationTarget(Vec<(ServiceId, ProviderGeneration)>);

struct ResolvedTarget {
    target: ActivationTarget,
    services: HashMap<ServiceId, ServiceValue>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum MountPhase {
    Inactive,
    Activating,
    Active,
    Recovering,
    RecoveryRunning,
    Failed,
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
    services: HashMap<ServiceId, ServiceValue>,
}

enum Action {
    Activate(ActivationStart),
    Recover {
        id: MountId,
        generation: u64,
        recoveries: Vec<Recovery>,
    },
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
        let (id, completion) =
            {
                let mut state = self.state.lock().await;
                state.prepare_transitions();

                for provision in spec.provisions() {
                    if state.mounts.values().any(|record| {
                        !record.retiring && record.spec.provisions().contains(provision)
                    }) {
                        return Err(ContextError::DuplicateService {
                            name: provision.name(),
                        });
                    }
                }

                if let Some((parent_id, generation)) = parent {
                    let Some(parent_record) = state.mounts.get(&parent_id) else {
                        return Err(ContextError::ScopeClosed { mount: parent_id });
                    };
                    let valid_parent = parent_record.phase == MountPhase::Activating
                        && !parent_record.retiring
                        && parent_record.activation.as_ref().is_some_and(|activation| {
                            activation.generation == generation && !activation.stale
                        });
                    if !valid_parent {
                        return Err(ContextError::ScopeClosed { mount: parent_id });
                    }
                }

                let id = MountId(state.next_mount_id);
                state.next_mount_id += 1;
                let completion = Arc::new(Completion::new());
                state.mounts.insert(
                    id,
                    MountRecord {
                        parent: parent.map(|(id, _)| id),
                        component,
                        spec,
                        phase: MountPhase::Inactive,
                        next_activation_generation: 1,
                        activation: None,
                        retiring: false,
                        completion: completion.clone(),
                    },
                );
                if let Some((parent_id, _)) = parent {
                    state
                        .mounts
                        .get_mut(&parent_id)
                        .and_then(|record| record.activation.as_mut())
                        .expect("validated parent activation remains under the same lock")
                        .children
                        .push(id);
                }
                (id, completion)
            };

        self.clone().drive().await;
        Ok(MountHandle {
            context: self,
            id,
            completion,
        })
    }

    async fn drive(self: Arc<Self>) {
        loop {
            let action = {
                let mut state = self.state.lock().await;
                state.next_action()
            };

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
                    };
                    let result = start.component.activate(scope).await;
                    let mut state = self.state.lock().await;
                    state.finish_activation(start.id, start.generation, result.is_err());
                }
                Action::Recover {
                    id,
                    generation,
                    mut recoveries,
                } => {
                    while let Some(recovery) = recoveries.pop() {
                        recovery.run().await;
                    }
                    let mut state = self.state.lock().await;
                    state.finish_recovery(id, generation);
                }
                Action::Continue => {}
                Action::Done => return,
            }
        }
    }
}

impl ContextState {
    fn next_action(&mut self) -> Action {
        self.prepare_transitions();
        let mut ids: Vec<_> = self.mounts.keys().copied().collect();
        ids.sort_unstable();

        if let Some(id) = ids.iter().copied().find(|id| {
            self.mounts.get(id).is_some_and(|record| {
                record.retiring
                    && matches!(record.phase, MountPhase::Inactive | MountPhase::Failed)
                    && record.activation.is_none()
            })
        }) {
            self.remove_mount(id);
            return Action::Continue;
        }

        for id in ids.iter().copied() {
            let Some(record) = self.mounts.get(&id) else {
                continue;
            };
            if record.phase != MountPhase::Recovering {
                continue;
            }
            let activation = record
                .activation
                .as_ref()
                .expect("recovering mount has an activation");
            let provider = ProviderGeneration {
                mount: id,
                activation: activation.generation,
            };
            let has_dependents = self.mounts.iter().any(|(other_id, other)| {
                other_id != &id
                    && other.activation.as_ref().is_some_and(|activation| {
                        activation
                            .target
                            .0
                            .iter()
                            .any(|(_, generation)| *generation == provider)
                    })
            });
            if has_dependents || !activation.children.is_empty() {
                continue;
            }

            let record = self
                .mounts
                .get_mut(&id)
                .expect("selected recovery mount remains under the same lock");
            record.phase = MountPhase::RecoveryRunning;
            let activation = record
                .activation
                .as_mut()
                .expect("selected recovery has an activation");
            return Action::Recover {
                id,
                generation: activation.generation,
                recoveries: std::mem::take(&mut activation.recoveries),
            };
        }

        let providers = self.effective_services();
        for id in ids {
            let Some(record) = self.mounts.get(&id) else {
                continue;
            };
            if record.phase != MountPhase::Inactive || record.retiring {
                continue;
            }
            let Some(resolved) = Self::resolve_target(&record.spec, &providers) else {
                continue;
            };

            let record = self
                .mounts
                .get_mut(&id)
                .expect("selected inactive mount remains under the same lock");
            let generation = record.next_activation_generation;
            record.next_activation_generation += 1;
            record.phase = MountPhase::Activating;
            record.activation = Some(ActivationRecord {
                generation,
                target: resolved.target,
                provisions: HashMap::new(),
                recoveries: Vec::new(),
                children: Vec::new(),
                stale: false,
                failed: false,
            });
            return Action::Activate(ActivationStart {
                id,
                parent: record.parent,
                generation,
                component: record.component.clone(),
                declared_requirements: record.spec.requirement_set(),
                declared_provisions: record.spec.provision_set(),
                services: resolved.services,
            });
        }

        Action::Done
    }

    fn finish_activation(&mut self, id: MountId, generation: u64, activation_failed: bool) {
        self.prepare_transitions();
        let providers = self.effective_services();
        let target_is_current = self.mounts.get(&id).is_some_and(|record| {
            let Some(activation) = record.activation.as_ref() else {
                return false;
            };
            record.phase == MountPhase::Activating
                && activation.generation == generation
                && !activation.stale
                && !record.retiring
                && Self::resolve_target(&record.spec, &providers)
                    .is_some_and(|resolved| resolved.target == activation.target)
        });

        let children = {
            let Some(record) = self.mounts.get_mut(&id) else {
                return;
            };
            let Some(activation) = record.activation.as_mut() else {
                return;
            };
            if record.phase != MountPhase::Activating || activation.generation != generation {
                return;
            }

            let missing_provision = record
                .spec
                .provisions()
                .iter()
                .any(|provision| !activation.provisions.contains_key(provision));
            if !activation_failed && !missing_provision && target_is_current {
                record.phase = MountPhase::Active;
                return;
            }

            activation.failed = (activation_failed || missing_provision) && target_is_current;
            record.phase = MountPhase::Recovering;
            activation.children.clone()
        };
        self.mark_children_retiring(&children);
    }

    fn finish_recovery(&mut self, id: MountId, generation: u64) {
        let Some(record) = self.mounts.get_mut(&id) else {
            return;
        };
        let Some(activation) = record.activation.as_ref() else {
            return;
        };
        if record.phase != MountPhase::RecoveryRunning || activation.generation != generation {
            return;
        }
        let failed = activation.failed;
        record.activation = None;
        if record.retiring {
            self.remove_mount(id);
        } else if failed {
            record.phase = MountPhase::Failed;
        } else {
            record.phase = MountPhase::Inactive;
        }
    }

    fn prepare_transitions(&mut self) {
        loop {
            let providers = self.effective_services();
            let mut ids: Vec<_> = self.mounts.keys().copied().collect();
            ids.sort_unstable();
            let stale_active = ids.iter().copied().find(|id| {
                self.mounts.get(id).is_some_and(|record| {
                    if record.phase != MountPhase::Active {
                        return false;
                    }
                    let activation = record
                        .activation
                        .as_ref()
                        .expect("active mount has an activation");
                    record.retiring
                        || !Self::resolve_target(&record.spec, &providers)
                            .is_some_and(|resolved| resolved.target == activation.target)
                })
            });

            let Some(id) = stale_active else {
                for id in ids {
                    let is_stale = self.mounts.get(&id).is_some_and(|record| {
                        if record.phase != MountPhase::Activating {
                            return false;
                        }
                        let activation = record
                            .activation
                            .as_ref()
                            .expect("activating mount has an activation");
                        record.retiring
                            || !Self::resolve_target(&record.spec, &providers)
                                .is_some_and(|resolved| resolved.target == activation.target)
                    });
                    if is_stale
                        && let Some(activation) = self
                            .mounts
                            .get_mut(&id)
                            .and_then(|record| record.activation.as_mut())
                    {
                        activation.stale = true;
                    }
                }
                return;
            };

            let children = {
                let record = self
                    .mounts
                    .get_mut(&id)
                    .expect("selected active mount remains under the same lock");
                record.phase = MountPhase::Recovering;
                record
                    .activation
                    .as_ref()
                    .expect("recovering mount has an activation")
                    .children
                    .clone()
            };
            self.mark_children_retiring(&children);
        }
    }

    fn mark_children_retiring(&mut self, children: &[MountId]) {
        for child in children {
            if let Some(record) = self.mounts.get_mut(child) {
                record.retiring = true;
            }
        }
    }

    fn effective_services(&self) -> HashMap<ServiceId, ProviderBinding> {
        let mut providers = HashMap::new();
        for (mount, record) in &self.mounts {
            if record.phase != MountPhase::Active || record.retiring {
                continue;
            }
            let activation = record
                .activation
                .as_ref()
                .expect("active mount has an activation");
            let generation = ProviderGeneration {
                mount: *mount,
                activation: activation.generation,
            };
            for (key, value) in &activation.provisions {
                providers.insert(
                    *key,
                    ProviderBinding {
                        generation,
                        value: value.clone(),
                    },
                );
            }
        }

        loop {
            let invalid: HashSet<_> = providers
                .values()
                .filter_map(|binding| {
                    let record = self.mounts.get(&binding.generation.mount)?;
                    let activation = record.activation.as_ref()?;
                    (!Self::target_matches(&activation.target, &providers))
                        .then_some(binding.generation.mount)
                })
                .collect();
            if invalid.is_empty() {
                return providers;
            }
            providers.retain(|_, binding| !invalid.contains(&binding.generation.mount));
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
            target.push((*requirement, provider.generation));
            services.insert(*requirement, provider.value.clone());
        }
        Some(ResolvedTarget {
            target: ActivationTarget(target),
            services,
        })
    }

    fn target_matches(
        target: &ActivationTarget,
        providers: &HashMap<ServiceId, ProviderBinding>,
    ) -> bool {
        target.0.iter().all(|(key, generation)| {
            providers
                .get(key)
                .is_some_and(|provider| provider.generation == *generation)
        })
    }

    fn remove_mount(&mut self, id: MountId) {
        let Some(record) = self.mounts.remove(&id) else {
            return;
        };
        if let Some(parent_id) = record.parent
            && let Some(parent) = self.mounts.get_mut(&parent_id)
            && let Some(activation) = parent.activation.as_mut()
        {
            activation.children.retain(|child| *child != id);
        }
        record.completion.finish();
    }
}
