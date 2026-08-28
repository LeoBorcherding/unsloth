use std::collections::{HashMap, HashSet};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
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
/// Activation receives an owner-bound scope rather than the unrestricted
/// context. The definition may be mounted more than once; each mount owns an
/// independent activation and recovery ledger.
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
    #[error("service `{name}` is provided more than once")]
    DuplicateService { name: &'static str },
    #[error("component requires unavailable service `{name}`")]
    MissingService { name: &'static str },
    #[error("mount {mount} did not declare service `{name}`")]
    UndeclaredService { mount: MountId, name: &'static str },
    #[error("activation scope for mount {mount} is no longer accepting work")]
    ScopeClosed { mount: MountId },
    #[error("effect installation for mount {mount} failed: {source}")]
    Effect {
        mount: MountId,
        #[source]
        source: BoxError,
    },
    #[error("component activation for mount {mount} failed: {source}")]
    Activation {
        mount: MountId,
        #[source]
        source: BoxError,
    },
}

/// Builds a context with host-owned root service capabilities.
#[derive(Default)]
pub struct ContextBuilder {
    services: HashMap<ServiceId, ServiceValue>,
}

impl ContextBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn provide<T>(&mut self, key: ServiceKey<T>, value: T) -> Result<&mut Self, ContextError>
    where
        T: Clone + Send + Sync + 'static,
    {
        let id = ServiceId::of(key);
        if self.services.contains_key(&id) {
            return Err(ContextError::DuplicateService { name: id.name() });
        }
        self.services.insert(id, Arc::new(value));
        Ok(self)
    }

    pub fn build(self) -> Context {
        Context {
            inner: Arc::new(ContextInner {
                services: self.services,
                state: Mutex::new(ContextState {
                    next_mount_id: 1,
                    mounts: HashMap::new(),
                }),
            }),
        }
    }
}

/// A host-owned mediated composition environment.
///
/// This type is deliberately absent from [`Component::activate`]. Root mounts
/// enter through the host; descendants can enter only through their owner's
/// [`ActivationScope`].
#[derive(Clone)]
pub struct Context {
    inner: Arc<ContextInner>,
}

impl Context {
    pub fn new() -> Self {
        ContextBuilder::new().build()
    }

    pub fn builder() -> ContextBuilder {
        ContextBuilder::new()
    }

    pub async fn mount(&self, component: Arc<dyn Component>) -> Result<MountHandle, ContextError> {
        self.inner.clone().mount(None, component).await
    }
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

/// The only component-facing composition capability.
///
/// Its private owner and service snapshot cannot be rebound by component code.
pub struct ActivationScope {
    context: Arc<ContextInner>,
    owner: MountId,
    parent: Option<MountId>,
    declared_services: HashSet<ServiceId>,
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
        self.ensure_open().await?;
        let id = ServiceId::of(key);
        if !self.declared_services.contains(&id) {
            return Err(ContextError::UndeclaredService {
                mount: self.owner,
                name: id.name(),
            });
        }

        let value = self
            .services
            .get(&id)
            .and_then(|value| value.downcast_ref::<T>())
            .expect("declared services are type-checked when the scope is built");
        Ok(value.clone())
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
        let Some(record) = state.mounts.get_mut(&self.owner) else {
            drop(state);
            applied.recovery.run().await;
            return Err(ContextError::ScopeClosed { mount: self.owner });
        };
        if record.phase != MountPhase::Activating {
            drop(state);
            applied.recovery.run().await;
            return Err(ContextError::ScopeClosed { mount: self.owner });
        }

        record.recoveries.push(applied.recovery);
        Ok(applied.output)
    }

    pub async fn mount(&self, component: Arc<dyn Component>) -> Result<MountHandle, ContextError> {
        self.ensure_open().await?;
        self.context
            .clone()
            .mount(Some(self.owner), component)
            .await
    }

    async fn ensure_open(&self) -> Result<(), ContextError> {
        let state = self.context.state.lock().await;
        let is_open = state
            .mounts
            .get(&self.owner)
            .is_some_and(|record| record.phase == MountPhase::Activating);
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
}

impl MountHandle {
    pub const fn id(&self) -> MountId {
        self.id
    }

    /// Recovers this mount's descendants and effects before returning.
    pub async fn retire(&self) {
        self.context.clone().retire(self.id).await;
    }
}

struct ContextInner {
    services: HashMap<ServiceId, ServiceValue>,
    state: Mutex<ContextState>,
}

struct ContextState {
    next_mount_id: u64,
    mounts: HashMap<MountId, MountRecord>,
}

struct MountRecord {
    parent: Option<MountId>,
    children: Vec<MountId>,
    recoveries: Vec<Recovery>,
    phase: MountPhase,
    completion: Arc<Completion>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum MountPhase {
    Activating,
    Active,
    Retiring,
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

impl ContextInner {
    async fn mount(
        self: Arc<Self>,
        parent: Option<MountId>,
        component: Arc<dyn Component>,
    ) -> Result<MountHandle, ContextError> {
        let spec = component.spec();
        let mut services = HashMap::new();
        for requirement in spec.requirements() {
            let Some(value) = self.services.get(requirement) else {
                return Err(ContextError::MissingService {
                    name: requirement.name(),
                });
            };
            services.insert(*requirement, value.clone());
        }

        let id = {
            let mut state = self.state.lock().await;
            if let Some(parent) = parent {
                let Some(parent_record) = state.mounts.get(&parent) else {
                    return Err(ContextError::ScopeClosed { mount: parent });
                };
                if parent_record.phase != MountPhase::Activating {
                    return Err(ContextError::ScopeClosed { mount: parent });
                }
            }

            let id = MountId(state.next_mount_id);
            state.next_mount_id += 1;
            state.mounts.insert(
                id,
                MountRecord {
                    parent,
                    children: Vec::new(),
                    recoveries: Vec::new(),
                    phase: MountPhase::Activating,
                    completion: Arc::new(Completion::new()),
                },
            );
            if let Some(parent) = parent {
                state
                    .mounts
                    .get_mut(&parent)
                    .expect("validated parent remains under the same lock")
                    .children
                    .push(id);
            }
            id
        };

        let scope = ActivationScope {
            context: self.clone(),
            owner: id,
            parent,
            declared_services: spec.requirement_set(),
            services,
        };

        if let Err(source) = component.activate(scope).await {
            self.clone().retire(id).await;
            return Err(ContextError::Activation { mount: id, source });
        }

        let mut state = self.state.lock().await;
        let Some(record) = state.mounts.get_mut(&id) else {
            return Err(ContextError::ScopeClosed { mount: id });
        };
        if record.phase != MountPhase::Activating {
            return Err(ContextError::ScopeClosed { mount: id });
        }
        record.phase = MountPhase::Active;
        drop(state);

        Ok(MountHandle { context: self, id })
    }

    fn retire(self: Arc<Self>, id: MountId) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        Box::pin(async move {
            enum Action {
                Recover {
                    parent: Option<MountId>,
                    children: Vec<MountId>,
                    recoveries: Vec<Recovery>,
                    completion: Arc<Completion>,
                },
                Wait(Arc<Completion>),
                Done,
            }

            let action = {
                let mut state = self.state.lock().await;
                match state.mounts.get_mut(&id) {
                    None => Action::Done,
                    Some(record) if record.phase == MountPhase::Retiring => {
                        Action::Wait(record.completion.clone())
                    }
                    Some(record) => {
                        record.phase = MountPhase::Retiring;
                        Action::Recover {
                            parent: record.parent,
                            children: std::mem::take(&mut record.children),
                            recoveries: std::mem::take(&mut record.recoveries),
                            completion: record.completion.clone(),
                        }
                    }
                }
            };

            let Action::Recover {
                parent,
                children,
                mut recoveries,
                completion,
            } = action
            else {
                if let Action::Wait(completion) = action {
                    completion.wait().await;
                }
                return;
            };

            for child in children.into_iter().rev() {
                self.clone().retire(child).await;
            }
            while let Some(recovery) = recoveries.pop() {
                recovery.run().await;
            }

            let mut state = self.state.lock().await;
            state.mounts.remove(&id);
            if let Some(parent) = parent
                && let Some(parent) = state.mounts.get_mut(&parent)
            {
                parent.children.retain(|child| *child != id);
            }
            completion.finish();
        })
    }
}
