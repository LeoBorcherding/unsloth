use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::Notify;
use tokio::time::timeout;

use crate::{
    ActivationScope, AppliedEffect, BoxError, Component, ComponentResult, ComponentSpec, Context,
    ContextError, Effect, MountHandle, MountId, ServiceKey,
};

const REGISTRY: ServiceKey<Registry> = ServiceKey::new("tests.registry");
const FOREIGN_REGISTRY: ServiceKey<Registry> = ServiceKey::new("tests.foreign-registry");
const DEPENDENCY: ServiceKey<Dependency> = ServiceKey::new("tests.dependency");
const CHAIN_A: ServiceKey<ChainValue> = ServiceKey::new("tests.chain-a");
const CHAIN_B: ServiceKey<ChainValue> = ServiceKey::new("tests.chain-b");

#[derive(Clone, Debug, Eq, PartialEq)]
struct Registration {
    id: u64,
    owner: MountId,
    label: String,
    result: String,
}

#[derive(Default)]
struct RegistryState {
    next_id: u64,
    live: BTreeMap<u64, Registration>,
    installed: Vec<Registration>,
    recovered: Vec<Registration>,
}

#[derive(Clone, Default)]
struct Registry {
    state: Arc<Mutex<RegistryState>>,
}

impl Registry {
    fn effect(
        &self,
        label: impl Into<String>,
        gate: Option<Arc<RecoveryGate>>,
    ) -> Effect<Registration> {
        let registry = self.clone();
        let label = label.into();
        Effect::new(move |owner| async move {
            let registration = {
                let mut state = registry.state.lock().expect("registry lock");
                state.next_id += 1;
                let registration = Registration {
                    id: state.next_id,
                    owner,
                    result: format!("{label}@{owner}"),
                    label,
                };
                state.live.insert(registration.id, registration.clone());
                state.installed.push(registration.clone());
                registration
            };

            let recovery_registry = registry.clone();
            let recovered = registration.clone();
            Ok::<_, BoxError>(AppliedEffect::new(registration, move || async move {
                if let Some(gate) = gate {
                    gate.started.notify_one();
                    gate.release.notified().await;
                }
                let mut state = recovery_registry.state.lock().expect("registry lock");
                let removed = state.live.remove(&recovered.id);
                assert_eq!(removed.as_ref(), Some(&recovered));
                state.recovered.push(recovered);
            }))
        })
    }

    fn resolve(&self, handle: &Registration) -> Option<String> {
        self.state
            .lock()
            .expect("registry lock")
            .live
            .get(&handle.id)
            .filter(|live| *live == handle)
            .map(|live| live.result.clone())
    }

    fn live(&self) -> Vec<Registration> {
        self.state
            .lock()
            .expect("registry lock")
            .live
            .values()
            .cloned()
            .collect()
    }

    fn installed_labels(&self) -> Vec<String> {
        self.state
            .lock()
            .expect("registry lock")
            .installed
            .iter()
            .map(|registration| registration.label.clone())
            .collect()
    }

    fn recovered_labels(&self) -> Vec<String> {
        self.state
            .lock()
            .expect("registry lock")
            .recovered
            .iter()
            .map(|registration| registration.label.clone())
            .collect()
    }
}

#[derive(Default)]
struct ActivationGate {
    reached: Notify,
    resume: Notify,
}

#[derive(Default)]
struct RecoveryGate {
    started: Notify,
    release: Notify,
}

struct RegistryProvider {
    registry: Registry,
    include_foreign_key: bool,
}

#[async_trait]
impl Component for RegistryProvider {
    fn spec(&self) -> ComponentSpec {
        let spec = ComponentSpec::new().provide(REGISTRY);
        if self.include_foreign_key {
            spec.provide(FOREIGN_REGISTRY)
        } else {
            spec
        }
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope.provide(REGISTRY, self.registry.clone()).await?;
        if self.include_foreign_key {
            scope
                .provide(FOREIGN_REGISTRY, self.registry.clone())
                .await?;
        }
        Ok(())
    }
}

async fn context_with_registry(registry: Registry) -> (Context, MountHandle) {
    let context = Context::new();
    let provider = context
        .mount(Arc::new(RegistryProvider {
            registry,
            include_foreign_key: false,
        }))
        .await
        .expect("registry provider");
    (context, provider)
}

struct Episode {
    labels: Vec<&'static str>,
    outputs: Arc<Mutex<BTreeMap<MountId, Vec<Registration>>>>,
    activation_gate: Option<Arc<ActivationGate>>,
    recovery_gate: Option<(&'static str, Arc<RecoveryGate>)>,
}

impl Episode {
    fn new(labels: impl IntoIterator<Item = &'static str>) -> Self {
        Self {
            labels: labels.into_iter().collect(),
            outputs: Arc::new(Mutex::new(BTreeMap::new())),
            activation_gate: None,
            recovery_gate: None,
        }
    }

    fn with_activation_gate(mut self, gate: Arc<ActivationGate>) -> Self {
        self.activation_gate = Some(gate);
        self
    }

    fn with_recovery_gate(mut self, label: &'static str, gate: Arc<RecoveryGate>) -> Self {
        self.recovery_gate = Some((label, gate));
        self
    }

    fn output(&self, owner: MountId) -> Registration {
        self.outputs
            .lock()
            .expect("outputs lock")
            .get(&owner)
            .expect("owner output")
            .first()
            .expect("registration output")
            .clone()
    }

    fn outputs(&self, owner: MountId) -> Vec<Registration> {
        self.outputs
            .lock()
            .expect("outputs lock")
            .get(&owner)
            .expect("owner outputs")
            .clone()
    }
}

#[async_trait]
impl Component for Episode {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(REGISTRY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let registry = scope.require(REGISTRY).await?;
        for (index, label) in self.labels.iter().enumerate() {
            let recovery_gate = self
                .recovery_gate
                .as_ref()
                .filter(|(gated_label, _)| gated_label == label)
                .map(|(_, gate)| gate.clone());
            let registration = scope
                .install(registry.effect(*label, recovery_gate))
                .await?;
            self.outputs
                .lock()
                .expect("outputs lock")
                .entry(scope.owner())
                .or_default()
                .push(registration);

            if index == 0
                && let Some(gate) = &self.activation_gate
            {
                gate.reached.notify_one();
                gate.resume.notified().await;
            }
        }
        Ok(())
    }
}

async fn assert_foreign_survivor(
    first_label: &'static str,
    second_label: &'static str,
    retire_first: bool,
) {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let first_definition = Arc::new(Episode::new([first_label]));
    let second_definition = Arc::new(Episode::new([second_label]));

    let first = context
        .mount(first_definition.clone())
        .await
        .expect("first mount");
    let second = context
        .mount(second_definition.clone())
        .await
        .expect("second mount");
    let first_registration = first_definition.output(first.id());
    let second_registration = second_definition.output(second.id());

    let (retired, retired_registration, survivor, survivor_registration) = if retire_first {
        (&first, &first_registration, &second, &second_registration)
    } else {
        (&second, &second_registration, &first, &first_registration)
    };
    retired.retire().await;

    assert_eq!(registry.resolve(retired_registration), None);
    assert_eq!(
        registry.resolve(survivor_registration),
        Some(survivor_registration.result.clone())
    );
    assert_eq!(registry.live(), vec![survivor_registration.clone()]);

    survivor.retire().await;
    provider.retire().await;
}

#[tokio::test]
async fn retiring_either_owner_in_either_mount_order_preserves_the_exact_survivor() {
    assert_foreign_survivor("A", "B", true).await;
    assert_foreign_survivor("A", "B", false).await;
    assert_foreign_survivor("B", "A", true).await;
    assert_foreign_survivor("B", "A", false).await;
}

#[tokio::test]
async fn interleaved_effects_recover_lifo_await_each_inverse_and_preserve_foreign_results() {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let activation_gate = Arc::new(ActivationGate::default());
    let recovery_gate = Arc::new(RecoveryGate::default());
    let a_definition = Arc::new(
        Episode::new(["A1", "A2"])
            .with_activation_gate(activation_gate.clone())
            .with_recovery_gate("A2", recovery_gate.clone()),
    );
    let b_definition = Arc::new(Episode::new(["B1"]));

    let a_context = context.clone();
    let a_for_mount = a_definition.clone();
    let a_mount = tokio::spawn(async move { a_context.mount(a_for_mount).await });
    activation_gate.reached.notified().await;

    let b = context
        .mount(b_definition.clone())
        .await
        .expect("foreign mount");
    activation_gate.resume.notify_one();
    let a = a_mount.await.expect("activation task").expect("A mount");

    assert_eq!(registry.installed_labels(), ["A1", "B1", "A2"]);
    let a_outputs = a_definition.outputs(a.id());
    let b_output = b_definition.output(b.id());

    let retirement = tokio::spawn(async move { a.retire().await });
    recovery_gate.started.notified().await;
    assert!(
        !retirement.is_finished(),
        "retirement returned before inverse"
    );
    assert_eq!(
        registry.resolve(&a_outputs[1]),
        Some(a_outputs[1].result.clone())
    );
    assert_eq!(registry.resolve(&b_output), Some(b_output.result.clone()));

    recovery_gate.release.notify_one();
    retirement.await.expect("retirement task");

    assert_eq!(registry.recovered_labels(), ["A2", "A1"]);
    assert_eq!(registry.resolve(&a_outputs[0]), None);
    assert_eq!(registry.resolve(&a_outputs[1]), None);
    assert_eq!(registry.resolve(&b_output), Some(b_output.result.clone()));
    assert_eq!(registry.live(), vec![b_output.clone()]);

    b.retire().await;
    provider.retire().await;
}

#[tokio::test]
async fn two_mounts_of_one_definition_have_independent_owners_and_ledgers() {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let definition = Arc::new(Episode::new(["shared-definition"]));

    let first = context
        .mount(definition.clone())
        .await
        .expect("first instance");
    let second = context
        .mount(definition.clone())
        .await
        .expect("second instance");
    let first_output = definition.output(first.id());
    let second_output = definition.output(second.id());

    assert_ne!(first.id(), second.id());
    assert_ne!(first_output, second_output);
    assert_eq!(first_output.owner, first.id());
    assert_eq!(second_output.owner, second.id());

    first.retire().await;
    assert_eq!(registry.resolve(&first_output), None);
    assert_eq!(
        registry.resolve(&second_output),
        Some(second_output.result.clone())
    );
    assert_eq!(registry.live(), vec![second_output.clone()]);

    second.retire().await;
    provider.retire().await;
}

struct ServiceProbe {
    observed_undeclared: Arc<Mutex<bool>>,
}

#[async_trait]
impl Component for ServiceProbe {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(REGISTRY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let _declared = scope.require(REGISTRY).await?;
        let error = match scope.require(FOREIGN_REGISTRY).await {
            Ok(_) => panic!("undeclared key must be unavailable through this scope"),
            Err(error) => error,
        };
        *self.observed_undeclared.lock().expect("probe lock") = matches!(
            error,
            ContextError::UndeclaredService { mount, name }
                if mount == scope.owner() && name == FOREIGN_REGISTRY.name()
        );
        Ok(())
    }
}

#[tokio::test]
async fn scope_exposes_only_declared_semantic_service_keys() {
    let registry = Registry::default();
    let context = Context::new();
    let provider = context
        .mount(Arc::new(RegistryProvider {
            registry,
            include_foreign_key: true,
        }))
        .await
        .expect("provider under two semantic keys");
    let observed_undeclared = Arc::new(Mutex::new(false));

    let probe = context
        .mount(Arc::new(ServiceProbe {
            observed_undeclared: observed_undeclared.clone(),
        }))
        .await
        .expect("probe mount");

    assert!(*observed_undeclared.lock().expect("probe lock"));
    probe.retire().await;
    provider.retire().await;
}

struct Parent {
    child: Arc<dyn Component>,
    output: Arc<Mutex<Option<Registration>>>,
}

#[async_trait]
impl Component for Parent {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(REGISTRY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let registry = scope.require(REGISTRY).await?;
        let output = scope.install(registry.effect("parent", None)).await?;
        *self.output.lock().expect("parent output lock") = Some(output);
        scope.mount(self.child.clone()).await?;
        Ok(())
    }
}

#[tokio::test]
async fn child_mount_is_owned_by_its_activation_and_recovers_before_the_parent() {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let child = Arc::new(Episode::new(["child"]));
    let parent_output = Arc::new(Mutex::new(None));
    let parent = context
        .mount(Arc::new(Parent {
            child,
            output: parent_output.clone(),
        }))
        .await
        .expect("parent mount");

    let parent_registration = parent_output
        .lock()
        .expect("parent output lock")
        .clone()
        .expect("parent registration");
    let child_registration = registry
        .live()
        .into_iter()
        .find(|registration| registration.label == "child")
        .expect("child registration");

    parent.retire().await;

    assert_eq!(registry.resolve(&child_registration), None);
    assert_eq!(registry.resolve(&parent_registration), None);
    assert_eq!(registry.recovered_labels(), ["child", "parent"]);
    assert!(registry.live().is_empty());
    provider.retire().await;
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Dependency(u64);

type Trace = Arc<Mutex<Vec<String>>>;

fn push(trace: &Trace, entry: impl Into<String>) {
    trace.lock().expect("trace lock").push(entry.into());
}

fn traced_effect(
    trace: Trace,
    owner: &'static str,
    value: Dependency,
    recovery_gate: Option<Arc<RecoveryGate>>,
) -> Effect<()> {
    Effect::new(move |_| async move {
        push(&trace, format!("{owner}:effect:{}", value.0));
        Ok::<_, BoxError>(AppliedEffect::new((), move || async move {
            push(&trace, format!("{owner}:recover:start:{}", value.0));
            if let Some(gate) = recovery_gate {
                gate.started.notify_one();
                gate.release.notified().await;
            }
            push(&trace, format!("{owner}:recover:done:{}", value.0));
        }))
    })
}

struct DependencyProvider {
    name: &'static str,
    value: Dependency,
    trace: Trace,
    activation_gate: Option<Arc<ActivationGate>>,
}

#[async_trait]
impl Component for DependencyProvider {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(DEPENDENCY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        push(&self.trace, format!("{}:activate", self.name));
        scope
            .install(traced_effect(
                self.trace.clone(),
                self.name,
                self.value.clone(),
                None,
            ))
            .await?;
        scope.provide(DEPENDENCY, self.value.clone()).await?;
        if let Some(gate) = &self.activation_gate {
            gate.reached.notify_one();
            gate.resume.notified().await;
        }
        Ok(())
    }
}

struct DependencyConsumer {
    name: &'static str,
    trace: Trace,
    next_recovery_gate: Arc<Mutex<Option<Arc<RecoveryGate>>>>,
}

impl DependencyConsumer {
    fn new(name: &'static str, trace: Trace) -> Self {
        Self {
            name,
            trace,
            next_recovery_gate: Arc::new(Mutex::new(None)),
        }
    }

    fn gate_next_recovery(&self, gate: Arc<RecoveryGate>) {
        *self.next_recovery_gate.lock().expect("consumer gate lock") = Some(gate);
    }
}

#[async_trait]
impl Component for DependencyConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(DEPENDENCY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let value = scope.require(DEPENDENCY).await?;
        push(&self.trace, format!("{}:activate:{}", self.name, value.0));
        let recovery_gate = self
            .next_recovery_gate
            .lock()
            .expect("consumer gate lock")
            .take();
        scope
            .install(traced_effect(
                self.trace.clone(),
                self.name,
                value,
                recovery_gate,
            ))
            .await?;
        Ok(())
    }
}

fn provider(
    name: &'static str,
    value: u64,
    trace: Trace,
    activation_gate: Option<Arc<ActivationGate>>,
) -> Arc<DependencyProvider> {
    Arc::new(DependencyProvider {
        name,
        value: Dependency(value),
        trace,
        activation_gate,
    })
}

fn entries(trace: &Trace, suffix: &str) -> Vec<String> {
    trace
        .lock()
        .expect("trace lock")
        .iter()
        .filter(|entry| entry.contains(suffix))
        .cloned()
        .collect()
}

#[tokio::test]
async fn late_provider_arrival_waits_for_full_provider_activation_before_consumers() {
    let context = Context::new();
    let trace = Trace::default();
    let consumer = context
        .mount(Arc::new(DependencyConsumer::new("consumer", trace.clone())))
        .await
        .expect("inactive consumer mount");
    assert!(trace.lock().expect("trace lock").is_empty());

    let gate = Arc::new(ActivationGate::default());
    let provider_context = context.clone();
    let provider_task = tokio::spawn({
        let gate = gate.clone();
        let trace = trace.clone();
        async move {
            provider_context
                .mount(provider("provider", 7, trace, Some(gate)))
                .await
        }
    });
    gate.reached.notified().await;

    assert_eq!(entries(&trace, ":activate"), ["provider:activate"]);
    assert!(
        !provider_task.is_finished(),
        "provider mount completed before activation"
    );

    gate.resume.notify_one();
    let provider = timeout(Duration::from_secs(2), provider_task)
        .await
        .expect("provider activation timeout")
        .expect("provider task")
        .expect("provider mount");
    assert_eq!(
        entries(&trace, ":activate"),
        ["provider:activate", "consumer:activate:7"]
    );

    consumer.retire().await;
    provider.retire().await;
}

#[tokio::test]
async fn equal_valued_replacements_use_fresh_identity_and_latest_target_during_recovery() {
    let context = Context::new();
    let trace = Trace::default();
    let first = context
        .mount(provider("provider-1", 7, trace.clone(), None))
        .await
        .expect("first provider");
    let consumer_definition = Arc::new(DependencyConsumer::new("consumer", trace.clone()));
    let recovery_gate = Arc::new(RecoveryGate::default());
    consumer_definition.gate_next_recovery(recovery_gate.clone());
    let consumer = context
        .mount(consumer_definition.clone())
        .await
        .expect("consumer");

    let first_retirement = tokio::spawn(async move { first.retire().await });
    recovery_gate.started.notified().await;
    let second = context
        .mount(provider("provider-2", 7, trace.clone(), None))
        .await
        .expect("equal-valued second provider");

    assert_eq!(
        entries(&trace, "consumer:activate"),
        ["consumer:activate:7"]
    );
    assert!(entries(&trace, "consumer:recover:start").len() == 1);
    assert!(entries(&trace, "provider-2:activate").len() == 1);
    assert!(
        entries(&trace, "provider-1:recover:start").is_empty(),
        "provider recovered before its committed dependent"
    );

    second.retire().await;
    let third = context
        .mount(provider("provider-3", 7, trace.clone(), None))
        .await
        .expect("third provider during dependent recovery");
    recovery_gate.release.notify_one();
    timeout(Duration::from_secs(2), first_retirement)
        .await
        .expect("first provider retirement timeout")
        .expect("first provider retirement task");

    assert_eq!(
        entries(&trace, "consumer:activate"),
        ["consumer:activate:7", "consumer:activate:7"]
    );
    let trace_snapshot = trace.lock().expect("trace lock").clone();
    let consumer_done = trace_snapshot
        .iter()
        .position(|entry| entry == "consumer:recover:done:7")
        .expect("consumer recovery completion");
    let first_provider_start = trace_snapshot
        .iter()
        .position(|entry| entry == "provider-1:recover:start:7")
        .expect("first provider recovery");
    let reactivation = trace_snapshot
        .iter()
        .rposition(|entry| entry == "consumer:activate:7")
        .expect("consumer reactivation");
    assert!(consumer_done < first_provider_start);
    assert!(first_provider_start < reactivation);

    consumer.retire().await;
    third.retire().await;
}

#[tokio::test]
async fn stable_mount_order_breaks_readiness_ties() {
    let context = Context::new();
    let trace = Trace::default();
    let first = context
        .mount(Arc::new(DependencyConsumer::new("first", trace.clone())))
        .await
        .expect("first inactive consumer");
    let second = context
        .mount(Arc::new(DependencyConsumer::new("second", trace.clone())))
        .await
        .expect("second inactive consumer");
    let provider = context
        .mount(provider("provider", 1, trace.clone(), None))
        .await
        .expect("provider");

    assert_eq!(
        entries(&trace, ":activate"),
        ["provider:activate", "first:activate:1", "second:activate:1"]
    );

    first.retire().await;
    second.retire().await;
    provider.retire().await;
}

struct SelfDependentProvider {
    activations: Arc<Mutex<u64>>,
}

#[async_trait]
impl Component for SelfDependentProvider {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(DEPENDENCY).provide(DEPENDENCY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        *self.activations.lock().expect("activation count lock") += 1;
        scope.provide(DEPENDENCY, Dependency(1)).await?;
        Ok(())
    }
}

#[tokio::test]
async fn a_mounts_own_provision_cannot_satisfy_its_requirement() {
    let context = Context::new();
    let activations = Arc::new(Mutex::new(0));
    let mount = context
        .mount(Arc::new(SelfDependentProvider {
            activations: activations.clone(),
        }))
        .await
        .expect("self-dependent mount is structurally valid");

    assert_eq!(*activations.lock().expect("activation count lock"), 0);
    mount.retire().await;
}

#[tokio::test]
async fn conflicting_provision_is_rejected_before_activation_or_effects() {
    let context = Context::new();
    let trace = Trace::default();
    let first = context
        .mount(provider("first", 1, trace.clone(), None))
        .await
        .expect("first provider");
    let error = match context
        .mount(provider("conflict", 2, trace.clone(), None))
        .await
    {
        Ok(_) => panic!("conflicting provider must not mount"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ContextError::DuplicateService { name } if name == DEPENDENCY.name()
    ));
    assert!(entries(&trace, "conflict").is_empty());
    first.retire().await;
}

#[derive(Clone, Copy)]
struct ChainValue;

#[derive(Clone, Copy)]
enum ChainNode {
    A,
    B,
    C,
}

struct ChainComponent {
    node: ChainNode,
    trace: Trace,
}

#[async_trait]
impl Component for ChainComponent {
    fn spec(&self) -> ComponentSpec {
        match self.node {
            ChainNode::A => ComponentSpec::new().provide(CHAIN_A),
            ChainNode::B => ComponentSpec::new().require(CHAIN_A).provide(CHAIN_B),
            ChainNode::C => ComponentSpec::new().require(CHAIN_B),
        }
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        match self.node {
            ChainNode::A => {
                push(&self.trace, "A");
                scope.provide(CHAIN_A, ChainValue).await?;
            }
            ChainNode::B => {
                let _ = scope.require(CHAIN_A).await?;
                push(&self.trace, "B");
                scope.provide(CHAIN_B, ChainValue).await?;
            }
            ChainNode::C => {
                let _ = scope.require(CHAIN_B).await?;
                push(&self.trace, "C");
            }
        }
        Ok(())
    }
}

#[tokio::test]
async fn representative_acyclic_mount_reorderings_converge_topologically() {
    let permutations = [
        [ChainNode::A, ChainNode::B, ChainNode::C],
        [ChainNode::A, ChainNode::C, ChainNode::B],
        [ChainNode::B, ChainNode::A, ChainNode::C],
        [ChainNode::B, ChainNode::C, ChainNode::A],
        [ChainNode::C, ChainNode::A, ChainNode::B],
        [ChainNode::C, ChainNode::B, ChainNode::A],
    ];

    for permutation in permutations {
        let context = Context::new();
        let trace = Trace::default();
        let mut mounts = Vec::new();
        for node in permutation {
            mounts.push(
                context
                    .mount(Arc::new(ChainComponent {
                        node,
                        trace: trace.clone(),
                    }))
                    .await
                    .expect("acyclic mount"),
            );
        }
        assert_eq!(*trace.lock().expect("trace lock"), ["A", "B", "C"]);
        for mount in mounts {
            mount.retire().await;
        }
    }
}
