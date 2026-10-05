use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::Notify;
use tokio::time::timeout;

use crate::{
    ActivationScope, AppliedEffect, BoxError, Component, ComponentResult, ComponentSpec, Context,
    ContextError, DiagnosticStage, Effect, MountHandle, MountId, Retirement, ServiceKey, UseGate,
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

                Ok::<_, BoxError>(())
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
        let Err(error) = scope.require(FOREIGN_REGISTRY).await else {
            panic!("undeclared key must be unavailable through this scope")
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

#[expect(
    clippy::needless_pass_by_value,
    reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
)]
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

            Ok::<_, BoxError>(())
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
                (*value).clone(),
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

    assert_eq!(consumer.missing_requirements().await, [DEPENDENCY.name()]);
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

    assert!(consumer.missing_requirements().await.is_empty());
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
    assert_eq!(entries(&trace, "consumer:recover:start").len(), 1);
    assert_eq!(entries(&trace, "provider-2:activate").len(), 1);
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
    let Err(error) = context
        .mount(provider("conflict", 2, trace.clone(), None))
        .await
    else {
        panic!("conflicting provider must not mount")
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
        let recovery_trace = self.trace.clone();
        let label = match self.node {
            ChainNode::A => "A:recover",
            ChainNode::B => "B:recover",
            ChainNode::C => "C:recover",
        };
        scope
            .install(Effect::new(move |_| async move {
                Ok::<_, BoxError>(AppliedEffect::new((), move || async move {
                    push(&recovery_trace, label);
                    Ok::<_, BoxError>(())
                }))
            }))
            .await?;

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

#[tokio::test]
async fn provider_withdrawal_recovers_a_transitive_chain_dependent_first() {
    let context = Context::new();
    let trace = Trace::default();
    let first = context
        .mount(Arc::new(ChainComponent {
            node: ChainNode::A,
            trace: trace.clone(),
        }))
        .await
        .expect("chain root");
    let _second = context
        .mount(Arc::new(ChainComponent {
            node: ChainNode::B,
            trace: trace.clone(),
        }))
        .await
        .expect("chain middle");
    let _third = context
        .mount(Arc::new(ChainComponent {
            node: ChainNode::C,
            trace: trace.clone(),
        }))
        .await
        .expect("chain leaf");

    first.retire().await;

    assert_eq!(
        *trace.lock().expect("trace lock"),
        ["A", "B", "C", "C:recover", "B:recover", "A:recover"]
    );
}

#[derive(Default)]
struct EffectBoundary {
    landed: Arc<Mutex<u64>>,
    recovered: Arc<Mutex<u64>>,
    reached: Arc<Notify>,
    resume: Arc<Notify>,
}

#[async_trait]
impl Component for EffectBoundary {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(DEPENDENCY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let _dependency = scope.require(DEPENDENCY).await?;
        let landed = self.landed.clone();
        let recovered = self.recovered.clone();
        let reached = self.reached.clone();
        let resume = self.resume.clone();
        scope
            .install(Effect::new(move |_| async move {
                *landed.lock().expect("landed lock") += 1;
                reached.notify_one();
                resume.notified().await;
                Ok::<_, BoxError>(AppliedEffect::new((), move || async move {
                    *recovered.lock().expect("recovered lock") += 1;
                    Ok::<_, BoxError>(())
                }))
            }))
            .await?;
        Ok(())
    }
}

#[tokio::test]
async fn target_change_during_effect_application_recovers_the_just_landed_effect_once() {
    let context = Context::new();
    let trace = Trace::default();
    let provider = context
        .mount(provider("provider", 1, trace, None))
        .await
        .expect("provider");
    let boundary = Arc::new(EffectBoundary::default());
    let consumer_context = context.clone();
    let consumer_definition = boundary.clone();
    let consumer_task =
        tokio::spawn(async move { consumer_context.mount(consumer_definition).await });
    boundary.reached.notified().await;

    let provider_retirement = tokio::spawn(async move { provider.retire().await });
    tokio::task::yield_now().await;
    assert!(!provider_retirement.is_finished());
    boundary.resume.notify_one();

    let consumer = timeout(Duration::from_secs(2), consumer_task)
        .await
        .expect("consumer timeout")
        .expect("consumer task")
        .expect("consumer mount");
    timeout(Duration::from_secs(2), provider_retirement)
        .await
        .expect("provider retirement timeout")
        .expect("provider retirement task");
    assert_eq!(*boundary.landed.lock().expect("landed lock"), 1);
    assert_eq!(*boundary.recovered.lock().expect("recovered lock"), 1);
    consumer.retire().await;
}

#[derive(Default)]
struct RetirementDuringActivation {
    owner: Arc<Mutex<Option<MountId>>>,
    owner_ready: Arc<Notify>,
    resume: Arc<Notify>,
    recovered: Arc<Mutex<u64>>,
}

#[async_trait]
impl Component for RetirementDuringActivation {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        *self.owner.lock().expect("owner lock") = Some(scope.owner());
        let recovered = self.recovered.clone();
        scope
            .install(Effect::new(move |_| async move {
                Ok::<_, BoxError>(AppliedEffect::new((), move || async move {
                    *recovered.lock().expect("recovered lock") += 1;
                    Ok::<_, BoxError>(())
                }))
            }))
            .await?;
        self.owner_ready.notify_one();
        self.resume.notified().await;
        Ok(())
    }
}

#[tokio::test]
async fn retirement_during_activation_closes_the_scope_and_waits_for_recovery() {
    let context = Context::new();
    let component = Arc::new(RetirementDuringActivation::default());
    let mount_context = context.clone();
    let mounted_component = component.clone();
    let mount_task = tokio::spawn(async move { mount_context.mount(mounted_component).await });
    component.owner_ready.notified().await;
    let owner = component
        .owner
        .lock()
        .expect("owner lock")
        .expect("activation owner");

    let retire_context = context.clone();
    let retirement = tokio::spawn(async move { retire_context.retire(owner).await });
    tokio::task::yield_now().await;
    assert!(!retirement.is_finished());
    component.resume.notify_one();

    timeout(Duration::from_secs(2), retirement)
        .await
        .expect("retirement timeout")
        .expect("retirement task");
    let handle = mount_task
        .await
        .expect("mount task")
        .expect("mount result after retirement");
    assert_eq!(handle.id(), owner);
    assert_eq!(*component.recovered.lock().expect("recovered lock"), 1);
}

struct FailingActivation {
    should_panic: bool,
    activations: Arc<Mutex<u64>>,
    recoveries: Trace,
}

#[async_trait]
impl Component for FailingActivation {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        *self.activations.lock().expect("activations lock") += 1;
        for label in ["A", "B", "C"] {
            let recoveries = self.recoveries.clone();
            scope
                .install(Effect::new(move |_| async move {
                    Ok::<_, BoxError>(AppliedEffect::new((), move || async move {
                        push(&recoveries, label);
                        if label == "A" {
                            Ok::<_, BoxError>(())
                        } else {
                            Err::<(), BoxError>(
                                std::io::Error::other(format!("{label} recovery failed")).into(),
                            )
                        }
                    }))
                }))
                .await?;
        }
        assert!(!self.should_panic, "activation panic");
        Err(std::io::Error::other("activation trap").into())
    }
}

#[tokio::test]
async fn activation_error_and_panic_are_sticky_isolated_and_recover_every_effect() {
    for should_panic in [false, true] {
        let context = Context::new();
        let activations = Arc::new(Mutex::new(0));
        let recoveries = Trace::default();
        let failed = context
            .mount(Arc::new(FailingActivation {
                should_panic,
                activations: activations.clone(),
                recoveries: recoveries.clone(),
            }))
            .await
            .expect("failed mount remains mounted");
        let sibling = context
            .mount(Arc::new(ChainComponent {
                node: ChainNode::A,
                trace: Trace::default(),
            }))
            .await
            .expect("sibling activation");

        assert_eq!(*recoveries.lock().expect("recovery trace"), ["C", "B", "A"]);
        assert_eq!(*activations.lock().expect("activations lock"), 1);
        let failure = failed.failure().await.expect("sticky failure");
        assert_eq!(
            failure
                .iter()
                .filter(|diagnostic| diagnostic.stage() == DiagnosticStage::Recovery)
                .count(),
            2
        );
        assert!(failure.iter().any(|diagnostic| {
            diagnostic.stage() == DiagnosticStage::Activation
                && diagnostic
                    .message()
                    .contains(if should_panic { "panicked" } else { "trap" })
        }));

        sibling.retire().await;
        failed.retire().await;
    }
}

#[derive(Default)]
struct CarrierFailureDuringActivation {
    owner: Mutex<Option<MountId>>,
    gate: Mutex<Option<UseGate>>,
    reached: Notify,
    resume: Notify,
    recovered: Arc<Mutex<u64>>,
}

#[async_trait]
impl Component for CarrierFailureDuringActivation {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        *self.owner.lock().expect("owner lock") = Some(scope.owner());
        let recovered = self.recovered.clone();
        scope
            .install(Effect::new(move |_| async move {
                Ok::<_, BoxError>(AppliedEffect::new((), move || async move {
                    *recovered.lock().expect("recovered lock") += 1;
                    Ok::<_, BoxError>(())
                }))
            }))
            .await?;
        *self.gate.lock().expect("gate lock") = Some(scope.use_gate().await?);

        self.reached.notify_one();
        self.resume.notified().await;
        Err(std::io::Error::other("late activation error").into())
    }
}

#[tokio::test]
async fn carrier_failure_during_activation_wins_over_the_late_activation_outcome() {
    let context = Context::new();
    let component = Arc::new(CarrierFailureDuringActivation::default());
    let mount_context = context.clone();
    let mounted_component = component.clone();
    let mount_task = tokio::spawn(async move { mount_context.mount(mounted_component).await });
    component.reached.notified().await;
    let id = component
        .owner
        .lock()
        .expect("owner lock")
        .expect("activation owner");
    let gate = component
        .gate
        .lock()
        .expect("gate lock")
        .clone()
        .expect("activation use gate");

    let failure_context = context.clone();
    let failure = tokio::spawn(async move {
        failure_context
            .carrier_failed(id, "carrier disconnected")
            .await;
    });
    wait_until_gate_closes(&gate).await;
    component.resume.notify_one();

    let mount = timeout(Duration::from_secs(2), mount_task)
        .await
        .expect("mount timeout")
        .expect("mount task")
        .expect("failed mount remains mounted");
    timeout(Duration::from_secs(2), failure)
        .await
        .expect("carrier failure timeout")
        .expect("carrier failure task");
    let diagnostics = mount.failure().await.expect("sticky carrier failure");
    assert!(diagnostics.iter().any(|diagnostic| {
        diagnostic.stage() == DiagnosticStage::Carrier
            && diagnostic.message() == "carrier disconnected"
    }));
    assert!(
        !diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message().contains("late activation error"))
    );
    assert_eq!(*component.recovered.lock().expect("recovered lock"), 1);
    mount.retire().await;
}

#[derive(Default)]
struct QuiescenceComponent {
    gate: Mutex<Option<UseGate>>,
    live: Arc<Mutex<bool>>,
}

#[async_trait]
impl Component for QuiescenceComponent {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let live = self.live.clone();
        scope
            .install(Effect::new(move |_| async move {
                *live.lock().expect("live lock") = true;
                let recovery_live = live.clone();
                Ok::<_, BoxError>(AppliedEffect::new((), move || async move {
                    *recovery_live.lock().expect("live lock") = false;
                    Ok::<_, BoxError>(())
                }))
            }))
            .await?;
        *self.gate.lock().expect("gate lock") = Some(scope.use_gate().await?);
        Ok(())
    }
}

async fn wait_until_gate_closes(gate: &UseGate) {
    timeout(Duration::from_secs(2), async {
        while gate.is_accepting() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("gate close timeout");
}

#[tokio::test]
async fn retirement_excludes_new_calls_and_drains_all_admitted_use_kinds() {
    let context = Context::new();
    let component = Arc::new(QuiescenceComponent::default());
    let mount = context
        .mount(component.clone())
        .await
        .expect("quiescence mount");
    let gate = component
        .gate
        .lock()
        .expect("gate lock")
        .clone()
        .expect("use gate");
    let borrow = gate.acquire().expect("borrow lease");
    let callback = gate.acquire().expect("callback lease");
    let stream = gate.acquire().expect("stream lease");
    let call = gate.acquire().expect("WIT call lease");

    let retirement = tokio::spawn(async move { mount.retire().await });
    wait_until_gate_closes(&gate).await;
    assert!(gate.acquire().is_err(), "retirement admitted new work");
    assert!(*component.live.lock().expect("live lock"));
    assert!(!retirement.is_finished());

    drop(borrow);
    drop(callback);
    drop(stream);
    assert!(!retirement.is_finished());
    drop(call);
    timeout(Duration::from_secs(2), retirement)
        .await
        .expect("quiescent retirement timeout")
        .expect("retirement task");
    assert!(!*component.live.lock().expect("live lock"));
}

#[tokio::test]
async fn retirement_deadline_keeps_recovery_owned_until_a_later_request() {
    let context = Context::with_retirement_timeout(Duration::from_millis(20));
    let component = Arc::new(QuiescenceComponent::default());
    let mount = context
        .mount(component.clone())
        .await
        .expect("quiescence mount");
    let gate = component
        .gate
        .lock()
        .expect("gate lock")
        .clone()
        .expect("use gate");
    let lease = gate.acquire().expect("in-flight call");

    assert_eq!(context.retire(mount.id()).await, Some(Retirement::Pending));
    assert_eq!(mount.retirement().await, Some(Retirement::Pending));
    assert_eq!(mount.retire().await, Retirement::Pending);
    assert!(
        matches!(
            mount.revise().await,
            Err(ContextError::RetirementIncomplete { mount: id }) if id == mount.id()
        ),
        "pending recovery cannot be bypassed by revision"
    );
    assert!(*component.live.lock().expect("live lock"));

    drop(lease);
    assert_eq!(mount.retire().await, Retirement::Clean);
    assert!(!*component.live.lock().expect("live lock"));
    assert_eq!(mount.retirement().await, Some(Retirement::Clean));
    assert_eq!(context.retire(mount.id()).await, None);
}

#[tokio::test]
async fn carrier_fatal_loss_recovers_owner_and_leaves_sticky_failure_without_harming_sibling() {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let failed_definition = Arc::new(Episode::new(["failed"]));
    let sibling_definition = Arc::new(Episode::new(["sibling"]));
    let failed = context
        .mount(failed_definition.clone())
        .await
        .expect("carrier-backed mount");
    let sibling = context
        .mount(sibling_definition.clone())
        .await
        .expect("sibling");
    let failed_registration = failed_definition.output(failed.id());
    let sibling_registration = sibling_definition.output(sibling.id());

    failed.carrier_failed("guest instance lost").await;

    assert_eq!(registry.resolve(&failed_registration), None);
    assert_eq!(
        registry.resolve(&sibling_registration),
        Some(sibling_registration.result.clone())
    );
    let failure = failed.failure().await.expect("carrier failure");
    assert!(failure.iter().any(|diagnostic| {
        diagnostic.stage() == DiagnosticStage::Carrier
            && diagnostic.message() == "guest instance lost"
    }));

    failed.retire().await;
    sibling.retire().await;
    provider.retire().await;
}

#[tokio::test]
async fn restart_reactivates_only_a_failed_mount() {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let definition = Arc::new(Episode::new(["restarted"]));
    let mount = context
        .mount(definition.clone())
        .await
        .expect("carrier-backed mount");
    assert!(!mount.restart().await, "an active mount is not restarted");

    mount.carrier_failed("guest instance lost").await;
    assert!(mount.failure().await.is_some());
    assert!(registry.live().is_empty());

    assert!(mount.restart().await);
    assert!(mount.failure().await.is_none());
    assert_eq!(definition.outputs(mount.id()).len(), 2);
    assert_eq!(
        registry.live(),
        vec![definition.outputs(mount.id())[1].clone()]
    );
    assert_eq!(registry.installed_labels(), ["restarted", "restarted"]);

    mount.carrier_failed("guest instance lost again").await;
    context.retire(mount.id()).await;
    assert!(!mount.restart().await, "a retired mount stays gone");
    assert!(registry.live().is_empty());
    provider.retire().await;
}

#[tokio::test]
async fn shutdown_waits_for_quiescence_and_recovers_every_mount() {
    let context = Context::new();
    let first = Arc::new(QuiescenceComponent::default());
    let second = Arc::new(QuiescenceComponent::default());
    let _first_mount = context.mount(first.clone()).await.expect("first mount");
    let _second_mount = context.mount(second.clone()).await.expect("second mount");
    let gate = first
        .gate
        .lock()
        .expect("gate lock")
        .clone()
        .expect("first use gate");
    let lease = gate.acquire().expect("in-flight call");

    let shutdown_context = context.clone();
    let shutdown = tokio::spawn(async move { shutdown_context.shutdown().await });
    wait_until_gate_closes(&gate).await;
    assert!(!shutdown.is_finished());
    assert!(*first.live.lock().expect("first live lock"));
    drop(lease);

    timeout(Duration::from_secs(2), shutdown)
        .await
        .expect("shutdown timeout")
        .expect("shutdown task");
    assert!(!*first.live.lock().expect("first live lock"));
    assert!(!*second.live.lock().expect("second live lock"));
}

#[derive(Clone, Copy)]
enum CycleSide {
    Left,
    Right,
}

const CYCLE_LEFT: ServiceKey<ChainValue> = ServiceKey::new("tests.cycle-left");
const CYCLE_RIGHT: ServiceKey<ChainValue> = ServiceKey::new("tests.cycle-right");

struct CyclicComponent(CycleSide);

#[async_trait]
impl Component for CyclicComponent {
    fn spec(&self) -> ComponentSpec {
        match self.0 {
            CycleSide::Left => ComponentSpec::new()
                .require(CYCLE_RIGHT)
                .provide(CYCLE_LEFT),
            CycleSide::Right => ComponentSpec::new()
                .require(CYCLE_LEFT)
                .provide(CYCLE_RIGHT),
        }
    }

    async fn activate(&self, _scope: ActivationScope) -> ComponentResult {
        panic!("a dependency cycle must not activate")
    }
}

#[tokio::test]
async fn unresolved_dependency_cycle_has_a_clear_stable_diagnostic() {
    let context = Context::new();
    let left = context
        .mount(Arc::new(CyclicComponent(CycleSide::Left)))
        .await
        .expect("left inactive mount");
    let right = context
        .mount(Arc::new(CyclicComponent(CycleSide::Right)))
        .await
        .expect("right inactive mount");

    let cycles = context.dependency_cycles().await;
    assert_eq!(cycles.len(), 1);
    assert_eq!(cycles[0].mounts(), [left.id(), right.id()]);
    assert_eq!(
        cycles[0].to_string(),
        format!(
            "dependency cycle prevents activation: {} -> {} -> {}",
            left.id(),
            right.id(),
            left.id()
        )
    );

    left.retire().await;
    right.retire().await;
}

#[tokio::test]
async fn aborting_mount_caller_does_not_cancel_reserved_activation_or_recovery() {
    let context = Context::new();
    let component = Arc::new(RetirementDuringActivation::default());
    let mount_context = context.clone();
    let mounted_component = component.clone();
    let mount_task = tokio::spawn(async move { mount_context.mount(mounted_component).await });
    component.owner_ready.notified().await;
    let owner = component
        .owner
        .lock()
        .expect("owner lock")
        .expect("activation owner");

    mount_task.abort();
    let Err(join_error) = mount_task.await else {
        panic!("aborted mount caller completed")
    };
    assert!(join_error.is_cancelled());
    let retire_context = context.clone();
    let retirement = tokio::spawn(async move { retire_context.retire(owner).await });
    component.resume.notify_one();

    timeout(Duration::from_secs(2), retirement)
        .await
        .expect("detached activation retirement timeout")
        .expect("retirement task");
    assert_eq!(*component.recovered.lock().expect("recovered lock"), 1);
}

#[tokio::test]
async fn aborting_retirement_caller_during_recovery_does_not_orphan_inverses() {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let recovery_gate = Arc::new(RecoveryGate::default());
    let definition = Arc::new(
        Episode::new(["first", "second"]).with_recovery_gate("second", recovery_gate.clone()),
    );
    let mount = context.mount(definition).await.expect("recovering mount");
    let id = mount.id();

    let first_retirement = tokio::spawn(async move { mount.retire().await });
    recovery_gate.started.notified().await;
    first_retirement.abort();
    assert!(
        first_retirement
            .await
            .expect_err("retirement caller was aborted")
            .is_cancelled()
    );

    let retry_context = context.clone();
    let retirement = tokio::spawn(async move { retry_context.retire(id).await });
    assert!(!retirement.is_finished());
    recovery_gate.release.notify_one();
    timeout(Duration::from_secs(2), retirement)
        .await
        .expect("continued recovery timeout")
        .expect("retirement task");
    assert_eq!(registry.recovered_labels(), ["second", "first"]);
    provider.retire().await;
}

#[derive(Default)]
struct CancellationChild {
    started: Notify,
    recovered: Arc<Mutex<u64>>,
}

#[async_trait]
impl Component for CancellationChild {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let recovered = self.recovered.clone();
        scope
            .install(Effect::new(move |_| async move {
                Ok::<_, BoxError>(AppliedEffect::new((), move || async move {
                    *recovered.lock().expect("child recovery lock") += 1;
                    Ok::<_, BoxError>(())
                }))
            }))
            .await?;
        self.started.notify_one();
        scope.cancelled().await;
        Ok(())
    }
}

struct ActivatingParent {
    child: Arc<CancellationChild>,
    owner: Arc<Mutex<Option<MountId>>>,
}

#[async_trait]
impl Component for ActivatingParent {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        *self.owner.lock().expect("parent owner lock") = Some(scope.owner());
        scope.mount(self.child.clone()).await?;
        Ok(())
    }
}

#[tokio::test]
async fn retiring_an_activating_parent_immediately_cancels_and_recovers_descendants() {
    let context = Context::new();
    let child = Arc::new(CancellationChild::default());
    let owner = Arc::new(Mutex::new(None));
    let parent_context = context.clone();
    let parent_child = child.clone();
    let parent_owner = owner.clone();
    let parent_mount = tokio::spawn(async move {
        parent_context
            .mount(Arc::new(ActivatingParent {
                child: parent_child,
                owner: parent_owner,
            }))
            .await
    });
    child.started.notified().await;
    let parent_id = owner
        .lock()
        .expect("parent owner lock")
        .expect("parent owner");

    timeout(Duration::from_secs(2), context.retire(parent_id))
        .await
        .expect("parent cascade timeout");
    parent_mount
        .await
        .expect("parent mount task")
        .expect("retired parent handle");
    assert_eq!(*child.recovered.lock().expect("child recovery lock"), 1);
}

#[tokio::test]
async fn shutdown_closes_admission_before_waiting_for_quiescence() {
    let context = Context::new();
    let component = Arc::new(QuiescenceComponent::default());
    let _mount = context
        .mount(component.clone())
        .await
        .expect("existing mount");
    let gate = component
        .gate
        .lock()
        .expect("gate lock")
        .clone()
        .expect("use gate");
    let lease = gate.acquire().expect("in-flight operation");

    let shutdown_context = context.clone();
    let shutdown = tokio::spawn(async move { shutdown_context.shutdown().await });
    wait_until_gate_closes(&gate).await;
    let Err(error) = context
        .mount(Arc::new(QuiescenceComponent::default()))
        .await
    else {
        panic!("shutdown admitted a concurrent mount")
    };
    assert!(matches!(error, ContextError::ShuttingDown));
    drop(lease);
    timeout(Duration::from_secs(2), shutdown)
        .await
        .expect("shutdown timeout")
        .expect("shutdown task");

    let Err(error) = context
        .mount(Arc::new(QuiescenceComponent::default()))
        .await
    else {
        panic!("closed Context admitted a mount")
    };
    assert!(matches!(error, ContextError::ShuttingDown));
}

#[tokio::test]
async fn quiescent_mounts_recover_when_multiple_use_gates_drain_out_of_order() {
    let context = Context::new();
    let first = Arc::new(QuiescenceComponent::default());
    let second = Arc::new(QuiescenceComponent::default());
    let _first_mount = context.mount(first.clone()).await.expect("first mount");
    let _second_mount = context.mount(second.clone()).await.expect("second mount");
    let first_gate = first
        .gate
        .lock()
        .expect("first gate lock")
        .clone()
        .expect("first gate");
    let second_gate = second
        .gate
        .lock()
        .expect("second gate lock")
        .clone()
        .expect("second gate");
    let first_lease = first_gate.acquire().expect("first lease");
    let second_lease = second_gate.acquire().expect("second lease");

    let shutdown_context = context.clone();
    let shutdown = tokio::spawn(async move { shutdown_context.shutdown().await });
    wait_until_gate_closes(&first_gate).await;
    wait_until_gate_closes(&second_gate).await;
    drop(second_lease);

    timeout(Duration::from_secs(2), async {
        while *second.live.lock().expect("second live lock") {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("second recovery did not run");
    assert!(*first.live.lock().expect("first live lock"));
    assert!(!shutdown.is_finished());

    drop(first_lease);
    timeout(Duration::from_secs(2), shutdown)
        .await
        .expect("shutdown timeout")
        .expect("shutdown task");
    assert!(!*first.live.lock().expect("first live lock"));
}

#[tokio::test]
async fn first_retirement_request_during_dependency_recovery_removes_the_mount() {
    let context = Context::new();
    let trace = Trace::default();
    let first_provider = context
        .mount(provider("provider-1", 1, trace.clone(), None))
        .await
        .expect("first provider");
    let consumer_definition = Arc::new(DependencyConsumer::new("consumer", trace.clone()));
    let recovery_gate = Arc::new(RecoveryGate::default());
    consumer_definition.gate_next_recovery(recovery_gate.clone());
    let consumer = context.mount(consumer_definition).await.expect("consumer");
    let consumer_id = consumer.id();

    let provider_retirement = tokio::spawn(async move { first_provider.retire().await });
    recovery_gate.started.notified().await;
    let retire_context = context.clone();
    let consumer_retirement = tokio::spawn(async move { retire_context.retire(consumer_id).await });
    recovery_gate.release.notify_one();
    timeout(Duration::from_secs(2), consumer_retirement)
        .await
        .expect("consumer retirement timeout")
        .expect("consumer retirement task");
    timeout(Duration::from_secs(2), provider_retirement)
        .await
        .expect("provider retirement timeout")
        .expect("provider retirement task");

    let replacement = context
        .mount(provider("provider-2", 2, trace.clone(), None))
        .await
        .expect("replacement provider");
    assert_eq!(
        entries(&trace, "consumer:activate"),
        ["consumer:activate:1"]
    );
    replacement.retire().await;
}

struct OptionalConsumer {
    trace: Trace,
}

#[async_trait]
impl Component for OptionalConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().optional(DEPENDENCY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let value = scope.try_require(DEPENDENCY).await?;
        push(
            &self.trace,
            format!(
                "optional:activate:{}",
                value.map_or_else(|| "none".into(), |value| value.0.to_string())
            ),
        );
        Ok(())
    }
}

async fn wait_for_entries(trace: &Trace, expected: &[&str]) {
    timeout(Duration::from_secs(5), async {
        while entries(trace, "optional:activate") != expected {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{:?} != {expected:?}", entries(trace, "optional:activate")));
}

#[tokio::test]
async fn optional_service_activates_without_it_and_follows_its_provider() {
    let context = Context::new();
    let trace = Trace::default();
    let consumer = context
        .mount(Arc::new(OptionalConsumer {
            trace: trace.clone(),
        }))
        .await
        .unwrap();
    assert!(consumer.missing_requirements().await.is_empty());
    wait_for_entries(&trace, &["optional:activate:none"]).await;

    let dependency = context
        .mount(provider("provider", 7, trace.clone(), None))
        .await
        .unwrap();
    wait_for_entries(&trace, &["optional:activate:none", "optional:activate:7"]).await;

    dependency.retire().await;
    wait_for_entries(
        &trace,
        &[
            "optional:activate:none",
            "optional:activate:7",
            "optional:activate:none",
        ],
    )
    .await;
    context.shutdown().await;
}

struct FailingRecovery {
    label: &'static str,
    recovered: Trace,
}

#[async_trait]
impl Component for FailingRecovery {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        for fails in [false, true] {
            let label = self.label;
            let recovered = self.recovered.clone();
            scope
                .install(Effect::new(move |_| async move {
                    Ok::<_, BoxError>(AppliedEffect::new((), move || async move {
                        if fails {
                            push(&recovered, format!("{label}:failed"));
                            Err::<(), BoxError>(
                                std::io::Error::other(format!("{label} recovery failed")).into(),
                            )
                        } else {
                            push(&recovered, format!("{label}:recovered"));
                            Ok(())
                        }
                    }))
                }))
                .await?;
        }
        Ok(())
    }
}

fn recovery_messages(retirement: &Retirement) -> Vec<String> {
    let Retirement::Failed(failures) = retirement else {
        panic!("expected failed recovery, got {retirement:?}");
    };
    assert!(
        failures
            .iter()
            .all(|failure| failure.stage() == DiagnosticStage::Recovery),
        "{failures:?}"
    );
    failures
        .iter()
        .map(|failure| failure.message().to_owned())
        .collect()
}

#[tokio::test]
async fn failed_recovery_is_retained_after_removal_and_repeated_retirement() {
    let context = Context::new();
    let recovered = Trace::default();
    let clean = context
        .mount(Arc::new(QuiescenceComponent::default()))
        .await
        .expect("clean mount");
    let failed = context
        .mount(Arc::new(FailingRecovery {
            label: "failed",
            recovered: recovered.clone(),
        }))
        .await
        .expect("failing mount");

    assert_eq!(clean.retire().await, Retirement::Clean);
    let outcome = failed.retire().await;
    assert_eq!(recovery_messages(&outcome), ["failed recovery failed"]);
    let Retirement::Failed(failures) = &outcome else {
        unreachable!()
    };
    assert_eq!(failures[0].mount(), failed.id());
    assert_eq!(
        *recovered.lock().expect("recovery trace"),
        ["failed:failed", "failed:recovered"]
    );
    assert_eq!(failed.retire().await, outcome);
    assert_eq!(failed.retirement().await, Some(outcome));
    assert_eq!(clean.retirement().await, Some(Retirement::Clean));
    assert_eq!(context.retire(failed.id()).await, None);
}

#[tokio::test]
async fn revision_after_failed_recovery_reports_the_predecessor_failure() {
    let context = Context::new();
    let clean = context
        .mount(Arc::new(QuiescenceComponent::default()))
        .await
        .expect("clean mount");
    let failed = context
        .mount(Arc::new(FailingRecovery {
            label: "revised",
            recovered: Trace::default(),
        }))
        .await
        .expect("failing mount");

    let (_, clean_predecessor) = clean.revise().await.expect("clean revision");
    assert_eq!(clean_predecessor, Retirement::Clean);
    let (replacement, predecessor) = failed.revise().await.expect("deliberate revision");
    assert_eq!(recovery_messages(&predecessor), ["revised recovery failed"]);
    assert_eq!(failed.retirement().await, Some(predecessor));
    assert_ne!(replacement.id(), failed.id());
    assert_eq!(replacement.failure().await, None);
}

#[tokio::test]
async fn descendant_recovery_failure_fails_the_withdrawn_parent_activation() {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let recovered = Trace::default();
    let parent = context
        .mount(Arc::new(Parent {
            child: Arc::new(FailingRecovery {
                label: "child",
                recovered: recovered.clone(),
            }),
            output: Arc::new(Mutex::new(None)),
        }))
        .await
        .expect("parent mount");

    assert_eq!(provider.retire().await, Retirement::Clean);

    assert_eq!(
        *recovered.lock().expect("recovery trace"),
        ["child:failed", "child:recovered"]
    );
    assert_eq!(registry.recovered_labels(), ["parent"]);
    let failure = parent
        .failure()
        .await
        .expect("a descendant inverse failure must fail the owning activation");
    assert!(
        failure.iter().any(|diagnostic| {
            diagnostic.stage() == DiagnosticStage::Recovery
                && diagnostic.mount() != parent.id()
                && diagnostic.message() == "child recovery failed"
        }),
        "{failure:?}"
    );
    assert_eq!(
        recovery_messages(&parent.retire().await),
        ["child recovery failed"]
    );
}

#[tokio::test]
async fn retiring_a_parent_reports_descendant_recovery_failure() {
    let registry = Registry::default();
    let (context, _provider) = context_with_registry(registry.clone()).await;
    let parent = |child: Arc<dyn Component>| Parent {
        child,
        output: Arc::new(Mutex::new(None)),
    };
    let clean = context
        .mount(Arc::new(parent(Arc::new(QuiescenceComponent::default()))))
        .await
        .expect("clean parent");
    let failed = context
        .mount(Arc::new(parent(Arc::new(FailingRecovery {
            label: "descendant",
            recovered: Trace::default(),
        }))))
        .await
        .expect("failing parent");

    assert_eq!(clean.retire().await, Retirement::Clean);
    let outcome = failed.retire().await;
    assert_eq!(recovery_messages(&outcome), ["descendant recovery failed"]);
    let Retirement::Failed(failures) = &outcome else {
        unreachable!()
    };
    assert_ne!(failures[0].mount(), failed.id());
    assert_eq!(registry.recovered_labels(), ["parent", "parent"]);
}

#[tokio::test]
async fn shutdown_reports_pending_recovery_then_the_retained_failure() {
    let context = Context::with_retirement_timeout(Duration::from_millis(20));
    let blocked = Arc::new(QuiescenceComponent::default());
    context.mount(blocked.clone()).await.expect("blocked mount");
    let failed = context
        .mount(Arc::new(FailingRecovery {
            label: "shutdown",
            recovered: Trace::default(),
        }))
        .await
        .expect("failing mount");
    let lease = blocked
        .gate
        .lock()
        .expect("gate lock")
        .clone()
        .expect("use gate")
        .acquire()
        .expect("in-flight call");

    assert_eq!(context.shutdown().await, Retirement::Pending);
    assert!(*blocked.live.lock().expect("live lock"));
    assert!(matches!(
        context
            .mount(Arc::new(QuiescenceComponent::default()))
            .await,
        Err(ContextError::ShuttingDown)
    ));

    drop(lease);
    let outcome = context.shutdown().await;
    assert_eq!(recovery_messages(&outcome), ["shutdown recovery failed"]);
    assert!(!*blocked.live.lock().expect("live lock"));
    assert_eq!(context.shutdown().await, outcome);
    assert_eq!(failed.retirement().await, Some(outcome));
}

#[tokio::test]
async fn restarted_mount_keeps_failed_recovery_in_its_retirement_outcome() {
    let context = Context::new();
    let recovered = Trace::default();
    let mount = context
        .mount(Arc::new(FailingRecovery {
            label: "restarted",
            recovered: recovered.clone(),
        }))
        .await
        .expect("failing mount");

    mount.carrier_failed("guest instance lost").await;
    let failure = mount.failure().await.expect("carrier failure");
    assert!(
        failure
            .iter()
            .any(|diagnostic| diagnostic.stage() == DiagnosticStage::Recovery)
    );
    assert!(mount.restart().await);
    assert_eq!(mount.failure().await, None);

    assert_eq!(
        recovery_messages(&mount.retire().await),
        ["restarted recovery failed", "restarted recovery failed"]
    );
    assert_eq!(recovered.lock().expect("recovery trace").len(), 4);
}

#[tokio::test]
async fn retirement_aggregation_keeps_failures_in_order_and_pending_dominant() {
    let combined = |outcomes: Vec<Retirement>| outcomes.into_iter().collect::<Retirement>();
    let context = Context::new();
    let mut failed = Vec::new();
    for label in ["first", "second"] {
        let mount = context
            .mount(Arc::new(FailingRecovery {
                label,
                recovered: Trace::default(),
            }))
            .await
            .expect("failing mount");
        failed.push(mount.retire().await);
    }
    let [first, second] = [failed[0].clone(), failed[1].clone()];
    let failures = |outcome: &Retirement| match outcome {
        Retirement::Failed(failures) => failures.clone(),
        other => panic!("expected failed recovery, got {other:?}"),
    };

    assert_eq!(combined(Vec::new()), Retirement::Clean);
    assert_eq!(
        combined(vec![Retirement::Clean, Retirement::Clean]),
        Retirement::Clean
    );
    assert_eq!(
        combined(vec![
            Retirement::Clean,
            Retirement::Failed(Vec::new()),
            Retirement::Clean,
        ]),
        Retirement::Failed(Vec::new()),
        "a failed retirement without diagnostics is never relabeled clean"
    );
    assert_eq!(
        combined(vec![first.clone(), Retirement::Clean, second.clone()]),
        Retirement::Failed([failures(&first), failures(&second)].concat())
    );
    assert_eq!(
        combined(vec![
            second.clone(),
            Retirement::Failed(Vec::new()),
            first.clone()
        ]),
        Retirement::Failed([failures(&second), failures(&first)].concat())
    );
    assert_eq!(
        combined(vec![
            first.clone(),
            Retirement::Pending,
            Retirement::Failed(Vec::new())
        ]),
        Retirement::Pending
    );
    assert_eq!(
        combined(vec![Retirement::Clean, Retirement::Pending]),
        Retirement::Pending
    );
}

/// Fails recovery once its admitted uses drain.
#[derive(Default)]
struct BlockedFailure {
    gate: Mutex<Option<UseGate>>,
}

#[async_trait]
impl Component for BlockedFailure {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .install(Effect::new(|_| async {
                Ok::<_, BoxError>(AppliedEffect::new((), || async {
                    Err::<(), BoxError>(std::io::Error::other("detached recovery failed").into())
                }))
            }))
            .await?;
        *self.gate.lock().expect("gate lock") = Some(scope.use_gate().await?);
        Ok(())
    }
}

#[tokio::test]
async fn shutdown_reports_each_detached_root_once_but_not_retired_revisions() {
    let context = Context::with_retirement_timeout(Duration::from_millis(20));
    let failing = |label| {
        Arc::new(FailingRecovery {
            label,
            recovered: Trace::default(),
        })
    };
    let revised = context.mount(failing("revised")).await.expect("revised");
    assert_eq!(
        recovery_messages(&revised.retire().await),
        ["revised recovery failed"],
        "a retiring caller reports its own outcome"
    );
    context
        .mount(failing("equal"))
        .await
        .expect("detached")
        .detach()
        .await;
    let blocked = Arc::new(BlockedFailure::default());
    let pending = context.mount(blocked.clone()).await.expect("pending");
    let lease = blocked
        .gate
        .lock()
        .expect("gate lock")
        .clone()
        .expect("use gate")
        .acquire()
        .expect("in-flight call");
    pending.detach().await;
    context.mount(failing("equal")).await.expect("mounted");

    assert_eq!(context.shutdown().await, Retirement::Pending);
    drop(lease);
    let outcome = context.shutdown().await;
    assert_eq!(
        recovery_messages(&outcome),
        [
            "equal recovery failed",
            "detached recovery failed",
            "equal recovery failed"
        ],
        "a detached root still mounted at shutdown is reported once, and \
         equal diagnostics of distinct mounts are both kept"
    );
    assert_eq!(context.shutdown().await, outcome);
}
