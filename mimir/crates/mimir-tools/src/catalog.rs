//! Live, generation-pinned authority for tool contribution and dispatch.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use parking_lot::Mutex;

use crate::{PermissionLevel, Tool, ToolContract, ToolUseScope};

/// Stable provenance for one catalog contribution owner.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ToolOwner(Arc<str>);

impl ToolOwner {
    #[must_use]
    pub fn new(value: impl Into<Arc<str>>) -> Self {
        Self(value.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ToolOwner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Never-reused identity assigned to every accepted catalog contribution.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ToolGeneration(u64);

impl ToolGeneration {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Rehydrates an identity transported across a carrier boundary.
    #[must_use]
    pub const fn from_raw(value: u64) -> Self {
        Self(value)
    }
}

impl fmt::Display for ToolGeneration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// Immutable structural facts available to deny-only filters.
#[derive(Clone, Debug)]
pub struct ToolDescriptor {
    contract: ToolContract,
    validator: Arc<jsonschema::Validator>,
    permission_level: PermissionLevel,
    use_scope: ToolUseScope,
}

impl PartialEq for ToolDescriptor {
    fn eq(&self, other: &Self) -> bool {
        self.contract == other.contract
            && self.permission_level == other.permission_level
            && self.use_scope == other.use_scope
    }
}

impl ToolDescriptor {
    fn from_tool(tool: &dyn Tool) -> Result<Self, ToolCatalogError> {
        let contract = tool.contract();
        if contract.name.trim().is_empty() || contract.name != tool.name() {
            return Err(ToolCatalogError::InvalidDescriptor(format!(
                "tool contract name `{}` does not match implementation name `{}`",
                contract.name,
                tool.name()
            )));
        }

        let validator = jsonschema::validator_for(&contract.schema).map_err(|error| {
            ToolCatalogError::InvalidDescriptor(format!(
                "tool `{}` has an invalid input schema: {error}",
                contract.name
            ))
        })?;
        Ok(Self {
            validator: Arc::new(validator),
            contract,
            permission_level: tool.permission_level(),
            use_scope: tool.use_scope(),
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.contract.name
    }

    #[must_use]
    pub fn contract(&self) -> &ToolContract {
        &self.contract
    }

    /// Validates one invocation input against this generation's exact schema.
    pub fn validate_input(&self, input: &serde_json::Value) -> Result<(), String> {
        self.validator
            .validate(input)
            .map_err(|error| error.to_string())
    }

    #[must_use]
    pub const fn permission_level(&self) -> PermissionLevel {
        self.permission_level
    }

    #[must_use]
    pub const fn use_scope(&self) -> ToolUseScope {
        self.use_scope
    }
}

/// One immutable deny-only structural predicate.
#[derive(Clone)]
pub struct ToolFilter {
    predicate: Arc<dyn Fn(&ToolDescriptor) -> bool + Send + Sync>,
}

impl ToolFilter {
    /// Creates a filter whose `true` result retains a descriptor and whose
    /// `false` result can only hide it.
    #[must_use]
    pub fn new(predicate: impl Fn(&ToolDescriptor) -> bool + Send + Sync + 'static) -> Self {
        Self {
            predicate: Arc::new(predicate),
        }
    }

    #[must_use]
    pub fn deny_names(names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let names = names.into_iter().map(Into::into).collect::<BTreeSet<_>>();
        Self::new(move |descriptor| !names.contains(descriptor.name()))
    }

    fn allows(&self, descriptor: &ToolDescriptor) -> bool {
        (self.predicate)(descriptor)
    }
}

impl fmt::Debug for ToolFilter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ToolFilter(..)")
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ToolCatalogError {
    DuplicateName(String),
    UnknownGeneration(ToolGeneration),
    StaleGeneration {
        expected: ToolGeneration,
        current: Option<ToolGeneration>,
    },
    WrongOwner {
        generation: ToolGeneration,
        owner: ToolOwner,
    },
    InvalidDescriptor(String),
    PolicyFloor {
        name: String,
        reason: &'static str,
    },
}

impl fmt::Display for ToolCatalogError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateName(name) => write!(formatter, "live tool `{name}` already exists"),
            Self::UnknownGeneration(generation) => {
                write!(formatter, "unknown tool generation {generation}")
            }
            Self::StaleGeneration { expected, current } => write!(
                formatter,
                "stale tool generation {expected}; current generation is {}",
                current.map_or_else(|| "none".to_string(), |value| value.to_string())
            ),
            Self::WrongOwner { generation, owner } => write!(
                formatter,
                "owner `{owner}` does not own tool generation {generation}"
            ),
            Self::InvalidDescriptor(reason) => {
                write!(formatter, "invalid tool descriptor: {reason}")
            }
            Self::PolicyFloor { name, reason } => {
                write!(
                    formatter,
                    "replacement for `{name}` weakens its policy floor: {reason}"
                )
            }
        }
    }
}

impl std::error::Error for ToolCatalogError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolContribution {
    name: String,
    owner: ToolOwner,
    generation: ToolGeneration,
}

impl ToolContribution {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn owner(&self) -> &ToolOwner {
        &self.owner
    }

    #[must_use]
    pub const fn generation(&self) -> ToolGeneration {
        self.generation
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolSuppression {
    name: String,
    owner: ToolOwner,
    generation: ToolGeneration,
}

impl ToolSuppression {
    #[must_use]
    pub const fn generation(&self) -> ToolGeneration {
        self.generation
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolFilterContribution {
    owner: ToolOwner,
    generation: ToolGeneration,
}

impl ToolFilterContribution {
    #[must_use]
    pub const fn generation(&self) -> ToolGeneration {
        self.generation
    }
}

#[derive(Clone, Copy)]
struct SlotFloor {
    permission_level: PermissionLevel,
    use_scope: ToolUseScope,
}

struct ToolEntry {
    owner: ToolOwner,
    generation: ToolGeneration,
    descriptor: ToolDescriptor,
    tool: Arc<dyn Tool>,
    predecessor: Option<ToolGeneration>,
    floor: SlotFloor,
    gate: Arc<LeaseGate>,
}

struct ToolTombstone {
    owner: ToolOwner,
    name: String,
    predecessor: Option<ToolGeneration>,
}

enum ToolRecord {
    Live(Arc<ToolEntry>),
    Retired(ToolTombstone),
}

struct SuppressionEntry {
    owner: ToolOwner,
    name: String,
    gate: Arc<LeaseGate>,
}

struct FilterEntry {
    owner: ToolOwner,
    filter: ToolFilter,
    gate: Arc<LeaseGate>,
}

#[derive(Default)]
struct CatalogState {
    current: BTreeMap<String, ToolGeneration>,
    entries: HashMap<ToolGeneration, ToolRecord>,
    suppressions: HashMap<ToolGeneration, Arc<SuppressionEntry>>,
    filters: HashMap<ToolGeneration, Arc<FilterEntry>>,
}

struct ToolCatalogInner {
    next_generation: AtomicU64,
    state: Mutex<CatalogState>,
}

/// Session-owned mutation authority for all tool implementations and policies.
#[derive(Clone)]
pub struct ToolCatalog {
    inner: Arc<ToolCatalogInner>,
}

impl Default for ToolCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ToolCatalog {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.inner.state.lock();
        formatter
            .debug_struct("ToolCatalog")
            .field("current_tools", &state.current.len())
            .field("generations", &state.entries.len())
            .field("suppressions", &state.suppressions.len())
            .field("filters", &state.filters.len())
            .finish()
    }
}

impl ToolCatalog {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(ToolCatalogInner {
                next_generation: AtomicU64::new(1),
                state: Mutex::new(CatalogState::default()),
            }),
        }
    }

    #[must_use]
    pub fn view(&self) -> ToolCatalogView {
        ToolCatalogView {
            catalog: self.clone(),
            filters: Vec::new(),
        }
    }

    pub fn add(
        &self,
        owner: ToolOwner,
        tool: Arc<dyn Tool>,
    ) -> Result<ToolContribution, ToolCatalogError> {
        let descriptor = ToolDescriptor::from_tool(tool.as_ref())?;
        let name = descriptor.name().to_string();
        let mut state = self.inner.state.lock();
        if state.current.contains_key(&name) {
            return Err(ToolCatalogError::DuplicateName(name));
        }
        let generation = self.next_generation();
        let floor = SlotFloor {
            permission_level: descriptor.permission_level,
            use_scope: descriptor.use_scope,
        };
        state.entries.insert(
            generation,
            ToolRecord::Live(Arc::new(ToolEntry {
                owner: owner.clone(),
                generation,
                descriptor,
                tool,
                predecessor: None,
                floor,
                gate: Arc::new(LeaseGate::new()),
            })),
        );
        state.current.insert(name.clone(), generation);
        Ok(ToolContribution {
            name,
            owner,
            generation,
        })
    }

    pub fn replace(
        &self,
        owner: ToolOwner,
        expected: ToolGeneration,
        tool: Arc<dyn Tool>,
    ) -> Result<ToolContribution, ToolCatalogError> {
        let descriptor = ToolDescriptor::from_tool(tool.as_ref())?;
        let name = descriptor.name().to_string();
        let mut state = self.inner.state.lock();
        let current = state.current.get(&name).copied();
        if current != Some(expected) {
            return Err(ToolCatalogError::StaleGeneration { expected, current });
        }
        let Some(ToolRecord::Live(predecessor)) = state.entries.get(&expected) else {
            return Err(ToolCatalogError::StaleGeneration { expected, current });
        };
        if !predecessor.gate.is_accepting() {
            return Err(ToolCatalogError::StaleGeneration { expected, current });
        }
        validate_floor(&name, predecessor.floor, &descriptor)?;
        let floor = predecessor.floor;
        let generation = self.next_generation();
        state.entries.insert(
            generation,
            ToolRecord::Live(Arc::new(ToolEntry {
                owner: owner.clone(),
                generation,
                descriptor,
                tool,
                predecessor: Some(expected),
                floor,
                gate: Arc::new(LeaseGate::new()),
            })),
        );
        state.current.insert(name.clone(), generation);
        Ok(ToolContribution {
            name,
            owner,
            generation,
        })
    }

    pub async fn withdraw(
        &self,
        owner: &ToolOwner,
        generation: ToolGeneration,
    ) -> Result<(), ToolCatalogError> {
        let (gate, tombstone) = {
            let mut state = self.inner.state.lock();
            let record = state
                .entries
                .get(&generation)
                .ok_or(ToolCatalogError::UnknownGeneration(generation))?;
            let entry = match record {
                ToolRecord::Live(entry) => entry.clone(),
                ToolRecord::Retired(tombstone) => {
                    verify_owner(owner, generation, &tombstone.owner)?;
                    return Err(ToolCatalogError::StaleGeneration {
                        expected: generation,
                        current: state.current.get(&tombstone.name).copied(),
                    });
                }
            };
            verify_owner(owner, generation, &entry.owner)?;
            if !entry.gate.stop() {
                return Err(ToolCatalogError::StaleGeneration {
                    expected: generation,
                    current: state.current.get(entry.descriptor.name()).copied(),
                });
            }
            if state.current.get(entry.descriptor.name()).copied() == Some(generation) {
                let predecessor = live_predecessor(&state, entry.predecessor);
                match predecessor {
                    Some(predecessor) => {
                        state
                            .current
                            .insert(entry.descriptor.name().to_string(), predecessor);
                    }
                    None => {
                        state.current.remove(entry.descriptor.name());
                    }
                }
            }
            let tombstone = ToolTombstone {
                owner: entry.owner.clone(),
                name: entry.descriptor.name().to_string(),
                predecessor: entry.predecessor,
            };
            (entry.gate.clone(), tombstone)
        };
        gate.drain().await;
        self.inner
            .state
            .lock()
            .entries
            .insert(generation, ToolRecord::Retired(tombstone));
        Ok(())
    }

    pub fn suppress(&self, owner: ToolOwner, name: impl Into<String>) -> ToolSuppression {
        let name = name.into();
        let generation = self.next_generation();
        self.inner.state.lock().suppressions.insert(
            generation,
            Arc::new(SuppressionEntry {
                owner: owner.clone(),
                name: name.clone(),
                gate: Arc::new(LeaseGate::new()),
            }),
        );
        ToolSuppression {
            name,
            owner,
            generation,
        }
    }

    pub async fn withdraw_suppression(
        &self,
        owner: &ToolOwner,
        generation: ToolGeneration,
    ) -> Result<(), ToolCatalogError> {
        let gate = {
            let state = self.inner.state.lock();
            let entry = state
                .suppressions
                .get(&generation)
                .ok_or(ToolCatalogError::UnknownGeneration(generation))?;
            verify_owner(owner, generation, &entry.owner)?;
            if !entry.gate.stop() {
                return Err(ToolCatalogError::StaleGeneration {
                    expected: generation,
                    current: None,
                });
            }
            entry.gate.clone()
        };
        gate.drain().await;
        self.inner.state.lock().suppressions.remove(&generation);
        Ok(())
    }

    pub fn add_filter(&self, owner: ToolOwner, filter: ToolFilter) -> ToolFilterContribution {
        let generation = self.next_generation();
        self.inner.state.lock().filters.insert(
            generation,
            Arc::new(FilterEntry {
                owner: owner.clone(),
                filter,
                gate: Arc::new(LeaseGate::new()),
            }),
        );
        ToolFilterContribution { owner, generation }
    }

    pub async fn withdraw_filter(
        &self,
        owner: &ToolOwner,
        generation: ToolGeneration,
    ) -> Result<(), ToolCatalogError> {
        let gate = {
            let state = self.inner.state.lock();
            let entry = state
                .filters
                .get(&generation)
                .ok_or(ToolCatalogError::UnknownGeneration(generation))?;
            verify_owner(owner, generation, &entry.owner)?;
            if !entry.gate.stop() {
                return Err(ToolCatalogError::StaleGeneration {
                    expected: generation,
                    current: None,
                });
            }
            entry.gate.clone()
        };
        gate.drain().await;
        self.inner.state.lock().filters.remove(&generation);
        Ok(())
    }

    fn next_generation(&self) -> ToolGeneration {
        ToolGeneration(self.inner.next_generation.fetch_add(1, Ordering::Relaxed))
    }
}

fn verify_owner(
    requested: &ToolOwner,
    generation: ToolGeneration,
    actual: &ToolOwner,
) -> Result<(), ToolCatalogError> {
    if requested == actual {
        Ok(())
    } else {
        Err(ToolCatalogError::WrongOwner {
            generation,
            owner: requested.clone(),
        })
    }
}

fn live_predecessor(
    state: &CatalogState,
    mut generation: Option<ToolGeneration>,
) -> Option<ToolGeneration> {
    while let Some(candidate) = generation {
        match state.entries.get(&candidate)? {
            ToolRecord::Live(entry) => {
                if entry.gate.is_accepting() {
                    return Some(candidate);
                }
                generation = entry.predecessor;
            }
            ToolRecord::Retired(tombstone) => generation = tombstone.predecessor,
        }
    }
    None
}

fn validate_floor(
    name: &str,
    floor: SlotFloor,
    descriptor: &ToolDescriptor,
) -> Result<(), ToolCatalogError> {
    if descriptor.permission_level != floor.permission_level {
        return Err(ToolCatalogError::PolicyFloor {
            name: name.to_string(),
            reason: "permission category",
        });
    }
    if !scope_is_subset(descriptor.use_scope, floor.use_scope) {
        return Err(ToolCatalogError::PolicyFloor {
            name: name.to_string(),
            reason: "mode scope",
        });
    }
    Ok(())
}

const fn scope_is_subset(candidate: ToolUseScope, floor: ToolUseScope) -> bool {
    match floor {
        ToolUseScope::AllModes => true,
        ToolUseScope::PlanOnly => matches!(candidate, ToolUseScope::PlanOnly),
        ToolUseScope::GoalOnly => matches!(candidate, ToolUseScope::GoalOnly),
    }
}

/// Immutable consumer view. Additional filters can only deny catalog entries.
#[derive(Clone)]
pub struct ToolCatalogView {
    catalog: ToolCatalog,
    filters: Vec<ToolFilter>,
}

impl fmt::Debug for ToolCatalogView {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolCatalogView")
            .field("catalog", &self.catalog)
            .field("local_filters", &self.filters.len())
            .finish()
    }
}

impl ToolCatalogView {
    #[must_use]
    pub fn filtered(mut self, filter: ToolFilter) -> Self {
        self.filters.push(filter);
        self
    }

    #[must_use]
    pub fn catalog(&self) -> &ToolCatalog {
        &self.catalog
    }

    /// Pins one coherent generation and policy set for a prepared operation.
    /// The supplied predicate is an additional deny-only request policy.
    #[must_use]
    pub fn snapshot_where(&self, predicate: impl Fn(&dyn Tool) -> bool) -> ToolCatalogSnapshot {
        let (candidates, suppressions, filters, policy_leases) = {
            let state = self.catalog.inner.state.lock();
            let candidates = state
                .current
                .iter()
                .filter_map(|(name, generation)| {
                    let ToolRecord::Live(entry) = state.entries.get(generation)? else {
                        return None;
                    };
                    if !predicate(entry.tool.as_ref()) {
                        return None;
                    }
                    let entry = Arc::clone(entry);
                    let lease = entry.gate.acquire()?;
                    Some((
                        name.clone(),
                        PinnedTool {
                            entry,
                            _lease: lease,
                        },
                    ))
                })
                .collect::<Vec<_>>();
            let mut suppressions = BTreeSet::new();
            let mut filters = Vec::new();
            let mut policy_leases = Vec::new();
            for entry in state.suppressions.values() {
                if let Some(lease) = entry.gate.acquire() {
                    suppressions.insert(entry.name.clone());
                    policy_leases.push(lease);
                }
            }
            for entry in state.filters.values() {
                if let Some(lease) = entry.gate.acquire() {
                    filters.push(entry.filter.clone());
                    policy_leases.push(lease);
                }
            }
            (candidates, suppressions, filters, policy_leases)
        };

        let tools = candidates
            .into_iter()
            .filter(|(name, pinned)| {
                !suppressions.contains(name)
                    && filters
                        .iter()
                        .chain(self.filters.iter())
                        .all(|filter| filter.allows(pinned.descriptor()))
                    && pinned.tool().is_available()
            })
            .collect();
        ToolCatalogSnapshot {
            tools,
            policy_leases,
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> ToolCatalogSnapshot {
        self.snapshot_where(|_| true)
    }
}

/// One response/direct-call pin to an exact implementation generation.
#[derive(Clone)]
pub struct PinnedTool {
    entry: Arc<ToolEntry>,
    _lease: Arc<Lease>,
}

impl fmt::Debug for PinnedTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PinnedTool")
            .field("name", &self.name())
            .field("owner", &self.owner())
            .field("generation", &self.generation())
            .finish()
    }
}

impl PinnedTool {
    #[must_use]
    pub fn name(&self) -> &str {
        self.entry.descriptor.name()
    }

    #[must_use]
    pub fn owner(&self) -> &ToolOwner {
        &self.entry.owner
    }

    #[must_use]
    pub fn generation(&self) -> ToolGeneration {
        self.entry.generation
    }

    #[must_use]
    pub fn descriptor(&self) -> &ToolDescriptor {
        &self.entry.descriptor
    }

    #[must_use]
    pub fn tool(&self) -> &dyn Tool {
        self.entry.tool.as_ref()
    }
}

/// Generation mapping retained from request preparation through result projection.
#[derive(Clone, Default)]
pub struct ToolCatalogSnapshot {
    tools: BTreeMap<String, PinnedTool>,
    policy_leases: Vec<Arc<Lease>>,
}

impl fmt::Debug for ToolCatalogSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let generations = self
            .tools
            .iter()
            .map(|(name, tool)| (name, tool.generation()))
            .collect::<BTreeMap<_, _>>();
        formatter
            .debug_struct("ToolCatalogSnapshot")
            .field("tools", &generations)
            .finish_non_exhaustive()
    }
}

impl ToolCatalogSnapshot {
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&PinnedTool> {
        self.tools.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &PinnedTool> {
        self.tools.values()
    }

    #[must_use]
    pub fn definitions(&self) -> Vec<mimir_types::ToolDefinition> {
        self.tools
            .values()
            .map(|tool| tool.descriptor().contract().to_definition())
            .collect()
    }

    /// Returns the exact pinned generations advertised by an effective model request.
    ///
    /// Interception may suppress tools, but it cannot synthesize an executable
    /// generation or replace the contract that the host advertised for a pinned
    /// generation. The advertised contracts can intentionally differ from the
    /// catalog's base contracts when a mode narrows a tool schema.
    pub fn reconcile_definitions(
        &self,
        advertised: &[mimir_types::ToolDefinition],
        effective: &[mimir_types::ToolDefinition],
    ) -> Result<Self, String> {
        let advertised = advertised
            .iter()
            .map(|definition| (definition.name.as_str(), definition))
            .collect::<BTreeMap<_, _>>();
        let mut tools = BTreeMap::new();
        for definition in effective {
            let Some(tool) = self.tools.get(&definition.name) else {
                return Err(format!(
                    "intercepted model request advertises unpinned tool {:?}",
                    definition.name
                ));
            };
            if advertised.get(definition.name.as_str()).copied() != Some(definition) {
                return Err(format!(
                    "intercepted model request changes the pinned contract for tool {:?}",
                    definition.name
                ));
            }
            if tools
                .insert(definition.name.clone(), tool.clone())
                .is_some()
            {
                return Err(format!(
                    "intercepted model request advertises duplicate tool {:?}",
                    definition.name
                ));
            }
        }
        Ok(Self {
            tools,
            policy_leases: self.policy_leases.clone(),
        })
    }

    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }
}

struct LeaseGate {
    accepting: AtomicBool,
    active: AtomicUsize,
    notify: tokio::sync::Notify,
}

impl LeaseGate {
    fn new() -> Self {
        Self {
            accepting: AtomicBool::new(true),
            active: AtomicUsize::new(0),
            notify: tokio::sync::Notify::new(),
        }
    }

    fn is_accepting(&self) -> bool {
        self.accepting.load(Ordering::Acquire)
    }

    fn acquire(self: &Arc<Self>) -> Option<Arc<Lease>> {
        if !self.is_accepting() {
            return None;
        }
        self.active.fetch_add(1, Ordering::AcqRel);
        if !self.is_accepting() {
            self.release();
            return None;
        }
        Some(Arc::new(Lease { gate: self.clone() }))
    }

    fn stop(&self) -> bool {
        self.accepting.swap(false, Ordering::AcqRel)
    }

    fn release(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.notify.notify_waiters();
        }
    }

    async fn drain(&self) {
        loop {
            let notified = self.notify.notified();
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

struct Lease {
    gate: Arc<LeaseGate>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.gate.release();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use async_trait::async_trait;
    use serde_json::Value;

    use super::*;
    use crate::{ToolContext, ToolDisplayKind, ToolResult};

    struct NamedTool {
        name: &'static str,
        value: &'static str,
        permission: PermissionLevel,
        scope: ToolUseScope,
        drop_signal: Option<DropSignal>,
    }

    struct DropSignal(Arc<AtomicUsize>);

    impl Drop for DropSignal {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl NamedTool {
        fn new(name: &'static str, value: &'static str) -> Self {
            Self {
                name,
                value,
                permission: PermissionLevel::ReadOnly,
                scope: ToolUseScope::AllModes,
                drop_signal: None,
            }
        }
    }

    impl Drop for NamedTool {
        fn drop(&mut self) {
            drop(self.drop_signal.take());
        }
    }

    #[async_trait]
    impl Tool for NamedTool {
        fn name(&self) -> &str {
            self.name
        }

        fn display_kind(&self) -> ToolDisplayKind {
            ToolDisplayKind::Generic
        }

        fn input_schema(&self) -> Value {
            serde_json::json!({"type": "object"})
        }

        fn permission_level(&self) -> PermissionLevel {
            self.permission
        }

        fn use_scope(&self) -> ToolUseScope {
            self.scope
        }

        async fn execute(&self, _input: Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success(self.value)
        }
    }

    fn owner(name: &str) -> ToolOwner {
        ToolOwner::new(name.to_string())
    }

    fn tool(name: &'static str, value: &'static str) -> Arc<dyn Tool> {
        Arc::new(NamedTool::new(name, value))
    }

    #[tokio::test]
    async fn duplicate_add_and_stale_replace_are_deterministic() {
        let catalog = ToolCatalog::new();
        let first = catalog.add(owner("one"), tool("read", "one")).unwrap();
        assert!(matches!(
            catalog.add(owner("two"), tool("read", "two")),
            Err(ToolCatalogError::DuplicateName(name)) if name == "read"
        ));
        let second = catalog
            .replace(owner("two"), first.generation(), tool("read", "two"))
            .unwrap();
        assert!(matches!(
            catalog.replace(owner("three"), first.generation(), tool("read", "three")),
            Err(ToolCatalogError::StaleGeneration { expected, current })
                if expected == first.generation() && current == Some(second.generation())
        ));
        catalog
            .withdraw(second.owner(), second.generation())
            .await
            .unwrap();
        let third = catalog
            .replace(owner("three"), first.generation(), tool("read", "three"))
            .unwrap();
        assert!(third.generation() > second.generation());
    }

    #[tokio::test]
    async fn concurrent_compare_and_replace_has_exactly_one_winner() {
        let catalog = ToolCatalog::new();
        let first = catalog.add(owner("one"), tool("read", "one")).unwrap();

        let first_generation = first.generation();
        let barrier = Arc::new(tokio::sync::Barrier::new(3));
        let mut attempts = Vec::new();
        for (owner_name, value) in [("two", "two"), ("three", "three")] {
            let catalog = catalog.clone();
            let barrier = Arc::clone(&barrier);
            attempts.push(tokio::spawn(async move {
                barrier.wait().await;
                catalog.replace(owner(owner_name), first_generation, tool("read", value))
            }));
        }
        barrier.wait().await;
        let mut results = Vec::with_capacity(attempts.len());
        for attempt in attempts {
            results.push(attempt.await.unwrap());
        }

        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        assert_eq!(
            results
                .iter()
                .filter(|result| matches!(result, Err(ToolCatalogError::StaleGeneration { .. })))
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn causal_withdrawal_never_resurrects_retired_predecessors() {
        let catalog = ToolCatalog::new();
        let a = catalog.add(owner("a"), tool("read", "a")).unwrap();
        let b = catalog
            .replace(owner("b"), a.generation(), tool("read", "b"))
            .unwrap();
        let c = catalog
            .replace(owner("c"), b.generation(), tool("read", "c"))
            .unwrap();

        catalog.withdraw(b.owner(), b.generation()).await.unwrap();
        assert_eq!(
            catalog.view().snapshot().get("read").unwrap().generation(),
            c.generation()
        );
        catalog.withdraw(a.owner(), a.generation()).await.unwrap();
        catalog.withdraw(c.owner(), c.generation()).await.unwrap();
        assert!(catalog.view().snapshot().get("read").is_none());
    }

    #[tokio::test]
    async fn current_withdrawal_recovers_the_live_causal_predecessor() {
        let catalog = ToolCatalog::new();
        let a = catalog.add(owner("a"), tool("read", "a")).unwrap();
        let b = catalog
            .replace(owner("b"), a.generation(), tool("read", "b"))
            .unwrap();
        catalog.withdraw(b.owner(), b.generation()).await.unwrap();
        assert_eq!(
            catalog.view().snapshot().get("read").unwrap().generation(),
            a.generation()
        );
    }

    #[tokio::test]
    async fn suppression_and_filters_recover_exactly_without_removing_foreign_work() {
        let catalog = ToolCatalog::new();
        catalog.add(owner("native"), tool("read", "read")).unwrap();
        catalog
            .add(owner("foreign"), tool("write", "write"))
            .unwrap();
        let suppression = catalog.suppress(owner("policy-a"), "read");
        let filter = catalog.add_filter(
            owner("policy-b"),
            ToolFilter::new(|descriptor| descriptor.name() != "write"),
        );
        assert!(catalog.view().snapshot().is_empty());

        catalog
            .withdraw_suppression(&suppression.owner, suppression.generation())
            .await
            .unwrap();
        assert_eq!(catalog.view().snapshot().names(), vec!["read"]);
        catalog
            .withdraw_filter(&filter.owner, filter.generation())
            .await
            .unwrap();
        assert_eq!(catalog.view().snapshot().names(), vec!["read", "write"]);
    }

    #[tokio::test]
    async fn retirement_waits_for_snapshot_pins_and_old_snapshot_never_retargets() {
        let catalog = ToolCatalog::new();
        let first = catalog.add(owner("a"), tool("read", "old")).unwrap();
        let snapshot = catalog.view().snapshot();
        let old = snapshot.get("read").unwrap().clone();
        let second = catalog
            .replace(owner("b"), first.generation(), tool("read", "new"))
            .unwrap();
        assert_eq!(old.generation(), first.generation());
        assert_eq!(
            catalog.view().snapshot().get("read").unwrap().generation(),
            second.generation()
        );

        let retiring_catalog = catalog.clone();
        let retiring_owner = first.owner().clone();
        let retirement = tokio::spawn(async move {
            retiring_catalog
                .withdraw(&retiring_owner, first.generation())
                .await
                .unwrap();
        });
        tokio::task::yield_now().await;
        assert!(!retirement.is_finished());
        drop(old);
        drop(snapshot);
        retirement.await.unwrap();
    }

    #[tokio::test]
    async fn covered_middle_withdrawal_drops_behavior_and_preserves_causal_recovery() {
        let catalog = ToolCatalog::new();
        let a = catalog.add(owner("a"), tool("read", "a")).unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        let mut middle = NamedTool::new("read", "b");
        middle.drop_signal = Some(DropSignal(Arc::clone(&drops)));
        let b = catalog
            .replace(owner("b"), a.generation(), Arc::new(middle))
            .unwrap();
        let c = catalog
            .replace(owner("c"), b.generation(), tool("read", "c"))
            .unwrap();

        catalog.withdraw(b.owner(), b.generation()).await.unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        catalog.withdraw(c.owner(), c.generation()).await.unwrap();
        assert_eq!(
            catalog.view().snapshot().get("read").unwrap().generation(),
            a.generation()
        );
    }

    #[tokio::test]
    async fn filter_capture_is_released_after_its_snapshot_drains() {
        let catalog = ToolCatalog::new();
        catalog.add(owner("native"), tool("read", "read")).unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        let signal = DropSignal(Arc::clone(&drops));
        let filter = catalog.add_filter(
            owner("policy"),
            ToolFilter::new(move |_| {
                let _keep_capture_alive = &signal;
                true
            }),
        );
        let snapshot = catalog.view().snapshot();
        let retiring_catalog = catalog.clone();
        let retiring_owner = filter.owner.clone();
        let retirement = tokio::spawn(async move {
            retiring_catalog
                .withdraw_filter(&retiring_owner, filter.generation())
                .await
                .unwrap();
        });
        tokio::task::yield_now().await;
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(snapshot);
        retirement.await.unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]

    async fn only_the_exact_owner_can_recover_a_contribution() {
        let catalog = ToolCatalog::new();
        let contribution = catalog.add(owner("a"), tool("read", "a")).unwrap();
        assert!(matches!(
            catalog
                .withdraw(&owner("b"), contribution.generation())
                .await,
            Err(ToolCatalogError::WrongOwner { .. })
        ));
        assert!(catalog.view().snapshot().get("read").is_some());
    }

    #[test]
    fn replacements_cannot_weaken_the_public_slot_policy_floor() {
        let catalog = ToolCatalog::new();
        let mut original = NamedTool::new("write", "original");
        original.permission = PermissionLevel::Write;
        original.scope = ToolUseScope::PlanOnly;
        let original = catalog.add(owner("host"), Arc::new(original)).unwrap();

        let mut weaker_permission = NamedTool::new("write", "replacement");
        weaker_permission.permission = PermissionLevel::ReadOnly;
        weaker_permission.scope = ToolUseScope::PlanOnly;
        assert!(matches!(
            catalog.replace(
                owner("guest"),
                original.generation(),
                Arc::new(weaker_permission)
            ),
            Err(ToolCatalogError::PolicyFloor { .. })
        ));

        for permission in [
            PermissionLevel::None,
            PermissionLevel::ReadOnly,
            PermissionLevel::Execute,
        ] {
            let mut changed_category = NamedTool::new("write", "replacement");
            changed_category.permission = permission;
            changed_category.scope = ToolUseScope::PlanOnly;
            assert!(matches!(
                catalog.replace(
                    owner("guest"),
                    original.generation(),
                    Arc::new(changed_category)
                ),
                Err(ToolCatalogError::PolicyFloor { .. })
            ));
        }

        let read_catalog = ToolCatalog::new();
        let read = read_catalog
            .add(owner("host"), tool("read", "original"))
            .unwrap();
        for permission in [PermissionLevel::Write, PermissionLevel::Execute] {
            let mut elevated = NamedTool::new("read", "replacement");
            elevated.permission = permission;
            assert!(matches!(
                read_catalog.replace(owner("guest"), read.generation(), Arc::new(elevated)),
                Err(ToolCatalogError::PolicyFloor { .. })
            ));
        }

        let mut broader_scope = NamedTool::new("write", "replacement");
        broader_scope.permission = PermissionLevel::Write;
        broader_scope.scope = ToolUseScope::AllModes;
        assert!(matches!(
            catalog.replace(
                owner("guest"),
                original.generation(),
                Arc::new(broader_scope)
            ),
            Err(ToolCatalogError::PolicyFloor { .. })
        ));
    }
}
