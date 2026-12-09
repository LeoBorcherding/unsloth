//! Session-owned descriptor and generation-pinned Human Command authority.

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use parking_lot::Mutex;

use super::TuiCommand;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct CommandOwner {
    identity: Arc<str>,
    namespace: Option<Arc<str>>,
}

impl CommandOwner {
    pub(crate) fn native(identity: impl Into<Arc<str>>) -> Self {
        Self {
            identity: identity.into(),
            namespace: None,
        }
    }

    pub(crate) fn guest(plugin_id: impl Into<Arc<str>>, activation: &str) -> Self {
        let plugin_id = plugin_id.into();
        Self {
            identity: format!("{plugin_id}:{activation}").into(),
            namespace: Some(plugin_id),
        }
    }

    fn effective_name(&self, local_name: &str) -> String {
        self.namespace.as_ref().map_or_else(
            || local_name.to_string(),
            |namespace| format!("{namespace}:{local_name}"),
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CommandArgument {
    None,
    Optional {
        hint: String,
        handoff_to_prompt: bool,
    },
}

impl CommandArgument {
    pub(crate) fn optional(hint: impl Into<String>) -> Self {
        Self::Optional {
            hint: hint.into(),
            handoff_to_prompt: false,
        }
    }

    pub(crate) fn prompt(hint: impl Into<String>) -> Self {
        Self::Optional {
            hint: hint.into(),
            handoff_to_prompt: true,
        }
    }
}

/// Host-resolved activity policy, independent of command identity and delivery.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CommandAvailability {
    IdleOnly,
    Any,
}

impl CommandAvailability {
    fn allows(self, busy: bool) -> bool {
        !busy || self == Self::Any
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CommandDescriptor {
    pub(crate) name: String,
    pub(crate) description: String,
    pub(crate) aliases: Vec<String>,
    pub(crate) argument: CommandArgument,
    pub(crate) order: i32,
    pub(crate) availability: CommandAvailability,
    // Native lifecycle actions may remain invocable without being suggested.
    suggest_while_busy: bool,
    /// Only the native terminal UI can carry out this command.
    pub(crate) terminal_only: bool,
}

impl CommandDescriptor {
    pub(crate) fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        argument: CommandArgument,
        order: i32,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            aliases: Vec::new(),
            argument,
            order,
            availability: CommandAvailability::IdleOnly,
            suggest_while_busy: true,
            terminal_only: false,
        }
    }

    pub(crate) fn terminal_only(mut self) -> Self {
        self.terminal_only = true;
        self
    }

    pub(crate) fn availability(mut self, availability: CommandAvailability) -> Self {
        self.availability = availability;
        self
    }

    pub(crate) fn explicit_while_busy(mut self) -> Self {
        self.availability = CommandAvailability::Any;
        self.suggest_while_busy = false;
        self
    }

    pub(crate) fn aliases(mut self, aliases: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.aliases = aliases.into_iter().map(Into::into).collect();
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum CommandOutcome {
    Native(TuiCommand),
    Display(String),
    Handled,
    Submit {
        input: Box<mimir_agent::RunInput>,
        delivery: crate::runtime::controller::InputDelivery,
    },
}

type CommandFuture = Pin<Box<dyn Future<Output = Result<CommandOutcome, String>> + Send + 'static>>;
type CommandCallback = Arc<
    dyn Fn(CommandGeneration, String, mimir_plugin::HumanCommandInvocation) -> CommandFuture
        + Send
        + Sync
        + 'static,
>;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct CommandGeneration(u64);

impl CommandGeneration {
    pub(crate) const fn get(self) -> u64 {
        self.0
    }

    pub(crate) const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CommandContribution {
    generation: CommandGeneration,
}

impl CommandContribution {
    pub(crate) const fn generation(&self) -> CommandGeneration {
        self.generation
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CommandRegistryError {
    InvalidDescriptor(String),
    Collision(String),
    Ambiguous {
        name: String,
        candidates: Vec<String>,
    },
    UnknownGeneration(CommandGeneration),
    WrongOwner(CommandGeneration),
    Retired(CommandGeneration),
}

impl fmt::Display for CommandRegistryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDescriptor(message) => {
                write!(formatter, "invalid command descriptor: {message}")
            }
            Self::Collision(name) => write!(formatter, "live command name `{name}` already exists"),
            Self::Ambiguous { name, candidates } => write!(
                formatter,
                "Command /{name} is ambiguous. Use {}.",
                candidates.join(" or ")
            ),
            Self::UnknownGeneration(generation) => {
                write!(formatter, "unknown command generation {}", generation.get())
            }
            Self::WrongOwner(generation) => write!(
                formatter,
                "command generation {} belongs to another owner",
                generation.get()
            ),
            Self::Retired(generation) => {
                write!(
                    formatter,
                    "command generation {} has retired",
                    generation.get()
                )
            }
        }
    }
}

impl std::error::Error for CommandRegistryError {}

#[derive(Clone)]

struct CommandEntry {
    scope: Option<u64>,
    owner: CommandOwner,
    generation: CommandGeneration,
    descriptor: CommandDescriptor,
    effective_aliases: Vec<String>,
    callback: CommandCallback,
    gate: Arc<UseGate>,

    activation_gate: Option<mimir_runtime::UseGate>,
    publication: Option<Arc<AtomicBool>>,

    predecessor: Option<CommandGeneration>,
}

impl CommandEntry {
    fn suggested_in_tui(&self, busy: bool) -> bool {
        self.descriptor.availability.allows(busy) && (!busy || self.descriptor.suggest_while_busy)
    }

    fn is_accepting(&self) -> bool {
        self.gate.is_accepting()
            && self
                .activation_gate
                .as_ref()
                .is_none_or(mimir_runtime::UseGate::is_accepting)
            && self
                .publication
                .as_ref()
                .is_none_or(|gate| gate.load(Ordering::Acquire))
    }

    fn acquire(&self) -> Option<(Arc<UseLease>, Option<Arc<mimir_runtime::UseLease>>)> {
        let lease = self.gate.acquire()?;
        let activation_lease = match &self.activation_gate {
            Some(gate) => Some(Arc::new(gate.acquire().ok()?)),
            None => None,
        };
        Some((lease, activation_lease))
    }
}

#[derive(Default)]
struct RegistryState {
    names: BTreeMap<(Option<u64>, String), CommandGeneration>,
    entries: HashMap<CommandGeneration, Arc<CommandEntry>>,
}

struct RegistryInner {
    next_generation: AtomicU64,
    state: Mutex<RegistryState>,
}

#[derive(Clone)]
pub(crate) struct HumanCommandRegistry {
    inner: Arc<RegistryInner>,
    session: Option<Arc<SessionCommands>>,
}

struct SessionCommands {
    scope: u64,
    id: Arc<str>,
    registry: std::sync::Weak<RegistryInner>,
}

impl Drop for SessionCommands {
    fn drop(&mut self) {
        let Some(registry) = self.registry.upgrade() else {
            return;
        };
        let mut state = registry.state.lock();
        state
            .names
            .retain(|(scope, _), _| *scope != Some(self.scope));
        state.entries.retain(|_, entry| {
            if entry.scope == Some(self.scope) {
                entry.gate.stop();
                false
            } else {
                true
            }
        });
    }
}

impl Default for HumanCommandRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for HumanCommandRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.inner.state.lock();
        formatter
            .debug_struct("HumanCommandRegistry")
            .field("commands", &state.entries.len())
            .field(
                "session",
                &self.session.as_ref().map(|session| session.id.as_ref()),
            )
            .finish()
    }
}

impl HumanCommandRegistry {
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(RegistryInner {
                next_generation: AtomicU64::new(1),
                state: Mutex::new(RegistryState::default()),
            }),
            session: None,
        }
    }

    /// A session contributes locally and sees the process's runtime commands.
    pub(crate) fn for_session(&self, id: impl Into<Arc<str>>) -> Self {
        let session = Arc::new(SessionCommands {
            scope: self.inner.next_generation.fetch_add(1, Ordering::Relaxed),
            id: id.into(),
            registry: Arc::downgrade(&self.inner),
        });
        Self {
            inner: self.inner.clone(),
            session: Some(session),
        }
    }

    fn scope(&self) -> Option<u64> {
        self.session.as_ref().map(|session| session.scope)
    }

    pub(crate) fn add<F, Fut>(
        &self,
        owner: CommandOwner,
        descriptor: CommandDescriptor,
        callback: F,
    ) -> Result<CommandContribution, CommandRegistryError>
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<CommandOutcome, String>> + Send + 'static,
    {
        self.register(
            owner,
            descriptor,
            None,
            move |_, tail, _| callback(tail),
            None,
            None,
        )
    }

    pub(crate) fn register_guest<F, Fut>(
        &self,
        owner: CommandOwner,
        descriptor: CommandDescriptor,
        expected: Option<CommandGeneration>,
        callback: F,
        activation_gate: mimir_runtime::UseGate,
        publication: Arc<AtomicBool>,
    ) -> Result<CommandContribution, CommandRegistryError>
    where
        F: Fn(CommandGeneration, String, mimir_plugin::HumanCommandInvocation) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<CommandOutcome, String>> + Send + 'static,
    {
        self.register(
            owner,
            descriptor,
            expected,
            callback,
            Some(activation_gate),
            Some(publication),
        )
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "the admission boundary accepts owned service and publication snapshots that are cloned into independently retained registrations"
    )]
    fn register<F, Fut>(
        &self,
        owner: CommandOwner,
        mut descriptor: CommandDescriptor,
        expected: Option<CommandGeneration>,
        callback: F,
        activation_gate: Option<mimir_runtime::UseGate>,
        publication: Option<Arc<AtomicBool>>,
    ) -> Result<CommandContribution, CommandRegistryError>
    where
        F: Fn(CommandGeneration, String, mimir_plugin::HumanCommandInvocation) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<CommandOutcome, String>> + Send + 'static,
    {
        validate_descriptor(&descriptor)?;
        descriptor.name = owner.effective_name(&descriptor.name);
        let effective_aliases = descriptor
            .aliases
            .iter()
            .map(|alias| owner.effective_name(alias))
            .collect::<Vec<_>>();
        descriptor.aliases.clone_from(&effective_aliases);

        let mut state = self.inner.state.lock();
        if let Some(expected) = expected {
            let entry = state
                .entries
                .get(&expected)
                .ok_or(CommandRegistryError::UnknownGeneration(expected))?;
            if entry.owner != owner || entry.scope != self.scope() {
                return Err(CommandRegistryError::WrongOwner(expected));
            }

            if entry.descriptor.name != descriptor.name
                || entry.effective_aliases != effective_aliases
            {
                return Err(CommandRegistryError::InvalidDescriptor(
                    "replacement must preserve the effective name and aliases".to_string(),
                ));
            }
            if !entry.gate.is_accepting()
                || state
                    .names
                    .get(&(entry.scope, entry.descriptor.name.clone()))
                    .copied()
                    != Some(expected)
            {
                return Err(CommandRegistryError::Retired(expected));
            }
        }
        for name in std::iter::once(&descriptor.name).chain(effective_aliases.iter()) {
            if state.names.iter().any(|((scope, registered), generation)| {
                registered == name
                    && (scope.is_none() || self.scope().is_none() || *scope == self.scope())
                    && Some(*generation) != expected
            }) {
                return Err(CommandRegistryError::Collision(name.clone()));
            }
        }

        if let Some(expected) = expected {
            state.names.retain(|_, generation| *generation != expected);
        }
        let generation =
            CommandGeneration(self.inner.next_generation.fetch_add(1, Ordering::Relaxed));
        let entry = Arc::new(CommandEntry {
            scope: self.scope(),
            owner: owner.clone(),
            generation,
            descriptor,
            effective_aliases,
            callback: Arc::new(move |generation, tail, invocation| {
                Box::pin(callback(generation, tail, invocation))
            }),
            gate: Arc::new(UseGate::new()),
            activation_gate,
            publication,

            predecessor: expected,
        });
        state
            .names
            .insert((entry.scope, entry.descriptor.name.clone()), generation);
        for alias in &entry.effective_aliases {
            state.names.insert((entry.scope, alias.clone()), generation);
        }
        state.entries.insert(generation, entry);
        drop(state);
        Ok(CommandContribution { generation })
    }

    pub(crate) fn snapshot(&self) -> CommandSnapshot {
        let state = self.inner.state.lock();
        let current = state
            .names
            .values()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        let entries = current
            .into_iter()
            .filter_map(|generation| state.entries.get(&generation).cloned())
            .filter(|entry| {
                entry.is_accepting() && (entry.scope.is_none() || entry.scope == self.scope())
            })
            .collect::<Vec<_>>();
        CommandSnapshot::new(
            entries,
            self.session.as_ref().map(|session| session.id.clone()),
        )
    }

    pub(crate) fn withdraw(
        &self,
        owner: &CommandOwner,
        generation: CommandGeneration,
    ) -> impl Future<Output = Result<(), CommandRegistryError>> + Send + use<> {
        let retired = self.retire_generation(owner, generation);
        async move {
            retired?.gate.drain().await;
            Ok(())
        }
    }

    fn retire_generation(
        &self,
        owner: &CommandOwner,
        generation: CommandGeneration,
    ) -> Result<Arc<CommandEntry>, CommandRegistryError> {
        let entry = {
            let mut state = self.inner.state.lock();
            let entry = state
                .entries
                .get(&generation)
                .cloned()
                .ok_or(CommandRegistryError::UnknownGeneration(generation))?;
            if &entry.owner != owner || entry.scope != self.scope() {
                return Err(CommandRegistryError::WrongOwner(generation));
            }
            if !entry.gate.stop() {
                return Err(CommandRegistryError::Retired(generation));
            }
            let was_current = state.names.values().any(|current| *current == generation);
            state.names.retain(|_, current| *current != generation);
            if was_current {
                let mut predecessor = entry.predecessor;
                while let Some(candidate) = predecessor {
                    let Some(previous) = state.entries.get(&candidate).cloned() else {
                        break;
                    };
                    if previous.is_accepting() {
                        state.names.insert(
                            (previous.scope, previous.descriptor.name.clone()),
                            previous.generation,
                        );
                        for alias in &previous.effective_aliases {
                            state
                                .names
                                .insert((previous.scope, alias.clone()), previous.generation);
                        }
                        break;
                    }
                    predecessor = previous.predecessor;
                }
            }
            for descendant in state.entries.values_mut() {
                if descendant.predecessor == Some(generation) {
                    Arc::make_mut(descendant).predecessor = entry.predecessor;
                }
            }

            state.entries.remove(&generation);

            entry
        };
        Ok(entry)
    }
}

fn validate_descriptor(descriptor: &CommandDescriptor) -> Result<(), CommandRegistryError> {
    if descriptor.description.trim().is_empty() {
        return Err(CommandRegistryError::InvalidDescriptor(
            "description cannot be empty".to_string(),
        ));
    }
    let mut names = std::collections::BTreeSet::new();
    for name in std::iter::once(&descriptor.name).chain(descriptor.aliases.iter()) {
        if !valid_local_name(name) {
            return Err(CommandRegistryError::InvalidDescriptor(format!(
                "name {name:?} must be lowercase ASCII letters, digits, or hyphens"
            )));
        }
        if !names.insert(name) {
            return Err(CommandRegistryError::InvalidDescriptor(format!(
                "duplicate name {name:?}"
            )));
        }
    }
    Ok(())
}

fn valid_local_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

#[derive(Clone)]
pub(crate) struct CommandSnapshot {
    session_id: Option<Arc<str>>,
    entries: Vec<(Arc<CommandEntry>, CommandDescriptor)>,
    names: BTreeMap<String, Vec<Arc<CommandEntry>>>,
}

impl fmt::Debug for CommandSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CommandSnapshot")
            .field("commands", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl CommandSnapshot {
    fn new(entries: Vec<Arc<CommandEntry>>, session_id: Option<Arc<str>>) -> Self {
        let mut names = BTreeMap::<String, Vec<Arc<CommandEntry>>>::new();
        for entry in &entries {
            for name in std::iter::once(&entry.descriptor.name).chain(&entry.effective_aliases) {
                names
                    .entry(name.clone())
                    .or_default()
                    .push(Arc::clone(entry));
                if let Some((_, local_name)) = name.split_once(':') {
                    names
                        .entry(local_name.to_string())
                        .or_default()
                        .push(Arc::clone(entry));
                }
            }
        }
        // Native names and aliases retain priority over plugin short names.
        for candidates in names.values_mut() {
            if candidates
                .iter()
                .any(|entry| entry.owner.namespace.is_none())
            {
                candidates.retain(|entry| entry.owner.namespace.is_none());
            }
        }
        let mut entries = entries
            .into_iter()
            .map(|entry| {
                let display_name = |name: &str| {
                    let local_name = name.split_once(':').map_or(name, |(_, local)| local);
                    match names.get(local_name).map(Vec::as_slice) {
                        Some([candidate]) if candidate.generation == entry.generation => {
                            local_name.to_string()
                        }
                        _ => name.to_string(),
                    }
                };
                let mut descriptor = entry.descriptor.clone();
                descriptor.name = display_name(&descriptor.name);
                descriptor.aliases = descriptor
                    .aliases
                    .iter()
                    .map(|name| display_name(name))
                    .collect();
                (entry, descriptor)
            })
            .collect::<Vec<_>>();
        entries.sort_by(|(left_entry, left), (right_entry, right)| {
            left.order
                .cmp(&right.order)
                .then_with(|| left.name.cmp(&right.name))
                .then_with(|| left_entry.generation.0.cmp(&right_entry.generation.0))
        });
        Self {
            session_id,
            entries,
            names,
        }
    }

    /// Resolve an exact, unambiguous command with no argument text yet.
    /// Use the invocation name index so aliases, namespaces and native priority agree.
    pub(crate) fn argument_hint(&self, text: &str) -> Option<&str> {
        if text.contains(['\n', '\r', '\t']) {
            return None;
        }
        let name = text.strip_prefix('/')?.trim_end_matches(' ');
        let [entry] = self.names.get(name)?.as_slice() else {
            return None;
        };
        match &entry.descriptor.argument {
            CommandArgument::Optional { hint, .. } if !hint.trim().is_empty() => Some(hint),
            _ => None,
        }
    }

    pub(crate) fn descriptors(&self) -> impl Iterator<Item = &CommandDescriptor> {
        self.entries.iter().map(|(_, descriptor)| descriptor)
    }

    pub(crate) fn tui_menu_commands(
        &self,
        busy: bool,
    ) -> impl Iterator<Item = (CommandGeneration, &CommandDescriptor)> {
        self.entries
            .iter()
            .filter(move |(entry, _)| entry.suggested_in_tui(busy))
            .map(|(entry, descriptor)| (entry.generation, descriptor))
    }

    pub(crate) fn accept(
        &self,
        text: &str,
    ) -> Option<Result<AcceptedCommand, CommandRegistryError>> {
        let text = text.trim();
        let command = text.strip_prefix('/')?;
        let (name, tail) = command
            .split_once(char::is_whitespace)
            .map_or((command, ""), |(name, tail)| (name, tail.trim()));
        let candidates = self.names.get(name)?;
        let [entry] = candidates.as_slice() else {
            let mut candidates = candidates
                .iter()
                .map(|entry| format!("/{}", entry.descriptor.name))
                .collect::<Vec<_>>();
            candidates.sort();
            return Some(Err(CommandRegistryError::Ambiguous {
                name: name.to_string(),
                candidates,
            }));
        };
        let Some((lease, activation_lease)) = entry.acquire() else {
            return Some(Err(CommandRegistryError::Retired(entry.generation)));
        };
        Some(Ok(AcceptedCommand {
            entry: Arc::clone(entry),
            session_id: self.session_id.clone(),
            invocation_id: format!("command-{}", mimir_memory::new_session_id()).into(),
            name: name.to_string(),
            tail: tail.to_string(),
            _lease: lease,

            _activation_lease: activation_lease,
        }))
    }

    pub(crate) fn accept_generation(
        &self,
        generation: CommandGeneration,
        tail: impl Into<String>,
    ) -> Result<AcceptedCommand, CommandRegistryError> {
        let (entry, descriptor) = self
            .entries
            .iter()
            .find(|(entry, _)| entry.generation == generation)
            .ok_or(CommandRegistryError::UnknownGeneration(generation))?;
        let (lease, activation_lease) = entry
            .acquire()
            .ok_or(CommandRegistryError::Retired(generation))?;
        Ok(AcceptedCommand {
            entry: Arc::clone(entry),
            session_id: self.session_id.clone(),
            invocation_id: format!("command-{}", mimir_memory::new_session_id()).into(),
            name: descriptor.name.clone(),
            tail: tail.into(),
            _lease: lease,

            _activation_lease: activation_lease,
        })
    }
}

#[derive(Clone)]
pub(crate) struct AcceptedCommand {
    session_id: Option<Arc<str>>,
    invocation_id: Arc<str>,
    entry: Arc<CommandEntry>,
    name: String,
    tail: String,
    _lease: Arc<UseLease>,

    _activation_lease: Option<Arc<mimir_runtime::UseLease>>,
}

impl AcceptedCommand {
    pub(crate) fn is_available(&self, busy: bool) -> bool {
        self.entry.descriptor.availability.allows(busy)
    }

    pub(crate) fn invocation_id(&self) -> &str {
        &self.invocation_id
    }

    pub(crate) fn is_native(&self) -> bool {
        self.entry.owner.namespace.is_none()
    }

    pub(crate) fn accepts_arguments(&self) -> bool {
        !matches!(self.entry.descriptor.argument, CommandArgument::None)
    }

    pub(crate) fn is_terminal_only(&self) -> bool {
        self.entry.descriptor.terminal_only
    }

    /// Only non-submitting native goal actions bypass model admission.
    pub(crate) fn is_goal_control(&self) -> bool {
        self.is_native()
            && self.name == "goal"
            && matches!(
                super::core::parse_goal_command(&self.tail),
                Ok(super::GoalCommand::Show
                    | super::GoalCommand::Pause
                    | super::GoalCommand::Clear
                    | super::GoalCommand::Edit { .. }
                    | super::GoalCommand::EditTerms { .. })
            )
    }

    pub(crate) fn is_host_control(&self) -> bool {
        self.is_native() && self.name == "plugins"
    }

    pub(crate) async fn dispatch(self) -> Result<CommandOutcome, String> {
        self.dispatch_with_deadline(None).await
    }

    pub(crate) async fn dispatch_with_deadline(
        self,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<CommandOutcome, String> {
        if matches!(self.entry.descriptor.argument, CommandArgument::None) && !self.tail.is_empty()
        {
            return Err(format!(
                "Usage: /{} (this command takes no arguments)",
                self.name
            ));
        }
        (self.entry.callback)(
            self.entry.generation,
            self.tail,
            mimir_plugin::HumanCommandInvocation {
                id: self.invocation_id,
                session_id: self.session_id,
                deadline,
            },
        )
        .await
    }
}

impl fmt::Debug for AcceptedCommand {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AcceptedCommand")
            .field("name", &self.entry.descriptor.name)
            .field("generation", &self.entry.generation)
            .field("tail", &self.tail)
            .finish_non_exhaustive()
    }
}

impl PartialEq for AcceptedCommand {
    fn eq(&self, other: &Self) -> bool {
        self.entry.generation == other.entry.generation && self.tail == other.tail
    }
}

impl Eq for AcceptedCommand {}

struct UseGate {
    accepting: AtomicBool,
    active: AtomicUsize,
    changed: tokio::sync::Notify,
}

impl UseGate {
    fn new() -> Self {
        Self {
            accepting: AtomicBool::new(true),
            active: AtomicUsize::new(0),
            changed: tokio::sync::Notify::new(),
        }
    }

    fn acquire(self: &Arc<Self>) -> Option<Arc<UseLease>> {
        if !self.accepting.load(Ordering::Acquire) {
            return None;
        }
        self.active.fetch_add(1, Ordering::AcqRel);
        if self.accepting.load(Ordering::Acquire) {
            Some(Arc::new(UseLease(Arc::clone(self))))
        } else {
            if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
                self.changed.notify_waiters();
            }
            None
        }
    }

    fn is_accepting(&self) -> bool {
        self.accepting.load(Ordering::Acquire)
    }

    fn stop(&self) -> bool {
        self.accepting.swap(false, Ordering::AcqRel)
    }

    async fn drain(&self) {
        loop {
            let changed = self.changed.notified();
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            changed.await;
        }
    }
}

struct UseLease(Arc<UseGate>);

impl Drop for UseLease {
    fn drop(&mut self) {
        if self.0.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.changed.notify_waiters();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    fn descriptor(name: &str) -> CommandDescriptor {
        CommandDescriptor::new(name, "Test command", CommandArgument::None, 0)
    }

    #[test]
    fn argument_hints_follow_invocation_resolution() {
        let registry = HumanCommandRegistry::new();
        for (owner, name, hint) in [
            (CommandOwner::native("native"), "effort", "level"),
            (CommandOwner::guest("example.one", "a"), "ask", "question"),
            (CommandOwner::guest("example.two", "a"), "ask", "topic"),
            (
                CommandOwner::guest("example.one", "a"),
                "effort",
                "plugin-level",
            ),
        ] {
            registry
                .add(
                    owner,
                    CommandDescriptor::new(name, "Test", CommandArgument::optional(hint), 0)
                        .aliases([format!("{name}-alias")]),
                    |_| async { Ok(CommandOutcome::Handled) },
                )
                .unwrap();
        }
        let snapshot = registry.snapshot();
        for (text, expected) in [
            ("/effort", Some("level")),
            ("/effort   ", Some("level")),
            ("/effort-alias", Some("level")),
            ("/example.one:effort", Some("plugin-level")),
            ("/example.one:ask", Some("question")),
            ("/example.two:ask-alias", Some("topic")),
            ("/ask", None),
            ("/ask-alias", None),
            ("/eff", None),
            ("/EFFORT", None),
            ("/effort high", None),
            ("/effort\n", None),
            ("hello /effort", None),
        ] {
            assert_eq!(snapshot.argument_hint(text), expected, "{text:?}");
        }
    }

    #[tokio::test]
    async fn session_views_isolate_commands_and_pin_runtime_invocation_identity() {
        let runtime = HumanCommandRegistry::new();
        runtime
            .register(
                CommandOwner::guest("example.remote", "activation"),
                descriptor("remote"),
                None,
                |_, _, invocation| async move {
                    Ok(CommandOutcome::Display(
                        invocation.session_id.expect("invoking session").to_string(),
                    ))
                },
                None,
                None,
            )
            .unwrap();
        let first = runtime.for_session("first");
        let second = runtime.for_session("second");
        for view in [&first, &second] {
            view.add(
                CommandOwner::native("native"),
                descriptor("new"),
                |_| async { Ok(CommandOutcome::Display("new".into())) },
            )
            .unwrap();
        }
        first
            .add(
                CommandOwner::guest("example.local", "activation"),
                descriptor("local"),
                |_| async { Ok(CommandOutcome::Display("local".into())) },
            )
            .unwrap();
        assert!(first.snapshot().accept("/local").is_some());
        assert!(second.snapshot().accept("/local").is_none());
        assert!(runtime.snapshot().accept("/new").is_none());
        let first_snapshot = first.snapshot();
        let accepted = first_snapshot.accept("/remote").unwrap().unwrap();
        assert_eq!(accepted.invocation_id(), accepted.clone().invocation_id());
        assert_ne!(
            accepted.invocation_id(),
            first_snapshot
                .accept("/remote")
                .unwrap()
                .unwrap()
                .invocation_id(),
            "separate acceptances of the same registration need separate event ownership"
        );
        assert_eq!(
            second
                .snapshot()
                .accept("/remote")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("second".into())
        );
        assert_eq!(
            accepted.dispatch().await.unwrap(),
            CommandOutcome::Display("first".into())
        );
        let first_generation = first_snapshot
            .tui_menu_commands(false)
            .find(|(_, command)| command.name == "new")
            .unwrap()
            .0;
        let second_generation = second
            .snapshot()
            .tui_menu_commands(false)
            .find(|(_, command)| command.name == "new")
            .unwrap()
            .0;
        assert_ne!(first_generation, second_generation);
        drop(first);
        assert!(matches!(
            first_snapshot.accept("/local"),
            Some(Err(CommandRegistryError::Retired(_)))
        ));
        assert!(second.snapshot().accept("/new").unwrap().is_ok());
        drop(second);
        assert_eq!(
            runtime.inner.state.lock().entries.len(),
            1,
            "only the runtime command remains"
        );
    }

    #[tokio::test]
    async fn namespaces_guests_and_rejects_every_effective_name_collision() {
        let registry = HumanCommandRegistry::new();
        let native = CommandOwner::native("mimir.native");
        registry
            .add(
                native.clone(),
                descriptor("status").aliases(["show"]),
                |_| async { Ok(CommandOutcome::Display("native".to_string())) },
            )
            .unwrap();
        assert!(matches!(
            registry.add(native, descriptor("other").aliases(["show"]), |_| async {
                Ok(CommandOutcome::Display("other".to_string()))
            }),
            Err(CommandRegistryError::Collision(name)) if name == "show"
        ));

        for plugin in ["com.example.alpha", "com.example.beta"] {
            registry
                .add(
                    CommandOwner::guest(plugin, "activation-1"),
                    descriptor("status").aliases(["show"]),
                    |_| async { Ok(CommandOutcome::Display("guest".to_string())) },
                )
                .unwrap();
        }
        let names = registry
            .snapshot()
            .descriptors()
            .map(|descriptor| descriptor.name.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            [
                "com.example.alpha:status",
                "com.example.beta:status",
                "status"
            ]
        );
        for (input, expected) in [
            ("/status", "native"),
            ("/show", "native"),
            ("/com.example.alpha:status", "guest"),
            ("/com.example.beta:status", "guest"),
            ("/com.example.beta:show", "guest"),
        ] {
            assert_eq!(
                registry
                    .snapshot()
                    .accept(input)
                    .unwrap()
                    .unwrap()
                    .dispatch()
                    .await
                    .unwrap(),
                CommandOutcome::Display(expected.to_string())
            );
        }
    }

    #[tokio::test]
    async fn unique_plugin_commands_expose_short_names_and_aliases() {
        let registry = HumanCommandRegistry::new();
        let registration = registry
            .add(
                CommandOwner::guest("com.example.browser", "activation-1"),
                descriptor("remote").aliases(["connect"]),
                |_| async { Ok(CommandOutcome::Display("opened".to_string())) },
            )
            .unwrap();
        let snapshot = registry.snapshot();
        let descriptor = snapshot.descriptors().next().unwrap();
        assert_eq!(descriptor.name, "remote");
        assert_eq!(descriptor.aliases, ["connect"]);
        let selected = snapshot
            .accept_generation(registration.generation(), "")
            .unwrap();
        for input in [
            "/remote",
            "/connect",
            "/com.example.browser:remote",
            "/com.example.browser:connect",
        ] {
            let accepted = snapshot.accept(input).unwrap().unwrap();
            assert_eq!(accepted, selected);
            assert_eq!(
                accepted.dispatch().await.unwrap(),
                CommandOutcome::Display("opened".to_string())
            );
        }
        assert_eq!(
            snapshot
                .accept_generation(registration.generation(), "extra")
                .unwrap()
                .dispatch()
                .await
                .unwrap_err(),
            "Usage: /remote (this command takes no arguments)"
        );
    }

    #[tokio::test]
    async fn ambiguous_short_names_report_choices_and_preserve_accepted_ownership() {
        let registry = HumanCommandRegistry::new();
        registry
            .add(
                CommandOwner::guest("com.example.alpha", "activation-1"),
                descriptor("remote").aliases(["connect"]),
                |_| async { Ok(CommandOutcome::Display("alpha".to_string())) },
            )
            .unwrap();
        let accepted = registry.snapshot().accept("/remote").unwrap().unwrap();
        registry
            .add(
                CommandOwner::guest("com.example.beta", "activation-1"),
                descriptor("browser").aliases(["remote", "connect"]),
                |_| async { Ok(CommandOutcome::Display("beta".to_string())) },
            )
            .unwrap();
        let snapshot = registry.snapshot();
        for name in ["remote", "connect"] {
            assert_eq!(
                snapshot.accept(&format!("/{name}")).unwrap().unwrap_err(),
                CommandRegistryError::Ambiguous {
                    name: name.to_string(),
                    candidates: vec![
                        "/com.example.alpha:remote".to_string(),
                        "/com.example.beta:browser".to_string()
                    ],
                }
            );
        }
        assert_eq!(
            snapshot
                .descriptors()
                .map(|descriptor| descriptor.name.as_str())
                .collect::<Vec<_>>(),
            ["browser", "com.example.alpha:remote"]
        );
        assert_eq!(
            accepted.dispatch().await.unwrap(),
            CommandOutcome::Display("alpha".to_string())
        );
        assert_eq!(
            snapshot
                .accept("/browser")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("beta".to_string())
        );
    }

    #[tokio::test]
    async fn accepted_dispatch_stays_pinned_while_retirement_drains() {
        let registry = HumanCommandRegistry::new();
        let owner = CommandOwner::native("mimir.native");
        let calls = Arc::new(AtomicUsize::new(0));
        let captured = Arc::clone(&calls);
        let contribution = registry
            .add(owner.clone(), descriptor("pinned"), move |_| {
                let captured = Arc::clone(&captured);
                async move {
                    captured.fetch_add(1, Ordering::SeqCst);
                    Ok(CommandOutcome::Display("old".to_string()))
                }
            })
            .unwrap();
        let accepted = registry.snapshot().accept("/pinned").unwrap().unwrap();
        let retiring = registry.withdraw(&owner, contribution.generation());
        assert!(registry.snapshot().accept("/pinned").is_none());
        tokio::pin!(retiring);
        assert!(futures::poll!(&mut retiring).is_pending());
        assert_eq!(
            accepted.dispatch().await.unwrap(),
            CommandOutcome::Display("old".to_string())
        );
        retiring.await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn guest_activation_contributions_publish_atomically() {
        let registry = HumanCommandRegistry::new();
        let publication = Arc::new(AtomicBool::new(false));
        registry
            .register(
                CommandOwner::guest("com.example.staged", "activation-1"),
                descriptor("staged"),
                None,
                |_, _, _| async { Ok(CommandOutcome::Display("committed".to_string())) },
                None,
                Some(Arc::clone(&publication)),
            )
            .unwrap();

        assert!(
            registry
                .snapshot()
                .accept("/com.example.staged:staged")
                .is_none()
        );
        assert!(registry.snapshot().accept("/staged").is_none());
        publication.store(true, Ordering::Release);
        assert_eq!(
            registry
                .snapshot()
                .accept("/staged")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("committed".to_string())
        );
    }

    #[tokio::test]
    async fn replacement_switches_current_generation_and_preserves_accepted_dispatch() {
        let registry = HumanCommandRegistry::new();
        let owner = CommandOwner::guest("com.example.plugin", "activation-1");
        let first = registry
            .add(owner.clone(), descriptor("replace"), |_| async {
                Ok(CommandOutcome::Display("old".to_string()))
            })
            .unwrap();
        let accepted = registry.snapshot().accept("/replace").unwrap().unwrap();

        let replacement = registry
            .register(
                owner.clone(),
                descriptor("replace"),
                Some(first.generation()),
                |_, _, _| async { Ok(CommandOutcome::Display("new".to_string())) },
                None,
                None,
            )
            .unwrap();
        assert_eq!(
            registry
                .snapshot()
                .accept("/replace")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("new".to_string())
        );
        assert_eq!(
            accepted.dispatch().await.unwrap(),
            CommandOutcome::Display("old".to_string())
        );

        registry
            .withdraw(&owner, replacement.generation())
            .await
            .unwrap();
        assert_eq!(
            registry
                .snapshot()
                .accept("/replace")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("old".to_string())
        );
    }

    #[tokio::test]
    async fn recovery_removes_only_the_exact_owner_generation() {
        let registry = HumanCommandRegistry::new();
        let first_owner = CommandOwner::guest("com.example.first", "activation-1");
        let second_owner = CommandOwner::guest("com.example.second", "activation-1");
        let first = registry
            .add(first_owner.clone(), descriptor("run"), |_| async {
                Ok(CommandOutcome::Display("first".to_string()))
            })
            .unwrap();
        registry
            .add(second_owner, descriptor("run"), |_| async {
                Ok(CommandOutcome::Display("second".to_string()))
            })
            .unwrap();
        assert!(matches!(
            registry
                .withdraw(
                    &CommandOwner::guest("com.example.wrong", "activation-1"),
                    first.generation()
                )
                .await,
            Err(CommandRegistryError::WrongOwner(_))
        ));
        registry
            .withdraw(&first_owner, first.generation())
            .await
            .unwrap();
        let snapshot = registry.snapshot();
        assert!(snapshot.accept("/com.example.first:run").is_none());
        assert!(snapshot.accept("/com.example.second:run").is_some());
        assert_eq!(snapshot.descriptors().next().unwrap().name, "run");
        assert_eq!(
            snapshot
                .accept("/run")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("second".to_string())
        );
    }

    #[tokio::test]
    async fn covered_middle_withdrawal_preserves_the_live_predecessor() {
        let registry = HumanCommandRegistry::new();
        let owner = CommandOwner::native("mimir.native");
        let first = registry
            .add(owner.clone(), descriptor("layered"), |_| async {
                Ok(CommandOutcome::Display("first".to_string()))
            })
            .unwrap();
        let second = registry
            .register(
                owner.clone(),
                descriptor("layered"),
                Some(first.generation()),
                |_, _, _| async { Ok(CommandOutcome::Display("second".to_string())) },
                None,
                None,
            )
            .unwrap();
        let third = registry
            .register(
                owner.clone(),
                descriptor("layered"),
                Some(second.generation()),
                |_, _, _| async { Ok(CommandOutcome::Display("third".to_string())) },
                None,
                None,
            )
            .unwrap();

        registry
            .withdraw(&owner, second.generation())
            .await
            .unwrap();
        assert_eq!(
            registry
                .snapshot()
                .accept("/layered")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("third".to_string())
        );

        registry.withdraw(&owner, third.generation()).await.unwrap();
        assert_eq!(
            registry
                .snapshot()
                .accept("/layered")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("first".to_string())
        );
    }

    #[tokio::test]
    async fn snapshots_observe_add_replace_and_withdraw_commits() {
        let registry = HumanCommandRegistry::new();
        let owner = CommandOwner::native("mimir.native");

        let first = registry
            .add(owner.clone(), descriptor("live"), |_| async {
                Ok(CommandOutcome::Display("first".to_string()))
            })
            .unwrap();
        assert_eq!(
            registry
                .snapshot()
                .accept("/live")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("first".into())
        );

        let second = registry
            .register(
                owner.clone(),
                descriptor("live"),
                Some(first.generation()),
                |_, _, _| async { Ok(CommandOutcome::Display("second".to_string())) },
                None,
                None,
            )
            .unwrap();
        assert_eq!(
            registry
                .snapshot()
                .accept("/live")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("second".into())
        );

        registry
            .withdraw(&owner, second.generation())
            .await
            .unwrap();
        assert_eq!(
            registry
                .snapshot()
                .accept("/live")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            CommandOutcome::Display("first".into())
        );
        registry.withdraw(&owner, first.generation()).await.unwrap();
        assert!(registry.snapshot().accept("/live").is_none());
    }

    #[tokio::test]
    async fn callback_failure_is_typed_and_does_not_retire_the_generation() {
        let registry = HumanCommandRegistry::new();
        registry
            .add(
                CommandOwner::native("mimir.native"),
                descriptor("fail"),
                |_| async { Err("command failed".to_string()) },
            )
            .unwrap();
        for _ in 0..2 {
            let error = registry
                .snapshot()
                .accept("/fail")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap_err();
            assert_eq!(error, "command failed");
        }
    }
}
