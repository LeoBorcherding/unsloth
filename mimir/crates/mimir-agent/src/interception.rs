//! Point-specific mutable Agent Interception.
//!
//! Each interception point owns its exact authority. Registrations are ordered,
//! owner-attributed, generation-pinned, and quiescently retired.

mod guest_registration;

pub use guest_registration::GuestInterception;

use std::{
    fmt,
    future::Future,
    panic::{AssertUnwindSafe, catch_unwind},
    pin::Pin,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use futures::FutureExt;
use mimir_provider::{CompletionRequest, CompletionStream};
use mimir_tools::ToolResult;
use mimir_tools::shell::{ShellLaunch, ShellLauncher};
use mimir_types::StopReason;
use tokio::sync::{Notify, mpsc};
use tokio_util::sync::CancellationToken;

use crate::FinishedTool;

/// Stable attribution for one native or guest interception contribution.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct InterceptionOwner(String);

impl InterceptionOwner {
    #[must_use]
    pub fn native(identity: impl Into<String>) -> Self {
        Self(format!("native:{}", identity.into()))
    }

    #[must_use]
    pub fn guest(plugin_id: impl Into<String>, activation: impl Into<String>) -> Self {
        Self(format!("guest:{}:{}", plugin_id.into(), activation.into()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Session-stable ordering identity for one guest callback at a typed point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestInterceptionIdentity {
    plugin_id: String,
    callback_id: String,
}

impl GuestInterceptionIdentity {
    #[must_use]
    pub fn new(plugin_id: impl Into<String>, callback_id: impl Into<String>) -> Self {
        Self {
            plugin_id: plugin_id.into(),
            callback_id: callback_id.into(),
        }
    }

    fn label(&self) -> String {
        format!("{}:{}", self.plugin_id, self.callback_id)
    }
}

/// Initial placement of a listener in a point's stable order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InterceptionPlacement {
    /// Append after all existing listeners.
    #[default]
    Normal,
    /// Insert before every existing listener. Later prepends run first.
    Prepend,
}

/// One attributed mutable-listener failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterceptionFailure {
    pub point: &'static str,
    pub owner: InterceptionOwner,
    pub generation: u64,
    pub message: String,
}

impl fmt::Display for InterceptionFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} listener {} generation {} failed: {}",
            self.point,
            self.owner.as_str(),
            self.generation,
            self.message
        )
    }
}

impl std::error::Error for InterceptionFailure {}

/// Error propagated through the tool-execution around chain.
///
/// Listener-created errors are attributed at the listener that returned them;
/// downstream failures retain the owner and generation that originally failed.
#[derive(Debug)]
pub enum ToolExecutionError {
    Listener(String),
    Downstream(InterceptionFailure),
}

impl fmt::Display for ToolExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Listener(message) => formatter.write_str(message),
            Self::Downstream(failure) => failure.fmt(formatter),
        }
    }
}

impl std::error::Error for ToolExecutionError {}

impl From<String> for ToolExecutionError {
    fn from(message: String) -> Self {
        Self::Listener(message)
    }
}

impl From<InterceptionFailure> for ToolExecutionError {
    fn from(failure: InterceptionFailure) -> Self {
        Self::Downstream(failure)
    }
}

type CallbackFuture<T> = Pin<Box<dyn Future<Output = Result<T, String>> + Send + 'static>>;
type WaterfallCallback<T> = Arc<dyn Fn(T) -> CallbackFuture<T> + Send + Sync>;

/// Point-specific immutable candidate for the proposed user-visible turn input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnInput {
    visible_text: String,
}

impl TurnInput {
    #[must_use]
    pub fn new(visible_text: impl Into<String>) -> Self {
        Self {
            visible_text: visible_text.into(),
        }
    }

    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    #[must_use]
    pub fn with_visible_text(mut self, visible_text: impl Into<String>) -> Self {
        self.visible_text = visible_text.into();
        self
    }
}

/// Turn-input waterfall decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnInputOutcome {
    Continue(TurnInput),
    Reject(String),
}

type TurnInputCallback = Arc<dyn Fn(TurnInput) -> CallbackFuture<TurnInputOutcome> + Send + Sync>;

/// Model-request waterfall decision.
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "the owned response variant stays inline to avoid an allocation for each message or completion; the larger enum size is intentional"
)]
pub enum ModelRequestOutcome {
    Continue(CompletionRequest),
    Reject(String),
}

type ModelRequestCallback =
    Arc<dyn Fn(CompletionRequest) -> CallbackFuture<ModelRequestOutcome> + Send + Sync>;

/// Error propagated through the model-response-stream around chain.
#[derive(Debug)]
pub enum ModelStreamError {
    Listener(String),
    Downstream(InterceptionFailure),
}

impl fmt::Display for ModelStreamError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Listener(message) => formatter.write_str(message),
            Self::Downstream(failure) => failure.fmt(formatter),
        }
    }
}

impl std::error::Error for ModelStreamError {}

impl From<String> for ModelStreamError {
    fn from(message: String) -> Self {
        Self::Listener(message)
    }
}

impl From<InterceptionFailure> for ModelStreamError {
    fn from(failure: InterceptionFailure) -> Self {
        Self::Downstream(failure)
    }
}

type ContinuationFuture<O, E> = Pin<Box<dyn Future<Output = Result<O, E>> + Send + 'static>>;
type ContinuationFn<I, O, E> = dyn Fn(I) -> ContinuationFuture<O, E> + Send + Sync;

struct ContinuationState<I, O, E> {
    inner: Mutex<ContinuationInner<I, O, E>>,
    settled: Notify,
    cancel: CancellationToken,
}

struct ContinuationInner<I, O, E> {
    invoke: Option<Arc<ContinuationFn<I, O, E>>>,
    active: bool,
}

enum ContinuationUnavailable {
    Poisoned,
    Consumed,
}

type ModelStreamNextState = ContinuationState<(), CompletionStream, ModelStreamError>;

struct ModelStreamDispatchLifetime {
    inner: Mutex<ModelStreamDispatchInner>,
    cancel: CancellationToken,
}

struct ModelStreamDispatchInner {
    closing: bool,
    authorities: Vec<Weak<ModelStreamNextState>>,
}

impl ModelStreamDispatchLifetime {
    fn new(parent_cancel: &CancellationToken) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(ModelStreamDispatchInner {
                closing: false,
                authorities: Vec::new(),
            }),
            cancel: parent_cancel.child_token(),
        })
    }

    fn register(&self, state: &Arc<ModelStreamNextState>) {
        let closing = {
            let mut inner = self
                .inner
                .lock()
                .expect("model-stream dispatch lifetime lock");
            inner.authorities.push(Arc::downgrade(state));
            inner.closing
        };
        if closing {
            state.cancel_and_close();
        }
    }

    async fn close_and_wait(&self) {
        {
            let mut inner = self
                .inner
                .lock()
                .expect("model-stream dispatch lifetime lock");
            inner.closing = true;
        }
        self.cancel.cancel();

        let mut observed = 0;
        loop {
            let (states, total) = {
                let inner = self
                    .inner
                    .lock()
                    .expect("model-stream dispatch lifetime lock");
                let total = inner.authorities.len();
                let states = inner.authorities[observed..total]
                    .iter()
                    .filter_map(Weak::upgrade)
                    .collect::<Vec<_>>();
                (states, total)
            };
            for state in &states {
                state.cancel_and_close();
            }
            for state in states {
                state.wait_idle().await;
            }

            let stable = self
                .inner
                .lock()
                .expect("model-stream dispatch lifetime lock")
                .authorities
                .len()
                == total;
            if stable {
                return;
            }
            observed = total;
        }
    }
}

impl<I, O, E> ContinuationState<I, O, E> {
    fn begin(self: &Arc<Self>) -> Result<ContinuationCall<I, O, E>, ContinuationUnavailable> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| ContinuationUnavailable::Poisoned)?;
        let invoke = inner
            .invoke
            .take()
            .ok_or(ContinuationUnavailable::Consumed)?;
        inner.active = true;
        Ok(ContinuationCall {
            state: Arc::clone(self),
            invoke,
        })
    }

    fn cancel_and_close(&self) {
        self.cancel.cancel();
        self.close();
    }

    fn close(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.invoke.take();
        }
    }

    async fn wait_idle(&self) {
        loop {
            let settled = self.settled.notified();
            if self.inner.lock().is_ok_and(|inner| !inner.active) {
                return;
            }
            settled.await;
        }
    }

    fn finish_call(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.active = false;
        }
        self.settled.notify_waiters();
    }
}

struct ContinuationCall<I, O, E> {
    state: Arc<ContinuationState<I, O, E>>,
    invoke: Arc<ContinuationFn<I, O, E>>,
}

impl<I, O, E> Drop for ContinuationCall<I, O, E> {
    fn drop(&mut self) {
        self.state.finish_call();
    }
}

/// Explicit one-shot authority over the next model stream middleware or source.
pub struct ModelResponseStreamNext {
    state: Arc<ModelStreamNextState>,
}

impl ModelResponseStreamNext {
    ///
    /// # Errors
    ///
    /// Returns an error if an interceptor fails, violates its continuation contract, or is cancelled before completing.
    pub async fn run(&self) -> Result<CompletionStream, ModelStreamError> {
        let call = self.state.begin().map_err(|error| {
            ModelStreamError::Listener(
                match error {
                    ContinuationUnavailable::Poisoned => {
                        "model-stream downstream authority is unavailable"
                    }
                    ContinuationUnavailable::Consumed => {
                        "model-stream downstream authority is one-shot"
                    }
                }
                .to_string(),
            )
        })?;
        tokio::select! {
            biased;
            () = self.state.cancel.cancelled() => Err(ModelStreamError::Listener(
                "model-stream interception was cancelled".to_string(),
            )),
            result = (call.invoke)(()) => result,
        }
    }
}

/// One generation-pinned model stream callback invocation.
pub struct ModelResponseStreamInvocation {
    next: ModelResponseStreamNext,
    owner: InterceptionOwner,
    generation: u64,
}

impl ModelResponseStreamInvocation {
    #[must_use]
    pub fn owner(&self) -> &InterceptionOwner {
        &self.owner
    }

    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub fn into_next(self) -> ModelResponseStreamNext {
        self.next
    }
}

type ModelStreamFuture =
    Pin<Box<dyn Future<Output = Result<CompletionStream, ModelStreamError>> + Send + 'static>>;
type ModelStreamCallback =
    Arc<dyn Fn(ModelResponseStreamInvocation) -> ModelStreamFuture + Send + Sync>;

/// Immutable candidate at tool pre-execution. Call identity and lifecycle
/// metadata are host-owned; listeners may replace only input and context.
#[derive(Debug, Clone)]
pub struct ToolPreExecution {
    execution_context: mimir_tools::ToolContext,
    tool_name: String,
    pub input: serde_json::Value,
    pub context: Vec<String>,
    turn: u32,
    message_count: usize,
}

/// Attributed tool pre-execution failure paired with the last accepted waterfall value.
#[derive(Debug)]
pub struct ToolPreExecutionFailure {
    pub failure: InterceptionFailure,
    pub effective: ToolPreExecution,
}

impl fmt::Display for ToolPreExecutionFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.failure.fmt(formatter)
    }
}

impl std::error::Error for ToolPreExecutionFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.failure)
    }
}

impl ToolPreExecution {
    pub(crate) fn new(
        execution_context: mimir_tools::ToolContext,
        tool_name: String,
        input: serde_json::Value,
        turn: u32,
        message_count: usize,
    ) -> Self {
        Self {
            execution_context,
            tool_name,
            input,
            context: Vec::new(),
            turn,
            message_count,
        }
    }

    #[must_use]
    pub fn execution_context(&self) -> &mimir_tools::ToolContext {
        &self.execution_context
    }

    #[must_use]
    ///
    /// # Panics
    ///
    /// Panics only if constructed without the host-admitted tool identity.
    pub fn tool_call_id(&self) -> &str {
        self.execution_context
            .tool_call_id
            .as_deref()
            .expect("accepted tool identity")
    }

    #[must_use]
    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }

    #[must_use]
    pub const fn turn(&self) -> u32 {
        self.turn
    }

    #[must_use]
    pub const fn message_count(&self) -> usize {
        self.message_count
    }
}

/// Serial tool pre-execution authority.
#[derive(Debug, Clone)]
pub enum ToolPreExecutionOutcome {
    Continue(ToolPreExecution),
    Ask(ToolPreExecution, String),
    Deny(ToolPreExecution, String),
}

type ToolPreCallback =
    Arc<dyn Fn(ToolPreExecution) -> CallbackFuture<ToolPreExecutionOutcome> + Send + Sync>;

/// Immutable value passed through the tool-execution around chain.
#[derive(Clone)]
pub struct ToolExecution {
    execution_context: mimir_tools::ToolContext,
    tool_name: String,
    input: serde_json::Value,
}

impl ToolExecution {
    pub(crate) fn new(
        execution_context: mimir_tools::ToolContext,
        tool_name: String,
        input: serde_json::Value,
    ) -> Self {
        Self {
            execution_context,
            tool_name,
            input,
        }
    }

    #[must_use]
    pub fn execution_context(&self) -> &mimir_tools::ToolContext {
        &self.execution_context
    }

    #[must_use]
    ///
    /// # Panics
    ///
    /// Panics only if constructed without the host-admitted tool identity.
    pub fn tool_call_id(&self) -> &str {
        self.execution_context
            .tool_call_id
            .as_deref()
            .expect("accepted tool identity")
    }

    #[must_use]
    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }

    #[must_use]
    pub fn input(&self) -> &serde_json::Value {
        &self.input
    }

    #[must_use]
    pub fn with_input(mut self, input: serde_json::Value) -> Self {
        self.input = input;
        self
    }
}

/// Explicit one-shot downstream authority for one tool-execution around listener.
type ToolExecutionNextState = ContinuationState<ToolExecution, ToolResult, ToolExecutionError>;

pub struct ToolExecutionNext {
    state: Arc<ToolExecutionNextState>,
}

impl ToolExecutionNext {
    /// Invokes the next listener or canonical tool exactly once while this
    /// listener callback remains active.
    ///
    /// # Errors
    ///
    /// Returns an error if an interceptor fails, violates its continuation contract, or is cancelled before completing.
    pub async fn run(&self, execution: ToolExecution) -> Result<ToolResult, ToolExecutionError> {
        let call = self.state.begin().map_err(|error| {
            ToolExecutionError::Listener(
                match error {
                    ContinuationUnavailable::Poisoned => {
                        "tool-execution downstream authority is unavailable"
                    }
                    ContinuationUnavailable::Consumed => {
                        "tool-execution downstream authority is one-shot and callback-scoped"
                    }
                }
                .to_string(),
            )
        })?;
        tokio::select! {
            biased;
            () = self.state.cancel.cancelled() => Err(ToolExecutionError::Listener(
                "tool-execution interception was cancelled".to_string(),
            )),
            result = (call.invoke)(execution) => result,
        }
    }
}

type ToolExecutionFuture =
    Pin<Box<dyn Future<Output = Result<ToolResult, ToolExecutionError>> + Send + 'static>>;
type ToolExecutionGuard = Arc<dyn Fn(&ToolExecution) -> Option<ToolResult> + Send + Sync>;
type ToolExecutionCallback =
    Arc<dyn Fn(ToolExecution, ToolExecutionNext) -> ToolExecutionFuture + Send + Sync>;

/// Immutable value passed through the tool post-execution waterfall. Call
/// identity and lifecycle metadata remain host-owned.
#[derive(Debug, Clone)]
pub struct ToolPostExecution {
    execution_context: mimir_tools::ToolContext,
    tool_name: String,
    input: serde_json::Value,
    pub result: ToolResult,
    pub context: Vec<String>,
    turn: u32,
    message_count: usize,
}

impl ToolPostExecution {
    pub(crate) fn new(
        execution_context: mimir_tools::ToolContext,
        tool_name: String,
        input: serde_json::Value,
        result: ToolResult,
        context: Vec<String>,
        turn: u32,
        message_count: usize,
    ) -> Self {
        Self {
            execution_context,
            tool_name,
            input,
            result,
            context,
            turn,
            message_count,
        }
    }

    #[must_use]
    pub fn execution_context(&self) -> &mimir_tools::ToolContext {
        &self.execution_context
    }

    #[must_use]
    ///
    /// # Panics
    ///
    /// Panics only if constructed without the host-admitted tool identity.
    pub fn tool_call_id(&self) -> &str {
        self.execution_context
            .tool_call_id
            .as_deref()
            .expect("accepted tool identity")
    }

    #[must_use]
    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }

    #[must_use]
    pub fn input(&self) -> &serde_json::Value {
        &self.input
    }

    #[must_use]
    pub const fn turn(&self) -> u32 {
        self.turn
    }

    #[must_use]
    pub const fn message_count(&self) -> usize {
        self.message_count
    }
}

/// Attributed tool post-execution failure paired with the last accepted waterfall value.
#[derive(Debug)]
pub struct ToolPostExecutionFailure {
    pub failure: InterceptionFailure,
    pub effective: ToolPostExecution,
}

impl fmt::Display for ToolPostExecutionFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.failure.fmt(formatter)
    }
}

impl std::error::Error for ToolPostExecutionFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.failure)
    }
}

type ToolPostCallback = WaterfallCallback<ToolPostExecution>;

/// Immutable proposed turn-stopping boundary.
#[derive(Debug, Clone)]
pub struct TurnStopping {
    pub turn: u32,
    pub message_count: usize,
    pub stop_reason: StopReason,
    pub proposed_stop: bool,
    pub tool_calls: Vec<FinishedTool>,
}

/// Serial turn-stopping authority. Steering is additive and implies continue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnStoppingOutcome {
    Continue,
    Stop,
    Steer(String),
}

type TurnStoppingCallback =
    Arc<dyn Fn(TurnStopping) -> CallbackFuture<TurnStoppingOutcome> + Send + Sync>;

type ShellLaunchCallback =
    Arc<dyn Fn(ShellLaunch) -> CallbackFuture<Option<ShellLauncher>> + Send + Sync>;

/// Effective stopping decision after serial interception.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnStoppingDecision {
    pub stop: bool,
    pub steering: Vec<String>,
}

struct CallState {
    owner: InterceptionOwner,
    generation: u64,
    in_flight: AtomicUsize,
    drained: Notify,
}

impl CallState {
    fn accepted(&self) {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
    }

    fn finished(&self) {
        if self.in_flight.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.drained.notify_waiters();
        }
    }

    async fn wait_drained(&self) {
        while self.in_flight.load(Ordering::Acquire) != 0 {
            let notified = self.drained.notified();
            if self.in_flight.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

struct Entry<C> {
    accepting: AtomicBool,
    calls: Arc<CallState>,
    callback: C,
}

struct DispatchLease<C> {
    entries: Vec<Arc<Entry<C>>>,
}

impl<C> Drop for DispatchLease<C> {
    fn drop(&mut self) {
        for entry in &self.entries {
            entry.calls.finished();
        }
    }
}

type DispatchSnapshot<C> = Arc<DispatchLease<C>>;

struct Slot<C> {
    stable_identity: Option<GuestInterceptionIdentity>,
    placement: InterceptionPlacement,
    entry: Option<Arc<Entry<C>>>,
}

struct Registry<C> {
    slots: Vec<Slot<C>>,
}

impl<C> Default for Registry<C> {
    fn default() -> Self {
        Self { slots: Vec::new() }
    }
}

impl<C> Registry<C> {
    fn insert(
        &mut self,
        entry: Arc<Entry<C>>,
        placement: InterceptionPlacement,
        stable_identity: Option<GuestInterceptionIdentity>,
    ) -> Result<(), String> {
        if let Some(identity) = stable_identity.as_ref()
            && let Some(index) = self
                .slots
                .iter()
                .position(|slot| slot.stable_identity.as_ref() == Some(identity))
        {
            if self.slots[index].entry.is_some() {
                return Err(format!(
                    "guest interceptor {} is already live at this point",
                    identity.label()
                ));
            }
            if self.slots[index].placement == placement {
                self.slots[index].entry = Some(entry);
                return Ok(());
            }
            self.slots.remove(index);
        }

        let slot = Slot {
            stable_identity,
            placement,
            entry: Some(entry),
        };
        match placement {
            InterceptionPlacement::Normal => self.slots.push(slot),
            InterceptionPlacement::Prepend => self.slots.insert(0, slot),
        }
        Ok(())
    }

    fn snapshot(&self) -> DispatchSnapshot<C> {
        let entries = self
            .slots
            .iter()
            .filter_map(|slot| slot.entry.as_ref())
            .filter(|entry| entry.accepting.load(Ordering::Acquire))
            .map(|entry| {
                entry.calls.accepted();
                Arc::clone(entry)
            })
            .collect();
        Arc::new(DispatchLease { entries })
    }

    fn remove(&mut self, generation: u64) {
        for slot in &mut self.slots {
            if slot
                .entry
                .as_ref()
                .is_some_and(|entry| entry.calls.generation == generation)
                && slot.stable_identity.is_some()
            {
                slot.entry = None;
            }
        }
        self.slots.retain(|slot| {
            slot.stable_identity.is_some()
                || slot
                    .entry
                    .as_ref()
                    .is_some_and(|entry| entry.calls.generation != generation)
        });
    }
}

#[derive(Default)]
struct InterceptionCore {
    next_generation: AtomicU64,
    turn_input: Mutex<Registry<TurnInputCallback>>,
    model_request: Mutex<Registry<ModelRequestCallback>>,
    model_stream: Mutex<Registry<ModelStreamCallback>>,
    tool_pre: Mutex<Registry<ToolPreCallback>>,
    tool_execution: Mutex<Registry<ToolExecutionCallback>>,
    tool_post: Mutex<Registry<ToolPostCallback>>,
    turn_stopping: Mutex<Registry<TurnStoppingCallback>>,
    shell_launch: Mutex<Registry<ShellLaunchCallback>>,
}

impl InterceptionCore {
    fn generation(&self) -> u64 {
        self.next_generation
            .fetch_add(1, Ordering::AcqRel)
            .checked_add(1)
            .expect("interception generations exhausted")
    }
}

/// The session's sole mutable lifecycle authority.
#[derive(Clone, Default)]
pub struct AgentInterception {
    core: Arc<InterceptionCore>,
}

impl fmt::Debug for AgentInterception {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentInterception")
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy)]
enum Point {
    TurnInput,
    ModelRequest,
    ModelStream,
    ToolPre,
    ToolExecution,
    ToolPost,
    TurnStopping,
    ShellLaunch,
}

impl Point {
    const fn name(self) -> &'static str {
        match self {
            Self::TurnInput => "turn-input",
            Self::ModelRequest => "model-request",
            Self::ModelStream => "model-response-stream",
            Self::ToolPre => "tool-pre-execution",
            Self::ToolExecution => "tool-execution",
            Self::ToolPost => "tool-post-execution",
            Self::TurnStopping => "turn-stopping",
            Self::ShellLaunch => "shell-launch",
        }
    }
}

type RetireInterception = Box<dyn FnOnce() -> Pin<Box<dyn Future<Output = ()> + Send>> + Send>;

/// Exact registration identity retained for exclusion and quiescent recovery.
pub struct InterceptionRegistration {
    retire: Option<RetireInterception>,
}

impl InterceptionRegistration {
    /// Excludes this generation from new snapshots and drains accepted calls.
    pub async fn retire(mut self) {
        if let Some(retire) = self.retire.take() {
            retire().await;
        }
    }
}

impl Drop for InterceptionRegistration {
    fn drop(&mut self) {
        let Some(retire) = self.retire.take() else {
            return;
        };
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(retire());
        } else {
            std::thread::Builder::new()
                .name("mimir-interception-retirement".to_string())
                .spawn(move || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("interception retirement runtime")
                        .block_on(retire());
                })
                .expect("interception retirement thread");
        }
    }
}

impl AgentInterception {
    fn try_register<C: Send + Sync + 'static>(
        &self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        stable_identity: Option<GuestInterceptionIdentity>,
        registry: &Mutex<Registry<C>>,
        callback: C,
    ) -> Result<InterceptionRegistration, String> {
        let generation = self.core.generation();
        let entry = Arc::new(Entry {
            accepting: AtomicBool::new(true),
            calls: Arc::new(CallState {
                owner,
                generation,
                in_flight: AtomicUsize::new(0),
                drained: Notify::new(),
            }),
            callback,
        });
        registry
            .lock()
            .expect("interception registry lock")
            .insert(Arc::clone(&entry), placement, stable_identity)?;
        let core = Arc::clone(&self.core);
        let retire_entry = Arc::clone(&entry);
        let retire = move || -> Pin<Box<dyn Future<Output = ()> + Send>> {
            retire_entry.accepting.store(false, Ordering::Release);
            match point_registry_remove(&core, generation, &retire_entry) {
                Some(calls) => Box::pin(async move { calls.wait_drained().await }),
                None => Box::pin(async {}),
            }
        };
        Ok(InterceptionRegistration {
            retire: Some(Box::new(retire)),
        })
    }

    fn register<C: Send + Sync + 'static>(
        &self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        registry: &Mutex<Registry<C>>,
        callback: C,
    ) -> InterceptionRegistration {
        self.try_register(owner, placement, None, registry, callback)
            .expect("native interception registration cannot conflict")
    }

    #[must_use]
    pub fn guest(&self, identity: GuestInterceptionIdentity) -> GuestInterception<'_> {
        GuestInterception {
            interception: self,
            identity,
        }
    }

    #[must_use]
    pub fn intercept_turn_input<F, Fut>(
        &self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> InterceptionRegistration
    where
        F: Fn(TurnInput) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<TurnInputOutcome, String>> + Send + 'static,
    {
        self.register(
            owner,
            placement,
            &self.core.turn_input,
            Arc::new(move |input| Box::pin(callback(input))),
        )
    }

    #[must_use]
    pub fn intercept_model_request<F, Fut>(
        &self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> InterceptionRegistration
    where
        F: Fn(CompletionRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ModelRequestOutcome, String>> + Send + 'static,
    {
        self.register(
            owner,
            placement,
            &self.core.model_request,
            Arc::new(move |request| Box::pin(callback(request))),
        )
    }

    #[must_use]
    pub fn intercept_model_response_stream<F, Fut, E>(
        &self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> InterceptionRegistration
    where
        F: Fn(ModelResponseStreamInvocation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<CompletionStream, E>> + Send + 'static,
        E: Into<ModelStreamError> + Send + 'static,
    {
        self.register(
            owner,
            placement,
            &self.core.model_stream,
            Arc::new(move |invocation| {
                let future = callback(invocation);
                Box::pin(async move { future.await.map_err(Into::into) })
            }),
        )
    }

    #[must_use]
    pub fn intercept_tool_pre_execution<F, Fut>(
        &self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> InterceptionRegistration
    where
        F: Fn(ToolPreExecution) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolPreExecutionOutcome, String>> + Send + 'static,
    {
        self.register(
            owner,
            placement,
            &self.core.tool_pre,
            Arc::new(move |input| Box::pin(callback(input))),
        )
    }

    #[must_use]
    pub fn intercept_tool_execution<F, Fut, E>(
        &self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> InterceptionRegistration
    where
        F: Fn(ToolExecution, ToolExecutionNext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolResult, E>> + Send + 'static,
        E: Into<ToolExecutionError> + Send + 'static,
    {
        self.register(
            owner,
            placement,
            &self.core.tool_execution,
            Arc::new(move |input, next| {
                let future = callback(input, next);
                Box::pin(async move { future.await.map_err(Into::into) })
            }),
        )
    }

    #[must_use]
    pub fn intercept_tool_post_execution<F, Fut>(
        &self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> InterceptionRegistration
    where
        F: Fn(ToolPostExecution) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolPostExecution, String>> + Send + 'static,
    {
        self.register(
            owner,
            placement,
            &self.core.tool_post,
            Arc::new(move |input| Box::pin(callback(input))),
        )
    }

    #[must_use]
    pub fn intercept_turn_stopping<F, Fut>(
        &self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> InterceptionRegistration
    where
        F: Fn(TurnStopping) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<TurnStoppingOutcome, String>> + Send + 'static,
    {
        self.register(
            owner,
            placement,
            &self.core.turn_stopping,
            Arc::new(move |input| Box::pin(callback(input))),
        )
    }

    /// Registers a listener that may wrap or refuse each shell launch.
    #[must_use]
    pub fn intercept_shell_launch<F, Fut>(
        &self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> InterceptionRegistration
    where
        F: Fn(ShellLaunch) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Option<ShellLauncher>, String>> + Send + 'static,
    {
        self.register(
            owner,
            placement,
            &self.core.shell_launch,
            Arc::new(move |launch| Box::pin(callback(launch))),
        )
    }

    /// Asks every shell-launch listener in order. A refusal stops the launch.
    /// Launchers do not nest, so a second launcher refuses it too.
    ///
    /// # Errors
    ///
    /// Returns the refusing listener's failure, or a failure attributed to the
    /// second listener that returned a launcher.
    ///
    /// # Panics
    ///
    /// Panics if an interception registry mutex is poisoned.
    pub async fn shell_launch(
        &self,
        launch: ShellLaunch,
    ) -> Result<Option<ShellLauncher>, InterceptionFailure> {
        let entries = self
            .core
            .shell_launch
            .lock()
            .expect("shell-launch registry lock")
            .snapshot();
        let mut chosen = None;
        for entry in &entries.entries {
            if let Some(launcher) = invoke(Point::ShellLaunch, entry, launch.clone()).await? {
                if chosen.is_some() {
                    return Err(failure(
                        Point::ShellLaunch,
                        &entry.calls,
                        "another plugin already wraps this shell launch, and launchers do not nest"
                            .to_string(),
                    ));
                }
                chosen = Some(launcher);
            }
        }
        Ok(chosen)
    }

    ///
    /// # Errors
    ///
    /// Returns an error if an interceptor fails, violates its continuation contract, or is cancelled before completing.
    ///
    /// # Panics
    ///
    /// Panics if an interception registry mutex is poisoned.
    pub async fn turn_input(&self, mut input: TurnInput) -> Result<TurnInput, InterceptionFailure> {
        let entries = self
            .core
            .turn_input
            .lock()
            .expect("turn-input registry lock")
            .snapshot();
        for entry in &entries.entries {
            match invoke(Point::TurnInput, entry, input).await? {
                TurnInputOutcome::Continue(next) => input = next,
                TurnInputOutcome::Reject(message) => {
                    return Err(failure(Point::TurnInput, &entry.calls, message));
                }
            }
        }
        Ok(input)
    }

    ///
    /// # Errors
    ///
    /// Returns an error if an interceptor fails, violates its continuation contract, or is cancelled before completing.
    ///
    /// # Panics
    ///
    /// Panics if an interception registry mutex is poisoned.
    pub async fn model_request(
        &self,
        mut request: CompletionRequest,
    ) -> Result<CompletionRequest, InterceptionFailure> {
        let entries = self
            .core
            .model_request
            .lock()
            .expect("model-request registry lock")
            .snapshot();
        for entry in &entries.entries {
            match invoke(Point::ModelRequest, entry, request).await? {
                ModelRequestOutcome::Continue(next) => request = next,
                ModelRequestOutcome::Reject(message) => {
                    return Err(failure(Point::ModelRequest, &entry.calls, message));
                }
            }
        }
        Ok(request)
    }

    /// Applies a generation-pinned around chain to one live provider stream.
    ///
    /// # Errors
    ///
    /// Returns an error if an interceptor fails, violates its continuation contract, or is cancelled before completing.
    ///
    /// # Panics
    ///
    /// Panics if an interception registry mutex is poisoned.
    pub async fn model_response_stream(
        &self,
        source: CompletionStream,
        cancel: CancellationToken,
    ) -> Result<CompletionStream, InterceptionFailure> {
        let entries = self
            .core
            .model_stream
            .lock()
            .expect("model-stream registry lock")
            .snapshot();
        let source = Arc::new(Mutex::new(Some(source)));
        let lifetime = ModelStreamDispatchLifetime::new(&cancel);
        let effective = match invoke_model_stream_chain(
            Arc::clone(&entries),
            0,
            source,
            lifetime.cancel.clone(),
            Arc::clone(&lifetime),
        )
        .await
        {
            Ok(effective) => effective,
            Err(failure) => {
                lifetime.close_and_wait().await;
                return Err(failure);
            }
        };
        Ok(pin_model_stream(effective, entries, lifetime))
    }

    ///
    /// # Errors
    ///
    /// Returns an error if an interceptor fails, violates its continuation contract, or is cancelled before completing.
    #[expect(
        clippy::result_large_err,
        reason = "failure retains the effective intercepted request for deterministic recovery"
    )]
    pub async fn tool_pre_execution(
        &self,
        input: ToolPreExecution,
    ) -> Result<ToolPreExecutionOutcome, ToolPreExecutionFailure> {
        let accepted = Arc::new(Mutex::new(input.clone()));
        self.tool_pre_execution_tracked(input, accepted).await
    }

    #[expect(
        clippy::result_large_err,
        reason = "failure retains the effective intercepted request for deterministic recovery"
    )]
    pub(crate) async fn tool_pre_execution_tracked(
        &self,
        mut input: ToolPreExecution,
        accepted: Arc<Mutex<ToolPreExecution>>,
    ) -> Result<ToolPreExecutionOutcome, ToolPreExecutionFailure> {
        let entries = self
            .core
            .tool_pre
            .lock()
            .expect("tool-pre registry lock")
            .snapshot();
        for entry in &entries.entries {
            let effective = input.clone();
            match invoke(Point::ToolPre, entry, input).await {
                Ok(ToolPreExecutionOutcome::Continue(next)) => {
                    *accepted.lock().expect("tool-pre accepted value lock") = next.clone();
                    input = next;
                }
                Ok(ToolPreExecutionOutcome::Ask(effective, reason)) => {
                    *accepted.lock().expect("tool-pre accepted value lock") = effective.clone();
                    return Ok(ToolPreExecutionOutcome::Ask(effective, reason));
                }
                Ok(ToolPreExecutionOutcome::Deny(effective, reason)) => {
                    *accepted.lock().expect("tool-pre accepted value lock") = effective.clone();
                    return Ok(ToolPreExecutionOutcome::Deny(effective, reason));
                }
                Err(failure) => {
                    return Err(ToolPreExecutionFailure { failure, effective });
                }
            }
        }
        Ok(ToolPreExecutionOutcome::Continue(input))
    }

    ///
    /// # Errors
    ///
    /// Returns an error if an interceptor fails, violates its continuation contract, or is cancelled before completing.
    pub async fn tool_execution<F, Fut>(
        &self,
        input: ToolExecution,
        cancel: CancellationToken,
        terminal: F,
    ) -> Result<ToolResult, InterceptionFailure>
    where
        F: Fn(ToolExecution) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolResult, String>> + Send + 'static,
    {
        let accepted = Arc::new(Mutex::new(input.clone()));
        self.tool_execution_tracked(input, cancel, accepted, Arc::new(|_| None), terminal)
            .await
    }

    pub(crate) async fn tool_execution_tracked<F, Fut>(
        &self,
        input: ToolExecution,
        cancel: CancellationToken,
        accepted: Arc<Mutex<ToolExecution>>,
        guard: ToolExecutionGuard,

        terminal: F,
    ) -> Result<ToolResult, InterceptionFailure>
    where
        F: Fn(ToolExecution) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolResult, String>> + Send + 'static,
    {
        let entries = self
            .core
            .tool_execution
            .lock()
            .expect("tool-execution registry lock")
            .snapshot();
        let terminal: Arc<dyn Fn(ToolExecution) -> CallbackFuture<ToolResult> + Send + Sync> =
            Arc::new(move |input| Box::pin(terminal(input)));
        invoke_tool_chain(entries, 0, input, terminal, cancel, accepted, guard).await
    }

    ///
    /// # Errors
    ///
    /// Returns an error if an interceptor fails, violates its continuation contract, or is cancelled before completing.
    #[expect(
        clippy::result_large_err,
        reason = "failure retains the effective intercepted result for deterministic recovery"
    )]
    pub async fn tool_post_execution(
        &self,
        input: ToolPostExecution,
    ) -> Result<ToolPostExecution, ToolPostExecutionFailure> {
        let accepted = Arc::new(Mutex::new(input.clone()));
        self.tool_post_execution_tracked(input, accepted).await
    }

    #[expect(
        clippy::result_large_err,
        reason = "failure retains the effective intercepted result for deterministic recovery"
    )]
    pub(crate) async fn tool_post_execution_tracked(
        &self,
        mut input: ToolPostExecution,
        accepted: Arc<Mutex<ToolPostExecution>>,
    ) -> Result<ToolPostExecution, ToolPostExecutionFailure> {
        let entries = self
            .core
            .tool_post
            .lock()
            .expect("tool-post registry lock")
            .snapshot();
        for entry in &entries.entries {
            let effective = input.clone();
            input = invoke(Point::ToolPost, entry, input)
                .await
                .map_err(|failure| ToolPostExecutionFailure { failure, effective })?;
            *accepted.lock().expect("tool-post accepted value lock") = input.clone();
        }
        Ok(input)
    }

    ///
    /// # Errors
    ///
    /// Returns an error if an interceptor fails, violates its continuation contract, or is cancelled before completing.
    ///
    /// # Panics
    ///
    /// Panics if an interception registry mutex is poisoned.
    pub async fn turn_stopping(
        &self,
        input: TurnStopping,
    ) -> Result<TurnStoppingDecision, InterceptionFailure> {
        let entries = self
            .core
            .turn_stopping
            .lock()
            .expect("turn-stopping registry lock")
            .snapshot();
        let mut decision = TurnStoppingDecision {
            stop: input.proposed_stop,
            steering: Vec::new(),
        };
        for entry in &entries.entries {
            match invoke(Point::TurnStopping, entry, input.clone()).await? {
                TurnStoppingOutcome::Continue => {}
                TurnStoppingOutcome::Steer(steering) => {
                    let steering = steering.trim();
                    if !steering.is_empty() {
                        decision.steering.push(steering.to_string());
                    }
                }
                TurnStoppingOutcome::Stop => decision.stop = true,
            }
        }
        if !decision.steering.is_empty() {
            decision.stop = false;
        }
        Ok(decision)
    }
}

#[async_trait::async_trait]
impl mimir_tools::shell::ShellLaunchPolicy for AgentInterception {
    async fn launcher(&self, launch: ShellLaunch) -> Result<Option<ShellLauncher>, String> {
        self.shell_launch(launch)
            .await
            .map_err(|failure| failure.message)
    }
}

fn pin_model_stream(
    mut stream: CompletionStream,
    entries: DispatchSnapshot<ModelStreamCallback>,
    lifetime: Arc<ModelStreamDispatchLifetime>,
) -> CompletionStream {
    let (sender, receiver) = mpsc::channel(64);
    let cancellation = CancellationToken::new();
    let output_cancel = cancellation.clone();
    let (output, completion) = CompletionStream::pending(receiver, cancellation);
    tokio::spawn(async move {
        loop {
            let event = tokio::select! {
                biased;
                () = lifetime.cancel.cancelled() => return,
                () = output_cancel.cancelled() => return,
                event = stream.recv() => event,
            };
            let Some(event) = event else {
                let outcome = stream.finish().await;
                lifetime.close_and_wait().await;
                drop(entries);
                completion.finish(outcome);
                return;
            };
            if sender.send(event).await.is_err() {
                return;
            }
        }
    });
    output
}

fn point_registry_remove<C: Send + Sync + 'static>(
    core: &InterceptionCore,
    generation: u64,
    expected: &Arc<Entry<C>>,
) -> Option<Arc<CallState>> {
    macro_rules! remove {
        ($field:ident) => {{
            let mut registry = core.$field.lock().expect("interception registry lock");
            if registry.slots.iter().any(|slot| {
                slot.entry.as_ref().is_some_and(|entry| {
                    entry.calls.generation == generation
                        && std::ptr::eq(
                            Arc::as_ptr(entry).cast::<()>(),
                            Arc::as_ptr(expected).cast::<()>(),
                        )
                })
            }) {
                registry.remove(generation);
                return Some(Arc::clone(&expected.calls));
            }
        }};
    }
    remove!(turn_input);
    remove!(model_request);
    remove!(model_stream);
    remove!(tool_pre);
    remove!(tool_execution);
    remove!(tool_post);
    remove!(turn_stopping);
    remove!(shell_launch);
    None
}

type CallbackEntry<T, O> = Arc<Entry<Arc<dyn Fn(T) -> CallbackFuture<O> + Send + Sync>>>;

async fn invoke<T, O>(
    point: Point,
    entry: &CallbackEntry<T, O>,
    input: T,
) -> Result<O, InterceptionFailure> {
    let future = catch_unwind(AssertUnwindSafe(|| (entry.callback)(input)))
        .map_err(|payload| failure(point, &entry.calls, panic_message(payload)))?;
    AssertUnwindSafe(future)
        .catch_unwind()
        .await
        .map_err(|payload| failure(point, &entry.calls, panic_message(payload)))?
        .map_err(|message| failure(point, &entry.calls, message))
}

fn invoke_model_stream_chain(
    entries: DispatchSnapshot<ModelStreamCallback>,
    index: usize,
    source: Arc<Mutex<Option<CompletionStream>>>,
    cancel: CancellationToken,
    lifetime: Arc<ModelStreamDispatchLifetime>,
) -> Pin<Box<dyn Future<Output = Result<CompletionStream, InterceptionFailure>> + Send>> {
    Box::pin(async move {
        let Some(entry) = entries.entries.get(index).cloned() else {
            return source
                .lock()
                .map_err(|_| InterceptionFailure {
                    point: Point::ModelStream.name(),
                    owner: InterceptionOwner::native("provider-stream"),
                    generation: 0,
                    message: "provider stream authority is unavailable".to_string(),
                })?
                .take()
                .ok_or_else(|| InterceptionFailure {
                    point: Point::ModelStream.name(),
                    owner: InterceptionOwner::native("provider-stream"),
                    generation: 0,
                    message: "provider stream authority is one-shot".to_string(),
                });
        };
        let next_entries = Arc::clone(&entries);
        let next_source = Arc::clone(&source);
        let next_lifetime = Arc::clone(&lifetime);
        let next_cancel = cancel.child_token();
        let downstream_cancel = next_cancel.clone();
        let next_state = Arc::new(ModelStreamNextState {
            inner: Mutex::new(ContinuationInner {
                invoke: Some(Arc::new(move |()| {
                    let entries = Arc::clone(&next_entries);
                    let source = Arc::clone(&next_source);
                    let cancel = downstream_cancel.clone();
                    let lifetime = Arc::clone(&next_lifetime);
                    Box::pin(async move {
                        invoke_model_stream_chain(entries, index + 1, source, cancel, lifetime)
                            .await
                            .map_err(ModelStreamError::Downstream)
                    })
                })),
                active: false,
            }),
            settled: Notify::new(),
            cancel: next_cancel,
        });
        lifetime.register(&next_state);
        let invocation = ModelResponseStreamInvocation {
            next: ModelResponseStreamNext {
                state: Arc::clone(&next_state),
            },
            owner: entry.calls.owner.clone(),
            generation: entry.calls.generation,
        };
        let future = match catch_unwind(AssertUnwindSafe(|| (entry.callback)(invocation))) {
            Ok(future) => future,
            Err(payload) => {
                next_state.cancel_and_close();
                return Err(failure(
                    Point::ModelStream,
                    &entry.calls,
                    panic_message(payload),
                ));
            }
        };
        let outcome = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                next_state.cancel_and_close();
                next_state.wait_idle().await;
                return Err(failure(
                    Point::ModelStream,
                    &entry.calls,
                    "model-stream interception was cancelled".to_string(),
                ));
            }
            outcome = AssertUnwindSafe(future).catch_unwind() => outcome,
        };
        match outcome {
            Err(payload) => {
                next_state.cancel_and_close();
                next_state.wait_idle().await;
                Err(failure(
                    Point::ModelStream,
                    &entry.calls,
                    panic_message(payload),
                ))
            }
            Ok(Ok(stream)) => Ok(stream),
            Ok(Err(ModelStreamError::Listener(message))) => {
                next_state.cancel_and_close();
                next_state.wait_idle().await;
                Err(failure(Point::ModelStream, &entry.calls, message))
            }
            Ok(Err(ModelStreamError::Downstream(failure))) => {
                next_state.cancel_and_close();
                next_state.wait_idle().await;
                Err(failure)
            }
        }
    })
}

fn invoke_tool_chain(
    entries: DispatchSnapshot<ToolExecutionCallback>,
    index: usize,
    input: ToolExecution,
    terminal: Arc<dyn Fn(ToolExecution) -> CallbackFuture<ToolResult> + Send + Sync>,
    cancel: CancellationToken,
    accepted: Arc<Mutex<ToolExecution>>,

    guard: ToolExecutionGuard,
) -> Pin<Box<dyn Future<Output = Result<ToolResult, InterceptionFailure>> + Send>> {
    Box::pin(async move {
        *accepted.lock().expect("tool-execution accepted value lock") = input.clone();

        if let Some(result) = guard(&input) {
            return Ok(result);
        }
        let Some(entry) = entries.entries.get(index).cloned() else {
            return terminal(input)
                .await
                .map_err(|message| InterceptionFailure {
                    point: Point::ToolExecution.name(),
                    owner: InterceptionOwner::native("canonical-tool"),
                    generation: 0,
                    message,
                });
        };
        let next_entries = Arc::clone(&entries);
        let next_terminal = Arc::clone(&terminal);

        let next_accepted = Arc::clone(&accepted);

        let next_guard = Arc::clone(&guard);
        let next_cancel = cancel.clone();
        let next_state = Arc::new(ToolExecutionNextState {
            inner: Mutex::new(ContinuationInner {
                invoke: Some(Arc::new(move |input| {
                    let entries = Arc::clone(&next_entries);
                    let terminal = Arc::clone(&next_terminal);
                    let cancel = next_cancel.clone();

                    let guard = Arc::clone(&next_guard);

                    let accepted = Arc::clone(&next_accepted);
                    Box::pin(async move {
                        invoke_tool_chain(
                            entries,
                            index + 1,
                            input,
                            terminal,
                            cancel,
                            accepted,
                            guard,
                        )
                        .await
                        .map_err(ToolExecutionError::Downstream)
                    })
                })),
                active: false,
            }),
            settled: Notify::new(),
            cancel: cancel.clone(),
        });
        let next = ToolExecutionNext {
            state: Arc::clone(&next_state),
        };
        let future = match catch_unwind(AssertUnwindSafe(|| (entry.callback)(input, next))) {
            Ok(future) => future,
            Err(payload) => {
                next_state.close();
                return Err(failure(
                    Point::ToolExecution,
                    &entry.calls,
                    panic_message(payload),
                ));
            }
        };
        let outcome = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                next_state.close();
                next_state.wait_idle().await;
                return Err(failure(
                    Point::ToolExecution,
                    &entry.calls,
                    "tool-execution interception was cancelled".to_string(),
                ));
            }
            outcome = AssertUnwindSafe(future).catch_unwind() => outcome,
        };
        next_state.close();

        next_state.wait_idle().await;
        let outcome = outcome.map_err(|payload| {
            failure(Point::ToolExecution, &entry.calls, panic_message(payload))
        })?;
        match outcome {
            Ok(result) => Ok(result),
            Err(ToolExecutionError::Listener(message)) => {
                Err(failure(Point::ToolExecution, &entry.calls, message))
            }
            Err(ToolExecutionError::Downstream(failure)) => Err(failure),
        }
    })
}

fn failure(point: Point, calls: &CallState, message: String) -> InterceptionFailure {
    InterceptionFailure {
        point: point.name(),
        owner: calls.owner.clone(),
        generation: calls.generation,
        message,
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the unwind adapter consumes the caught panic payload after rendering its diagnostic"
)]
fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "listener panicked with a non-string payload".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    use mimir_types::StreamEvent;
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;

    fn tool_context(id: &str) -> mimir_tools::ToolContext {
        let mut context = crate::ToolExecutionRuntime::new(
            std::path::PathBuf::from("."),
            "interception-test",
            None,
            None,
        )
        .unwrap()
        .context(
            tokio_util::sync::CancellationToken::default(),
            mimir_tools::Extensions::default(),
        );
        context.tool_call_id = Some(id.to_string());
        context
    }

    fn execution(input: serde_json::Value) -> ToolExecution {
        ToolExecution::new(tool_context("call-1"), "test".to_string(), input)
    }

    fn completion_stream(events: impl IntoIterator<Item = StreamEvent>) -> CompletionStream {
        let events = events.into_iter().collect::<Vec<_>>();
        let (sender, receiver) = mpsc::channel(events.len().max(1));
        for event in events {
            sender.try_send(event).expect("test stream has capacity");
        }
        drop(sender);
        CompletionStream::new(receiver)
    }

    async fn collect_stream(mut stream: CompletionStream) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        while let Some(event) = stream.recv().await {
            events.push(event);
        }
        events
    }

    #[tokio::test]
    async fn waterfalls_use_current_values_in_explicit_placement_order() {
        let interception = AgentInterception::default();
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut registrations = Vec::new();
        for (label, placement) in [
            ("normal-1", InterceptionPlacement::Normal),
            ("normal-2", InterceptionPlacement::Normal),
            ("prepend", InterceptionPlacement::Prepend),
        ] {
            let order = Arc::clone(&order);
            registrations.push(interception.intercept_turn_input(
                InterceptionOwner::native(label),
                placement,
                move |input| {
                    let order = Arc::clone(&order);
                    async move {
                        order.lock().unwrap().push(label);
                        let text = format!("{}:{label}", input.visible_text());
                        Ok(TurnInputOutcome::Continue(input.with_visible_text(text)))
                    }
                },
            ));
        }

        let input = interception
            .turn_input(TurnInput::new("start"))
            .await
            .unwrap();

        assert_eq!(input.visible_text(), "start:prepend:normal-1:normal-2");
        assert_eq!(*order.lock().unwrap(), ["prepend", "normal-1", "normal-2"]);
        drop(registrations);
    }

    #[tokio::test]
    async fn model_request_waterfall_and_rejection_short_circuit() {
        let interception = AgentInterception::default();
        let later_calls = Arc::new(AtomicUsize::new(0));
        let first = interception.intercept_model_request(
            InterceptionOwner::native("rewrite"),
            InterceptionPlacement::Normal,
            |mut request| async move {
                request.model = "rewritten".to_string();
                Ok(ModelRequestOutcome::Continue(request))
            },
        );
        let reject = interception.intercept_model_request(
            InterceptionOwner::native("reject"),
            InterceptionPlacement::Normal,
            |request| async move {
                assert_eq!(request.model, "rewritten");
                Ok(ModelRequestOutcome::Reject("not allowed".to_string()))
            },
        );
        let calls = Arc::clone(&later_calls);
        let later = interception.intercept_model_request(
            InterceptionOwner::native("later"),
            InterceptionPlacement::Normal,
            move |request| {
                let calls = Arc::clone(&calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(ModelRequestOutcome::Continue(request))
                }
            },
        );
        let _registrations = (first, reject, later);

        let failure = interception
            .model_request(CompletionRequest::new("original"))
            .await
            .expect_err("rejection must fail the request boundary");

        assert_eq!(failure.point, "model-request");
        assert_eq!(failure.owner.as_str(), "native:reject");
        assert_eq!(failure.message, "not allowed");
        assert_eq!(later_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn stream_around_replacement_and_retirement_are_generation_pinned() {
        let interception = AgentInterception::default();
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let callback_entered = Arc::clone(&entered);
        let callback_release = Arc::clone(&release);
        let registration = interception.intercept_model_response_stream(
            InterceptionOwner::guest("streamer", "activation-1"),
            InterceptionPlacement::Normal,
            move |invocation| {
                let entered = Arc::clone(&callback_entered);
                let release = Arc::clone(&callback_release);
                async move {
                    entered.notify_one();
                    release.notified().await;
                    let mut source = invocation.into_next().run().await?;
                    let (sender, receiver) = mpsc::channel(4);
                    tokio::spawn(async move {
                        while let Some(event) = source.recv().await {
                            if event == StreamEvent::Ping {
                                for effective in [
                                    StreamEvent::TextDelta {
                                        index: 0,
                                        text: "effective".to_string(),
                                    },
                                    StreamEvent::MessageStop,
                                ] {
                                    if sender.send(effective).await.is_err() {
                                        return;
                                    }
                                }
                            }
                        }
                    });
                    Ok::<_, ModelStreamError>(CompletionStream::new(receiver))
                }
            },
        );

        let (source_sender, source_receiver) = mpsc::channel(1);
        source_sender
            .try_send(StreamEvent::Ping)
            .expect("test source has capacity");
        let first_dispatch = interception.clone();
        let transform = tokio::spawn(async move {
            first_dispatch
                .model_response_stream(
                    CompletionStream::new(source_receiver),
                    CancellationToken::new(),
                )
                .await
        });
        entered.notified().await;

        let retirement = tokio::spawn(registration.retire());
        tokio::task::yield_now().await;
        assert!(!retirement.is_finished());
        let unaffected = interception
            .model_response_stream(
                completion_stream([StreamEvent::Ping]),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(collect_stream(unaffected).await, [StreamEvent::Ping]);

        release.notify_waiters();
        let effective_stream = transform.await.unwrap().unwrap();
        assert!(!retirement.is_finished());

        drop(source_sender);
        let effective = collect_stream(effective_stream).await;
        retirement.await.unwrap();
        assert_eq!(
            effective,
            [
                StreamEvent::TextDelta {
                    index: 0,
                    text: "effective".to_string(),
                },
                StreamEvent::MessageStop,
            ]
        );
    }

    #[tokio::test]
    async fn model_stream_downstream_authority_lives_with_the_returned_stream() {
        let interception = AgentInterception::default();
        let _registration = interception.intercept_model_response_stream(
            InterceptionOwner::native("delayed-delegation"),
            InterceptionPlacement::Normal,
            |invocation| async move {
                let next = invocation.into_next();
                let (sender, receiver) = mpsc::channel(4);
                tokio::spawn(async move {
                    if sender
                        .send(StreamEvent::TextDelta {
                            index: 0,
                            text: "synthetic-prefix".to_string(),
                        })
                        .await
                        .is_err()
                    {
                        return;
                    }
                    let Ok(mut downstream) = next.run().await else {
                        return;
                    };
                    while let Some(event) = downstream.recv().await {
                        if sender.send(event).await.is_err() {
                            return;
                        }
                    }
                });
                Ok::<_, ModelStreamError>(CompletionStream::new(receiver))
            },
        );

        let effective = interception
            .model_response_stream(
                completion_stream([StreamEvent::MessageStop]),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(
            collect_stream(effective).await,
            [
                StreamEvent::TextDelta {
                    index: 0,
                    text: "synthetic-prefix".to_string(),
                },
                StreamEvent::MessageStop,
            ]
        );
    }

    #[tokio::test]
    async fn model_stream_eof_revokes_escaped_authority_before_retirement() {
        let interception = AgentInterception::default();
        let escaped = Arc::new(Mutex::new(None));
        let callback_escaped = Arc::clone(&escaped);
        let registration = interception.intercept_model_response_stream(
            InterceptionOwner::native("escaped-after-eof"),
            InterceptionPlacement::Normal,
            move |invocation| {
                *callback_escaped.lock().unwrap() = Some(invocation.into_next());
                async move { Ok::<_, ModelStreamError>(completion_stream(std::iter::empty())) }
            },
        );

        let effective = interception
            .model_response_stream(
                completion_stream([StreamEvent::MessageStop]),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(collect_stream(effective).await.is_empty());

        tokio::time::timeout(std::time::Duration::from_secs(1), registration.retire())
            .await
            .expect("EOF must revoke escaped authority so retirement can drain");
        let next = escaped
            .lock()
            .unwrap()
            .take()
            .expect("listener should expose its downstream authority");
        assert!(
            next.run().await.is_err(),
            "downstream authority must not outlive the effective stream"
        );
    }

    #[tokio::test]
    async fn model_stream_eof_cancels_and_waits_for_active_downstream_call() {
        struct SetOnDrop(Arc<AtomicBool>);

        impl Drop for SetOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let interception = AgentInterception::default();
        let entered = Arc::new(Notify::new());
        let settled = Arc::new(AtomicBool::new(false));
        let task = Arc::new(Mutex::new(None));

        let outer_entered = Arc::clone(&entered);
        let outer_task = Arc::clone(&task);
        let outer = interception.intercept_model_response_stream(
            InterceptionOwner::native("active-after-eof"),
            InterceptionPlacement::Normal,
            move |invocation| {
                let entered = Arc::clone(&outer_entered);
                let task = Arc::clone(&outer_task);
                async move {
                    let next = invocation.into_next();
                    *task.lock().unwrap() = Some(tokio::spawn(async move { next.run().await }));
                    entered.notified().await;
                    Ok::<_, ModelStreamError>(completion_stream(std::iter::empty()))
                }
            },
        );
        let inner_entered = Arc::clone(&entered);
        let inner_settled = Arc::clone(&settled);
        let inner = interception.intercept_model_response_stream(
            InterceptionOwner::native("blocked-downstream"),
            InterceptionPlacement::Normal,
            move |_invocation| {
                let entered = Arc::clone(&inner_entered);
                let settled = Arc::clone(&inner_settled);
                async move {
                    let _settled = SetOnDrop(settled);
                    entered.notify_one();
                    std::future::pending::<Result<CompletionStream, ModelStreamError>>().await
                }
            },
        );

        let effective = interception
            .model_response_stream(
                completion_stream([StreamEvent::MessageStop]),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(collect_stream(effective).await.is_empty());
        assert!(
            settled.load(Ordering::SeqCst),
            "EOF must wait until an active downstream call is cancelled"
        );

        let task = task
            .lock()
            .unwrap()
            .take()
            .expect("outer listener should launch downstream work");
        let result = tokio::time::timeout(std::time::Duration::from_secs(1), task)
            .await
            .expect("cancelled downstream call must settle")
            .expect("downstream task must not panic");
        assert!(result.is_err());
        tokio::time::timeout(std::time::Duration::from_secs(1), async move {
            outer.retire().await;
            inner.retire().await;
        })
        .await
        .expect("retirement must observe the settled downstream call");
    }

    #[tokio::test]
    async fn model_stream_listener_error_cancels_active_downstream_before_returning() {
        struct SetOnDrop(Arc<AtomicBool>);

        impl Drop for SetOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let interception = AgentInterception::default();
        let entered = Arc::new(Notify::new());
        let settled = Arc::new(AtomicBool::new(false));
        let task = Arc::new(Mutex::new(None));

        let outer_entered = Arc::clone(&entered);
        let outer_task = Arc::clone(&task);
        let outer = interception.intercept_model_response_stream(
            InterceptionOwner::native("failing-outer"),
            InterceptionPlacement::Normal,
            move |invocation| {
                let entered = Arc::clone(&outer_entered);
                let task = Arc::clone(&outer_task);
                async move {
                    let next = invocation.into_next();
                    *task.lock().unwrap() = Some(tokio::spawn(async move { next.run().await }));
                    entered.notified().await;
                    Err::<CompletionStream, _>(ModelStreamError::Listener(
                        "outer failed".to_string(),
                    ))
                }
            },
        );
        let inner_entered = Arc::clone(&entered);
        let inner_settled = Arc::clone(&settled);
        let inner = interception.intercept_model_response_stream(
            InterceptionOwner::native("pending-inner"),
            InterceptionPlacement::Normal,
            move |_invocation| {
                let entered = Arc::clone(&inner_entered);
                let settled = Arc::clone(&inner_settled);
                async move {
                    let _settled = SetOnDrop(settled);
                    entered.notify_one();
                    std::future::pending::<Result<CompletionStream, ModelStreamError>>().await
                }
            },
        );

        let outcome = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            interception.model_response_stream(
                completion_stream([StreamEvent::MessageStop]),
                CancellationToken::new(),
            ),
        )
        .await
        .expect("listener error must cancel and drain active downstream work");
        let Err(failure) = outcome else {
            panic!("the outer listener error must fail the boundary")
        };
        assert_eq!(failure.owner.as_str(), "native:failing-outer");
        assert_eq!(failure.message, "outer failed");
        assert!(
            settled.load(Ordering::SeqCst),
            "the pending inner callback must settle before the error returns"
        );

        let task = task
            .lock()
            .unwrap()
            .take()
            .expect("outer listener should launch downstream work");
        let result = tokio::time::timeout(std::time::Duration::from_secs(1), task)
            .await
            .expect("cancelled downstream call must settle")
            .expect("downstream task must not panic");
        assert!(result.is_err());
        tokio::time::timeout(std::time::Duration::from_secs(1), async move {
            outer.retire().await;
            inner.retire().await;
        })
        .await
        .expect("error-path retirement must drain");
    }

    #[tokio::test]
    async fn tool_pre_execution_is_serial_and_ask_short_circuits() {
        let interception = AgentInterception::default();
        let later_calls = Arc::new(AtomicUsize::new(0));
        let rewrite = interception.intercept_tool_pre_execution(
            InterceptionOwner::native("rewrite"),
            InterceptionPlacement::Normal,
            |mut input| async move {
                input.input = json!({"effective": true});
                input.context.push("guidance".to_string());
                Ok(ToolPreExecutionOutcome::Continue(input))
            },
        );
        let ask = interception.intercept_tool_pre_execution(
            InterceptionOwner::native("ask"),
            InterceptionPlacement::Normal,
            |input| async move {
                assert_eq!(input.input, json!({"effective": true}));
                assert_eq!(input.context, ["guidance"]);
                Ok(ToolPreExecutionOutcome::Ask(input, "confirm".to_string()))
            },
        );
        let calls = Arc::clone(&later_calls);
        let later = interception.intercept_tool_pre_execution(
            InterceptionOwner::native("later"),
            InterceptionPlacement::Normal,
            move |input| {
                let calls = Arc::clone(&calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(ToolPreExecutionOutcome::Continue(input))
                }
            },
        );
        let _registrations = (rewrite, ask, later);
        let outcome = interception
            .tool_pre_execution(ToolPreExecution::new(
                tool_context("call-1"),
                "test".to_string(),
                json!({"effective": false}),
                1,
                2,
            ))
            .await
            .unwrap();

        assert!(matches!(outcome, ToolPreExecutionOutcome::Ask(_, reason) if reason == "confirm"));
        assert_eq!(later_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn tool_execution_uses_an_explicit_around_chain() {
        let interception = AgentInterception::default();
        let order = Arc::new(Mutex::new(Vec::new()));
        let outer_order = Arc::clone(&order);
        let outer = interception.intercept_tool_execution(
            InterceptionOwner::native("outer"),
            InterceptionPlacement::Normal,
            move |mut input, next| {
                let order = Arc::clone(&outer_order);
                async move {
                    order.lock().unwrap().push("outer-before");
                    input.input["outer"] = json!(true);
                    let result = next.run(input).await?;
                    order.lock().unwrap().push("outer-after");
                    Ok::<ToolResult, ToolExecutionError>(result)
                }
            },
        );
        let inner_order = Arc::clone(&order);
        let inner = interception.intercept_tool_execution(
            InterceptionOwner::native("inner"),
            InterceptionPlacement::Normal,
            move |mut input, next| {
                let order = Arc::clone(&inner_order);
                async move {
                    order.lock().unwrap().push("inner-before");
                    input.input["inner"] = json!(true);
                    let result = next.run(input).await?;
                    order.lock().unwrap().push("inner-after");
                    Ok::<ToolResult, ToolExecutionError>(result)
                }
            },
        );
        let _registrations = (outer, inner);
        let terminal_order = Arc::clone(&order);
        let result = interception
            .tool_execution(
                execution(json!({})),
                CancellationToken::new(),
                move |input| {
                    let order = Arc::clone(&terminal_order);
                    async move {
                        order.lock().unwrap().push("terminal");
                        assert_eq!(input.input, json!({"outer": true, "inner": true}));
                        Ok(ToolResult::success("done"))
                    }
                },
            )
            .await
            .unwrap();

        assert_eq!(result.content, "done");
        assert_eq!(
            *order.lock().unwrap(),
            [
                "outer-before",
                "inner-before",
                "terminal",
                "inner-after",
                "outer-after"
            ]
        );
    }

    #[tokio::test]
    async fn tool_execution_downstream_authority_is_one_shot() {
        let interception = AgentInterception::default();
        let terminal_calls = Arc::new(AtomicUsize::new(0));
        let registration = interception.intercept_tool_execution(
            InterceptionOwner::native("double-call"),
            InterceptionPlacement::Normal,
            |input, next| async move {
                let first = next.run(input.clone()).await?;
                let second = next
                    .run(input)
                    .await
                    .expect_err("the same downstream authority must not run twice");
                assert!(second.to_string().contains("one-shot and callback-scoped"));
                Ok::<ToolResult, ToolExecutionError>(first)
            },
        );
        let calls = Arc::clone(&terminal_calls);

        let result = interception
            .tool_execution(
                execution(json!({})),
                CancellationToken::new(),
                move |_input| {
                    let calls = Arc::clone(&calls);
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        Ok(ToolResult::success("once"))
                    }
                },
            )
            .await
            .unwrap();

        assert_eq!(result.content, "once");
        assert_eq!(terminal_calls.load(Ordering::SeqCst), 1);
        drop(registration);
    }

    #[tokio::test]
    async fn tool_execution_waits_for_an_escaped_downstream_call() {
        let interception = AgentInterception::default();
        let entered = Arc::new(tokio::sync::Barrier::new(3));
        let release = Arc::new(Notify::new());
        let callback_entered = Arc::clone(&entered);
        let registration = interception.intercept_tool_execution(
            InterceptionOwner::native("escaped-call"),
            InterceptionPlacement::Normal,
            move |input, next| {
                let entered = Arc::clone(&callback_entered);
                async move {
                    let _downstream = tokio::spawn(async move { next.run(input).await });
                    entered.wait().await;
                    Ok::<ToolResult, ToolExecutionError>(ToolResult::success("wrapper"))
                }
            },
        );
        let terminal_entered = Arc::clone(&entered);
        let terminal_release = Arc::clone(&release);
        let dispatch = tokio::spawn(async move {
            interception
                .tool_execution(
                    execution(json!({})),
                    CancellationToken::new(),
                    move |_input| {
                        let entered = Arc::clone(&terminal_entered);
                        let release = Arc::clone(&terminal_release);
                        async move {
                            entered.wait().await;
                            release.notified().await;
                            Ok(ToolResult::success("terminal"))
                        }
                    },
                )
                .await
        });

        entered.wait().await;
        tokio::task::yield_now().await;
        assert!(
            !dispatch.is_finished(),
            "an accepted downstream call must settle before its callback scope returns"
        );

        release.notify_waiters();
        let result = dispatch.await.unwrap().unwrap();
        assert_eq!(result.content, "wrapper");
        drop(registration);
    }

    #[tokio::test]
    async fn tool_execution_preserves_downstream_failure_attribution() {
        let interception = AgentInterception::default();
        let outer = interception.intercept_tool_execution(
            InterceptionOwner::native("outer"),
            InterceptionPlacement::Normal,
            |input, next| async move { next.run(input).await },
        );
        let middle = interception.intercept_tool_execution(
            InterceptionOwner::native("middle"),
            InterceptionPlacement::Normal,
            |_input, _next| async move { Err::<ToolResult, _>("middle failed".to_string()) },
        );
        let _registrations = (outer, middle);

        let failure = interception
            .tool_execution(
                execution(json!({})),
                CancellationToken::new(),
                |_input| async move { Ok(ToolResult::success("unreachable")) },
            )
            .await
            .unwrap_err();

        assert_eq!(failure.owner.as_str(), "native:middle");
        assert_eq!(failure.generation, 2);
        assert_eq!(failure.message, "middle failed");
    }

    #[tokio::test]
    async fn tool_post_waterfall_and_turn_stopping_additive_authority() {
        let interception = AgentInterception::default();
        let post_one = interception.intercept_tool_post_execution(
            InterceptionOwner::native("post-1"),
            InterceptionPlacement::Normal,
            |mut completed| async move {
                completed.result.content.push_str(":one");
                completed.context.push("one".to_string());
                Ok(completed)
            },
        );
        let post_two = interception.intercept_tool_post_execution(
            InterceptionOwner::native("post-2"),
            InterceptionPlacement::Normal,
            |mut completed| async move {
                assert_eq!(completed.result.content, "base:one");
                completed.result.content.push_str(":two");
                Ok(completed)
            },
        );
        let completed = interception
            .tool_post_execution(ToolPostExecution::new(
                tool_context("call-1"),
                "test".to_string(),
                json!({}),
                ToolResult::success("base"),
                Vec::new(),
                1,
                2,
            ))
            .await
            .unwrap();
        assert_eq!(completed.result.content, "base:one:two");
        assert_eq!(completed.context, ["one"]);

        let later_calls = Arc::new(AtomicUsize::new(0));
        let steer = interception.intercept_turn_stopping(
            InterceptionOwner::native("steer"),
            InterceptionPlacement::Normal,
            |_| async { Ok(TurnStoppingOutcome::Steer("continue".to_string())) },
        );
        let stop = interception.intercept_turn_stopping(
            InterceptionOwner::native("stop"),
            InterceptionPlacement::Normal,
            |_| async { Ok(TurnStoppingOutcome::Stop) },
        );
        let calls = Arc::clone(&later_calls);
        let later = interception.intercept_turn_stopping(
            InterceptionOwner::native("later"),
            InterceptionPlacement::Normal,
            move |_| {
                let calls = Arc::clone(&calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(TurnStoppingOutcome::Continue)
                }
            },
        );
        let decision = interception
            .turn_stopping(TurnStopping {
                turn: 1,
                message_count: 2,
                stop_reason: StopReason::EndTurn,
                proposed_stop: false,
                tool_calls: Vec::new(),
            })
            .await
            .unwrap();
        assert!(!decision.stop);
        assert_eq!(decision.steering, ["continue"]);
        assert_eq!(later_calls.load(Ordering::SeqCst), 1);
        drop((post_one, post_two, steer, stop, later));
    }

    #[tokio::test]
    async fn shell_launch_refuses_nested_launchers_and_listener_refusals() {
        let interception = AgentInterception::default();
        let launch = || ShellLaunch {
            context: tool_context("shell-1"),
            command: "make".to_string(),
            working_directory: std::path::PathBuf::from("."),
        };
        let launcher = |program: &str| ShellLauncher {
            program: program.to_string(),
            arguments: Vec::new(),
        };
        assert_eq!(interception.shell_launch(launch()).await.unwrap(), None);

        let direct = interception.intercept_shell_launch(
            InterceptionOwner::native("direct"),
            InterceptionPlacement::Normal,
            |_| async { Ok(None) },
        );
        let jail = interception.intercept_shell_launch(
            InterceptionOwner::native("jail"),
            InterceptionPlacement::Normal,
            move |_| async move { Ok(Some(launcher("jail"))) },
        );
        assert_eq!(
            interception.shell_launch(launch()).await.unwrap(),
            Some(launcher("jail"))
        );

        let container = interception.intercept_shell_launch(
            InterceptionOwner::native("container"),
            InterceptionPlacement::Normal,
            move |_| async move { Ok(Some(launcher("container"))) },
        );
        let nested = interception.shell_launch(launch()).await.unwrap_err();
        assert_eq!(nested.owner.as_str(), "native:container");
        assert!(nested.message.contains("launchers do not nest"), "{nested}");
        container.retire().await;

        let refuse = interception.intercept_shell_launch(
            InterceptionOwner::native("refuse"),
            InterceptionPlacement::Prepend,
            |launch| async move { Err(format!("{} is not allowed", launch.command)) },
        );
        let refused = interception.shell_launch(launch()).await.unwrap_err();
        assert_eq!(refused.owner.as_str(), "native:refuse");
        assert_eq!(refused.message, "make is not allowed");
        drop((direct, jail, refuse));
    }

    #[tokio::test]
    async fn native_failures_are_owner_and_generation_attributed() {
        let interception = AgentInterception::default();
        let registration = interception.intercept_turn_input(
            InterceptionOwner::native("failing"),
            InterceptionPlacement::Normal,
            |_| async { Err("broken callback".to_string()) },
        );

        let failure = interception
            .turn_input(TurnInput::new("input"))
            .await
            .expect_err("listener error must fail its mutable boundary");

        assert_eq!(failure.point, "turn-input");
        assert_eq!(failure.owner.as_str(), "native:failing");
        assert!(failure.generation > 0);
        assert_eq!(failure.message, "broken callback");
        drop(registration);
    }
}
