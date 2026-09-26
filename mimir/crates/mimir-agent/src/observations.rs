//! Ordered, immutable session observations and their owner-scoped broker.

use std::{
    collections::{BTreeMap, VecDeque},
    future::Future,
    panic::{AssertUnwindSafe, catch_unwind},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use futures::FutureExt;

use tokio::sync::{Notify, mpsc, oneshot};

mod delivery;
pub use delivery::{NativeDeliveryRegistration, NativeSessionDelivery};

use crate::events::{PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent, TurnEvent};

const MAX_RETAINED_DIAGNOSTICS: usize = 256;

/// Immutable event envelope delivered by the session's sole observation source.
#[derive(Debug, Clone)]
pub struct SessionObservation {
    pub sequence: u64,
    pub source: SessionObservationSource,
    pub event: SessionEvent,
}

/// Complete source lineage assigned when an event is accepted by the broker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionObservationSource {
    pub session_id: String,
    pub run_id: String,
    pub agent_id: String,
    pub parent_agent_id: Option<String>,
    /// Host-only routing identity; distinct from the plugin/agent owner.
    pub command_invocation: Option<Arc<str>>,
    pub turn: Option<u32>,
    pub model_attempt: Option<u32>,
    pub tool_call_id: Option<String>,
}

/// Stable attribution for one native or guest observer registration.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ObservationOwner(String);

impl ObservationOwner {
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

/// An attributed observer failure. Failures never alter the observed operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservationDiagnostic {
    pub sequence: u64,
    pub owner: ObservationOwner,
    pub generation: u64,
    pub message: String,
}

type ObserverFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type ObserverCallback = Arc<dyn Fn(SessionObservation) -> ObserverFuture + Send + Sync>;
type ObserverFilter = Arc<dyn Fn(&SessionObservationSource, &SessionEvent) -> bool + Send + Sync>;

type ObserverOverflow = Arc<dyn Fn(String) + Send + Sync>;

struct ObserverCallState {
    owner: ObservationOwner,
    generation: u64,
    in_flight: AtomicUsize,
    drained: Notify,
    callback: ObserverCallback,
}

impl ObserverCallState {
    fn finish_call(&self) {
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

struct ObserverEntry {
    generation: u64,
    accepting: AtomicBool,
    filter: ObserverFilter,

    capacity: Option<usize>,
    overflow: Option<ObserverOverflow>,
    calls: Arc<ObserverCallState>,
}

#[derive(Default)]
struct BrokerState {
    next_sequence: u64,
    next_generation: u64,

    next_run: u64,
    observers: BTreeMap<u64, Arc<ObserverEntry>>,

    retiring_observers: BTreeMap<u64, Arc<ObserverEntry>>,
    diagnostics: VecDeque<ObservationDiagnostic>,
}

#[expect(
    clippy::large_enum_variant,
    reason = "the owned response variant stays inline to avoid an allocation for each message or completion; the larger enum size is intentional"
)]
enum BrokerMessage {
    Observation {
        observation: SessionObservation,
        candidates: Vec<Arc<ObserverEntry>>,
    },
    Barrier(oneshot::Sender<()>),
    AfterDrain(Box<dyn FnOnce() + Send + 'static>),
}

struct BrokerCore {
    native_delivery: Arc<Mutex<delivery::NativeDeliveryState>>,
    projection_commit: Arc<tokio::sync::Mutex<()>>,
    sender: mpsc::UnboundedSender<BrokerMessage>,
    receiver: Mutex<Option<mpsc::UnboundedReceiver<BrokerMessage>>>,
    state: Arc<Mutex<BrokerState>>,
}

/// One ordered no-drop broker for a logical session.
#[derive(Clone)]
pub struct SessionObservationBroker {
    core: Arc<BrokerCore>,
}

impl std::fmt::Debug for SessionObservationBroker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.core.state.lock().expect("observation broker lock");
        formatter
            .debug_struct("SessionObservationBroker")
            .field("observers", &state.observers.len())
            .field("next_sequence", &state.next_sequence)
            .finish()
    }
}

impl Default for SessionObservationBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionObservationBroker {
    #[must_use]
    pub fn new() -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        Self {
            core: Arc::new(BrokerCore {
                native_delivery: Arc::new(Mutex::new(delivery::NativeDeliveryState::default())),
                projection_commit: Arc::new(tokio::sync::Mutex::new(())),
                sender,
                receiver: Mutex::new(Some(receiver)),
                state: Arc::new(Mutex::new(BrokerState {
                    next_sequence: 1,
                    next_generation: 1,

                    next_run: 1,
                    ..BrokerState::default()
                })),
            }),
        }
    }

    /// Registers one owner-bound observer in stable registration order.
    #[must_use]
    pub fn observe<F, Fut>(&self, owner: ObservationOwner, callback: F) -> ObservationRegistration
    where
        F: Fn(SessionObservation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        self.register(owner, |_, _| true, None, None, callback)
    }

    /// Registers a bounded fail-stop observer. Reaching `capacity` excludes the
    /// exact generation and reports overflow to its owning lifecycle.
    #[must_use]
    ///
    /// # Panics
    ///
    /// Panics if `capacity` is zero or the observation registry mutex is poisoned.
    pub fn observe_fail_stop<F, Fut, O>(
        &self,
        owner: ObservationOwner,
        capacity: usize,
        callback: F,
        overflow: O,
    ) -> ObservationRegistration
    where
        F: Fn(SessionObservation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
        O: Fn(String) + Send + Sync + 'static,
    {
        assert!(capacity > 0, "observation capacity must be positive");
        self.register(
            owner,
            |_, _| true,
            Some(capacity),
            Some(Arc::new(overflow)),
            callback,
        )
    }

    /// Registers an observer restricted to matching source/event pairs.
    #[must_use]
    pub fn observe_matching<M, F, Fut>(
        &self,
        owner: ObservationOwner,
        matches: M,
        callback: F,
    ) -> ObservationRegistration
    where
        M: Fn(&SessionObservationSource, &SessionEvent) -> bool + Send + Sync + 'static,
        F: Fn(SessionObservation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        self.register(owner, matches, None, None, callback)
    }

    fn register<M, F, Fut>(
        &self,
        owner: ObservationOwner,
        matches: M,
        capacity: Option<usize>,
        overflow: Option<ObserverOverflow>,
        callback: F,
    ) -> ObservationRegistration
    where
        M: Fn(&SessionObservationSource, &SessionEvent) -> bool + Send + Sync + 'static,
        F: Fn(SessionObservation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        let mut state = self.core.state.lock().expect("observation broker lock");
        let generation = state.next_generation;
        state.next_generation = state
            .next_generation
            .checked_add(1)
            .expect("observation generations exhausted");
        let calls = Arc::new(ObserverCallState {
            owner,
            generation,
            in_flight: AtomicUsize::new(0),
            drained: Notify::new(),
            callback: Arc::new(move |observation| Box::pin(callback(observation))),
        });
        let entry = Arc::new(ObserverEntry {
            generation,
            accepting: AtomicBool::new(true),
            filter: Arc::new(matches),

            capacity,
            overflow,
            calls,
        });
        state.observers.insert(generation, Arc::clone(&entry));
        drop(state);
        ObservationRegistration {
            broker: self.clone(),
            entry,
            retired: false,
        }
    }

    pub(crate) fn accept(&self, source: SessionObservationSource, event: SessionEvent) {
        self.ensure_worker();
        let mut state = self.core.state.lock().expect("observation broker lock");
        let sequence = state.next_sequence;
        state.next_sequence = state
            .next_sequence
            .checked_add(1)
            .expect("session observation sequence exhausted");
        let observation = SessionObservation {
            sequence,
            source,
            event,
        };
        self.deliver_native(NativeSessionDelivery::Observation(&observation));
        let mut candidates = Vec::new();
        let mut overflowed = Vec::new();
        for entry in state.observers.values() {
            if !entry.accepting.load(Ordering::Acquire) {
                continue;
            }
            if entry
                .capacity
                .is_some_and(|capacity| entry.calls.in_flight.load(Ordering::Acquire) >= capacity)
            {
                entry.accepting.store(false, Ordering::Release);
                overflowed.push(Arc::clone(entry));
            } else {
                entry.calls.in_flight.fetch_add(1, Ordering::AcqRel);
                candidates.push(Arc::clone(entry));
            }
        }
        for entry in &overflowed {
            if state
                .observers
                .get(&entry.generation)
                .is_some_and(|registered| Arc::ptr_eq(registered, entry))
            {
                state.observers.remove(&entry.generation);
            }
        }
        drop(state);

        for entry in overflowed {
            let message = format!(
                "ordered observation capacity {} exhausted",
                entry.capacity.expect("only bounded observers overflow")
            );
            record_diagnostic(
                &self.core.state,
                &observation,
                &entry.calls,
                message.clone(),
            );
            if let Some(overflow) = &entry.overflow
                && catch_unwind(AssertUnwindSafe(|| overflow(message))).is_err()
            {
                tracing::warn!(
                    owner = entry.calls.owner.as_str(),
                    generation = entry.generation,
                    "observation overflow handler panicked"
                );
            }
        }
        self.core
            .sender
            .send(BrokerMessage::Observation {
                observation,
                candidates,
            })
            .expect("session observation worker must outlive its broker");
    }

    /// Waits until every event accepted before this call has attempted all observers.
    pub async fn drain(&self) {
        self.ensure_worker();
        let (sender, receiver) = oneshot::channel();
        if self
            .core
            .sender
            .send(BrokerMessage::Barrier(sender))
            .is_ok()
        {
            let _ = receiver.await;
        }
    }

    /// Enqueues work after all previously accepted observations have finished,
    /// before any subsequently accepted observations are dispatched.
    ///
    /// # Panics
    ///
    /// Panics if the observation worker has stopped while its broker is still alive.
    pub fn enqueue_after_drain(&self, action: impl FnOnce() + Send + 'static) {
        self.ensure_worker();
        self.core
            .sender
            .send(BrokerMessage::AfterDrain(Box::new(action)))
            .expect("session observation worker must outlive its broker");
    }

    #[must_use]
    ///
    /// # Panics
    ///
    /// Panics if the observation registry mutex is poisoned.
    pub fn take_diagnostics(&self) -> Vec<ObservationDiagnostic> {
        self.core
            .state
            .lock()
            .expect("observation broker lock")
            .diagnostics
            .drain(..)
            .collect()
    }

    fn allocate_run_id(&self, agent_id: &str) -> String {
        let mut state = self.core.state.lock().expect("observation broker lock");
        let run = state.next_run;
        state.next_run = state
            .next_run
            .checked_add(1)
            .expect("observation run identities exhausted");
        format!("{agent_id}:run:{run}")
    }

    fn ensure_worker(&self) {
        let receiver = self
            .core
            .receiver
            .lock()
            .expect("observation receiver lock")
            .take();
        let Some(receiver) = receiver else {
            return;
        };
        let state = Arc::clone(&self.core.state);
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(run_broker(state, receiver));
        } else {
            std::thread::Builder::new()
                .name("mimir-session-observations".to_string())
                .spawn(move || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("observation runtime")
                        .block_on(run_broker(state, receiver));
                })
                .expect("observation worker thread");
        }
    }

    fn retire(&self, entry: &Arc<ObserverEntry>) {
        entry.accepting.store(false, Ordering::Release);
        let retain_until_drained = {
            let mut state = self.core.state.lock().expect("observation broker lock");
            if state
                .observers
                .get(&entry.generation)
                .is_some_and(|registered| Arc::ptr_eq(registered, entry))
            {
                state.observers.remove(&entry.generation);
            }
            if entry.calls.in_flight.load(Ordering::Acquire) == 0 {
                false
            } else {
                state
                    .retiring_observers
                    .insert(entry.generation, Arc::clone(entry));
                true
            }
        };
        if retain_until_drained {
            let state = Arc::clone(&self.core.state);
            let entry = Arc::clone(entry);
            spawn_observation_task(async move {
                entry.calls.wait_drained().await;
                let mut state = state.lock().expect("observation broker lock");
                if state
                    .retiring_observers
                    .get(&entry.generation)
                    .is_some_and(|retiring| Arc::ptr_eq(retiring, &entry))
                {
                    state.retiring_observers.remove(&entry.generation);
                }
            });
        }
    }
}

fn spawn_observation_task(future: impl Future<Output = ()> + Send + 'static) {
    if let Ok(runtime) = tokio::runtime::Handle::try_current() {
        runtime.spawn(future);
    } else {
        std::thread::Builder::new()
            .name("mimir-session-observations".to_string())
            .spawn(move || {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("observation runtime")
                    .block_on(future);
            })
            .expect("observation worker thread");
    }
}

async fn run_broker(
    state: Arc<Mutex<BrokerState>>,
    mut receiver: mpsc::UnboundedReceiver<BrokerMessage>,
) {
    while let Some(message) = receiver.recv().await {
        match message {
            BrokerMessage::Barrier(done) => {
                let _ = done.send(());
            }
            BrokerMessage::AfterDrain(action) => action(),
            BrokerMessage::Observation {
                observation,
                candidates,
            } => {
                dispatch_observation(&state, observation, candidates).await;
            }
        }
    }
}

async fn dispatch_observation(
    state: &Arc<Mutex<BrokerState>>,
    observation: SessionObservation,
    candidates: Vec<Arc<ObserverEntry>>,
) {
    let mut callbacks = Vec::with_capacity(candidates.len());
    for observer in candidates {
        match catch_unwind(AssertUnwindSafe(|| {
            (observer.filter)(&observation.source, &observation.event)
        })) {
            Ok(true) => callbacks.push(invoke_observer(
                Arc::clone(state),
                Arc::clone(&observer.calls),
                observation.clone(),
            )),
            Ok(false) => observer.calls.finish_call(),
            Err(payload) => {
                observer.calls.finish_call();
                record_diagnostic(
                    state,
                    &observation,
                    &observer.calls,
                    format!("observer filter panicked: {}", panic_message(payload)),
                );
            }
        }
    }
    futures::future::join_all(callbacks).await;
}

async fn invoke_observer(
    state: Arc<Mutex<BrokerState>>,
    calls: Arc<ObserverCallState>,
    observation: SessionObservation,
) {
    let outcome = match catch_unwind(AssertUnwindSafe(|| (calls.callback)(observation.clone()))) {
        Ok(callback) => match AssertUnwindSafe(callback).catch_unwind().await {
            Ok(outcome) => outcome,
            Err(payload) => Err(format!(
                "observer callback panicked: {}",
                panic_message(payload)
            )),
        },
        Err(payload) => Err(format!(
            "observer callback panicked: {}",
            panic_message(payload)
        )),
    };
    calls.finish_call();
    if let Err(message) = outcome {
        record_diagnostic(&state, &observation, &calls, message);
    }
}

fn record_diagnostic(
    state: &Arc<Mutex<BrokerState>>,
    observation: &SessionObservation,
    observer: &ObserverCallState,
    message: String,
) {
    tracing::warn!(
        sequence = observation.sequence,
        owner = observer.owner.as_str(),
        generation = observer.generation,
        %message,
        "session observation listener failed"
    );
    let mut state = state.lock().expect("observation broker lock");
    if state.diagnostics.len() == MAX_RETAINED_DIAGNOSTICS {
        state.diagnostics.pop_front();
    }
    state.diagnostics.push_back(ObservationDiagnostic {
        sequence: observation.sequence,
        owner: observer.owner.clone(),
        generation: observer.generation,
        message,
    });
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
        .unwrap_or_else(|| "non-string panic payload".to_string())
}

/// Exact registration identity retained for exclusion and quiescent recovery.
pub struct ObservationRegistration {
    broker: SessionObservationBroker,
    entry: Arc<ObserverEntry>,
    retired: bool,
}

impl ObservationRegistration {
    #[must_use]
    pub fn owner(&self) -> &ObservationOwner {
        &self.entry.calls.owner
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.entry.generation
    }

    /// Excludes this exact registration from new snapshots and drains accepted calls.
    pub async fn retire(mut self) {
        self.broker.retire(&self.entry);
        self.entry.calls.wait_drained().await;
        self.retired = true;
    }
}

impl Drop for ObservationRegistration {
    fn drop(&mut self) {
        if !self.retired {
            self.broker.retire(&self.entry);
        }
    }
}

#[derive(Debug, Default)]
struct PublisherState {
    run_id: String,
    turn: Option<u32>,
    model_attempt: Option<u32>,
    model_attempt_preallocated: bool,
    stream_tool_calls: BTreeMap<usize, String>,
}

/// Agent-bound publisher that snapshots event lineage at acceptance time.
#[derive(Clone, Debug)]
pub(crate) struct ObservationPublisher {
    broker: SessionObservationBroker,
    session_id: Arc<str>,
    agent_id: Arc<str>,
    parent_agent_id: Option<Arc<str>>,
    command_invocation: Option<Arc<str>>,
    isolated_activity: bool,
    state: Arc<Mutex<PublisherState>>,
}

impl ObservationPublisher {
    pub(crate) fn new(
        broker: SessionObservationBroker,
        session_id: impl Into<Arc<str>>,
        agent_id: impl Into<Arc<str>>,
        parent_agent_id: Option<impl Into<Arc<str>>>,
    ) -> Self {
        Self {
            broker,
            session_id: session_id.into(),
            agent_id: agent_id.into(),
            parent_agent_id: parent_agent_id.map(Into::into),
            command_invocation: None,
            isolated_activity: false,
            state: Arc::new(Mutex::new(PublisherState::default())),
        }
    }

    pub(crate) fn broker(&self) -> &SessionObservationBroker {
        &self.broker
    }

    pub(crate) fn agent_id(&self) -> &str {
        &self.agent_id
    }

    fn new_activity(&self) -> Self {
        Self {
            broker: self.broker.clone(),
            session_id: Arc::clone(&self.session_id),
            agent_id: Arc::clone(&self.agent_id),
            parent_agent_id: self.parent_agent_id.clone(),
            command_invocation: self.command_invocation.clone(),
            isolated_activity: true,
            state: Arc::new(Mutex::new(PublisherState {
                run_id: self.broker.allocate_run_id(&self.agent_id),
                ..PublisherState::default()
            })),
        }
    }

    fn activity_id(&self) -> String {
        self.state
            .lock()
            .expect("observation publisher lock")
            .run_id
            .clone()
    }

    pub(crate) fn publish(&self, event: SessionEvent) {
        let source = self.source_for(&event);
        self.broker.accept(source, event);
    }

    fn source_for(&self, event: &SessionEvent) -> SessionObservationSource {
        let mut state = self.state.lock().expect("observation publisher lock");
        if matches!(event, SessionEvent::Run(RunEvent::ExecutionStarted(_))) {
            if !self.isolated_activity || state.run_id.is_empty() {
                state.run_id = self.broker.allocate_run_id(&self.agent_id);
            }
            state.turn = None;
            state.model_attempt = None;
            state.model_attempt_preallocated = false;
            state.stream_tool_calls.clear();
        }
        match event {
            SessionEvent::Turn(
                TurnEvent::Started { turn }
                | TurnEvent::Completed { turn, .. }
                | TurnEvent::ModelRequestStarted { turn, .. }
                | TurnEvent::ModelResponseStarted { turn, .. },
            ) if state.turn != Some(*turn) => {
                state.turn = Some(*turn);
                state.model_attempt = None;
                state.model_attempt_preallocated = false;
                state.stream_tool_calls.clear();
            }
            _ => {}
        }
        if matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModelRequestStarted { .. })
        ) {
            if state.model_attempt.is_none() {
                state.model_attempt = Some(1);
            } else if !state.model_attempt_preallocated {
                state.model_attempt = Some(state.model_attempt.unwrap_or(1).saturating_add(1));
            }
            state.model_attempt_preallocated = false;
        } else if matches!(event, SessionEvent::Run(RunEvent::ModelRetryScheduled(_))) {
            state.model_attempt = Some(state.model_attempt.unwrap_or(1).saturating_add(1));
            state.model_attempt_preallocated = true;
            state.stream_tool_calls.clear();
        } else if matches!(event, SessionEvent::Run(RunEvent::ModelAttemptReset(_))) {
            state.model_attempt_preallocated = false;
            state.stream_tool_calls.clear();
        }
        if let SessionEvent::Stream(StreamEvent::ContentBlockStart {
            index,
            id: Some(id),
            name: Some(_),
            ..
        }) = event
        {
            state.stream_tool_calls.insert(*index, id.clone());
        }
        if state.run_id.is_empty() {
            state.run_id = self.broker.allocate_run_id(&self.agent_id);
        }
        let tool_call_id = tool_call_id(event, &state);
        if let SessionEvent::Stream(StreamEvent::ContentBlockStop { index }) = event {
            state.stream_tool_calls.remove(index);
        }
        SessionObservationSource {
            session_id: self.session_id.to_string(),
            run_id: state.run_id.clone(),
            agent_id: self.agent_id.to_string(),
            parent_agent_id: self.parent_agent_id.as_ref().map(ToString::to_string),
            command_invocation: self.command_invocation.clone(),
            turn: state.turn,
            model_attempt: state.model_attempt,
            tool_call_id,
        }
    }
}

fn tool_call_id(event: &SessionEvent, state: &PublisherState) -> Option<String> {
    match event {
        SessionEvent::Tool(
            ToolEvent::UserRequestReady {
                tool_call_id: id, ..
            }
            | ToolEvent::Started { id, .. }
            | ToolEvent::CompletionStatus { id, .. }
            | ToolEvent::Progress { id, .. }
            | ToolEvent::Styled { id, .. },
        ) => Some(id.clone()),
        SessionEvent::Tool(ToolEvent::Finished(tool)) => Some(tool.id.clone()),
        SessionEvent::Tool(ToolEvent::OutputDelta(delta)) => Some(delta.tool_call_id.clone()),
        SessionEvent::Tool(ToolEvent::ResultCompacted(compaction)) => {
            compaction.tool_call_id.clone()
        }
        SessionEvent::Plan(PlanEvent::Submitted { id, .. } | PlanEvent::Updated { id, .. }) => {
            Some(id.clone())
        }
        SessionEvent::Stream(StreamEvent::ContentBlockStart { id, name, .. }) if name.is_some() => {
            id.clone()
        }
        SessionEvent::Stream(
            StreamEvent::InputJsonDelta { index, .. } | StreamEvent::ContentBlockStop { index },
        ) => state.stream_tool_calls.get(index).cloned(),
        _ => None,
    }
}

/// Agent-scoped event ingress for tools and frontend adapters.
#[derive(Clone, Debug)]
pub struct SessionEventEmitter {
    publisher: ObservationPublisher,
}

impl SessionEventEmitter {
    /// Retains command attribution when a callback acquires another tool snapshot.
    #[must_use]
    pub fn command_invocation(&self) -> Option<Arc<str>> {
        self.publisher.command_invocation.clone()
    }

    /// Attributes this activity and its nested tools to an accepted command.
    #[must_use]
    pub fn with_command_invocation(mut self, invocation: Option<Arc<str>>) -> Self {
        self.publisher.command_invocation = invocation;
        self
    }

    /// Publishes an isolated non-model activity on the existing session broker.
    #[must_use]
    pub fn activity(broker: SessionObservationBroker, session_id: String, owner: String) -> Self {
        Self::new(ObservationPublisher::new(
            broker,
            session_id,
            owner,
            None::<String>,
        ))
        .new_activity()
    }

    /// Installs the standard tool event publishers for this activity.
    pub fn attach(&self, context: &mimir_tools::ToolContext) {
        context.extensions.insert(self.clone());
        let events = self.clone();
        context
            .extensions
            .insert(mimir_tools::ask_user::RequestPublisher(Arc::new(
                move |tool_call_id, request| {
                    events.emit(SessionEvent::Tool(crate::ToolEvent::UserRequestReady {
                        tool_call_id,
                        request,
                    }));
                },
            )));
        let events = self.clone();
        let tool_call_id = context.tool_call_id.clone();
        context
            .extensions
            .insert(mimir_tools::ToolUpdateEmitter::new(move |update| {
                let Some(id) = &tool_call_id else {
                    return;
                };
                let event = match update {
                    mimir_tools::ToolUpdate::Progress(text) => crate::ToolEvent::Progress {
                        id: id.clone(),
                        text,
                    },
                    mimir_tools::ToolUpdate::Output { stream, bytes } => {
                        crate::ToolEvent::OutputDelta(mimir_tools::ShellOutputDelta {
                            tool_call_id: id.clone(),
                            stream,
                            bytes,
                        })
                    }
                    mimir_tools::ToolUpdate::Style(style) => crate::ToolEvent::Styled {
                        id: id.clone(),
                        style,
                    },
                };
                events.emit(SessionEvent::Tool(event));
            }));
    }

    pub(crate) fn new(publisher: ObservationPublisher) -> Self {
        Self { publisher }
    }

    /// Creates an isolated activity lineage on the same session broker.
    pub(crate) fn new_activity(&self) -> Self {
        Self::new(self.publisher.new_activity())
    }

    pub(crate) fn activity_id(&self) -> String {
        self.publisher.activity_id()
    }

    /// Accepts one event into the session's sole ordered observation broker.
    pub fn emit(&self, event: SessionEvent) {
        self.publisher.publish(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn command_provenance_survives_nested_activities_without_changing_owner() {
        let broker = SessionObservationBroker::new();
        let plain = SessionEventEmitter::activity(broker, "session".into(), "plugin".into());
        let first = plain
            .clone()
            .with_command_invocation(Some("command-first".into()));
        let second = plain
            .clone()
            .with_command_invocation(Some("command-second".into()));
        let event = SessionEvent::Turn(TurnEvent::Started { turn: 1 });
        let nested = first.new_activity().publisher.source_for(&event);
        assert_eq!(nested.agent_id, "plugin");
        assert_eq!(nested.command_invocation.as_deref(), Some("command-first"));
        assert_eq!(
            second.new_activity().command_invocation().as_deref(),
            Some("command-second")
        );
        assert!(plain.new_activity().command_invocation().is_none());
    }

    #[tokio::test]
    async fn attached_tool_updates_preserve_identity_order_and_close_before_late_output() {
        let broker = SessionObservationBroker::new();
        let observed = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&observed);
        let _registration = broker.observe(ObservationOwner::native("updates"), move |event| {
            let captured = Arc::clone(&captured);
            async move {
                captured.lock().unwrap().push(event.event);
                Ok(())
            }
        });
        let emitter =
            SessionEventEmitter::activity(broker.clone(), "session".into(), "agent".into());
        let context = mimir_tools::ToolContext {
            working_dir: std::path::PathBuf::from("."),
            session_id: "session".into(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            tool_call_id: Some("tool-7".into()),
            invocation_id: Some("invocation-7".into()),
            invocation_deadline: None,
            session_mode: mimir_types::SessionMode::Build,
            tool_runtime: mimir_tools::ToolRuntimeState::default(),
            extensions: mimir_tools::Extensions::default(),
        };
        emitter.attach(&context);
        context.report_progress("building");
        context.report_output(mimir_tools::ShellOutputStream::Stdout, b"chunk".to_vec());
        context
            .extensions
            .get::<mimir_tools::ToolUpdateEmitter>()
            .unwrap()
            .close();
        context.report_progress("late");
        broker.drain().await;

        let observed = observed.lock().unwrap();
        assert!(matches!(
            &observed[0],
            SessionEvent::Tool(ToolEvent::Progress { id, text })
                if id == "tool-7" && text == "building"
        ));
        assert!(matches!(
            &observed[1],
            SessionEvent::Tool(ToolEvent::OutputDelta(delta))
                if delta.tool_call_id == "tool-7" && delta.bytes == b"chunk"
        ));
        assert_eq!(observed.len(), 2);
    }

    fn source(run: &str) -> SessionObservationSource {
        SessionObservationSource {
            session_id: "session".to_string(),
            run_id: run.to_string(),
            agent_id: "agent".to_string(),
            parent_agent_id: None,
            command_invocation: None,
            turn: Some(1),
            model_attempt: Some(1),
            tool_call_id: None,
        }
    }

    #[tokio::test]
    async fn broker_orders_no_drop_events_and_isolates_observer_failure() {
        let broker = SessionObservationBroker::new();
        let observed = Arc::new(Mutex::new(Vec::new()));
        let first = Arc::clone(&observed);
        let _first = broker.observe(ObservationOwner::native("first"), move |event| {
            let first = Arc::clone(&first);
            async move {
                first
                    .lock()
                    .unwrap()
                    .push((event.sequence, event.event.kind()));
                Ok(())
            }
        });
        let _failing = broker.observe(ObservationOwner::native("failing"), |_| async {
            Err("observer failed".to_string())
        });
        for index in 0..600 {
            broker.accept(
                source("run"),
                SessionEvent::Stream(StreamEvent::TextDelta {
                    index,
                    text: "x".to_string(),
                }),
            );
        }
        broker.drain().await;

        let observed = observed.lock().unwrap();
        assert_eq!(observed.len(), 600);
        assert!(observed.iter().enumerate().all(|(index, event)| {
            event.0 == u64::try_from(index + 1).unwrap() && event.1 == "text_delta"
        }));
        drop(observed);
        let diagnostics = broker.take_diagnostics();
        assert_eq!(diagnostics.len(), MAX_RETAINED_DIAGNOSTICS);
        assert_eq!(diagnostics.first().unwrap().sequence, 345);
        assert_eq!(diagnostics.last().unwrap().sequence, 600);
        assert!(diagnostics.iter().all(|failure| {
            failure.owner == ObservationOwner::native("failing")
                && failure.message == "observer failed"
        }));
    }

    #[tokio::test]
    async fn retirement_drains_an_event_accepted_before_the_worker_yields() {
        let broker = SessionObservationBroker::new();
        let calls = Arc::new(AtomicUsize::new(0));
        let observer = broker.observe(ObservationOwner::native("retiring"), {
            let calls = Arc::clone(&calls);
            move |_| {
                let calls = Arc::clone(&calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            }
        });

        broker.accept(
            source("run"),
            SessionEvent::Run(RunEvent::Status("accepted".into())),
        );
        observer.retire().await;

        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn drain_waits_for_blocked_callback_after_registration_retirement() {
        let broker = SessionObservationBroker::new();
        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let registration = broker.observe(ObservationOwner::native("retiring"), {
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            move |_| {
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(())
                }
            }
        });

        broker.accept(
            source("run"),
            SessionEvent::Run(RunEvent::Status("blocked".into())),
        );
        started.notified().await;

        let retiring = tokio::spawn(registration.retire());
        while broker
            .core
            .state
            .lock()
            .unwrap()
            .retiring_observers
            .is_empty()
        {
            tokio::task::yield_now().await;
        }
        let mut draining = tokio::spawn({
            let broker = broker.clone();
            async move { broker.drain().await }
        });
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), &mut draining)
                .await
                .is_err(),
            "drain must retain callbacks accepted before registration retirement"
        );

        release.notify_one();
        tokio::time::timeout(std::time::Duration::from_secs(2), draining)
            .await
            .expect("drain should finish after callback release")
            .expect("drain task should not panic");
        tokio::time::timeout(std::time::Duration::from_secs(2), retiring)
            .await
            .expect("registration retirement should finish")
            .expect("retirement task should not panic");
    }

    #[tokio::test]
    async fn bounded_observer_overflow_is_fail_stop_without_losing_survivor_events() {
        let broker = SessionObservationBroker::new();
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());

        let bounded_calls = Arc::new(AtomicUsize::new(0));
        let failed = Arc::new(Mutex::new(Vec::new()));
        let _bounded = broker.observe_fail_stop(
            ObservationOwner::guest("plugin", "activation"),
            2,
            {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                let calls = Arc::clone(&bounded_calls);
                move |_| {
                    let entered = Arc::clone(&entered);
                    let release = Arc::clone(&release);
                    let calls = Arc::clone(&calls);
                    async move {
                        if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                            entered.notify_one();
                            release.notified().await;
                        }
                        Ok(())
                    }
                }
            },
            {
                let failed = Arc::clone(&failed);
                move |message| failed.lock().unwrap().push(message)
            },
        );
        let survivor_calls = Arc::new(AtomicUsize::new(0));
        let _survivor = broker.observe(ObservationOwner::native("survivor"), {
            let calls = Arc::clone(&survivor_calls);
            move |_| {
                let calls = Arc::clone(&calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            }
        });

        for status in ["one", "two", "overflow"] {
            broker.accept(
                source("run"),
                SessionEvent::Run(RunEvent::Status(status.to_string())),
            );
        }
        entered.notified().await;
        assert_eq!(failed.lock().unwrap().len(), 1);
        assert!(failed.lock().unwrap()[0].contains("capacity 2 exhausted"));

        release.notify_waiters();
        broker.drain().await;
        assert_eq!(survivor_calls.load(Ordering::SeqCst), 3);
        assert_eq!(
            broker
                .take_diagnostics()
                .iter()
                .filter(|diagnostic| diagnostic.message.contains("capacity 2 exhausted"))
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn after_drain_work_is_ordered_between_earlier_and_later_observations() {
        let broker = SessionObservationBroker::new();
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let order = Arc::new(Mutex::new(Vec::new()));
        let _registration = broker.observe(ObservationOwner::native("ordered"), {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            let order = Arc::clone(&order);
            move |observation| {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                let order = Arc::clone(&order);
                async move {
                    let SessionEvent::Run(RunEvent::Status(label)) = observation.event else {
                        panic!("unexpected observation");
                    };
                    if label == "before" {
                        entered.notify_one();
                        release.notified().await;
                    }
                    order.lock().unwrap().push(label);
                    Ok(())
                }
            }
        });

        broker.accept(
            source("run"),
            SessionEvent::Run(RunEvent::Status("before".into())),
        );
        entered.notified().await;
        broker.enqueue_after_drain({
            let order = Arc::clone(&order);
            move || order.lock().unwrap().push("rebuilt".to_string())
        });
        broker.accept(
            source("run"),
            SessionEvent::Run(RunEvent::Status("after".into())),
        );

        assert!(order.lock().unwrap().is_empty());
        release.notify_one();
        broker.drain().await;
        assert_eq!(&*order.lock().unwrap(), &["before", "rebuilt", "after"]);
    }

    #[tokio::test]
    async fn broker_waits_for_every_matching_observer_before_advancing() {
        let broker = SessionObservationBroker::new();
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let blocked_calls = Arc::new(AtomicUsize::new(0));
        let _blocked = broker.observe(ObservationOwner::native("blocked"), {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            let blocked_calls = Arc::clone(&blocked_calls);
            move |_| {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                let blocked_calls = Arc::clone(&blocked_calls);
                async move {
                    if blocked_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                        entered.notify_one();
                        release.notified().await;
                    }
                    Ok(())
                }
            }
        });
        let (healthy_tx, mut healthy_rx) = mpsc::unbounded_channel();
        let _healthy = broker.observe(ObservationOwner::native("healthy"), move |observation| {
            let healthy_tx = healthy_tx.clone();
            async move {
                healthy_tx.send(observation.sequence).unwrap();
                Ok(())
            }
        });

        broker.accept(
            source("run"),
            SessionEvent::Run(RunEvent::Status("one".into())),
        );
        broker.accept(
            source("run"),
            SessionEvent::Run(RunEvent::Status("two".into())),
        );
        entered.notified().await;

        assert_eq!(
            tokio::time::timeout(std::time::Duration::from_secs(1), healthy_rx.recv())
                .await
                .expect("every matching observer must be attempted")
                .unwrap(),
            1
        );
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), healthy_rx.recv())
                .await
                .is_err(),
            "sequence two must wait until every sequence-one observer settles"
        );
        assert_eq!(blocked_calls.load(Ordering::SeqCst), 1);

        release.notify_one();
        broker.drain().await;
        assert_eq!(healthy_rx.recv().await.unwrap(), 2);
        assert_eq!(blocked_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn dispatch_snapshots_add_remove_and_retirement_drains_accepted_calls() {
        let broker = SessionObservationBroker::new();
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let observer = broker.observe(ObservationOwner::native("slow"), {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            let calls = Arc::clone(&calls);
            move |_| {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                let calls = Arc::clone(&calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    entered.notify_one();
                    release.notified().await;
                    Ok(())
                }
            }
        });
        broker.accept(
            source("run"),
            SessionEvent::Run(RunEvent::Status("one".into())),
        );
        entered.notified().await;
        let retirement = tokio::spawn(observer.retire());
        tokio::task::yield_now().await;
        assert!(!retirement.is_finished());
        broker.accept(
            source("run"),
            SessionEvent::Run(RunEvent::Status("two".into())),
        );
        release.notify_waiters();
        retirement.await.unwrap();
        broker.drain().await;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn mid_dispatch_registration_starts_with_the_next_snapshot() {
        let broker = SessionObservationBroker::new();
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let slow_calls = Arc::new(AtomicUsize::new(0));
        let _slow = broker.observe(ObservationOwner::native("slow"), {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            let slow_calls = Arc::clone(&slow_calls);
            move |_| {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                let slow_calls = Arc::clone(&slow_calls);
                async move {
                    if slow_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                        entered.notify_one();
                        release.notified().await;
                    }
                    Ok(())
                }
            }
        });
        broker.accept(
            source("run"),
            SessionEvent::Run(RunEvent::Status("one".into())),
        );
        entered.notified().await;
        let later_calls = Arc::new(AtomicUsize::new(0));
        let _later = broker.observe(ObservationOwner::native("later"), {
            let calls = Arc::clone(&later_calls);
            move |_| {
                let calls = Arc::clone(&calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            }
        });
        release.notify_waiters();
        broker.drain().await;
        assert_eq!(later_calls.load(Ordering::SeqCst), 0);
        broker.accept(
            source("run"),
            SessionEvent::Run(RunEvent::Status("two".into())),
        );
        release.notify_waiters();
        broker.drain().await;
        assert_eq!(later_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn observer_panics_are_diagnostic_and_do_not_stop_survivors() {
        let broker = SessionObservationBroker::new();
        let _filter_panic = broker.observe_matching(
            ObservationOwner::native("filter-panic"),
            |_, _| panic!("filter boom"),
            |_| async { Ok(()) },
        );
        let _callback_panic = broker
            .observe(ObservationOwner::native("callback-panic"), |_| async {
                panic!("callback boom")
            });
        let healthy_calls = Arc::new(AtomicUsize::new(0));
        let _healthy = broker.observe(ObservationOwner::native("healthy"), {
            let calls = Arc::clone(&healthy_calls);
            move |_| {
                let calls = Arc::clone(&calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            }
        });

        for status in ["one", "two"] {
            broker.accept(
                source("run"),
                SessionEvent::Run(RunEvent::Status(status.to_string())),
            );
        }
        broker.drain().await;

        assert_eq!(healthy_calls.load(Ordering::SeqCst), 2);
        let diagnostics = broker.take_diagnostics();
        assert_eq!(diagnostics.len(), 4);
        assert!(diagnostics.iter().any(|diagnostic| {
            diagnostic.owner == ObservationOwner::native("filter-panic")
                && diagnostic.message.contains("filter boom")
        }));
        assert!(diagnostics.iter().any(|diagnostic| {
            diagnostic.owner == ObservationOwner::native("callback-panic")
                && diagnostic.message.contains("callback boom")
        }));
    }

    #[test]
    fn publisher_assigns_stable_complete_lineage_across_retries_and_rebuilds() {
        let broker = SessionObservationBroker::new();
        let first = ObservationPublisher::new(broker.clone(), "session", "agent", None::<String>);
        let rebuilt = ObservationPublisher::new(broker.clone(), "session", "agent", None::<String>);

        let first_run = first.source_for(&SessionEvent::Run(RunEvent::Status("first".into())));
        let rebuilt_run = rebuilt.source_for(&SessionEvent::Run(RunEvent::Status("second".into())));
        assert_ne!(first_run.run_id, rebuilt_run.run_id);

        let request = SessionEvent::Turn(TurnEvent::ModelRequestStarted {
            model: "test-model".to_string(),
            reasoning_effort: None,
            turn: 7,
            message_count: 0,
            token_estimate: 0,
            system_prompt_tokens: 0,
            tool_definitions_tokens: 0,
            conversation_history_tokens: 0,
            tool_results_tokens: 0,
            attachments_tokens: 0,
            request_local_guidance: Vec::new(),
            acceptance_pack_ids: Vec::new(),
            workspace_revision: 0,
            current_validation_count: 0,
            stale_validation_count: 0,
            stable_instructions_hash: String::new(),
            tool_schema_hash: String::new(),
            prompt_cache_key_hash: None,
            provider_session_id_hash: None,
        });
        let request_source = first.source_for(&request);
        assert_eq!(request_source.turn, Some(7));
        assert_eq!(request_source.model_attempt, Some(1));

        let retry_source = first.source_for(&SessionEvent::Run(RunEvent::ModelRetryScheduled(
            crate::events::ModelRetryScheduled {
                attempt: 2,
                max_attempts: 3,
                delay: std::time::Duration::ZERO,
                retry_after: None,
                reason: "transport".to_string(),
            },
        )));
        assert_eq!(retry_source.model_attempt, Some(2));

        let scheduled_request_source = first.source_for(&request);
        assert_eq!(scheduled_request_source.model_attempt, Some(2));
        let overflow_request_source = first.source_for(&request);
        assert_eq!(overflow_request_source.model_attempt, Some(3));

        let plan_source = first.source_for(&SessionEvent::Plan(PlanEvent::Submitted {
            id: "submit-tool".to_string(),
            session_id: "session".to_string(),
            plan: mimir_types::PlanProposal {
                name: "Plan".to_string(),
                tabs: Vec::new(),
                delivery_steps: Vec::new(),
            },
        }));
        assert_eq!(plan_source.tool_call_id.as_deref(), Some("submit-tool"));

        let child =
            ObservationPublisher::new(broker, "session", "child", Some("agent".to_string()));
        let child_source = child.source_for(&SessionEvent::Tool(ToolEvent::CompletionStatus {
            id: "child-tool".to_string(),
            is_error: false,
        }));
        assert_eq!(child_source.parent_agent_id.as_deref(), Some("agent"));
        assert_eq!(child_source.tool_call_id.as_deref(), Some("child-tool"));
    }
}
