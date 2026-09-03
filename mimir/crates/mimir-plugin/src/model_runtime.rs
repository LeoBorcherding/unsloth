use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

use mimir_runtime::{ServiceKey, UseGate};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

use crate::agent_interception::{
    ModelRequest, ModelStreamEvent, ProviderFailure, StopReason, Usage,
};

pub const MODEL_RUNTIME_SERVICE: ServiceKey<ModelRuntimeService> =
    ServiceKey::new("mimir.model-runtime");

pub const MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES: usize = 4;
pub const MODEL_RUNTIME_STREAM_CAPACITY: usize = 64;
pub const MODEL_RUNTIME_MAX_PULL_EVENTS: u32 = 32;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelCapabilities {
    pub streaming: bool,
    pub tool_use: bool,
    pub vision: bool,
    pub thinking: bool,
    pub system_prompt: bool,
    pub caching: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelDescriptor {
    pub id: String,
    pub name: Option<String>,
    pub context_window: Option<u64>,
    pub max_output_tokens: Option<u32>,
    pub capabilities: ModelCapabilities,
}

#[derive(Clone, Debug)]
pub enum ModelTerminal {
    End(StopReason),
    Cancelled,
    Deadline,
    Lagged,
    Failed(ProviderFailure),
}

#[derive(Clone, Debug)]
pub enum ModelPull {
    Pending,
    Events(Vec<ModelStreamEvent>),
    Terminal(ModelTerminal),
}

#[derive(Clone, Default)]
pub struct ModelCancellation {
    inner: Arc<ModelCancellationInner>,
}

#[derive(Default)]
struct ModelCancellationInner {
    cancelled: AtomicBool,
    notify: Notify,
}

impl ModelCancellation {
    pub fn cancel(&self) {
        if !self.inner.cancelled.swap(true, Ordering::AcqRel) {
            self.inner.notify.notify_waiters();
        }
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::Acquire)
    }

    pub async fn cancelled(&self) {
        loop {
            let notified = self.inner.notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

#[derive(Clone)]
pub struct ModelCallContext {
    pub plugin_id: String,
    pub activation_id: String,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub cancellation: ModelCancellation,
    pub(crate) parent_cancelled: Option<Arc<AtomicBool>>,
    pub(crate) gate: Option<UseGate>,
}

impl ModelCallContext {
    fn is_cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
            || self
                .parent_cancelled
                .as_ref()
                .is_some_and(|cancelled| cancelled.load(Ordering::Acquire))
            || self.gate.as_ref().is_some_and(|gate| !gate.is_accepting())
    }

    async fn cancelled(&self) {
        loop {
            if self.is_cancelled() {
                return;
            }
            tokio::select! {
                () = self.cancellation.cancelled() => return,
                () = self.gate_closed() => return,
                () = tokio::time::sleep(std::time::Duration::from_millis(10)) => {}
            }
        }
    }

    async fn gate_closed(&self) {
        match &self.gate {
            Some(gate) => gate.closed().await,
            None => std::future::pending().await,
        }
    }
}

pub struct ModelEventStream {
    next: Box<dyn FnMut() -> Pin<Box<dyn Future<Output = Option<ModelStreamEvent>> + Send>> + Send>,
}

impl ModelEventStream {
    #[must_use]
    pub fn new<F, Fut>(mut next: F) -> Self
    where
        F: FnMut() -> Fut + Send + 'static,
        Fut: Future<Output = Option<ModelStreamEvent>> + Send + 'static,
    {
        Self {
            next: Box::new(move || Box::pin(next())),
        }
    }

    async fn next(&mut self) -> Option<ModelStreamEvent> {
        (self.next)().await
    }
}

type StartFuture = Pin<Box<dyn Future<Output = Result<ModelEventStream, ProviderFailure>> + Send>>;
type StartInference = dyn Fn(ModelRequest, ModelCallContext) -> StartFuture + Send + Sync + 'static;

struct RuntimeSnapshot {
    catalog: Arc<[ModelDescriptor]>,
    start: Arc<StartInference>,
}

#[derive(Clone)]
pub struct ModelRuntimeService {
    snapshot: Arc<RwLock<Arc<RuntimeSnapshot>>>,
    concurrency: Arc<Semaphore>,
}

impl std::fmt::Debug for ModelRuntimeService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelRuntimeService")
            .field("models", &self.catalog().len())
            .finish_non_exhaustive()
    }
}

impl ModelRuntimeService {
    #[must_use]
    pub fn new<F, Fut>(catalog: Vec<ModelDescriptor>, start: F) -> Self
    where
        F: Fn(ModelRequest, ModelCallContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ModelEventStream, ProviderFailure>> + Send + 'static,
    {
        Self {
            snapshot: Arc::new(RwLock::new(Arc::new(RuntimeSnapshot {
                catalog: catalog.into(),
                start: Arc::new(move |request, context| Box::pin(start(request, context))),
            }))),
            concurrency: Arc::new(Semaphore::new(MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES)),
        }
    }

    #[must_use]
    pub fn catalog(&self) -> Vec<ModelDescriptor> {
        self.snapshot().catalog.to_vec()
    }

    pub fn replace_with(&self, replacement: &Self) {
        *self
            .snapshot
            .write()
            .expect("Model Runtime snapshot is available") = replacement.snapshot();
    }

    fn snapshot(&self) -> Arc<RuntimeSnapshot> {
        self.snapshot
            .read()
            .expect("Model Runtime snapshot is available")
            .clone()
    }

    pub(crate) fn infer(
        &self,
        request: ModelRequest,
        context: ModelCallContext,
        runtime: &tokio::runtime::Handle,
    ) -> Result<ModelInference, String> {
        let snapshot = self.snapshot();
        if !snapshot
            .catalog
            .iter()
            .any(|model| model.id == request.model)
        {
            return Err(format!(
                "model `{}` is not in the sanitized catalog",
                request.model
            ));
        }
        if context.cancellation.is_cancelled() {
            return Err("model inference is already cancelled".to_string());
        }
        if context
            .deadline
            .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            return Err("model inference deadline has expired".to_string());
        }

        if context.is_cancelled() {
            return Err("model inference is already cancelled".to_string());
        }
        let permit = Arc::clone(&self.concurrency)
            .try_acquire_owned()
            .map_err(|_| "Model Runtime inference limit reached".to_string())?;
        let state = Arc::new(Mutex::new(InferenceState::default()));
        let completion = Arc::new(InferenceCompletion::default());
        let inference = ModelInference {
            state: Arc::clone(&state),
            cancellation: context.cancellation.clone(),
            completion: Arc::clone(&completion),
        };
        let start = Arc::clone(&snapshot.start);
        runtime.spawn(run_inference(
            request, context, start, permit, state, completion,
        ));
        Ok(inference)
    }
}

#[derive(Default)]
struct InferenceState {
    events: VecDeque<ModelStreamEvent>,
    usage: Option<Usage>,
    terminal: Option<ModelTerminal>,
}
#[derive(Default)]
struct InferenceCompletion {
    finished: AtomicBool,
    notify: Notify,
}

impl InferenceCompletion {
    fn finish(&self) {
        self.finished.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    async fn wait(&self) {
        while !self.finished.load(Ordering::Acquire) {
            let notified = self.notify.notified();
            if self.finished.load(Ordering::Acquire) {
                break;
            }
            notified.await;
        }
    }
}

pub(crate) struct ModelInference {
    state: Arc<Mutex<InferenceState>>,
    cancellation: ModelCancellation,
    completion: Arc<InferenceCompletion>,
}

impl ModelInference {
    pub(crate) fn pull(&self, limit: u32) -> Result<ModelPull, String> {
        if limit == 0 || limit > MODEL_RUNTIME_MAX_PULL_EVENTS {
            return Err(format!(
                "model stream pull limit must be between 1 and {MODEL_RUNTIME_MAX_PULL_EVENTS}"
            ));
        }
        let mut state = self
            .state
            .lock()
            .map_err(|_| "model inference state is unavailable".to_string())?;
        let count = usize::try_from(limit)
            .unwrap_or(usize::MAX)
            .min(state.events.len());
        if count != 0 {
            return Ok(ModelPull::Events(state.events.drain(..count).collect()));
        }
        Ok(state
            .terminal
            .clone()
            .map_or(ModelPull::Pending, ModelPull::Terminal))
    }

    pub(crate) fn cancel(&self) {
        self.cancellation.cancel();
    }

    pub(crate) fn usage(&self) -> Option<Usage> {
        self.state.lock().ok().and_then(|state| state.usage.clone())
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.completion.finished.load(Ordering::Acquire)
    }

    pub(crate) async fn shutdown(&self) {
        self.cancel();
        self.completion.wait().await;
    }
}

impl Drop for ModelInference {
    fn drop(&mut self) {
        self.cancel();
    }
}

async fn run_inference(
    request: ModelRequest,
    context: ModelCallContext,
    start: Arc<StartInference>,
    _permit: OwnedSemaphorePermit,
    state: Arc<Mutex<InferenceState>>,
    completion: Arc<InferenceCompletion>,
) {
    let terminal = async {
        let mut stream = select_with_context(&context, start(request, context.clone())).await??;
        let mut stop_reason = StopReason::EndTurn;

        loop {
            let event = match select_with_context(&context, stream.next()).await? {
                Some(event) => sanitize_event(event),
                None => return Ok(ModelTerminal::End(stop_reason)),
            };
            match &event {
                ModelStreamEvent::MessageDelta(delta) => {
                    if let Some(reason) = &delta.stop_reason {
                        stop_reason = reason.clone();
                    }
                    if let Some(usage) = &delta.usage {
                        if let Ok(mut state) = state.lock() {
                            state.usage = Some(usage.clone());
                        }
                    }
                }
                ModelStreamEvent::Error(failure) => {
                    return Ok(ModelTerminal::Failed(failure.clone()));
                }
                ModelStreamEvent::MessageStop => {
                    push_event(&state, event, &context.cancellation)?;
                    return Ok(ModelTerminal::End(stop_reason));
                }
                _ => {}
            }
            push_event(&state, event, &context.cancellation)?;
        }
    }
    .await;

    let terminal = match terminal {
        Ok(terminal) => terminal,
        Err(ContextOutcome::Cancelled) => ModelTerminal::Cancelled,
        Err(ContextOutcome::Deadline) => ModelTerminal::Deadline,
        Err(ContextOutcome::Lagged) => ModelTerminal::Lagged,
        Err(ContextOutcome::Failed(failure)) => ModelTerminal::Failed(failure),
    };
    let terminal = sanitize_terminal(terminal);
    if let Ok(mut state) = state.lock() {
        state.terminal = Some(terminal);
    }

    completion.finish();
}

enum ContextOutcome {
    Cancelled,
    Deadline,
    Lagged,
    Failed(ProviderFailure),
}

impl From<ProviderFailure> for ContextOutcome {
    fn from(failure: ProviderFailure) -> Self {
        Self::Failed(failure)
    }
}

async fn select_with_context<T>(
    context: &ModelCallContext,
    future: impl Future<Output = T>,
) -> Result<T, ContextOutcome> {
    if let Some(deadline) = context.deadline {
        tokio::select! {
            biased;
            () = tokio::time::sleep_until(deadline) => Err(ContextOutcome::Deadline),
            () = context.cancelled() => Err(ContextOutcome::Cancelled),
            output = future => Ok(output),
        }
    } else {
        tokio::select! {
            biased;
            () = context.cancelled() => Err(ContextOutcome::Cancelled),
            output = future => Ok(output),
        }
    }
}
fn sanitize_terminal(terminal: ModelTerminal) -> ModelTerminal {
    match terminal {
        ModelTerminal::Failed(failure) => ModelTerminal::Failed(sanitize_failure(failure)),
        terminal => terminal,
    }
}

fn sanitize_event(event: ModelStreamEvent) -> ModelStreamEvent {
    match event {
        ModelStreamEvent::MessageDelta(mut delta) => {
            if let Some(usage) = &mut delta.usage {
                usage.provider_usage = crate::agent_interception::JsonValue {
                    root: 0,
                    nodes: vec![crate::agent_interception::JsonNode::Null],
                };
            }
            ModelStreamEvent::MessageDelta(delta)
        }
        ModelStreamEvent::Error(failure) => ModelStreamEvent::Error(sanitize_failure(failure)),
        event => event,
    }
}

fn sanitize_failure(mut failure: ProviderFailure) -> ProviderFailure {
    failure.message = match failure.kind {
        crate::agent_interception::ProviderFailureKind::Retryable => {
            "provider request temporarily failed"
        }
        crate::agent_interception::ProviderFailureKind::ContextOverflow => {
            "model context window exceeded"
        }
        crate::agent_interception::ProviderFailureKind::Fatal => "provider request failed",
    }
    .to_string();
    failure
}

fn push_event(
    state: &Arc<Mutex<InferenceState>>,
    event: ModelStreamEvent,
    cancellation: &ModelCancellation,
) -> Result<(), ContextOutcome> {
    let mut state = state.lock().map_err(|_| {
        ContextOutcome::Failed(ProviderFailure {
            kind: crate::agent_interception::ProviderFailureKind::Fatal,
            message: "model inference state is unavailable".to_string(),
            retry_after_ms: None,
        })
    })?;
    if state.events.len() >= MODEL_RUNTIME_STREAM_CAPACITY {
        cancellation.cancel();
        return Err(ContextOutcome::Lagged);
    }
    state.events.push_back(event);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_interception::{CacheAffinity, OpenaiOptions, ProviderOptions, ToolChoice};

    fn request(model: &str) -> ModelRequest {
        ModelRequest {
            model: model.to_string(),
            messages: Vec::new(),
            stable_instructions: None,
            request_local_instructions: None,
            tools: Vec::new(),
            max_tokens: 16,
            temperature: None,
            stop_sequences: Vec::new(),
            options: ProviderOptions {
                provider_turn_id: None,
                thinking_budget: None,
                reasoning_effort: None,
                cache_affinity: CacheAffinity {
                    prompt_cache_key: None,
                    provider_session_id: None,
                },
                prompt_cache_breakpoint: false,
                local_cache_prompt: false,
                tool_choice: ToolChoice::None,
                openai: OpenaiOptions {
                    reasoning_summary: None,
                    text_verbosity: None,
                    service_tier: None,
                    oauth_transport: None,
                },
            },
        }
    }

    fn descriptor(id: &str) -> ModelDescriptor {
        ModelDescriptor {
            id: id.to_string(),
            name: None,
            context_window: None,
            max_output_tokens: None,
            capabilities: ModelCapabilities {
                streaming: true,
                tool_use: false,
                vision: false,
                thinking: false,
                system_prompt: true,
                caching: false,
            },
        }
    }

    fn context(deadline: Option<tokio::time::Instant>) -> ModelCallContext {
        ModelCallContext {
            plugin_id: "com.example.plugin".to_string(),
            activation_id: "mount:1".to_string(),
            operation_id: "operation-1".to_string(),
            deadline,
            cancellation: ModelCancellation::default(),

            parent_cancelled: None,
            gate: None,
        }
    }

    async fn terminal(inference: &ModelInference) -> ModelTerminal {
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            loop {
                match inference.pull(MODEL_RUNTIME_MAX_PULL_EVENTS).unwrap() {
                    ModelPull::Pending | ModelPull::Events(_) => tokio::task::yield_now().await,
                    ModelPull::Terminal(terminal) => return terminal,
                }
            }
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn empty_catalog_is_usable_and_unknown_models_reject() {
        let service = ModelRuntimeService::new(Vec::new(), |_, _| async {
            unreachable!("empty catalog cannot start inference")
        });
        assert!(service.catalog().is_empty());
        let error = match service.infer(
            request("missing"),
            context(None),
            &tokio::runtime::Handle::current(),
        ) {
            Err(error) => error,
            Ok(_) => panic!("unknown model should be rejected"),
        };
        assert!(error.contains("sanitized catalog"));
    }

    fn tagged_service(model: &'static str, tokens: u64) -> ModelRuntimeService {
        ModelRuntimeService::new(vec![descriptor(model)], move |request, _| async move {
            let observed_tokens = if request.model == model {
                tokens
            } else {
                u64::MAX
            };
            let events = Arc::new(Mutex::new(VecDeque::from([
                ModelStreamEvent::MessageDelta(crate::agent_interception::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: Some(Usage {
                        input_tokens: observed_tokens,
                        output_tokens: 0,
                        reasoning_tokens: 0,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                        total_tokens: observed_tokens,
                        provider_usage: crate::agent_interception::JsonValue {
                            root: 0,
                            nodes: vec![crate::agent_interception::JsonNode::Null],
                        },
                    }),
                }),
                ModelStreamEvent::MessageStop,
            ])));
            Ok(ModelEventStream::new(move || {
                let event = events.lock().unwrap().pop_front();
                async move { event }
            }))
        })
    }

    #[tokio::test]
    async fn concurrent_replacement_keeps_catalog_and_executor_from_one_snapshot() {
        let old = tagged_service("old/model", 1);
        let new = tagged_service("new/model", 2);
        let service = old.clone();
        let replacing = service.clone();
        let replacement = tokio::spawn(async move {
            for index in 0..500 {
                replacing.replace_with(if index % 2 == 0 { &new } else { &old });
                tokio::task::yield_now().await;
            }
        });

        for _ in 0..500 {
            let model = service.catalog()[0].id.clone();
            let Ok(inference) = service.infer(
                request(&model),
                context(None),
                &tokio::runtime::Handle::current(),
            ) else {
                tokio::task::yield_now().await;
                continue;
            };
            assert!(matches!(
                terminal(&inference).await,
                ModelTerminal::End(StopReason::EndTurn)
            ));
            let expected = if model == "old/model" { 1 } else { 2 };
            assert_eq!(
                inference
                    .usage()
                    .expect("tagged usage is retained")
                    .input_tokens,
                expected,
                "a successful inference must use the executor paired with its catalog"
            );
        }
        replacement.await.unwrap();
    }

    #[tokio::test]
    async fn streams_usage_and_normalized_end() {
        let usage = Usage {
            input_tokens: 3,
            output_tokens: 5,
            reasoning_tokens: 0,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            total_tokens: 8,
            provider_usage: crate::agent_interception::JsonValue {
                root: 0,
                nodes: vec![crate::agent_interception::JsonNode::StringValue(
                    "raw-provider-payload".to_string(),
                )],
            },
        };
        let events = VecDeque::from([
            ModelStreamEvent::MessageDelta(crate::agent_interception::MessageDelta {
                stop_reason: Some(StopReason::EndTurn),
                usage: Some(usage.clone()),
            }),
            ModelStreamEvent::MessageStop,
        ]);
        let events = Arc::new(Mutex::new(events));
        let service = ModelRuntimeService::new(vec![descriptor("p/m")], move |_, _| {
            let events = Arc::clone(&events);
            async move {
                Ok(ModelEventStream::new(move || {
                    let event = events.lock().unwrap().pop_front();
                    async move { event }
                }))
            }
        });
        let inference = service
            .infer(
                request("p/m"),
                context(None),
                &tokio::runtime::Handle::current(),
            )
            .unwrap();

        assert!(matches!(
            terminal(&inference).await,
            ModelTerminal::End(StopReason::EndTurn)
        ));
        let observed = inference.usage().expect("usage should be retained");
        assert_eq!(observed.input_tokens, usage.input_tokens);
        assert_eq!(observed.output_tokens, usage.output_tokens);
        assert_eq!(observed.total_tokens, usage.total_tokens);

        assert!(matches!(
            observed.provider_usage.nodes.as_slice(),
            [crate::agent_interception::JsonNode::Null]
        ));
    }

    #[tokio::test]
    async fn provider_failures_are_sanitized_before_guest_observation() {
        let service = ModelRuntimeService::new(vec![descriptor("p/m")], |_, _| async {
            Err(ProviderFailure {
                kind: crate::agent_interception::ProviderFailureKind::Retryable,
                message: "raw provider body with secret".to_string(),
                retry_after_ms: Some(50),
            })
        });
        let inference = service
            .infer(
                request("p/m"),
                context(None),
                &tokio::runtime::Handle::current(),
            )
            .unwrap();
        match terminal(&inference).await {
            ModelTerminal::Failed(failure) => {
                assert_eq!(failure.message, "provider request temporarily failed");
                assert_eq!(failure.retry_after_ms, Some(50));
            }
            terminal => panic!("unexpected terminal outcome: {terminal:?}"),
        }
    }

    #[tokio::test]
    async fn cancellation_deadline_and_lag_are_terminal_and_bounded() {
        let pending = || ModelEventStream::new(|| std::future::pending());
        let service = ModelRuntimeService::new(vec![descriptor("p/m")], move |_, _| {
            let stream = pending();
            async move { Ok(stream) }
        });
        let inference = service
            .infer(
                request("p/m"),
                context(None),
                &tokio::runtime::Handle::current(),
            )
            .unwrap();
        inference.cancel();
        assert!(matches!(
            terminal(&inference).await,
            ModelTerminal::Cancelled
        ));

        let inference = service
            .infer(
                request("p/m"),
                context(Some(
                    tokio::time::Instant::now() + std::time::Duration::from_millis(1),
                )),
                &tokio::runtime::Handle::current(),
            )
            .unwrap();
        assert!(matches!(
            terminal(&inference).await,
            ModelTerminal::Deadline
        ));

        let service = ModelRuntimeService::new(vec![descriptor("p/m")], |_, _| async {
            Ok(ModelEventStream::new(|| async {
                Some(ModelStreamEvent::Ping)
            }))
        });
        let inference = service
            .infer(
                request("p/m"),
                context(None),
                &tokio::runtime::Handle::current(),
            )
            .unwrap();
        assert!(matches!(terminal(&inference).await, ModelTerminal::Lagged));
        assert!(matches!(inference.pull(0), Err(_)));
    }

    #[tokio::test]
    async fn admission_is_bounded_and_shutdown_drains_provider_work() {
        struct DropSignal(Arc<AtomicBool>);
        impl Drop for DropSignal {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let captured = Arc::clone(&dropped);
        let service = ModelRuntimeService::new(vec![descriptor("p/m")], move |_, call| {
            assert_eq!(call.plugin_id, "com.example.plugin");
            assert_eq!(call.activation_id, "mount:1");
            assert!(call.operation_id.starts_with("operation-"));
            let signal = DropSignal(Arc::clone(&captured));
            async move {
                Ok(ModelEventStream::new(move || {
                    let _signal = &signal;
                    std::future::pending()
                }))
            }
        });
        let mut inferences = Vec::new();
        for _ in 0..MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES {
            inferences.push(
                service
                    .infer(
                        request("p/m"),
                        context(None),
                        &tokio::runtime::Handle::current(),
                    )
                    .unwrap(),
            );
        }
        assert!(matches!(
            service.infer(
                request("p/m"),
                context(None),
                &tokio::runtime::Handle::current(),
            ),
            Err(error) if error.contains("limit")
        ));
        for inference in &inferences {
            inference.shutdown().await;
        }
        assert!(dropped.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn parent_operation_cancellation_is_terminal() {
        let service = ModelRuntimeService::new(vec![descriptor("p/m")], |_, _| async {
            Ok(ModelEventStream::new(|| std::future::pending()))
        });
        let parent_cancelled = Arc::new(AtomicBool::new(false));
        let mut call = context(None);
        call.parent_cancelled = Some(Arc::clone(&parent_cancelled));
        let inference = service
            .infer(request("p/m"), call, &tokio::runtime::Handle::current())
            .unwrap();
        parent_cancelled.store(true, Ordering::Release);
        assert!(matches!(
            terminal(&inference).await,
            ModelTerminal::Cancelled
        ));
    }
}
