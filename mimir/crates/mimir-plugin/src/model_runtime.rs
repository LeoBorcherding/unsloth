use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, RwLock},
};

use mimir_runtime::{ServiceKey, UseGate};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, watch};
use tokio_util::sync::CancellationToken;

use crate::agent_types::{ModelRequest, ModelStreamEvent, ProviderFailure, StopReason, Usage};

pub const MODEL_RUNTIME_SERVICE: ServiceKey<ModelRuntimeService> =
    ServiceKey::new("mimir.model-runtime");

pub const MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES: usize = 4;
pub const MODEL_RUNTIME_STREAM_CAPACITY: usize = 64;

#[derive(Clone, Debug, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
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
    Failed(ProviderFailure),
}

#[derive(Clone, Debug)]
pub(crate) struct ModelOutcome {
    pub(crate) terminal: ModelTerminal,
    pub(crate) usage: Option<Usage>,
}

#[derive(Clone)]
pub struct ModelCallContext {
    pub plugin_id: String,
    pub activation_id: String,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub cancellation: CancellationToken,
    pub(crate) parent_cancelled: Option<tokio_util::sync::CancellationToken>,
    pub(crate) gate: Option<UseGate>,
}

impl ModelCallContext {
    fn is_cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
            || self
                .parent_cancelled
                .as_ref()
                .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
            || self.gate.as_ref().is_some_and(|gate| !gate.is_accepting())
    }

    async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let parent_cancelled = async {
            match &self.parent_cancelled {
                Some(parent) => parent.cancelled().await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            () = self.cancellation.cancelled() => {},
            () = parent_cancelled => {},
            () = self.gate_closed() => {},
        }
    }

    async fn gate_closed(&self) {
        match &self.gate {
            Some(gate) => gate.closed().await,
            None => std::future::pending().await,
        }
    }
}

type NextModelEvent =
    Box<dyn FnMut() -> Pin<Box<dyn Future<Output = Option<ModelStreamEvent>> + Send>> + Send>;

pub struct ModelEventStream {
    next: NextModelEvent,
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

#[derive(Clone)]
pub struct ModelRuntimeService {
    provider: Arc<RwLock<ModelRuntimeProvider>>,
    concurrency: Arc<Semaphore>,
}

#[derive(Clone)]
struct ModelRuntimeProvider {
    catalog: Vec<ModelDescriptor>,
    start: Arc<StartInference>,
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
            provider: Arc::new(RwLock::new(ModelRuntimeProvider {
                catalog,
                start: Arc::new(move |request, context| Box::pin(start(request, context))),
            })),
            concurrency: Arc::new(Semaphore::new(MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES)),
        }
    }

    /// # Panics
    /// Panics if the provider lock was poisoned.
    #[must_use]
    pub fn catalog(&self) -> Vec<ModelDescriptor> {
        self.provider
            .read()
            .expect("model provider lock poisoned")
            .catalog
            .clone()
    }

    /// Change the provider without withdrawing the service from its consumers.
    /// Admitted inferences retain their provider and the shared concurrency limit.
    ///
    /// # Panics
    /// Panics if either provider lock was poisoned.
    pub fn replace_with(&self, replacement: &Self) {
        let replacement = replacement
            .provider
            .read()
            .expect("model provider lock poisoned")
            .clone();
        *self.provider.write().expect("model provider lock poisoned") = replacement;
    }

    pub(crate) fn infer(
        &self,
        request: ModelRequest,
        context: ModelCallContext,
        runtime: &tokio::runtime::Handle,
    ) -> Result<ModelInference, String> {
        let provider = self.provider.read().expect("model provider lock poisoned");
        if !provider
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
        let (events, receiver) = mpsc::channel(MODEL_RUNTIME_STREAM_CAPACITY);
        let (finished, completion) = watch::channel(None);
        let inference = ModelInference {
            events: Some(receiver),
            cancellation: context.cancellation.clone(),
            completion,
        };
        runtime.spawn(run_inference(
            request,
            context,
            Arc::clone(&provider.start),
            permit,
            events,
            finished,
        ));
        Ok(inference)
    }
}

pub(crate) struct ModelInference {
    events: Option<mpsc::Receiver<ModelStreamEvent>>,
    cancellation: CancellationToken,
    completion: watch::Receiver<Option<ModelOutcome>>,
}

impl ModelInference {
    pub(crate) fn take_events(&mut self) -> mpsc::Receiver<ModelStreamEvent> {
        self.events
            .take()
            .expect("inference stream transferred exactly once")
    }

    pub(crate) fn completion(&self) -> impl Future<Output = ModelOutcome> + Send + 'static + use<> {
        let mut completion = self.completion.clone();
        async move {
            loop {
                if let Some(outcome) = completion.borrow_and_update().clone() {
                    return outcome;
                }
                if completion.changed().await.is_err() {
                    return ModelOutcome {
                        terminal: ModelTerminal::Cancelled,
                        usage: None,
                    };
                }
            }
        }
    }

    pub(crate) fn cancel(&self) {
        self.cancellation.cancel();
    }
    pub(crate) fn is_finished(&self) -> bool {
        self.completion.borrow().is_some()
    }
    pub(crate) async fn shutdown(&self) {
        self.cancel();
        self.completion().await;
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
    events: mpsc::Sender<ModelStreamEvent>,
    finished: watch::Sender<Option<ModelOutcome>>,
) {
    let mut usage = None;
    let terminal = async {
        let mut stream = select_with_context(&context, start(request, context.clone())).await??;
        let mut stop_reason = StopReason::EndTurn;
        loop {
            let Some(event) = (match select_with_context(&context, stream.next()).await? {
                Some(event) => sanitize_event(event),
                None => return Ok(ModelTerminal::End(stop_reason)),
            }) else {
                continue;
            };
            match &event {
                ModelStreamEvent::MessageDelta(delta) => {
                    if let Some(reason) = delta.stop_reason {
                        stop_reason = reason;
                    }
                    if let Some(value) = &delta.usage {
                        usage = Some(value.clone());
                    }
                }
                ModelStreamEvent::Error(failure) => {
                    return Ok(ModelTerminal::Failed(failure.clone()));
                }
                _ => {}
            }
            let stopped = matches!(event, ModelStreamEvent::MessageStop);
            // Dropping events does not lose the independent final outcome.
            let _ = select_with_context(&context, events.send(event)).await?;
            if stopped {
                return Ok(ModelTerminal::End(stop_reason));
            }
        }
    }
    .await;
    let terminal = match terminal {
        Ok(terminal) => terminal,
        Err(ContextOutcome::Cancelled) => ModelTerminal::Cancelled,
        Err(ContextOutcome::Deadline) => ModelTerminal::Deadline,
        Err(ContextOutcome::Failed(failure)) => ModelTerminal::Failed(failure),
    };
    finished.send_replace(Some(ModelOutcome {
        terminal: sanitize_terminal(terminal),
        usage,
    }));
}

enum ContextOutcome {
    Cancelled,
    Deadline,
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

fn sanitize_event(event: ModelStreamEvent) -> Option<ModelStreamEvent> {
    match event {
        ModelStreamEvent::MessageDelta(mut delta) => {
            if let Some(usage) = &mut delta.usage {
                usage.provider_usage = crate::agent_types::JsonValue {
                    root: 0,
                    nodes: vec![crate::agent_types::JsonNode::Null],
                };
            }
            Some(ModelStreamEvent::MessageDelta(delta))
        }
        ModelStreamEvent::ContentBlockStart(mut block) => {
            block.provider_data = crate::agent_types::JsonValue {
                root: 0,
                nodes: vec![crate::agent_types::JsonNode::Null],
            };
            Some(ModelStreamEvent::ContentBlockStart(block))
        }
        ModelStreamEvent::ThinkingSignatureDelta(_) => None,
        ModelStreamEvent::Error(failure) => {
            Some(ModelStreamEvent::Error(sanitize_failure(failure)))
        }
        event => Some(event),
    }
}

fn sanitize_failure(mut failure: ProviderFailure) -> ProviderFailure {
    failure.message = match failure.kind {
        crate::agent_types::ProviderFailureKind::Retryable => "provider request temporarily failed",
        crate::agent_types::ProviderFailureKind::ContextOverflow => "model context window exceeded",
        crate::agent_types::ProviderFailureKind::Fatal => "provider request failed",
    }
    .to_string();
    failure
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_types::{CacheAffinity, OpenaiOptions, ProviderOptions, ToolChoice};
    use std::{
        collections::VecDeque,
        sync::{
            Mutex,
            atomic::{AtomicBool, Ordering},
        },
    };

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
            cancellation: CancellationToken::default(),

            parent_cancelled: None,
            gate: None,
        }
    }

    async fn terminal(inference: &ModelInference) -> ModelTerminal {
        tokio::time::timeout(std::time::Duration::from_secs(1), inference.completion())
            .await
            .unwrap()
            .terminal
    }

    #[tokio::test]
    async fn provider_replacement_keeps_consumers_and_admitted_inferences() {
        let observed = Arc::new(Mutex::new(Vec::new()));
        let captured = observed.clone();
        let service = ModelRuntimeService::new(vec![descriptor("p/old")], move |request, _| {
            captured.lock().unwrap().push(request.model);
            async { Ok(ModelEventStream::new(std::future::pending)) }
        });
        let consumer = service.clone();
        let runtime = tokio::runtime::Handle::current();
        let mut admitted = Vec::new();
        for _ in 0..MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES {
            admitted.push(
                service
                    .infer(request("p/old"), context(None), &runtime)
                    .unwrap(),
            );
        }
        let captured = observed.clone();
        service.replace_with(&ModelRuntimeService::new(
            vec![descriptor("p/new")],
            move |request, _| {
                captured.lock().unwrap().push(request.model);
                async {
                    Ok(ModelEventStream::new(|| async {
                        Some(ModelStreamEvent::MessageStop)
                    }))
                }
            },
        ));
        assert_eq!(consumer.catalog()[0].id, "p/new");
        assert!(
            consumer
                .infer(request("p/old"), context(None), &runtime)
                .is_err()
        );
        assert!(
            matches!(consumer.infer(request("p/new"), context(None), &runtime), Err(error) if error.contains("limit"))
        );
        tokio::task::yield_now().await;
        assert_eq!(
            *observed.lock().unwrap(),
            vec!["p/old"; MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES]
        );
        assert!(admitted.iter().all(|inference| !inference.is_finished()));
        for inference in admitted {
            inference.shutdown().await;
        }
        let next = consumer
            .infer(request("p/new"), context(None), &runtime)
            .unwrap();
        assert!(matches!(terminal(&next).await, ModelTerminal::End(_)));
        assert_eq!(observed.lock().unwrap().last().unwrap(), "p/new");
    }

    #[tokio::test]
    async fn empty_catalog_is_usable_and_unknown_models_reject() {
        let service = ModelRuntimeService::new(Vec::new(), |_, _| async {
            unreachable!("empty catalog cannot start inference")
        });
        assert!(service.catalog().is_empty());
        let Err(error) = service.infer(
            request("missing"),
            context(None),
            &tokio::runtime::Handle::current(),
        ) else {
            panic!("unknown model should be rejected")
        };
        assert!(error.contains("sanitized catalog"));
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
            provider_usage: crate::agent_types::JsonValue {
                root: 0,
                nodes: vec![crate::agent_types::JsonNode::StringValue(
                    "raw-provider-payload".to_string(),
                )],
            },
        };
        let events = VecDeque::from([
            ModelStreamEvent::MessageDelta(crate::agent_types::MessageDelta {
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
        let observed = inference
            .completion()
            .await
            .usage
            .expect("usage should be retained");
        assert_eq!(observed.input_tokens, usage.input_tokens);
        assert_eq!(observed.output_tokens, usage.output_tokens);
        assert_eq!(observed.total_tokens, usage.total_tokens);

        assert!(matches!(
            observed.provider_usage.nodes.as_slice(),
            [crate::agent_types::JsonNode::Null]
        ));
    }

    #[test]
    fn provider_specific_content_block_data_is_sanitized() {
        let event = sanitize_event(ModelStreamEvent::ContentBlockStart(
            crate::agent_types::ContentBlockStart {
                index: 0,
                block_type: "redacted_thinking".to_string(),
                id: None,
                name: None,
                provider_data: crate::agent_types::JsonValue {
                    root: 0,
                    nodes: vec![crate::agent_types::JsonNode::StringValue(
                        "raw encrypted provider payload".to_string(),
                    )],
                },
            },
        ))
        .expect("content block start should be preserved");
        let ModelStreamEvent::ContentBlockStart(block) = event else {
            panic!("content block start should be preserved");
        };
        assert!(matches!(
            block.provider_data.nodes.as_slice(),
            [crate::agent_types::JsonNode::Null]
        ));
    }

    #[test]
    fn provider_thinking_signatures_are_not_guest_events() {
        assert!(
            sanitize_event(ModelStreamEvent::ThinkingSignatureDelta(
                crate::agent_types::ThinkingSignatureDelta {
                    index: 0,
                    signature: "raw provider signature".to_string(),
                },
            ))
            .is_none()
        );
    }

    #[tokio::test]
    async fn provider_failures_are_sanitized_before_guest_observation() {
        let service = ModelRuntimeService::new(vec![descriptor("p/m")], |_, _| async {
            Err(ProviderFailure {
                kind: crate::agent_types::ProviderFailureKind::Retryable,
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
    async fn cancellation_and_deadlines_interrupt_idle_and_backpressured_streams() {
        let pending = || ModelEventStream::new(std::future::pending);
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
        let mut inference = inference;
        let events = inference.take_events();
        // The producer fills its bounded channel and then suspends. Cancellation
        // must still complete without the consumer having to drain that channel.
        tokio::task::yield_now().await;
        assert_eq!(events.len(), MODEL_RUNTIME_STREAM_CAPACITY);
        assert!(!inference.is_finished());
        inference.cancel();
        assert!(matches!(
            terminal(&inference).await,
            ModelTerminal::Cancelled
        ));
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
            Ok(ModelEventStream::new(std::future::pending))
        });
        let parent_cancelled = CancellationToken::new();
        let mut call = context(None);
        call.parent_cancelled = Some(parent_cancelled.clone());
        let inference = service
            .infer(request("p/m"), call, &tokio::runtime::Handle::current())
            .unwrap();
        parent_cancelled.cancel();
        assert!(matches!(
            terminal(&inference).await,
            ModelTerminal::Cancelled
        ));
    }
}
