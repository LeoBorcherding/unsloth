use std::{future::Future, pin::Pin, sync::Arc};

use mimir_runtime::{ServiceKey, UseGate};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

use crate::agent_types::{ModelRequest, ModelStreamEvent, ProviderFailure, StopReason};

use crate::operation_runtime::{self, Operation, OperationStop};

pub const MODEL_RUNTIME_SERVICE: ServiceKey<ModelRuntimeService> =
    ServiceKey::new("mimir.model-runtime");

pub const MODEL_RUNTIME_STREAM_CAPACITY: usize = 64;

pub(crate) use crate::carrier::bindings::mimir::model::model_runtime::Outcome as ModelOutcome;
pub use crate::carrier::bindings::mimir::model::model_runtime::{
    Capabilities as ModelCapabilities, InferError, Model as ModelDescriptor,
    Terminal as ModelTerminal,
};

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
        operation_runtime::is_cancelled(
            &self.cancellation,
            self.parent_cancelled.as_ref(),
            self.gate.as_ref(),
        )
    }

    async fn cancelled(&self) {
        operation_runtime::cancelled(
            &self.cancellation,
            self.parent_cancelled.as_ref(),
            self.gate.as_ref(),
        )
        .await;
    }
}

type NextModelEvent =
    Box<dyn FnMut() -> Pin<Box<dyn Future<Output = Option<ModelStreamEvent>> + Send>> + Send>;
type CleanupModelStream = Box<dyn FnOnce() -> Pin<Box<dyn Future<Output = ()> + Send>> + Send>;

pub struct ModelEventStream {
    next: NextModelEvent,
    cleanup: Option<CleanupModelStream>,
}

impl ModelEventStream {
    /// Use for sources with no independently running work. Sources that need
    /// awaited retirement must attach cleanup with `with_cleanup`.
    #[must_use]
    pub fn new<F, Fut>(mut next: F) -> Self
    where
        F: FnMut() -> Fut + Send + 'static,
        Fut: Future<Output = Option<ModelStreamEvent>> + Send + 'static,
    {
        Self {
            next: Box::new(move || Box::pin(next())),
            cleanup: None,
        }
    }

    /// Retain source cleanup until inference completion. Cleanup is awaited even
    /// after cancellation or a deadline; it must cancel and settle source work.
    #[must_use]
    pub fn with_cleanup<C, Cleanup>(mut self, cleanup: C) -> Self
    where
        C: FnOnce() -> Cleanup + Send + 'static,
        Cleanup: Future<Output = ()> + Send + 'static,
    {
        self.cleanup = Some(Box::new(move || Box::pin(cleanup())));
        self
    }

    async fn settle(&mut self) {
        if let Some(cleanup) = self.cleanup.take() {
            cleanup().await;
        }
    }

    async fn next(&mut self) -> Option<ModelStreamEvent> {
        (self.next)().await
    }
}

type StartFuture = Pin<Box<dyn Future<Output = Result<ModelEventStream, ProviderFailure>> + Send>>;
type StartInference = dyn Fn(ModelRequest, ModelCallContext) -> StartFuture + Send + Sync + 'static;

type ModelCatalog = dyn Fn() -> Vec<ModelDescriptor> + Send + Sync + 'static;
pub use crate::carrier::bindings::mimir::json::types::JsonValue as ModelSettingsJson;
pub use crate::carrier::bindings::mimir::model_configuration::model_configuration::NativeModelSettings;
type NativeSettingsList = dyn Fn() -> Result<Vec<NativeModelSettings>, String> + Send + Sync;
type SaveSettingsFuture = Pin<Box<dyn Future<Output = Result<NativeModelSettings, String>> + Send>>;
type NativeSettingsSave = dyn Fn(String, String, ModelSettingsJson, Vec<String>, ModelCallContext) -> SaveSettingsFuture
    + Send
    + Sync;

#[derive(Clone)]
struct NativeConfiguration {
    list: Arc<NativeSettingsList>,
    save: Arc<NativeSettingsSave>,
}

#[derive(Clone)]
pub struct ModelRuntimeService {
    catalog: Arc<ModelCatalog>,
    start: Arc<StartInference>,
    native_configuration: Option<NativeConfiguration>,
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
        Self::dynamic(move || catalog.clone(), start)
    }

    #[must_use]
    pub fn dynamic<C, F, Fut>(catalog: C, start: F) -> Self
    where
        C: Fn() -> Vec<ModelDescriptor> + Send + Sync + 'static,
        F: Fn(ModelRequest, ModelCallContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ModelEventStream, ProviderFailure>> + Send + 'static,
    {
        Self {
            catalog: Arc::new(catalog),
            start: Arc::new(move |request, context| Box::pin(start(request, context))),
            native_configuration: None,
        }
    }

    /// Attach host-native settings persistence to this session's Model Runtime.
    #[must_use]
    pub fn with_native_configuration<L, S, Fut>(mut self, list: L, save: S) -> Self
    where
        L: Fn() -> Result<Vec<NativeModelSettings>, String> + Send + Sync + 'static,
        S: Fn(String, String, ModelSettingsJson, Vec<String>, ModelCallContext) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<NativeModelSettings, String>> + Send + 'static,
    {
        self.native_configuration = Some(NativeConfiguration {
            list: Arc::new(list),
            save: Arc::new(move |provider, model, patch, remove, context| {
                Box::pin(save(provider, model, patch, remove, context))
            }),
        });
        self
    }

    /// # Errors
    /// Returns an error if native settings are unavailable or cannot be read.
    pub fn list_native(&self) -> Result<Vec<NativeModelSettings>, String> {
        let configuration = self
            .native_configuration
            .as_ref()
            .ok_or("native model configuration is unavailable")?;
        (configuration.list)()
    }

    /// Persist sparse native settings and await the host's configuration update.
    ///
    /// # Errors
    /// Returns validation, persistence, refresh, or pre-admission cancellation errors.
    pub async fn save_native(
        &self,
        provider: String,
        model: String,
        patch: ModelSettingsJson,
        remove: Vec<String>,
        context: ModelCallContext,
    ) -> Result<NativeModelSettings, String> {
        if context.is_cancelled()
            || context
                .deadline
                .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            return Err("model settings operation was cancelled or expired".into());
        }
        let configuration = self
            .native_configuration
            .as_ref()
            .ok_or("native model configuration is unavailable")?;
        (configuration.save)(provider, model, patch, remove, context).await
    }

    /// # Panics
    /// Panics if the provider lock was poisoned.
    #[must_use]
    pub fn catalog(&self) -> Vec<ModelDescriptor> {
        (self.catalog)()
    }
    pub(crate) fn infer(
        &self,
        request: ModelRequest,
        context: ModelCallContext,
        runtime: &tokio::runtime::Handle,
    ) -> Result<ModelInference, InferError> {
        if !(self.catalog)()
            .iter()
            .any(|model| model.id == request.model)
        {
            return Err(InferError::UnknownModel);
        }
        let start = Arc::clone(&self.start);
        if context
            .deadline
            .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            return Err(InferError::Deadline);
        }

        if context.is_cancelled() {
            return Err(InferError::Cancelled);
        }
        let (events, receiver) = mpsc::channel(MODEL_RUNTIME_STREAM_CAPACITY);
        let (finished, completion) = watch::channel(None);
        let inference = ModelInference {
            events: Some(receiver),
            transferred: "inference stream transferred exactly once",
            cancellation: context.cancellation.clone(),
            completion,
            closed: ModelOutcome {
                terminal: ModelTerminal::Cancelled,
                usage: None,
            },
        };
        runtime.spawn(run_inference(
            context.clone(),
            async move { start(request, context).await },
            events,
            finished,
        ));
        Ok(inference)
    }
}

pub(crate) type ModelInference = Operation<ModelStreamEvent, ModelOutcome>;

async fn run_inference(
    context: ModelCallContext,
    start: impl Future<Output = Result<ModelEventStream, ProviderFailure>> + Send,
    events: mpsc::Sender<ModelStreamEvent>,
    finished: watch::Sender<Option<ModelOutcome>>,
) {
    let mut usage = None;
    let mut stream = None;
    let terminal = async {
        tokio::pin!(start);
        match select_with_context(&context, &mut start).await {
            Ok(result) => stream = Some(result?),
            Err(outcome) => {
                // Acquisition may own provider resources already. Signal it, then
                // join rather than dropping its future at an arbitrary await.
                context.cancellation.cancel();
                if let Ok(acquired) = start.await {
                    stream = Some(acquired);
                }
                return Err(outcome);
            }
        }
        let stream = stream.as_mut().expect("stream just initialized");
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
            // MessageStop is progress only; the source must settle before completion is final.
            let _ = select_with_context(&context, events.send(event)).await?;
        }
    }
    .await;
    let terminal = match terminal {
        Ok(terminal) => terminal,
        Err(ContextOutcome::Cancelled) => ModelTerminal::Cancelled,
        Err(ContextOutcome::Deadline) => ModelTerminal::Deadline,
        Err(ContextOutcome::Failed(failure)) => ModelTerminal::Failed(failure),
    };
    if !matches!(terminal, ModelTerminal::End(_)) {
        context.cancellation.cancel();
    }
    if let Some(mut stream) = stream {
        stream.settle().await;
    }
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

impl From<OperationStop> for ContextOutcome {
    fn from(stop: OperationStop) -> Self {
        match stop {
            OperationStop::Cancelled => Self::Cancelled,
            OperationStop::Deadline => Self::Deadline,
        }
    }
}

async fn select_with_context<T>(
    context: &ModelCallContext,
    future: impl Future<Output = T>,
) -> Result<T, ContextOutcome> {
    operation_runtime::select(context.deadline, context.cancelled(), future)
        .await
        .map_err(Into::into)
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
                    nodes: vec![crate::json_types::JsonNode::Null],
                };
            }
            Some(ModelStreamEvent::MessageDelta(delta))
        }
        ModelStreamEvent::ContentBlockStart(mut block) => {
            block.provider_data = crate::agent_types::JsonValue {
                root: 0,
                nodes: vec![crate::json_types::JsonNode::Null],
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
    use crate::agent_types::{CacheAffinity, OpenaiOptions, ProviderOptions, ToolChoice, Usage};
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
    async fn cancellation_joins_acquisition_and_cleans_up_returned_stream() {
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (cancelled_tx, cancelled_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let cleaned = Arc::new(AtomicBool::new(false));
        let observed = cleaned.clone();
        let start = Mutex::new(Some((started_tx, cancelled_tx, release_rx, cleaned)));
        let service = ModelRuntimeService::new(vec![descriptor("p/m")], move |_, call| {
            let (started_tx, cancelled_tx, release_rx, cleaned) =
                start.lock().unwrap().take().unwrap();
            async move {
                started_tx.send(()).unwrap();
                call.cancellation.cancelled().await;
                cancelled_tx.send(()).unwrap();
                release_rx.await.unwrap();
                Ok(
                    ModelEventStream::new(std::future::pending).with_cleanup(move || async move {
                        cleaned.store(true, Ordering::SeqCst);
                    }),
                )
            }
        });
        let inference = service
            .infer(
                request("p/m"),
                context(None),
                &tokio::runtime::Handle::current(),
            )
            .unwrap();
        started_rx.await.unwrap();
        inference.cancel();
        cancelled_rx.await.unwrap();
        assert!(!inference.is_finished());
        assert!(!observed.load(Ordering::SeqCst));
        release_tx.send(()).unwrap();
        assert!(matches!(
            terminal(&inference).await,
            ModelTerminal::Cancelled
        ));
        assert!(observed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn completion_waits_for_source_cleanup_after_cancellation_and_deadline() {
        for mode in ["cancel", "deadline"] {
            let (started_tx, started_rx) = tokio::sync::oneshot::channel();
            let (cleanup_tx, cleanup_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = tokio::sync::oneshot::channel();
            let settled = Arc::new(AtomicBool::new(false));
            let observed = settled.clone();
            let call = context(
                (mode == "deadline")
                    .then(|| tokio::time::Instant::now() + std::time::Duration::from_millis(100)),
            );
            let start = Mutex::new(Some((started_tx, cleanup_tx, release_rx, settled)));
            let service = ModelRuntimeService::new(vec![descriptor("p/m")], move |_, _| {
                let (started_tx, cleanup_tx, release_rx, settled) =
                    start.lock().unwrap().take().unwrap();
                async move {
                    let mut started_tx = Some(started_tx);
                    Ok(ModelEventStream::new(move || {
                        if let Some(started) = started_tx.take() {
                            let _ = started.send(());
                        }
                        std::future::pending()
                    })
                    .with_cleanup(move || async move {
                        cleanup_tx.send(()).unwrap();
                        release_rx.await.unwrap();
                        settled.store(true, Ordering::SeqCst);
                    }))
                }
            });
            let inference = service
                .infer(request("p/m"), call, &tokio::runtime::Handle::current())
                .unwrap();
            started_rx.await.unwrap();
            if mode == "cancel" {
                inference.cancel();
            }
            tokio::time::timeout(std::time::Duration::from_secs(2), cleanup_rx)
                .await
                .unwrap()
                .unwrap();
            assert!(!inference.is_finished());
            // Activation recovery uses shutdown, not merely the cancellation signal.
            assert!(
                tokio::time::timeout(std::time::Duration::from_millis(10), inference.shutdown(),)
                    .await
                    .is_err()
            );
            assert!(!observed.load(Ordering::SeqCst));
            release_tx.send(()).unwrap();
            let terminal = terminal(&inference).await;
            assert!(observed.load(Ordering::SeqCst));
            if mode == "deadline" {
                assert!(matches!(terminal, ModelTerminal::Deadline));
            } else {
                assert!(matches!(terminal, ModelTerminal::Cancelled));
            }
        }
    }

    #[tokio::test]
    async fn dynamic_catalog_is_consulted_for_each_inference() {
        let catalog = Arc::new(Mutex::new(vec![descriptor("p/old")]));
        let visible = Arc::clone(&catalog);
        let observed = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&observed);
        let service = ModelRuntimeService::dynamic(
            move || visible.lock().unwrap().clone(),
            move |request, _| {
                captured.lock().unwrap().push(request.model);
                async {
                    let mut sent = false;
                    Ok(ModelEventStream::new(move || {
                        let event = (!sent).then_some(ModelStreamEvent::MessageStop);
                        sent = true;
                        async move { event }
                    }))
                }
            },
        );
        let runtime = tokio::runtime::Handle::current();
        let old = service
            .infer(request("p/old"), context(None), &runtime)
            .unwrap();
        assert!(matches!(terminal(&old).await, ModelTerminal::End(_)));

        *catalog.lock().unwrap() = vec![descriptor("p/new")];
        assert_eq!(service.catalog()[0].id, "p/new");
        assert!(
            service
                .infer(request("p/old"), context(None), &runtime)
                .is_err()
        );
        let next = service
            .infer(request("p/new"), context(None), &runtime)
            .unwrap();
        assert!(matches!(terminal(&next).await, ModelTerminal::End(_)));
        assert_eq!(*observed.lock().unwrap(), vec!["p/old", "p/new"]);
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
        assert!(matches!(error, InferError::UnknownModel));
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
                nodes: vec![crate::json_types::JsonNode::StringValue(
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
            [crate::json_types::JsonNode::Null]
        ));
    }

    #[tokio::test]
    async fn message_stop_does_not_hide_a_late_failure() {
        let failure = ProviderFailure {
            kind: crate::agent_types::ProviderFailureKind::Retryable,
            message: "late provider failure".to_string(),
            retry_after_ms: Some(25),
        };
        let events = Arc::new(Mutex::new(VecDeque::from([
            ModelStreamEvent::MessageStop,
            ModelStreamEvent::Error(failure),
        ])));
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
            ModelTerminal::Failed(ProviderFailure {
                kind: crate::agent_types::ProviderFailureKind::Retryable,
                retry_after_ms: Some(25),
                ..
            })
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
                    nodes: vec![crate::json_types::JsonNode::StringValue(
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
            [crate::json_types::JsonNode::Null]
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
    async fn concurrent_admission_is_unbounded_and_shutdown_drains_provider_work() {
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
        for _ in 0..8 {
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
