//! Controllable provider calls for catalog/agent boundary regressions.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use mimir_provider::{
    CompletionRequest, CompletionSender, CompletionStream, ProviderCacheHintPolicy,
    ProviderCapabilities,
    catalog::{InvocationContext, ModelDescriptor, ProviderFactory},
};
use mimir_types::{Result, StreamEvent};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub(crate) struct StartedCall {
    pub(crate) request: CompletionRequest,
    pub(crate) events: mpsc::Sender<StreamEvent>,
    pub(crate) finished: CompletionSender,
    pub(crate) cancellation: CancellationToken,
}

pub(crate) struct ControlledFactory {
    cache_hints: ProviderCacheHintPolicy,
    thinking: bool,
    calls: mpsc::UnboundedSender<StartedCall>,
    pub(crate) starts: AtomicUsize,
}

impl ControlledFactory {
    pub(crate) fn new(
        cache_hints: ProviderCacheHintPolicy,
    ) -> (Arc<Self>, mpsc::UnboundedReceiver<StartedCall>) {
        Self::with_thinking(cache_hints, false)
    }

    pub(crate) fn with_thinking(
        cache_hints: ProviderCacheHintPolicy,
        thinking: bool,
    ) -> (Arc<Self>, mpsc::UnboundedReceiver<StartedCall>) {
        let (calls, receiver) = mpsc::unbounded_channel();
        (
            Arc::new(Self {
                cache_hints,
                thinking,
                calls,
                starts: AtomicUsize::new(0),
            }),
            receiver,
        )
    }
}

#[async_trait::async_trait]
impl ProviderFactory for ControlledFactory {
    async fn discover(&self) -> Result<Vec<ModelDescriptor>> {
        Ok(vec![ModelDescriptor {
            id: "model".into(),
            name: None,
            context_window: Some(32_768),
            max_output_tokens: Some(4096),
            capabilities: ProviderCapabilities {
                streaming: true,
                thinking: self.thinking,
                ..ProviderCapabilities::default()
            },
            thinking_level_map: None,
            thinking_toggle: false,
            cache_hints: self.cache_hints,
        }])
    }

    async fn start(
        &self,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CompletionStream> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        let (events, receiver) = mpsc::channel(8);
        let cancellation = context.cancellation;
        let (stream, finished) = CompletionStream::pending(receiver, cancellation.clone());
        self.calls
            .send(StartedCall {
                request,
                events,
                finished,
                cancellation,
            })
            .map_err(|_| mimir_types::MimirError::Provider("test call receiver closed".into()))?;
        Ok(stream)
    }
}
