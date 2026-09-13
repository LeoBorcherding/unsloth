//! Controllable provider calls for catalog/agent boundary regressions.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use mimir_provider::{
    CompletionRequest, ProviderCacheHintPolicy, ProviderCapabilities,
    catalog::{
        InvocationContext, ModelDescriptor, ProviderExecution, ProviderFactory, ProviderTerminal,
    },
};
use mimir_types::{Result, StreamEvent};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

pub(crate) struct StartedCall {
    pub(crate) request: CompletionRequest,
    pub(crate) events: mpsc::Sender<StreamEvent>,
    pub(crate) finished: oneshot::Sender<Result<ProviderTerminal>>,
    pub(crate) cancellation: CancellationToken,
}

pub(crate) struct ControlledFactory {
    cache_hints: ProviderCacheHintPolicy,
    calls: mpsc::UnboundedSender<StartedCall>,
    pub(crate) starts: AtomicUsize,
}

impl ControlledFactory {
    pub(crate) fn new(
        cache_hints: ProviderCacheHintPolicy,
    ) -> (Arc<Self>, mpsc::UnboundedReceiver<StartedCall>) {
        let (calls, receiver) = mpsc::unbounded_channel();
        (
            Arc::new(Self {
                cache_hints,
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
                ..ProviderCapabilities::default()
            },
            cache_hints: self.cache_hints,
        }])
    }

    async fn start(
        &self,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<ProviderExecution> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        let (events, receiver) = mpsc::channel(8);
        let (finished, outcome) = oneshot::channel();
        self.calls
            .send(StartedCall {
                request,
                events,
                finished,
                cancellation: context.cancellation,
            })
            .map_err(|_| mimir_types::MimirError::Provider("test call receiver closed".into()))?;
        Ok(ProviderExecution::new(receiver, outcome))
    }
}
