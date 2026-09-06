use std::{future::Future, pin::Pin, sync::Arc};

use mimir_runtime::{ServiceKey, UseGate};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, watch};
use tokio_util::sync::CancellationToken;

pub const MCP_RUNTIME_SERVICE: ServiceKey<McpRuntimeService> = ServiceKey::new("mimir.mcp-runtime");

pub const MCP_RUNTIME_MAX_CONCURRENT_OPERATIONS: usize = 16;
pub const MCP_RUNTIME_MAX_OWNED_OPERATIONS: usize = 32;

pub const MCP_RUNTIME_STREAM_CAPACITY: usize = 256;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
pub struct McpCapabilities {
    pub tools: bool,
    pub resources: bool,
    pub resource_subscriptions: bool,
    pub prompts: bool,
    pub completion: bool,
    pub logging: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct McpServerDescriptor {
    pub name: String,
    pub connected: bool,
    pub capabilities: Option<McpCapabilities>,
}

#[derive(Clone, Debug)]
pub enum McpRequest {
    ListTools {
        server: String,
        cursor: Option<String>,
    },
    CallTool {
        server: String,
        name: String,
        arguments: crate::agent_types::JsonValue,
    },
    ListResources {
        server: String,
        cursor: Option<String>,
    },
    ListResourceTemplates {
        server: String,
        cursor: Option<String>,
    },
    ReadResource {
        server: String,
        uri: String,
    },
    SubscribeResource {
        server: String,
        uri: String,
    },
    UnsubscribeResource {
        server: String,
        uri: String,
    },
    ListPrompts {
        server: String,
        cursor: Option<String>,
    },
    GetPrompt {
        server: String,
        name: String,
        arguments: crate::agent_types::JsonValue,
    },
    Direct {
        server: String,
        method: String,
        parameters: crate::agent_types::JsonValue,
    },
}

impl McpRequest {
    #[must_use]
    pub fn server(&self) -> &str {
        match self {
            Self::ListTools { server, .. }
            | Self::CallTool { server, .. }
            | Self::ListResources { server, .. }
            | Self::ListResourceTemplates { server, .. }
            | Self::ReadResource { server, .. }
            | Self::SubscribeResource { server, .. }
            | Self::UnsubscribeResource { server, .. }
            | Self::ListPrompts { server, .. }
            | Self::GetPrompt { server, .. }
            | Self::Direct { server, .. } => server,
        }
    }
}

#[derive(Clone, Debug)]
pub enum McpResponse {
    Tools(crate::agent_types::JsonValue),
    Tool(crate::agent_types::JsonValue),
    Resources(crate::agent_types::JsonValue),
    ResourceTemplates(crate::agent_types::JsonValue),
    Resource(crate::agent_types::JsonValue),
    Subscribed,
    Unsubscribed,
    Prompts(crate::agent_types::JsonValue),
    Prompt(crate::agent_types::JsonValue),
    Direct(crate::agent_types::JsonValue),
}

#[derive(Clone, Debug)]
pub enum McpTerminal {
    Complete(McpResponse),
    Cancelled,
    Deadline,
    Failed(String),
}

pub use crate::carrier::bindings::mimir::plugin_runtime::mcp_runtime::Progress as McpProgress;

#[derive(Clone)]
pub struct McpCallContext {
    pub plugin_id: String,
    pub activation_id: String,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub cancellation: CancellationToken,
    pub(crate) parent_cancelled: Option<tokio_util::sync::CancellationToken>,
    pub(crate) gate: Option<UseGate>,
    pub(crate) events: Option<mpsc::Sender<McpProgress>>,
}

impl McpCallContext {
    ///
    /// # Errors
    ///
    /// Returns an error if the operation is cancelled or has no active progress channel.
    /// A caller may discard progress and still await the terminal result.
    pub async fn emit_progress(&self, progress: McpProgress) -> Result<(), String> {
        let events = self
            .events
            .as_ref()
            .ok_or_else(|| "MCP operation stream is not active".to_string())?;
        tokio::select! {
            biased;
            () = self.cancelled() => Err("MCP operation cancelled".into()),
            _ = events.send(progress) => Ok(()),
        }
    }
}

impl McpCallContext {
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
            || self
                .parent_cancelled
                .as_ref()
                .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
            || self.gate.as_ref().is_some_and(|gate| !gate.is_accepting())
    }

    pub async fn cancelled(&self) {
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

type StartFuture = Pin<Box<dyn Future<Output = Result<McpResponse, String>> + Send>>;
type StartOperation = dyn Fn(McpRequest, McpCallContext) -> StartFuture + Send + Sync + 'static;

#[derive(Clone)]
pub struct McpRuntimeService {
    catalog: Arc<dyn Fn() -> Vec<McpServerDescriptor> + Send + Sync>,
    start: Arc<StartOperation>,
    concurrency: Arc<Semaphore>,
}

impl std::fmt::Debug for McpRuntimeService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpRuntimeService")
            .field("servers", &self.catalog().len())
            .finish_non_exhaustive()
    }
}

impl McpRuntimeService {
    #[must_use]
    pub fn new<C, F, Fut>(catalog: C, start: F) -> Self
    where
        C: Fn() -> Vec<McpServerDescriptor> + Send + Sync + 'static,
        F: Fn(McpRequest, McpCallContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<McpResponse, String>> + Send + 'static,
    {
        Self {
            catalog: Arc::new(catalog),
            start: Arc::new(move |request, context| Box::pin(start(request, context))),
            concurrency: Arc::new(Semaphore::new(MCP_RUNTIME_MAX_CONCURRENT_OPERATIONS)),
        }
    }

    #[must_use]
    pub fn catalog(&self) -> Vec<McpServerDescriptor> {
        (self.catalog)()
    }

    pub(crate) fn start(
        &self,
        request: McpRequest,
        mut context: McpCallContext,
        runtime: &tokio::runtime::Handle,
    ) -> Result<McpOperation, String> {
        if !self
            .catalog()
            .iter()
            .any(|server| server.name == request.server())
        {
            return Err(format!(
                "MCP server `{}` is not in the sanitized catalog",
                request.server()
            ));
        }
        if context.is_cancelled() {
            return Err("MCP operation is already cancelled".to_string());
        }
        if context
            .deadline
            .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            return Err("MCP operation deadline has expired".to_string());
        }
        let permit = Arc::clone(&self.concurrency)
            .try_acquire_owned()
            .map_err(|_| "MCP Runtime operation limit reached".to_string())?;
        let (events, receiver) = mpsc::channel(MCP_RUNTIME_STREAM_CAPACITY);
        context.events = Some(events);
        let (finished, completion) = watch::channel(None);
        let operation = McpOperation {
            events: Some(receiver),
            cancellation: context.cancellation.clone(),
            completion,
        };
        runtime.spawn(run_operation(
            request,
            context,
            Arc::clone(&self.start),
            permit,
            finished,
        ));
        Ok(operation)
    }
}

pub(crate) struct McpOperation {
    events: Option<mpsc::Receiver<McpProgress>>,
    cancellation: CancellationToken,
    completion: watch::Receiver<Option<McpTerminal>>,
}

impl McpOperation {
    pub(crate) fn take_events(&mut self) -> mpsc::Receiver<McpProgress> {
        self.events
            .take()
            .expect("MCP progress transferred exactly once")
    }
    pub(crate) fn completion(&self) -> impl Future<Output = McpTerminal> + Send + 'static + use<> {
        let mut completion = self.completion.clone();
        async move {
            loop {
                if let Some(terminal) = completion.borrow_and_update().clone() {
                    return terminal;
                }
                if completion.changed().await.is_err() {
                    return McpTerminal::Cancelled;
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

impl Drop for McpOperation {
    fn drop(&mut self) {
        self.cancel();
    }
}

async fn run_operation(
    request: McpRequest,
    context: McpCallContext,
    start: Arc<StartOperation>,
    _permit: OwnedSemaphorePermit,
    finished: watch::Sender<Option<McpTerminal>>,
) {
    let operation = start(request, context.clone());
    let terminal = if let Some(deadline) = context.deadline {
        tokio::select! {
            biased;
            () = tokio::time::sleep_until(deadline) => McpTerminal::Deadline,
            () = context.cancelled() => McpTerminal::Cancelled,
            result = operation => result.map_or_else(McpTerminal::Failed, McpTerminal::Complete),
        }
    } else {
        tokio::select! {
            biased;
            () = context.cancelled() => McpTerminal::Cancelled,
            result = operation => result.map_or_else(McpTerminal::Failed, McpTerminal::Complete),
        }
    };
    finished.send_replace(Some(terminal));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context(deadline: Option<tokio::time::Instant>) -> McpCallContext {
        McpCallContext {
            plugin_id: "com.example.plugin".to_string(),
            activation_id: "mount:1".to_string(),
            operation_id: "operation-1".to_string(),
            deadline,
            cancellation: CancellationToken::default(),
            parent_cancelled: None,
            gate: None,

            events: None,
        }
    }

    fn request() -> McpRequest {
        McpRequest::ListTools {
            server: "fixture".to_string(),
            cursor: None,
        }
    }

    async fn terminal(operation: &McpOperation) -> McpTerminal {
        tokio::time::timeout(std::time::Duration::from_secs(1), operation.completion())
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn empty_catalog_is_present_but_rejects_unknown_servers() {
        let service = McpRuntimeService::new(Vec::new, |_, _| async {
            unreachable!("empty catalog cannot start an operation")
        });
        assert!(service.catalog().is_empty());
        let Err(error) =
            service.start(request(), context(None), &tokio::runtime::Handle::current())
        else {
            panic!("empty catalog must reject an unknown server")
        };
        assert!(error.contains("sanitized catalog"));
    }

    #[tokio::test]
    async fn operation_completes_with_typed_response_and_attribution() {
        let service = McpRuntimeService::new(
            || {
                vec![McpServerDescriptor {
                    name: "fixture".to_string(),
                    connected: true,
                    capabilities: Some(McpCapabilities {
                        tools: true,
                        ..McpCapabilities::default()
                    }),
                }]
            },
            |request, context| async move {
                assert!(matches!(request, McpRequest::ListTools { .. }));
                assert_eq!(context.plugin_id, "com.example.plugin");
                assert_eq!(context.activation_id, "mount:1");
                Ok(McpResponse::Tools(crate::agent_types::JsonValue {
                    root: 0,
                    nodes: vec![crate::agent_types::JsonNode::Object(Vec::new())],
                }))
            },
        );
        let operation = service
            .start(request(), context(None), &tokio::runtime::Handle::current())
            .unwrap();
        assert!(matches!(
            terminal(&operation).await,
            McpTerminal::Complete(McpResponse::Tools(_))
        ));
    }

    #[tokio::test]
    async fn operation_streams_bounded_progress_before_terminal() {
        let service = McpRuntimeService::new(
            || {
                vec![McpServerDescriptor {
                    name: "fixture".to_string(),
                    connected: true,
                    capabilities: None,
                }]
            },
            |_, context| async move {
                context
                    .emit_progress(McpProgress {
                        progress: 1.0,
                        total: Some(2.0),
                        message: Some("halfway".to_string()),
                    })
                    .await?;
                Ok(McpResponse::Subscribed)
            },
        );
        let mut operation = service
            .start(request(), context(None), &tokio::runtime::Handle::current())
            .unwrap();
        let mut events = operation.take_events();
        // Completion stays observable independently of buffered progress.
        assert!(matches!(
            terminal(&operation).await,
            McpTerminal::Complete(McpResponse::Subscribed)
        ));
        let progress = events.recv().await.unwrap();
        assert_eq!(progress.progress.to_bits(), 1.0_f64.to_bits());
        assert_eq!(progress.total, Some(2.0));
        assert_eq!(progress.message.as_deref(), Some("halfway"));
        assert!(events.recv().await.is_none());
        assert!(matches!(
            terminal(&operation).await,
            McpTerminal::Complete(McpResponse::Subscribed)
        ));
    }

    #[tokio::test]
    async fn cancellation_deadline_and_shutdown_settle_host_work() {
        let service = McpRuntimeService::new(
            || {
                vec![McpServerDescriptor {
                    name: "fixture".to_string(),
                    connected: true,
                    capabilities: None,
                }]
            },
            |_, _| std::future::pending(),
        );
        let operation = service
            .start(request(), context(None), &tokio::runtime::Handle::current())
            .unwrap();
        operation.cancel();
        assert!(matches!(terminal(&operation).await, McpTerminal::Cancelled));

        let operation = service
            .start(
                request(),
                context(Some(
                    tokio::time::Instant::now() + std::time::Duration::from_millis(1),
                )),
                &tokio::runtime::Handle::current(),
            )
            .unwrap();
        assert!(matches!(terminal(&operation).await, McpTerminal::Deadline));

        let operation = service
            .start(request(), context(None), &tokio::runtime::Handle::current())
            .unwrap();
        operation.shutdown().await;
        assert!(operation.is_finished());
    }
}
