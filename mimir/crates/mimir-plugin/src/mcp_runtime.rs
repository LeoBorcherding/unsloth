use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use mimir_runtime::{ServiceKey, UseGate};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

pub const MCP_RUNTIME_SERVICE: ServiceKey<McpRuntimeService> = ServiceKey::new("mimir.mcp-runtime");

pub const MCP_RUNTIME_MAX_CONCURRENT_OPERATIONS: usize = 16;
pub const MCP_RUNTIME_MAX_OWNED_OPERATIONS: usize = 32;

pub const MCP_RUNTIME_MAX_PULL_EVENTS: u32 = 64;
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

#[derive(Clone, Debug, PartialEq)]
pub struct McpProgress {
    pub progress: f64,
    pub total: Option<f64>,
    pub message: Option<String>,
}

#[derive(Clone, Debug)]
pub enum McpPull {
    Pending,
    Progress(Vec<McpProgress>),
    Terminal(McpTerminal),
}

#[derive(Clone, Default)]
pub struct McpCancellation {
    inner: Arc<McpCancellationInner>,
}

#[derive(Default)]
struct McpCancellationInner {
    cancelled: AtomicBool,
    notify: Notify,
}

impl McpCancellation {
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
pub struct McpCallContext {
    pub plugin_id: String,
    pub activation_id: String,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub cancellation: McpCancellation,
    pub(crate) parent_cancelled: Option<Arc<AtomicBool>>,
    pub(crate) gate: Option<UseGate>,
    pub(crate) events: Option<Arc<Mutex<VecDeque<McpProgress>>>>,
}

impl McpCallContext {
    ///
    /// # Errors
    ///
    /// Returns an error if the operation is cancelled or its progress receiver is no longer available.
    pub fn emit_progress(&self, progress: McpProgress) -> Result<(), String> {
        let Some(events) = &self.events else {
            return Err("MCP operation stream is not active".to_string());
        };
        let mut events = events
            .lock()
            .map_err(|_| "MCP operation stream is unavailable".to_string())?;
        if events.len() >= MCP_RUNTIME_STREAM_CAPACITY {
            return Err("MCP operation stream capacity reached".to_string());
        }
        events.push_back(progress);
        Ok(())
    }
}

impl McpCallContext {
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
            || self
                .parent_cancelled
                .as_ref()
                .is_some_and(|cancelled| cancelled.load(Ordering::Acquire))
            || self.gate.as_ref().is_some_and(|gate| !gate.is_accepting())
    }

    pub async fn cancelled(&self) {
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
        let events = Arc::new(Mutex::new(VecDeque::new()));
        context.events = Some(Arc::clone(&events));
        let terminal = Arc::new(Mutex::new(None));
        let completion = Arc::new(McpCompletion::default());
        let operation = McpOperation {
            events,
            terminal: Arc::clone(&terminal),
            cancellation: context.cancellation.clone(),
            completion: Arc::clone(&completion),
        };
        runtime.spawn(run_operation(
            request,
            context,
            Arc::clone(&self.start),
            permit,
            terminal,
            completion,
        ));
        Ok(operation)
    }
}

#[derive(Default)]
struct McpCompletion {
    finished: AtomicBool,
    notify: Notify,
}

impl McpCompletion {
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

pub(crate) struct McpOperation {
    events: Arc<Mutex<VecDeque<McpProgress>>>,
    terminal: Arc<Mutex<Option<McpTerminal>>>,
    cancellation: McpCancellation,
    completion: Arc<McpCompletion>,
}

impl McpOperation {
    pub(crate) fn pull(&self, limit: u32) -> Result<McpPull, String> {
        if limit == 0 || limit > MCP_RUNTIME_MAX_PULL_EVENTS {
            return Err(format!(
                "MCP operation pull limit must be between 1 and {MCP_RUNTIME_MAX_PULL_EVENTS}"
            ));
        }
        let mut events = self
            .events
            .lock()
            .map_err(|_| "MCP operation stream is unavailable".to_string())?;
        let count = usize::try_from(limit)
            .unwrap_or(usize::MAX)
            .min(events.len());
        if count != 0 {
            return Ok(McpPull::Progress(events.drain(..count).collect()));
        }
        drop(events);
        let terminal = self
            .terminal
            .lock()
            .map_err(|_| "MCP operation state is unavailable".to_string())?
            .clone();
        Ok(terminal.map_or(McpPull::Pending, McpPull::Terminal))
    }

    pub(crate) fn cancel(&self) {
        self.cancellation.cancel();
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.completion.finished.load(Ordering::Acquire)
    }

    pub(crate) async fn shutdown(&self) {
        self.cancel();
        self.completion.wait().await;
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
    terminal_state: Arc<Mutex<Option<McpTerminal>>>,
    completion: Arc<McpCompletion>,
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
    if let Ok(mut terminal_state) = terminal_state.lock() {
        *terminal_state = Some(terminal);
    }
    completion.finish();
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
            cancellation: McpCancellation::default(),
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
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            loop {
                match operation.pull(MCP_RUNTIME_MAX_PULL_EVENTS).unwrap() {
                    McpPull::Pending => tokio::task::yield_now().await,
                    McpPull::Progress(_) => {}
                    McpPull::Terminal(terminal) => return terminal,
                }
            }
        })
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
                context.emit_progress(McpProgress {
                    progress: 1.0,
                    total: Some(2.0),
                    message: Some("halfway".to_string()),
                })?;
                Ok(McpResponse::Subscribed)
            },
        );
        let operation = service
            .start(request(), context(None), &tokio::runtime::Handle::current())
            .unwrap();
        let progress = loop {
            match operation.pull(1).unwrap() {
                McpPull::Pending => tokio::task::yield_now().await,
                McpPull::Progress(progress) => break progress,
                McpPull::Terminal(_) => panic!("terminal response overtook progress"),
            }
        };
        assert_eq!(
            progress,
            vec![McpProgress {
                progress: 1.0,
                total: Some(2.0),
                message: Some("halfway".to_string()),
            }]
        );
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
