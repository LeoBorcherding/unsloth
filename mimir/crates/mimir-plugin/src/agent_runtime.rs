use std::{future::Future, pin::Pin, sync::Arc};

use mimir_runtime::UseGate;

/// Guest-authored assignment accepted by the host-owned Agent Runtime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AgentRunBrief {
    pub objective: String,
    pub scope: Option<String>,
    pub known_findings: Vec<String>,
    pub constraints: Vec<String>,
    pub acceptance_criteria: Vec<String>,
    pub verification: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AgentRunRequest {
    pub profile: String,
    pub brief: AgentRunBrief,
    pub description: String,
    pub background: bool,
    pub model: Option<String>,
    pub reasoning_level: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AgentRunContinuation {
    pub brief: AgentRunBrief,
    pub description: String,
    pub background: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AgentRunStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Deadline,
    Cancelled,
    Interrupted,
}

impl AgentRunStatus {
    #[must_use]
    pub const fn terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Deadline | Self::Cancelled | Self::Interrupted
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AgentRunObservation {
    pub run_id: String,
    pub profile: String,
    pub description: String,
    pub status: AgentRunStatus,
    pub background: bool,
    pub turns: u32,
    pub tool_uses: u32,
    pub tokens: u64,
    pub activity: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AgentRunUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AgentRunOutcome {
    pub run_id: String,
    pub status: AgentRunStatus,
    pub result: Option<String>,
    pub error: Option<String>,
    pub changed_files: Vec<String>,
    pub usage: AgentRunUsage,
}

/// Host attribution and lifecycle state for one guest-requested run.
#[derive(Clone)]
pub struct AgentRunCallContext {
    pub plugin_id: String,
    pub activation_id: String,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub(crate) parent_cancelled: Option<tokio_util::sync::CancellationToken>,
    pub(crate) gate: Option<UseGate>,
}

impl AgentRunCallContext {
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.parent_cancelled
            .as_ref()
            .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
            || self.gate.as_ref().is_some_and(|gate| !gate.is_accepting())
    }
}

type ObserveRun = dyn Fn() -> Result<AgentRunObservation, String> + Send + Sync;
type ContinueRun =
    dyn Fn(AgentRunContinuation, AgentRunCallContext) -> Result<(), String> + Send + Sync;
type SteerRun = dyn Fn(String) -> Result<(), String> + Send + Sync;
type CancelRun = dyn Fn() -> Result<(), String> + Send + Sync;
type CollectRun = dyn Fn() -> Result<Option<AgentRunOutcome>, String> + Send + Sync;
type WaitFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;
type WaitRun = dyn Fn() -> WaitFuture + Send + Sync;

/// An activation-owned capability for exactly one host-identified run.
pub struct AgentRun {
    id: String,
    observe: Arc<ObserveRun>,
    continue_run: Arc<ContinueRun>,
    steer: Arc<SteerRun>,
    cancel: Arc<CancelRun>,
    collect: Arc<CollectRun>,
    wait: Arc<WaitRun>,
}

impl std::fmt::Debug for AgentRun {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentRun")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl AgentRun {
    #[must_use]
    pub fn new<O, C, S, X, L, W, Fut>(
        id: impl Into<String>,
        observe: O,
        continue_run: C,
        steer: S,
        cancel: X,
        collect: L,
        wait: W,
    ) -> Self
    where
        O: Fn() -> Result<AgentRunObservation, String> + Send + Sync + 'static,
        C: Fn(AgentRunContinuation, AgentRunCallContext) -> Result<(), String>
            + Send
            + Sync
            + 'static,
        S: Fn(String) -> Result<(), String> + Send + Sync + 'static,
        X: Fn() -> Result<(), String> + Send + Sync + 'static,
        L: Fn() -> Result<Option<AgentRunOutcome>, String> + Send + Sync + 'static,
        W: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            id: id.into(),
            observe: Arc::new(observe),
            continue_run: Arc::new(continue_run),
            steer: Arc::new(steer),
            cancel: Arc::new(cancel),
            collect: Arc::new(collect),
            wait: Arc::new(move || Box::pin(wait())),
        }
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    pub(crate) fn observe(&self) -> Result<AgentRunObservation, String> {
        (self.observe)()
    }

    pub(crate) fn continue_run(
        &self,
        request: AgentRunContinuation,
        context: AgentRunCallContext,
    ) -> Result<(), String> {
        (self.continue_run)(request, context)
    }

    pub(crate) fn steer(&self, message: String) -> Result<(), String> {
        (self.steer)(message)
    }

    pub(crate) fn cancel(&self) -> Result<(), String> {
        (self.cancel)()
    }

    pub(crate) fn collect(&self) -> Result<Option<AgentRunOutcome>, String> {
        (self.collect)()
    }

    pub(crate) fn wait(
        &self,
    ) -> impl Future<Output = Result<AgentRunOutcome, String>> + Send + 'static + use<> {
        let completion = (self.wait)();
        let collect = self.collect.clone();
        async move {
            completion.await?;
            collect()?.ok_or_else(|| "Agent Runtime completed without an outcome".to_string())
        }
    }

    pub(crate) async fn shutdown(&self) -> Result<(), String> {
        let cancellation = self.cancel();
        let completion = (self.wait)().await;
        cancellation.and(completion)
    }
}

type StartRun =
    dyn Fn(AgentRunRequest, AgentRunCallContext) -> Result<AgentRun, String> + Send + Sync;

#[derive(Clone)]
pub(crate) struct AgentRunService {
    start: Arc<StartRun>,
}

impl AgentRunService {
    pub(crate) fn new<F>(start: F) -> Self
    where
        F: Fn(AgentRunRequest, AgentRunCallContext) -> Result<AgentRun, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            start: Arc::new(start),
        }
    }

    pub(crate) fn start(
        &self,
        request: AgentRunRequest,
        context: AgentRunCallContext,
    ) -> Result<AgentRun, String> {
        if context.is_cancelled() {
            return Err("Agent Runtime operation is already cancelled".to_string());
        }
        if context
            .deadline
            .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            return Err("Agent Runtime operation deadline has expired".to_string());
        }
        (self.start)(request, context)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;

    fn request() -> AgentRunRequest {
        AgentRunRequest {
            profile: "fixture".to_string(),
            brief: AgentRunBrief {
                objective: "objective".to_string(),
                scope: None,
                known_findings: Vec::new(),
                constraints: Vec::new(),
                acceptance_criteria: Vec::new(),
                verification: Vec::new(),
            },
            description: "fixture".to_string(),
            background: false,
            model: None,
            reasoning_level: None,
        }
    }

    fn context(cancelled: bool) -> AgentRunCallContext {
        let token = tokio_util::sync::CancellationToken::new();
        if cancelled {
            token.cancel();
        }
        AgentRunCallContext {
            plugin_id: "plugin".to_string(),
            activation_id: "activation".to_string(),
            operation_id: "operation".to_string(),
            deadline: None,
            parent_cancelled: Some(token),
            gate: None,
        }
    }

    #[test]
    fn cancelled_parent_prevents_run_admission() {
        let starts = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&starts);
        let service = AgentRunService::new(move |_, _| {
            observed.fetch_add(1, Ordering::SeqCst);
            Err("unexpected start".to_string())
        });

        assert_eq!(
            service.start(request(), context(true)).unwrap_err(),
            "Agent Runtime operation is already cancelled"
        );
        assert_eq!(starts.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn shutdown_waits_even_when_cancellation_reports_an_error() {
        let waited = Arc::new(AtomicBool::new(false));
        let observed = Arc::clone(&waited);
        let run = AgentRun::new(
            "agent-host-1",
            || Err("unused observation".to_string()),
            |_, _| Err("unused continuation".to_string()),
            |_| Err("unused steering".to_string()),
            || Err("cancel failed".to_string()),
            || Err("unused collection".to_string()),
            move || {
                let waited = Arc::clone(&observed);
                async move {
                    waited.store(true, Ordering::SeqCst);
                    Ok(())
                }
            },
        );

        assert_eq!(run.shutdown().await.unwrap_err(), "cancel failed");
        assert!(waited.load(Ordering::SeqCst));
    }
}
