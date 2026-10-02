//! Session ownership and control supplied by the application runtime.

use std::sync::Arc;

use async_trait::async_trait;
use mimir_runtime::ServiceKey;
use tokio::sync::mpsc;

pub use crate::carrier::bindings::mimir::sessions::session_control::{
    Answer, CommandResult, Completion, Configuration, ConfigurationChange, ContextRevision,
    ContextSelection, ContextSnapshot, Delivery, Event, EventDetail, GoalCause, GoalChange,
    GoalInfo, GoalPhase, GoalStart, Input, McpRemote, McpServer, McpStdio, McpTransport,
    MessagePage, MessageSelection, Mode, ModelChoice, Notice, PlanArtifact, PlanDecision,
    PlanStatus, ProviderChoice, Question, QuestionOption, ReasoningControl, RequestInfo,
    RequestStatus, SessionError, SessionInfo, SessionPage, SessionStatus, SkillDescription,
    Snapshot, UserRequest,
};
pub use crate::input_types::{Image, SkillSelection, TextRange};

pub const SESSION_CONTROL_SERVICE: ServiceKey<SessionControlService> =
    ServiceKey::new("mimir.session-control");

/// An independent transient MCP grant. Drop starts cleanup; close awaits it.
#[async_trait]
pub trait PluginMcpAttachment: Send + Sync {
    async fn close(&self) -> Result<(), SessionError>;
}

/// Access to one live session incarnation, either owning or ambient.
/// Only dropping the last owning attachment retires its runtime resources.
#[async_trait]
pub trait PluginSession: Send + Sync {
    /// List the session's host-resolved human commands.
    ///
    /// # Errors
    /// Returns an error if the session has retired or its command registry is unavailable.
    fn commands(&self) -> Result<Vec<crate::human_commands::Descriptor>, SessionError>;
    async fn command(
        &self,
        name: String,
        tail: String,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<CommandResult, SessionError>;
    /// Pins tools and execution state without starting a model turn.
    async fn tools(
        self: Arc<Self>,
        call: crate::ToolCallContext,
    ) -> Result<crate::ToolInvocation, String>;

    /// Atomically connect and own transient MCP servers, retaining this session.
    /// Cancellation returns None only after rollback succeeds. The caller must
    /// retain and join this operation through cancellation to observe cleanup errors.
    async fn attach_mcp(
        self: Arc<Self>,
        servers: Vec<McpServer>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<Option<Arc<dyn PluginMcpAttachment>>, SessionError>;
    /// Release this attachment and await any retirement it starts.
    async fn release(self: Arc<Self>) -> Result<(), String>;
    /// Read current state and persisted conversation.
    ///
    /// # Errors
    /// Returns an error if the session has retired or storage cannot be read.
    async fn snapshot(&self) -> Result<Snapshot, SessionError>;
    /// Read session and request state without converting messages.
    ///
    /// # Errors
    /// Returns an error if the session has retired or storage cannot be read.
    async fn status(&self) -> Result<SessionStatus, SessionError>;
    /// Read a bounded visible active-branch page, including pre-compaction history.
    /// Bytes use JSON-encoded WIT messages, matching the SDK's Serde encoding.
    async fn read_messages(&self, selection: MessageSelection)
    -> Result<MessagePage, SessionError>;
    /// Read a bounded committed model conversation without mutating it.
    async fn context_snapshot(
        &self,
        selection: ContextSelection,
    ) -> Result<ContextSnapshot, SessionError>;
    /// Subscribe to changes while this attachment remains live. `Lifecycle`
    /// filters events before they are queued for the plugin.
    ///
    /// # Errors
    /// Returns an error if the session has retired.
    fn subscribe(&self, detail: EventDetail) -> Result<mpsc::Receiver<Event>, SessionError>;
    async fn prompt(&self, input: Input, delivery: Delivery) -> Result<String, SessionError>;
    /// Add guidance to the active model run.
    ///
    /// # Errors
    /// Returns an error when no run can accept guidance.
    fn steer(&self, text: String) -> Result<(), SessionError>;
    /// Queue `plugin`'s coalesced status notice for this session's model;
    /// the transcript attributes it to `plugin_name`.
    ///
    /// # Errors
    /// Returns an error when the notice exceeds its limits or the session retired.
    fn notify(&self, plugin: &str, plugin_name: &str, notice: Notice) -> Result<(), SessionError>;
    async fn configure(&self, change: ConfigurationChange) -> Result<Configuration, SessionError>;
    async fn decide_plan(
        &self,
        plan_id: String,
        decision: PlanDecision,
    ) -> Result<Option<String>, SessionError>;
    /// Change the session's goal as `/goal` does; start and resume return the
    /// accepted request id.
    async fn change_goal(&self, change: GoalChange) -> Result<Option<String>, SessionError>;
    /// Answer the currently pending request using its host-assigned identity.
    ///
    /// # Errors
    /// Returns an error if the request expired or the answer is invalid.
    fn answer(&self, request_id: &str, answers: Vec<Answer>) -> Result<(), SessionError>;
    async fn cancel_request(&self, id: &str) -> Result<bool, SessionError>;
    fn cancel_all(&self);
}

/// Shared session creation and restoration. Implementations reuse one live
/// controller per session identity, including sessions attached by a frontend.
#[async_trait]
pub trait SessionControl: Send + Sync {
    /// Live-only access; implementations must not acquire an owning attachment.
    ///
    /// # Errors
    /// Returns an error if the requested incarnation is unavailable, not ready,
    /// or retiring.
    fn current(&self, id: &str) -> Result<Arc<dyn PluginSession>, SessionError>;
    fn catalog(&self) -> Vec<ProviderChoice>;
    async fn list(
        &self,
        cwd: Option<String>,
        cursor: Option<String>,
    ) -> Result<SessionPage, SessionError>;
    async fn create(
        &self,
        cwd: String,
        configuration: ConfigurationChange,
    ) -> Result<Arc<dyn PluginSession>, SessionError>;
    async fn open(&self, id: String) -> Result<Arc<dyn PluginSession>, SessionError>;
}

impl SessionError {
    /// A person-readable explanation of this error.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::Closed => "session has closed".into(),
            Self::NotReady => "session is not ready yet".into(),
            Self::Cancelled => "session operation cancelled".into(),
            Self::NotFound(message)
            | Self::Busy(message)
            | Self::Invalid(message)
            | Self::Failed(message) => message.clone(),
        }
    }
}

#[derive(Clone)]
pub struct SessionControlService(pub Arc<dyn SessionControl>);
