//! Single process frontend owning SDK conversations and ordered lifecycle views.
use crate::{
    admission::Overlap,
    control, projection,
    protocol::{self, Command, ConfigurationChange, DiagnosticKind, Error, Mode, Request},
    public_entry::{ContentOwner, PublicEntryCache},
    retention::Retention,
    transfer::{self, EventFrames},
};
use futures::{
    FutureExt as _, StreamExt as _,
    future::LocalBoxFuture,
    stream::{FuturesUnordered, LocalBoxStream},
};
use mimir_plugin_sdk::{CallContext, Frontend, Plugin, raw::session_control as api};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    rc::Rc,
};

const MAX_PENDING_COMMANDS: usize = 64;

// These futures never escape Frontend::run. They borrow its live callback authority
// and retain their exact SDK attachment; no task or borrowed context is detached.
enum Completion {
    Opened {
        id: protocol::RequestId,
        opening: Option<String>,
        result: Result<(Rc<api::Session>, api::ViewState), Error>,
    },
    State {
        id: protocol::RequestId,
        conversation: String,
        session: Rc<api::Session>,
        result: Result<api::ViewState, Error>,
    },
    View {
        id: protocol::RequestId,
        conversation: String,
        session: Rc<api::Session>,
        subscription: String,
        result: Result<(LocalBoxStream<'static, api::ViewEvent>, api::ViewEvent), Error>,
    },
    Reply {
        id: protocol::RequestId,
        attachment: Option<(String, Rc<api::Session>)>,
        result: Result<Value, Error>,
    },
    Mcp {
        id: protocol::RequestId,
        conversation: String,
        session: Rc<api::Session>,
        result: Result<api::McpOperation, Error>,
    },
    Invoked {
        id: protocol::RequestId,
        conversation: String,
        session: Rc<api::Session>,
        operation: String,
        compression: bool,
        result: Result<api::CommandResult, Error>,
    },
    Closed {
        id: protocol::RequestId,
        conversation: String,
        session: Rc<api::Session>,
        result: Result<(), Error>,
    },
}

async fn next_pending<'a>(
    pending: &mut FuturesUnordered<LocalBoxFuture<'a, Completion>>,
) -> Completion {
    if pending.is_empty() {
        return futures::future::pending().await;
    }
    pending.next().await.expect("a retained command exists")
}

pub struct StudioFrontend;
impl Plugin for StudioFrontend {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        Ok(Self)
    }
}

fn native_error(error: api::SessionError) -> Error {
    // Never forward arbitrary diagnostics: they may contain credentials/settings.
    let (code, message) = match error {
        api::SessionError::Closed => ("closed", "Conversation has closed."),
        api::SessionError::NotReady => (
            "not_ready",
            "Conversation is not ready. Retry after activation.",
        ),
        api::SessionError::NotFound(_) => ("not_found", "Project or conversation was not found."),
        api::SessionError::Busy(message)
            if matches!(
                message.as_str(),
                "A follow-up is already queued; wait for it to settle"
                    | "Extensions are being applied; wait for application to finish"
                    | "A request is active or stopping; wait for awaited cleanup"
            ) =>
        {
            (
                "busy",
                "Goal start or resume is busy. Wait for current work and awaited cleanup, then refresh the native view.",
            )
        }
        api::SessionError::Busy(message) if message.starts_with("a prompt is already active") => (
            "busy",
            "Conversation has active work. Wait for terminal cleanup or stop the exact request.",
        ),
        api::SessionError::Busy(message)
            if message
                == "this conversation is open in another Mimir process; close it there first" =>
        {
            (
                "busy",
                "Conversation is in use by another process. Close that owner before reopening.",
            )
        }
        api::SessionError::Busy(_) => (
            "busy",
            "Conversation is busy with native work or another owner. Wait for authoritative idle state before acting.",
        ),
        api::SessionError::Invalid(message) if message.starts_with("saved model unavailable:") => (
            "model_unavailable",
            "The saved provider/model is unavailable. Restore that exact model's configuration or credentials before reopening; saved identity and history were not changed.",
        ),
        api::SessionError::Failed(message)
            if matches!(
                message.as_str(),
                "a prompt is already active for this session"
                    | "a follow-up is already queued for this session"
                    | "This command requires an idle session. Finish or cancel the active task first."
            ) =>
        {
            (
                "busy",
                "This command requires an idle conversation. Wait for terminal cleanup or stop the exact request.",
            )
        }
        api::SessionError::Failed(message) if message == "command requires the native TUI" => (
            "unsupported_command",
            "This command requires the native terminal UI and cannot run in Studio.",
        ),
        api::SessionError::Failed(message) if message == "command requires a connected model" => (
            "not_ready",
            "This command requires a connected native model.",
        ),
        api::SessionError::Invalid(message)
            if message == "stale goal controls; refresh the native view" =>
        {
            (
                "stale_goal",
                "Goal controls changed. Refresh the native view before choosing an action; do not replay the old command.",
            )
        }
        api::SessionError::Invalid(message)
            if message == "Connect a model before running a goal" =>
        {
            ("invalid", "Connect a model before running a goal.")
        }
        api::SessionError::Invalid(message)
            if matches!(
                message.as_str(),
                "No goal exists in this session"
                    | "A terminal goal cannot be edited"
                    | "Only an active goal can be paused"
                    | "Only a paused or blocked goal can be resumed"
                    | "Goal is already cleared"
                    | "A nonterminal goal already exists; inspect, resume or clear it"
            ) =>
        {
            (
                "invalid",
                "This goal action is not admitted. Refresh the native view and inspect its action reasons.",
            )
        }
        api::SessionError::Invalid(message)
            if message == "answer does not match pending question controls" =>
        {
            (
                "invalid_answer",
                "Answer every current question once using its available options or freeform text.",
            )
        }
        api::SessionError::Invalid(message)
            if message == "requested project trust conflicts with the live session" =>
        {
            (
                "trust_conflict",
                "Conversation is already open with different project trust. Close it before reopening with the requested trust.",
            )
        }
        api::SessionError::Invalid(message)
            if message.starts_with(
                "session directory must be an existing readable/searchable folder:",
            ) && message.contains("(os error 2)") =>
        {
            (
                "not_found",
                "That host folder does not exist. Choose an existing folder.",
            )
        }
        api::SessionError::Invalid(message)
            if message.starts_with(
                "session directory must be an existing readable/searchable folder:",
            ) && message.contains("(os error 13)") =>
        {
            (
                "denied",
                "The host OS denies access to that folder. Choose another folder or ask its owner for access.",
            )
        }
        api::SessionError::Invalid(message)
            if message.starts_with("session directory is not an existing folder:") =>
        {
            ("invalid", "Choose a host directory, not a file.")
        }
        api::SessionError::Invalid(message)
            if matches!(
                message.as_str(),
                "the selected plan is no longer current"
                    | "the selected plan has changed"
                    | "the selected plan has already been decided"
                    | "the selected plan has finished"
                    | "plan file is missing"
            ) =>
        {
            (
                "stale_plan",
                "The reviewed plan changed or was already decided. Refresh authoritative state before choosing again.",
            )
        }
        api::SessionError::Invalid(message)
            if message == "selected model does not accept image input" =>
        {
            (
                "image_unsupported",
                "The selected model does not accept image input. Choose a vision-capable model or remove the attachments.",
            )
        }
        api::SessionError::Invalid(_) => (
            "invalid",
            "Project directory or configuration is invalid or inaccessible. Check host permissions and model choices.",
        ),
        api::SessionError::Cancelled => ("cancelled", "Operation was cancelled."),
        api::SessionError::Failed(_) => (
            "failed",
            "Mimir could not complete the operation. Check the host runtime diagnostics.",
        ),
    };
    Error {
        code,
        message: message.into(),
        overlap: None,
    }
}

fn mcp_error(error: api::McpError) -> Error {
    // The dedicated native MCP boundary guarantees sanitized actionable text.
    let (code, message) = match error {
        api::McpError::Closed => ("closed", "Conversation or MCP edit has closed.".into()),
        api::McpError::NotFound(message) => ("not_found", message),
        api::McpError::Conflict(message) => ("conflict", message),
        api::McpError::Invalid(message) => ("invalid", message),
        api::McpError::Denied(message) => ("denied", message),
        api::McpError::Busy(message) => ("busy", message),
        api::McpError::Failed(message) => ("failed", message),
    };
    Error {
        code,
        message,
        overlap: None,
    }
}

fn prompt_error(error: api::SessionError) -> Error {
    match error {
        api::SessionError::Busy(_) => Error {
            code: "busy",
            message: "Conversation cannot accept another prompt while native work is active. Wait for it to finish or stop its exact request, then retry.".into(),
            overlap: None,
        },
        error => native_error(error),
    }
}
fn draft(id: &str, draft: api::McpDraft, json: String) -> Value {
    json!({"edit_id":id,"source":draft.source,"name":draft.name,"revision":draft.revision,"json":json})
}
struct Edit {
    conversation: String,
    native: api::McpEdit,
}

impl From<ConfigurationChange> for api::ConfigurationChange {
    fn from(change: ConfigurationChange) -> Self {
        Self {
            provider: change.provider,
            model: change.model,
            reasoning: change.reasoning,
            mode: change.mode.map(|mode| match mode {
                Mode::Build => api::Mode::Build,
                Mode::Plan => api::Mode::Plan,
            }),
        }
    }
}

struct View {
    conversation: String,
    reader: LocalBoxStream<'static, api::ViewEvent>,
    projection: projection::Projection,
}
struct Owner {
    content: Rc<ContentOwner>,
    session: Rc<api::Session>,
    retention: Retention,
    failed_epoch: Option<u64>,
}
#[derive(Default)]
struct Runtime {
    public_entries: Rc<PublicEntryCache>,
    frames: VecDeque<(String, EventFrames)>,
    sessions: HashMap<String, Owner>,
    opening: HashSet<String>,
    pending_opens: usize,
    pending_views: HashSet<String>,
    closing: HashSet<String>,
    diagnostics: HashMap<String, control::Diagnostics>,
    receipts: HashMap<String, control::Receipts>,
    views: HashMap<String, View>,
    notifications: VecDeque<Value>,
    next_subscription: u64,
    maintenance_admitted: bool,
    cleanup_failed: bool,
    edits: HashMap<String, Edit>,
    next_edit: u64,
    #[cfg(feature = "retirement-fixtures")]
    fixture_now: u64,
}

fn cleanup_error() -> Error {
    Error {
        code: "failed",
        message: "Idle cleanup failed. Resources may still be owned; inspect native diagnostics before retrying.".into(),
        overlap: None,
    }
}

impl Runtime {
    fn check_admission(&self) -> Result<(), Error> {
        if self.maintenance_admitted {
            return Err(Error {
                code: "closed",
                message: "Runtime admission is closed for maintenance. Await process cleanup before reopening.".into(),
                overlap: None,
            });
        }
        Ok(())
    }
    fn owner(&self, id: &str) -> Result<&Owner, Error> {
        self.check_admission()?;
        if self.closing.contains(id) {
            return Err(Error {
                code: "closed",
                message: "Conversation is closing; await native cleanup.".into(),
                overlap: None,
            });
        }
        self.sessions.get(id).ok_or_else(Error::not_found)
    }
    fn session(&self, id: &str) -> Result<&Rc<api::Session>, Error> {
        let owner = self.owner(id)?;
        if owner.retention.cleanup_failed {
            return Err(cleanup_error());
        }
        Ok(&owner.session)
    }
    fn interrupt(&mut self, id: &str) {
        if let Some(owner) = self.sessions.get_mut(id) {
            owner.retention.interrupt();
        }
    }
    async fn maintain(&mut self, context: &CallContext) -> Vec<Value> {
        if self.maintenance_admitted {
            return Vec::new();
        }
        #[cfg(feature = "retirement-fixtures")]
        let clock = || self.fixture_now;
        #[cfg(not(feature = "retirement-fixtures"))]
        let clock = wasip3::clocks::monotonic_clock::now;
        let mut retired = Vec::new();
        let mut released = Vec::new();
        for (id, owner) in &mut self.sessions {
            let viewed = self.views.values().any(|view| view.conversation == *id);
            // Retained work clones the exact attachment before its native future
            // is polled, and holds it through completion reconciliation. Never
            // retire that attachment or race an explicit owning close.
            if viewed
                || Rc::strong_count(&owner.session) > 1
                || owner.retention.cleanup_failed
                || self.closing.contains(id)
            {
                owner.retention.interrupt();
                continue;
            }
            let status = match owner.session.quiescence(context) {
                Ok(status) => status,
                Err(_) => {
                    // Unknown is not quiescent; no elapsed eligibility survives.
                    owner.retention.interrupt();
                    continue;
                }
            };
            let epoch = status.quiescent.then_some(status.epoch);
            let Some(epoch) = owner.retention.observe(clock, viewed, epoch) else {
                continue;
            };
            // Native linearizes work/owner admission with this conditional close.
            // The plugin loop serializes view commands with maintenance, retaining
            // the owner until awaited native confirmation (including failures).
            match owner.session.close_if_quiescent(context, epoch).await {
                Ok(result) if result.released => {
                    retired.push(json!({"conversation_id":id,"released":true,"lease_released":result.lease_released}));
                    released.push(id.clone());
                }
                Ok(_) => owner.retention.interrupt(),
                Err(_) => {
                    owner.retention.cleanup_failed = true;
                    owner.failed_epoch = Some(epoch);
                    retired.push(json!({"conversation_id":id,"released":false,"lease_released":false,"error":cleanup_error()}));
                }
            }
        }
        for id in released {
            if let Some(owner) = self.sessions.remove(&id) {
                self.public_entries.close(&owner.content);
            }
            self.edits.retain(|_, edit| edit.conversation != id);
            self.diagnostics.remove(&id);
            self.receipts.remove(&id);
        }
        retired
    }
    fn open<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        command: Command,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        self.check_admission()?;
        if self.sessions.len() + self.pending_opens >= protocol::MAX_SESSIONS {
            return Err(Error::limit());
        }
        let opening = match &command {
            Command::Open(conversation) => {
                if self.opening.contains(conversation) || self.closing.contains(conversation) {
                    return Err(Error {
                        code: "busy",
                        message: "Conversation is opening or closing. Await its completion.".into(),
                        overlap: None,
                    });
                }
                Some(conversation.clone())
            }
            Command::Create { .. } => None,
            _ => unreachable!("only opens acquire attachments"),
        };
        let previous = opening.as_ref().and_then(|conversation| {
            self.sessions
                .get(conversation)
                .map(|owner| (owner.session.clone(), owner.failed_epoch))
        });
        if let Some(conversation) = &opening {
            self.opening.insert(conversation.clone());
            self.interrupt(conversation);
        }
        self.pending_opens += 1;
        Ok(async move {
            let result = async {
                if let Some((session, Some(epoch))) = &previous {
                    let retired = session
                        .close_if_quiescent(context, *epoch)
                        .await
                        .map_err(|_| cleanup_error())?;
                    if !retired.released {
                        return Err(cleanup_error());
                    }
                }
                let session = match command {
                    Command::Open(conversation) => {
                        api::open(context, conversation, Some(true)).await
                    }
                    Command::Create { cwd, configuration } => {
                        api::create(context, cwd, configuration.into(), Some(true)).await
                    }
                    _ => unreachable!(),
                }
                .map_err(native_error)?;
                let state = match session.state(context).await {
                    Ok(state) => state,
                    Err(error) => {
                        let close = session.close(context).await;
                        return Err(native_error(close.err().unwrap_or(error)));
                    }
                };
                let session = if let Some((previous, None)) = previous {
                    session.close(context).await.map_err(native_error)?;
                    previous
                } else {
                    Rc::new(session)
                };
                Ok((session, state))
            }
            .await;
            Completion::Opened {
                id,
                opening,
                result,
            }
        }
        .boxed_local())
    }
    fn read<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        command: Command,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        self.check_admission()?;
        let conversation = match &command {
            Command::State(conversation) | Command::View(conversation) => conversation,
            Command::ReadEntries {
                conversation_id, ..
            }
            | Command::ReadPublicEntry {
                conversation_id, ..
            }
            | Command::Cancel {
                conversation_id, ..
            }
            | Command::ChildDetail {
                conversation_id, ..
            }
            | Command::Files {
                conversation_id, ..
            } => conversation_id,
            _ => unreachable!("only independent session reads are retained here"),
        }
        .clone();
        let session = self.session(&conversation)?.clone();
        let content_owner = self.owner(&conversation)?.content.clone();
        let public_entries = self.public_entries.clone();
        self.interrupt(&conversation);
        let subscription = if matches!(command, Command::View(_)) {
            if self.views.len() + self.pending_views.len() >= protocol::MAX_VIEWS {
                return Err(Error::limit());
            }
            self.next_subscription = self
                .next_subscription
                .checked_add(1)
                .ok_or_else(Error::limit)?;
            let subscription = format!("view-{}", self.next_subscription);
            self.pending_views.insert(subscription.clone());
            Some(subscription)
        } else {
            None
        };
        Ok(async move {
            if matches!(command, Command::State(_)) {
                let result = session.state(context).await.map_err(native_error);
                return Completion::State { id, conversation, session, result };
            }
            if let Some(subscription) = subscription {
                let result = async {
                    let reader = session.open_view(api::ViewDetail::Full).map_err(native_error)?;
                    let mut reader = futures::stream::unfold(reader, |mut reader| async move {
                        reader.next().await.map(|event| (event, reader))
                    }).boxed_local();
                    let start = reader.next().await.ok_or(Error { code: "closed", message: "Native view ended before its initial capture.".into(), overlap: None })?;
                    if !matches!(start.item, api::ViewItem::Start(_)) {
                        return Err(Error { code: "failed", message: "Native view did not return its initial capture.".into(), overlap: None });
                    }
                    Ok((reader, start))
                }.await;
                return Completion::View { id, conversation, session, subscription, result };
            }
            let result = async {
                Ok(match command {
                    Command::ReadEntries { selection, .. } => Self::read_entries(context, &session, &public_entries, content_owner, selection).await?,
                    Command::ReadPublicEntry { cut, entry_id, offset, max_bytes, .. } => {
                        let conversation = content_owner.conversation.clone();
                        let encoded = Self::public_entry(context, &session, &public_entries, content_owner, &cut, &entry_id).await?;
                        transfer::content_chunk(json!({"conversation_id":conversation,"cut":cut,"entry_id":entry_id}), &encoded, offset, max_bytes as usize)?
                    },
                    Command::Files { query, max_results, .. } => json!(session.files(context, query, max_results).await.map_err(native_error)?),
                    Command::Cancel { request_id, .. } => {
                        let cancelled = session.cancel_request(context, request_id.clone()).await.map_err(native_error)?;
                        json!({"conversation_id":conversation,"request_id":request_id,"cancel_requested":cancelled})
                    }
                    Command::ChildDetail { handle, attempt, .. } => {
                        let outcome = session.child_outcome(&handle, attempt).map_err(native_error)?;
                        let children = session.children(context).await.map_err(native_error)?;
                        projection::child_detail(&children, outcome.as_ref(), &handle, attempt)
                    }
                    _ => unreachable!(),
                })
            }.await;
            Completion::Reply { id, attachment: Some((conversation, session)), result }
        }.boxed_local())
    }
    fn retain<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        command: Command,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        self.check_admission()?;
        let conversation = match &command {
            Command::Configure {
                conversation_id, ..
            }
            | Command::SetMode {
                conversation_id, ..
            }
            | Command::InspectExtensions {
                conversation_id, ..
            }
            | Command::ReloadPlugins {
                conversation_id, ..
            } => Some(conversation_id),
            Command::Models(id) | Command::RefreshModels(id) => Some(id),
            Command::Catalog(_) | Command::List { .. } => None,
            _ => unreachable!("only independent native waits are retained here"),
        };
        let attachment = conversation
            .map(|conversation| {
                let session = self.session(conversation)?.clone();
                self.interrupt(conversation);
                Ok((conversation.clone(), session))
            })
            .transpose()?;
        Ok(async move {
            let result = async {
                let session = attachment.as_ref().map(|(_, session)| session);
                Ok(match command {
                    Command::Configure { configuration, .. } => json!(session.unwrap()
                        .configure(context, configuration.into()).await.map_err(native_error)?),
                    Command::SetMode { conversation_id, mode } => {
                        let configuration = session.unwrap().configure(context, api::ConfigurationChange {
                            mode: Some(match mode { Mode::Build => api::Mode::Build, Mode::Plan => api::Mode::Plan }),
                            provider: None, model: None, reasoning: None,
                        }).await.map_err(native_error)?;
                        json!({"conversation_id":conversation_id,"mode":configuration.mode})
                    }
                    Command::Models(_) => json!(session.unwrap().models(context).await.map_err(native_error)?),
                    Command::RefreshModels(_) => json!(session.unwrap().refresh_models(context).await.map_err(native_error)?),
                    Command::InspectExtensions { conversation_id, operation_id } => {
                        let session = session.unwrap();
                        let inventory = session.inspect_extensions(context, operation_id).await.map_err(native_error)?;
                        let (skills, omitted_skills) = projection::skills(session.skills().map_err(native_error)?);
                        json!({"conversation_id":conversation_id,"inventory":inventory,"skills":skills,"omitted_skills":omitted_skills})
                    }
                    Command::ReloadPlugins { operation_id, .. } => json!(session.unwrap().reload_plugins(context, operation_id).await.map_err(native_error)?),
                    Command::Catalog(cwd) => json!(api::catalog(context, cwd, Some(true)).await.map_err(native_error)?),
                    Command::List { cwd, cursor } => json!(api::list(context, cwd, cursor).await.map_err(native_error)?),
                    _ => unreachable!("retained command was validated before polling"),
                })
            }.await;
            Completion::Reply { id, attachment, result }
        }.boxed_local())
    }
    fn invoke<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        conversation: String,
        operation: String,
        name: String,
        tail: String,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        let session = self.session(&conversation)?.clone();
        self.receipts
            .entry(conversation.clone())
            .or_default()
            .reserve(&operation)?;
        self.interrupt(&conversation);
        // Discovery is presentation only. Native still owns generation pinning and
        // every admission check when the retained future is polled.
        let descriptor = session
            .commands()
            .map_err(native_error)
            .and_then(|descriptors| {
                descriptors
                    .into_iter()
                    .find(|d| d.name == name || d.aliases.contains(&name))
                    .ok_or(Error {
                        code: "unsupported_command",
                        message:
                            "Unknown or terminal-only command. Choose an effective native command."
                                .into(),
                        overlap: None,
                    })
            });
        Ok(async move {
            let compression = descriptor.as_ref().is_ok_and(|d| d.name == "compress");
            let result = match descriptor {
                Ok(_) => session
                    .command(context, name, tail)
                    .await
                    .map_err(native_error),
                Err(error) => Err(error),
            };
            Completion::Invoked {
                id,
                conversation,
                session,
                operation,
                compression,
                result,
            }
        }
        .boxed_local())
    }
    fn mcp_run<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        conversation: String,
        operation: String,
        name: Option<String>,
        reconnect: bool,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        let session = self.session(&conversation)?.clone();
        self.interrupt(&conversation);
        Ok(async move {
            let result = if reconnect {
                session.mcp_reconnect(context, operation, name).await
            } else {
                session.mcp_apply(context, operation).await
            }
            .map_err(mcp_error);
            Completion::Mcp {
                id,
                conversation,
                session,
                result,
            }
        }
        .boxed_local())
    }
    fn end_views(&mut self, conversation: &str, event: Value) {
        self.views.retain(|subscription, view| {
            if view.conversation != conversation {
                return true;
            }
            self.notifications
                .push_back(json!({"subscription":subscription,"event":event}));
            false
        });
        self.frames
            .retain(|(subscription, _)| self.views.contains_key(subscription));
    }
    fn close<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        conversation: String,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        if self.opening.contains(&conversation) {
            return Err(Error {
                code: "busy",
                message: "Conversation is opening. Await its completion before closing.".into(),
                overlap: None,
            });
        }
        // Explicit close remains a cleanup retry even after failed retirement.
        let session = self.owner(&conversation)?.session.clone();
        self.public_entries
            .close(&self.owner(&conversation)?.content);
        self.interrupt(&conversation);
        self.closing.insert(conversation.clone());
        // This ends read/answer authority immediately, not native cleanup. Only
        // the retained close completion below may acknowledge owning release.
        self.end_views(&conversation, json!({"type":"closed"}));
        Ok(async move {
            let result = session.close(context).await.map_err(native_error);
            Completion::Closed {
                id,
                conversation,
                session,
                result,
            }
        }
        .boxed_local())
    }
    fn completed(&mut self, completed: Completion) -> (protocol::RequestId, Result<Value, Error>) {
        match completed {
            Completion::Opened {
                id,
                opening,
                result,
            } => {
                self.pending_opens -= 1;
                if let Some(conversation) = opening.as_ref() {
                    self.opening.remove(conversation);
                }
                let result = result.map(|(session, state)| {
                    let conversation = state.info.id.clone();
                    let replacing = self
                        .sessions
                        .get(&conversation)
                        .is_some_and(|owner| !Rc::ptr_eq(&owner.session, &session));
                    if replacing {
                        self.public_entries
                            .close(&self.sessions[&conversation].content);
                        self.edits
                            .retain(|_, edit| edit.conversation != conversation);
                        self.diagnostics.remove(&conversation);
                        self.receipts.remove(&conversation);
                    }
                    let content = self
                        .sessions
                        .get(&conversation)
                        .filter(|_| !replacing)
                        .map(|owner| owner.content.clone())
                        .unwrap_or_else(|| Rc::new(ContentOwner::new(conversation.clone())));
                    self.sessions.insert(
                        conversation.clone(),
                        Owner {
                            content,
                            session,
                            retention: Retention::default(),
                            failed_epoch: None,
                        },
                    );
                    if opening.is_some() {
                        self.end_views(
                            &conversation,
                            json!({"type":"invalidated","reason":"reopened"}),
                        );
                    }
                    self.state(&state)
                });
                (id, result)
            }
            Completion::State {
                id,
                conversation,
                session,
                result,
            } => {
                let result = result.and_then(|state| {
                    if !self
                        .sessions
                        .get(&conversation)
                        .is_some_and(|owner| Rc::ptr_eq(&owner.session, &session))
                        || self.closing.contains(&conversation)
                    {
                        return Err(native_error(api::SessionError::Closed));
                    }
                    self.interrupt(&conversation);
                    Ok(self.state(&state))
                });
                (id, result)
            }
            Completion::View {
                id,
                conversation,
                session,
                subscription,
                result,
            } => {
                self.pending_views.remove(&subscription);
                let result = result.and_then(|(reader, start)| {
                    if !self
                        .sessions
                        .get(&conversation)
                        .is_some_and(|owner| Rc::ptr_eq(&owner.session, &session))
                        || self.closing.contains(&conversation)
                    {
                        return Err(native_error(api::SessionError::Closed));
                    }
                    let mut projection = projection::Projection::default();
                    let mut event = projection
                        .event(&start)
                        .expect("start has a safe projection");
                    let diagnostics = self.diagnostics.entry(conversation.clone()).or_default();
                    diagnostics.event(&start);
                    event["state"]["usage"] = diagnostics.usage();
                    event["state"]["compression"] = json!(diagnostics.compression());
                    self.views.insert(
                        subscription.clone(),
                        View {
                            conversation,
                            reader,
                            projection,
                        },
                    );
                    let position = start.position;
                    drop(start);
                    let mut frames = EventFrames::new(subscription.clone(), position, event);
                    let first = frames
                        .next()
                        .expect("a captured view has one or more frames");
                    self.frames.push_back((subscription, frames));
                    Ok(serde_json::from_slice(&first[4..]).expect("encoded view envelope"))
                });
                (id, result)
            }
            Completion::Reply {
                id,
                attachment,
                result,
            } => {
                if let Some((conversation, session)) = attachment
                    && self
                        .sessions
                        .get(&conversation)
                        .is_some_and(|owner| Rc::ptr_eq(&owner.session, &session))
                {
                    self.interrupt(&conversation);
                }
                (id, result)
            }
            Completion::Mcp {
                id,
                conversation,
                session,
                result,
            } => {
                if self
                    .sessions
                    .get(&conversation)
                    .is_some_and(|owner| Rc::ptr_eq(&owner.session, &session))
                {
                    self.interrupt(&conversation);
                }
                (id, result.map(|operation| json!(operation)))
            }
            Completion::Invoked {
                id,
                conversation,
                session,
                operation,
                compression,
                result,
            } => {
                // The saved ID can be reopened before an older invocation settles.
                // Only its exact attachment may update receipts or diagnostics.
                let current = self
                    .sessions
                    .get(&conversation)
                    .is_some_and(|owner| Rc::ptr_eq(&owner.session, &session));
                let result = result.map(|native| {
                    if compression
                        && let api::CommandResult::Submitted(request) = &native
                        && current
                    {
                        self.diagnostics
                            .entry(conversation.clone())
                            .or_default()
                            .compression_started(request);
                    }
                    let mut public = control::outcome(&conversation, &native);
                    public["operation_id"] = json!(operation);
                    public
                });
                // A concurrent explicit close may already have released this owner.
                if current {
                    if let Some(receipts) = self.receipts.get_mut(&conversation) {
                        receipts.settle(&operation, &result);
                    }
                    self.interrupt(&conversation);
                }
                (id, result)
            }
            Completion::Closed {
                id,
                conversation,
                session,
                result,
            } => {
                if self
                    .sessions
                    .get(&conversation)
                    .is_some_and(|owner| Rc::ptr_eq(&owner.session, &session))
                {
                    self.closing.remove(&conversation);
                    if result.is_ok() {
                        self.sessions.remove(&conversation);
                        self.edits
                            .retain(|_, edit| edit.conversation != conversation);
                        self.diagnostics.remove(&conversation);
                        self.receipts.remove(&conversation);
                    } else {
                        self.sessions.get_mut(&conversation).unwrap().content =
                            Rc::new(ContentOwner::new(conversation.clone()));
                        self.interrupt(&conversation);
                    }
                }
                (id, result.map(|()| json!({"closed":true})))
            }
        }
    }
    fn response(&mut self, id: protocol::RequestId, result: Result<Value, Error>) -> Vec<u8> {
        let response = match result {
            Ok(value) => json!({"id":id,"result":value}),
            Err(error) => json!({"id":id,"error":error}),
        };
        protocol::encode(&response).unwrap_or_else(|error| {
            if let Some(subscription) = response
                .get("result")
                .and_then(|value| value.get("subscription"))
                .and_then(Value::as_str)
            {
                self.views.remove(subscription);
            }
            protocol::encode(&json!({"id":id,"error":error})).expect("bounded error frame")
        })
    }
    async fn next_frame(&mut self) -> Option<Vec<u8>> {
        while let Some((_, frames)) = self.frames.front_mut() {
            if let Some(frame) = frames.next() {
                return Some(frame);
            }
            self.frames.pop_front();
        }
        let (subscription, event) = self.next_event().await;
        match event {
            Some(event) => {
                let projected = self.event(&subscription, &event)?;
                let position = event.position;
                drop(event);
                let mut frames = EventFrames::new(subscription.clone(), position, projected);
                let first = frames.next();
                self.frames.push_back((subscription, frames));
                first
            }
            None => {
                self.views.remove(&subscription);
                Some(
                    protocol::encode(
                        &json!({"subscription":subscription,"event":{"type":"closed"}}),
                    )
                    .expect("bounded view close"),
                )
            }
        }
    }

    async fn next_event(&mut self) -> (String, Option<api::ViewEvent>) {
        // Empty views must not spin/starve stdin. Pending reads live inside each
        // retained stream; cancellation of this selection does not lose an item.
        if self.views.is_empty() {
            return futures::future::pending().await;
        }
        let reads = self
            .views
            .iter_mut()
            .map(|(id, view)| {
                let id = id.clone();
                view.reader
                    .next()
                    .map(move |event| (id, event))
                    .boxed_local()
            })
            .collect::<Vec<_>>();
        futures::future::select_all(reads).await.0
    }
    fn state(&mut self, state: &api::ViewState) -> Value {
        let diagnostics = self.diagnostics.entry(state.info.id.clone()).or_default();
        diagnostics.reconcile(state);
        let mut public = projection::state(state);
        public["usage"] = diagnostics.usage();
        public["compression"] = json!(diagnostics.compression());
        public
    }
    fn event(&mut self, subscription: &str, event: &api::ViewEvent) -> Option<Value> {
        let view = self
            .views
            .get_mut(subscription)
            .expect("selected view exists");
        let diagnostics = self
            .diagnostics
            .entry(view.conversation.clone())
            .or_default();
        let changed = diagnostics.event(event);
        let mut projected = view.projection.event(event);
        if let Some(value) = projected.as_mut() {
            if value.get("state").is_some() {
                value["state"]["usage"] = diagnostics.usage();
                value["state"]["compression"] = json!(diagnostics.compression());
            }
            if changed {
                value["usage"] = diagnostics.usage();
                value["compression"] = json!(diagnostics.compression());
            }
        } else if changed {
            projected = Some(
                json!({"type":"usage","usage":diagnostics.usage(),"compression":diagnostics.compression()}),
            );
        }
        projected
    }
    async fn overlap(
        &self,
        context: &CallContext,
        target: &api::ViewState,
    ) -> Result<Overlap, Error> {
        let mut overlap = Overlap::new(target);
        // Query native state, never infer activity from a connected view or owner.
        // Commands are admitted sequentially by this one frontend, while native
        // workloads run independently. No scheduler or reservation is introduced.
        for (id, owner) in &self.sessions {
            if id != &target.info.id {
                let state = owner.session.state(context).await.map_err(native_error)?;
                overlap.include(&target.info.id, &state);
            }
        }
        overlap.conversations.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(overlap)
    }

    async fn command(&mut self, context: &CallContext, command: Command) -> Result<Value, Error> {
        if !matches!(command, Command::Ping | Command::MaintenanceStatus) {
            self.check_admission()?;
        }
        Ok(match command {
            Command::Ping => json!({"protocol":1,"plugin":"studio.frontend"}),
            Command::MaintenanceStatus => {
                json!({"admitted":self.maintenance_admitted,"cleanup_failed":self.cleanup_failed})
            }
            Command::PrepareRestart | Command::Shutdown => {
                let idle_only = matches!(command, Command::PrepareRestart);
                let ids = match api::drain(context, idle_only).await {
                    Ok(ids) => ids,
                    Err(api::SessionError::Busy(_)) => {
                        return Err(Error {
                            code: "busy",
                            message: "Whole-runtime restart refused: a hosted conversation has active, queued, question, child, tool, MCP, opening or cleanup work. Stop it explicitly and await cleanup first.".into(),
                            overlap: None,
                        });
                    }
                    Err(api::SessionError::Failed(_)) => {
                        self.maintenance_admitted = true;
                        self.cleanup_failed = true;
                        return Err(Error {
                            code: "cleanup_failed",
                            message: "Native conversation cleanup is incomplete. Runtime admission is closed; do not replace this process or report clean shutdown.".into(),
                            overlap: None,
                        });
                    }
                    Err(error) => return Err(native_error(error)),
                };
                self.maintenance_admitted = true;
                self.views.clear();
                self.frames.clear();
                for owner in self.sessions.values() {
                    self.public_entries.close(&owner.content);
                }
                self.sessions.clear();
                self.edits.clear();
                self.closing.clear();
                self.diagnostics.clear();
                self.receipts.clear();
                json!({"cleanup_confirmed":true,"scope":"all_hosted_conversations","conversation_ids":ids,"runtime_cleanup":"pending_process_exit"})
            }
            #[cfg(feature = "retirement-fixtures")]
            Command::RetentionFixture { advance_ns } => {
                // Freeze real elapsed time only in the separately built acceptance
                // component. Native eligibility/ownership/close remain real.
                let mut retired = self.maintain(context).await;
                self.fixture_now = self
                    .fixture_now
                    .checked_add(advance_ns)
                    .ok_or_else(Error::limit)?;
                retired.extend(self.maintain(context).await);
                let owners = self.sessions.iter().map(|(id, owner)| {
                    let status = owner.session.quiescence(context).ok();
                    json!({"conversation_id":id,"viewed":self.views.values().any(|view| view.conversation == *id),
                        "quiescent":status.as_ref().is_some_and(|value| value.quiescent),
                        "epoch":status.map(|value| value.epoch),"cleanup_failed":owner.retention.cleanup_failed})
                }).collect::<Vec<_>>();
                json!({"now_ns":self.fixture_now,"retired":retired,"owners":owners})
            }
            Command::Skills(id) => {
                crate::inputs::skills(self.session(&id)?.skills().map_err(native_error)?)
            }
            Command::Subagents(id) => {
                json!({"subagents": self.session(&id)?.subagents().map_err(native_error)?})
            }
            Command::Prompt {
                conversation_id,
                submission_key,
                input,
                overlap_confirmed,
            } => {
                // Even an overlap refusal interrupts the continuous idle interval.
                self.interrupt(&conversation_id);
                let session = self.session(&conversation_id)?;
                if !overlap_confirmed
                    && session
                        .submitted_request(context, submission_key.clone())
                        .await
                        .map_err(native_error)?
                        .is_none()
                {
                    // Native checks the whole journal, including inactive branches.
                    // A retry is not new work; never infer keys from view history.
                    let state = session.state(context).await.map_err(native_error)?;
                    self.overlap(context, &state).await?.check()?;
                }
                let request_id = session
                    .prompt(
                        context,
                        input,
                        mimir_plugin_sdk::raw::input::Delivery::Start,
                        Some(submission_key.clone()),
                    )
                    .await
                    .map_err(prompt_error)?;
                json!({"conversation_id":conversation_id,"submission_key":submission_key,"request_id":request_id})
            }
            Command::ChangeGoal {
                conversation_id,
                revision,
                change,
            } => {
                let request_id = self
                    .session(&conversation_id)?
                    .change_goal(context, revision, change)
                    .await
                    .map_err(native_error)?;
                json!({"conversation_id":conversation_id,"request_id":request_id})
            }
            Command::DecidePlan {
                conversation_id,
                plan_id,
                plan_fingerprint,
                plan_status,
                decision,
            } => {
                let request_id = self
                    .session(&conversation_id)?
                    .decide_plan(
                        context,
                        plan_id.clone(),
                        plan_fingerprint,
                        plan_status,
                        decision,
                    )
                    .await
                    .map_err(native_error)?;
                json!({"conversation_id":conversation_id,"plan_id":plan_id,"decision":decision,"request_id":request_id})
            }
            Command::Answer {
                conversation_id,
                subscription,
                request_id,
                user_request_id,
                answers,
            } => {
                let stale = || {
                    Error {
                    code: "stale_answer",
                    message: "This question is no longer answerable from this view. Reconnect and check the current question and accepted history before answering.".into(),
                    overlap: None,
                }
                };
                let view = self.views.get(&subscription).ok_or_else(stale)?;
                if view.conversation != conversation_id
                    || !view.projection.matches_answer(
                        &conversation_id,
                        &request_id,
                        &user_request_id,
                    )
                {
                    return Err(stale());
                }
                // The incarnation-pinned native handle checks active execution,
                // cancellation, exact pending ID and all answer controls atomically.
                self.session(&conversation_id)?
                    .answer(&request_id, &user_request_id, &answers)
                    .map_err(|error| match error {
                        api::SessionError::NotFound(_) | api::SessionError::Closed => stale(),
                        _ => native_error(error),
                    })?;
                json!({"conversation_id":conversation_id,"subscription":subscription,"request_id":request_id,"user_request_id":user_request_id,"accepted":true})
            }
            Command::Commands(id) => {
                control::catalog(&id, &self.session(&id)?.commands().map_err(native_error)?)?
            }
            Command::Receipt {
                conversation_id,
                operation_id,
            } => {
                self.session(&conversation_id)?;
                self.receipts
                    .entry(conversation_id.clone())
                    .or_default()
                    .read(&conversation_id, &operation_id)?
            }
            Command::Diagnostics {
                conversation_id,
                kind,
            } => {
                let state = self
                    .session(&conversation_id)?
                    .state(context)
                    .await
                    .map_err(native_error)?;
                self.diagnostics
                    .entry(conversation_id.clone())
                    .or_default()
                    .reconcile(&state);
                let data = if matches!(kind, DiagnosticKind::Context) {
                    let snapshot = self
                        .session(&conversation_id)?
                        .context_snapshot(
                            context,
                            api::ContextSelection {
                                max_messages: control::CONTEXT_MESSAGES,
                                max_bytes: control::CONTEXT_BYTES,
                            },
                        )
                        .await
                        .map_err(native_error)?;
                    control::context(&snapshot)
                } else {
                    self.session(&conversation_id)?;
                    self.diagnostics
                        .entry(conversation_id.clone())
                        .or_default()
                        .read(kind)
                };
                let clipped = data
                    .get("omitted_messages")
                    .and_then(Value::as_u64)
                    .is_some_and(|n| n > 0)
                    || data
                        .get("incomplete_messages")
                        .and_then(Value::as_u64)
                        .is_some_and(|n| n > 0)
                    || data
                        .get("omitted_attempts")
                        .and_then(Value::as_u64)
                        .is_some_and(|n| n > 0);
                json!({"conversation_id":conversation_id,"kind":kind,"data":data,"clipped":clipped})
            }
            Command::McpRelease {
                conversation_id,
                edit_id,
            } => {
                self.session(&conversation_id)?;
                self.edits
                    .get(&edit_id)
                    .filter(|edit| edit.conversation == conversation_id)
                    .ok_or_else(Error::not_found)?;
                self.edits.remove(&edit_id);
                json!({"released":true})
            }
            Command::McpRun { .. } => return Err(Error::invalid()), // retained by Frontend::run
            Command::McpInspectOperation {
                conversation_id,
                operation_id,
            } => {
                json!(
                    self.session(&conversation_id)?
                        .mcp_inspect_operation(&operation_id)
                        .map_err(mcp_error)?
                )
            }
            Command::McpInventory(id) => {
                json!(self.session(&id)?.mcp_inventory().map_err(mcp_error)?)
            }
            Command::McpEdit {
                conversation_id,
                source,
                name,
            } => {
                // Independent writers retain independent native revisions, even for
                // the same target. Never evict a still-open browser draft silently.
                if self.edits.len() >= 128 {
                    return Err(Error::limit());
                }
                let native = self
                    .session(&conversation_id)?
                    .mcp_edit(&source, &name)
                    .map_err(mcp_error)?;
                let (metadata, json) = native.read().map_err(mcp_error)?;
                self.next_edit = self.next_edit.checked_add(1).ok_or_else(Error::limit)?;
                let id = format!("edit-{}", self.next_edit);
                let result = draft(&id, metadata, json);
                // Do not retain a resource if the browser cannot receive its ID.
                protocol::encode(&json!({"id":9_007_199_254_740_991u64,"result":&result}))
                    .map_err(|_| Error::limit())?;
                self.edits.insert(
                    id,
                    Edit {
                        conversation: conversation_id,
                        native,
                    },
                );
                result
            }
            Command::McpSave {
                conversation_id,
                edit_id,
                revision,
                json,
            } => {
                self.interrupt(&conversation_id);
                self.session(&conversation_id)?;
                let edit = self
                    .edits
                    .get(&edit_id)
                    .filter(|edit| edit.conversation == conversation_id)
                    .ok_or_else(Error::not_found)?;
                let (metadata, json) = edit
                    .native
                    .save(context, &revision, &json)
                    .map_err(mcp_error)?;
                let configured_state = json!(metadata.configured_state);
                let inventory = self
                    .session(&conversation_id)
                    .and_then(|session| session.mcp_inventory().map_err(mcp_error))
                    .map(|inventory| json!(inventory));
                protocol::saved_result(draft(&edit_id, metadata, json), configured_state, inventory)
            }
            Command::Overlap(id) => {
                let target = self
                    .session(&id)?
                    .state(context)
                    .await
                    .map_err(native_error)?;
                json!(self.overlap(context, &target).await?)
            }
            Command::CloseView(subscription) => {
                self.views
                    .remove(&subscription)
                    .ok_or_else(Error::not_found)?;
                self.frames.retain(|(id, _)| id != &subscription);
                json!({"closed":true})
            }
            Command::Invoke { .. }
            | Command::Create { .. }
            | Command::Open(_)
            | Command::State(_)
            | Command::View(_)
            | Command::ReadEntries { .. }
            | Command::ReadPublicEntry { .. }
            | Command::Cancel { .. }
            | Command::ChildDetail { .. }
            | Command::Files { .. }
            | Command::Close(_)
            | Command::Configure { .. }
            | Command::SetMode { .. }
            | Command::Models(_)
            | Command::RefreshModels(_)
            | Command::InspectExtensions { .. }
            | Command::ReloadPlugins { .. }
            | Command::Catalog(_)
            | Command::List { .. } => {
                unreachable!("long-lived operations are retained by the frontend pump")
            }
        })
    }
    async fn read_entries(
        context: &CallContext,
        session: &api::Session,
        cache: &PublicEntryCache,
        owner: Rc<ContentOwner>,
        selection: api::EntrySelection,
    ) -> Result<Value, Error> {
        let mut page = session
            .read_entries(context, selection.clone())
            .await
            .map_err(native_error)?;
        let mut public = projection::EntryPage::new(&page, &selection);
        if !matches!(selection.anchor, api::EntryAnchor::After(_)) {
            page.entries.reverse();
        }
        let mut entries = page.entries.into_iter().peekable();
        while let Some(item) = entries.next() {
            match item {
                api::PageEntry::Entry(entry) => {
                    let native_bytes = serde_json::to_vec(&entry).unwrap().len() as u64;
                    let rows = projection::entry(&entry);
                    if !public.push(entry.id, rows, native_bytes)? {
                        break;
                    }
                }
                api::PageEntry::Oversized(header) => {
                    if !public.is_empty() {
                        public.defer();
                        break;
                    }
                    let native_bytes = serde_json::to_vec(&header).unwrap().len() as u64;
                    let encoded = Self::public_entry(
                        context,
                        session,
                        cache,
                        owner.clone(),
                        &page.cut,
                        &header.id,
                    )
                    .await?;
                    public.push_encoded(header.id, &encoded, native_bytes)?;
                    if entries.peek().is_some() {
                        public.defer();
                    }
                    break;
                }
            }
        }
        Ok(public.finish())
    }

    async fn public_entry(
        context: &CallContext,
        session: &api::Session,
        cache: &PublicEntryCache,
        owner: Rc<ContentOwner>,
        cut: &api::JournalCut,
        id: &str,
    ) -> Result<Rc<str>, Error> {
        cache
            .get(
                owner,
                cut,
                id,
                async {
                    session
                        .quiescence(context)
                        .map(|_| ())
                        .map_err(native_error)
                },
                async {
                    let mut buffer = Vec::new();
                    let mut total = None;
                    loop {
                        let chunk = session
                            .read_entry_chunk(
                                context,
                                api::ChunkSelection {
                                    cut: cut.clone(),
                                    id: id.into(),
                                    offset: buffer.len() as u64,
                                    max_bytes: 4 * 1024 * 1024,
                                },
                            )
                            .await
                            .map_err(native_error)?;
                        let size = usize::try_from(chunk.total).map_err(|_| Error::limit())?;
                        if chunk.id != id
                            || chunk.offset != buffer.len() as u64
                            || chunk.bytes.is_empty()
                            || total.is_some_and(|total| total != size)
                            || chunk.bytes.len() > size.saturating_sub(buffer.len())
                        {
                            return Err(Error {
                                code: "failed",
                                message: "Native saved entry read was inconsistent.".into(),
                                overlap: None,
                            });
                        }
                        if total.is_none() {
                            buffer.try_reserve_exact(size).map_err(|_| Error::limit())?;
                            total = Some(size);
                        }
                        buffer.extend(chunk.bytes);
                        if buffer.len() == size {
                            break;
                        }
                    }
                    let entry: api::DisplayEntry =
                        serde_json::from_slice(&buffer).map_err(|_| Error {
                            code: "failed",
                            message: "Native saved entry could not be projected.".into(),
                            overlap: None,
                        })?;
                    drop(buffer);
                    if entry.id != id {
                        return Err(Error::invalid());
                    }
                    let rows = projection::entry(&entry);
                    drop(entry);
                    Ok(serde_json::to_string(&rows).expect("public rows serialize"))
                },
            )
            .await
    }
    async fn close_all(&mut self, context: &CallContext) -> Result<(), String> {
        self.views.clear();
        self.frames.clear();
        self.edits.clear();
        for owner in self.sessions.values() {
            self.public_entries.close(&owner.content);
        }
        let mut failed = false;
        for (_, owner) in self.sessions.drain() {
            // Attempt every owner even if one native close reports failure.
            if owner.session.close(context).await.is_err() {
                failed = true;
            }
        }
        if failed {
            Err("conversation close failed; host recovery remains awaited".into())
        } else {
            Ok(())
        }
    }
}

impl Frontend for StudioFrontend {
    async fn run(&self, context: &CallContext) -> Result<(), String> {
        let (input, input_done) = wasip3::cli::stdin::read_via_stream();
        // A WASI StreamRead can consume bytes even when dropped before yielding
        // them. Keep the actual read inside this retained stream when a native
        // view wins select; dropping only Next must never discard command bytes.
        let mut chunks = futures::stream::unfold(input, |mut input| async move {
            let chunk = input.read(Vec::with_capacity(8192)).await;
            Some((chunk, input))
        })
        .boxed_local();
        let (mut output, bytes) = wasip3::wit_stream::new();
        let output_done = wasip3::cli::stdout::write_via_stream(bytes);
        let mut runtime = Runtime::default();
        let mut pending = FuturesUnordered::<LocalBoxFuture<'_, Completion>>::new();
        let mut decoder = protocol::Decoder::default();
        // Retain the timer across stream/command selections, so a busy stream
        // cannot indefinitely defer maintenance of a different idle conversation.
        let mut tick = wasip3::clocks::monotonic_clock::wait_for(1_000_000_000).boxed_local();
        let mut eof = false;
        let result = async {
            loop {
                if let Some(notification) = runtime.notifications.pop_front() {
                    let frame = protocol::encode(&notification).expect("bounded view invalidation");
                    if !output.write_all(frame).await.is_empty() { return Err("frontend output closed".into()); }
                    continue;
                }
                // Poll retained invocations even during a burst of buffered input.
                // Dropping Next never drops the futures owned by FuturesUnordered.
                if let Some(Some(completed)) = pending.next().now_or_never() {
                    let (id, result) = runtime.completed(completed);
                    if !output.write_all(runtime.response(id, result)).await.is_empty() { return Err("frontend output closed".into()); }
                    continue;
                }
                if let Some(body) = decoder.take()? {
                    let request: Request = serde_json::from_slice(&body).map_err(|_| "invalid frontend JSON request".to_string())?;
                    drop(body);
                    let (id, result) = match request.command() {
                        Ok((id, command @ (Command::Open(_) | Command::Create { .. }))) => {
                            let admission = if pending.len() >= MAX_PENDING_COMMANDS { Err(Error::limit()) }
                                else { runtime.open(context, id, command) };
                            match admission { Ok(future) => { pending.push(future); continue; }, Err(error) => (id, Err(error)) }
                        },
                        Ok((id, command @ (Command::State(_) | Command::View(_) | Command::ReadEntries { .. } | Command::ReadPublicEntry { .. }
                            | Command::ChildDetail { .. } | Command::Files { .. } | Command::Cancel { .. }))) => {
                            // Reserve control admission even when history/discovery fills its budget.
                            let limit = if matches!(command, Command::Cancel { .. }) { MAX_PENDING_COMMANDS + 16 } else { MAX_PENDING_COMMANDS };
                            let admission = if pending.len() >= limit { Err(Error::limit()) }
                                else { runtime.read(context, id, command) };
                            match admission { Ok(future) => { pending.push(future); continue; }, Err(error) => (id, Err(error)) }
                        },
                        Ok((id, Command::Invoke {conversation_id, operation_id, name, tail})) => {
                            let admission = if pending.len() >= MAX_PENDING_COMMANDS { Err(Error::limit()) }
                                else { runtime.invoke(context, id, conversation_id, operation_id, name, tail) };
                            match admission { Ok(future) => { pending.push(future); continue; }, Err(error) => (id, Err(error)) }
                        },
                        Ok((id, Command::McpRun { conversation_id, operation_id, name, reconnect })) => {
                            let admission = if pending.len() >= MAX_PENDING_COMMANDS { Err(Error::limit()) }
                                else { runtime.mcp_run(context, id, conversation_id, operation_id, name, reconnect) };
                            match admission { Ok(future) => { pending.push(future); continue; }, Err(error) => (id, Err(error)) }
                        },
                        Ok((id, Command::Close(conversation))) => {
                            let admission = if pending.len() >= MAX_PENDING_COMMANDS { Err(Error::limit()) }
                                else { runtime.close(context, id, conversation) };
                            match admission { Ok(future) => { pending.push(future); continue; }, Err(error) => (id, Err(error)) }
                        },
                        Ok((id, command @ (Command::Configure { .. } | Command::SetMode { .. }
                            | Command::Models(_) | Command::RefreshModels(_) | Command::InspectExtensions { .. }
                            | Command::ReloadPlugins { .. } | Command::Catalog(_) | Command::List { .. }))) => {
                            let admission = if pending.len() >= MAX_PENDING_COMMANDS { Err(Error::limit()) }
                                else { runtime.retain(context, id, command) };
                            match admission { Ok(future) => { pending.push(future); continue; }, Err(error) => (id, Err(error)) }
                        },
                        Ok((id, command)) => (id, runtime.command(context, command).await),
                        Err((id, error)) => (id, Err(error)),
                    };
                    if !output.write_all(runtime.response(id, result)).await.is_empty() { return Err("frontend output closed".into()); }
                    runtime.maintain(context).await;
                    continue;
                }
                if eof { decoder.finish()?; return Ok(()); }
                futures::select_biased! {
                    completed = next_pending(&mut pending).fuse() => {
                        let (id, result) = runtime.completed(completed);
                        if !output.write_all(runtime.response(id, result)).await.is_empty() { return Err("frontend output closed".into()); }
                    },
                    chunk = chunks.next().fuse() => {
                        let chunk = chunk.expect("retained stdin stream always yields a read result");
                        eof = matches!(chunk.0, mimir_plugin_sdk::wit_bindgen::StreamResult::Dropped);
                        decoder.push(&chunk.1)?;
                    },
                    () = tick.as_mut().fuse() => {
                        runtime.maintain(context).await;
                        tick = wasip3::clocks::monotonic_clock::wait_for(1_000_000_000).boxed_local();
                    },
                    frame = runtime.next_frame().fuse() => {
                        if let Some(frame) = frame
                            && !output.write_all(frame).await.is_empty() { return Err("frontend output closed".into()); }
                    },
                }
            }
        }.await;
        // Close input admission first. Native owning close cancels command work;
        // poll retained invocations alongside it until both have actually settled.
        // On callback cancellation/trap the host performs awaited activation recovery.
        drop(chunks);
        let (cleanup, opened_cleanup) = futures::join!(runtime.close_all(context), async {
            let mut failed = false;
            while let Some(completed) = pending.next().await {
                if let Completion::Opened {
                    result: Ok((session, _)),
                    ..
                } = completed
                {
                    failed |= session.close(context).await.is_err();
                }
            }
            if failed {
                Err("pending conversation close failed".to_string())
            } else {
                Ok(())
            }
        });
        let cleanup = cleanup.and(opened_cleanup);
        let cleanup = if runtime.cleanup_failed {
            Err("native maintenance cleanup failed; shutdown was not clean".into())
        } else {
            cleanup
        };
        drop(output);
        let flushed = output_done
            .await
            .map_err(|_| "frontend stdout failed".to_string());
        // On protocol errors, dropping stdin closes admission and returning lets
        // host recovery cancel pending OS reads instead of waiting on the peer.
        if eof {
            input_done
                .await
                .map_err(|_| "frontend stdin failed".to_string())?;
        }
        result.and(cleanup).and(flushed)
    }
}

mimir_plugin_sdk::export!(StudioFrontend, frontend);
