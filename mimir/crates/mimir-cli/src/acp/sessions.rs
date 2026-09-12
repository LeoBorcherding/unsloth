use crate::runtime::session_registry::{RegistryState, TransitionError};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        CloseSessionResponse, DeleteSessionResponse, ListSessionsResponse, NewSessionResponse,
        SessionConfigOption, SessionId, SessionInfo, SetSessionConfigOptionRequest,
        SetSessionConfigOptionResponse,
    },
};
use mimir_agent::SessionMode;
use tokio::sync::Mutex;

use crate::{
    headless::AcpArgs,
    mcp::SessionMcpServer,
    plan::PlanStore,
    runtime::{RuntimeHost, SessionFrontend, SessionHostOpen},
    session::{SessionConfig, delete_tool_output_artifacts},
};

use super::{
    actor::SessionClient,
    elicitation::FormResponder,
    error::{internal, invalid_params, invalid_request},
    mcp::session_mcp_servers,
    terminal::AcpTerminalRuntime,
};

const CLEANUP_TIMEOUT: Duration = Duration::from_secs(12);

/// Concurrency-safe registry scoped to exactly one ACP connection.
pub(super) struct SessionRegistry {
    runtime: RuntimeHost,
    args: AcpArgs,
    inner: Mutex<RegistryState<Arc<SessionClient>>>,
}

impl SessionRegistry {
    pub(super) fn new(runtime: RuntimeHost, args: AcpArgs) -> Self {
        Self {
            runtime,
            args,
            inner: Mutex::new(RegistryState::default()),
        }
    }

    pub(super) async fn create(
        &self,
        cwd: PathBuf,
        additional_directories: &[PathBuf],
        servers: &[agent_client_protocol::schema::v1::McpServer],

        connection: &ConnectionTo<Client>,
        terminal_supported: bool,
        form_supported: bool,
    ) -> agent_client_protocol::Result<NewSessionResponse> {
        let cwd = validate_cwd(cwd)?;
        reject_additional_directories(additional_directories)?;
        let mcp_servers = session_mcp_servers(servers)?;
        let id = loop {
            let id = mimir_memory::new_session_id();
            if self.reserve(&id).await.is_ok() {
                break id;
            }
        };
        let result = self
            .open_reserved(
                id.clone(),
                cwd,
                mcp_servers,
                false,
                connection,
                terminal_supported,
                form_supported,
            )
            .await;
        if result.is_err() {
            self.release_reservation(&id).await;
        }
        result?;
        let options = self
            .inner
            .lock()
            .await
            .actor(&id)
            .expect("newly activated ACP session")
            .config_options();
        Ok(NewSessionResponse::new(id).config_options(options))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
    )]
    pub(super) async fn activate_existing(
        &self,
        session_id: SessionId,
        cwd: PathBuf,
        additional_directories: &[PathBuf],
        servers: &[agent_client_protocol::schema::v1::McpServer],
        replay: bool,
        connection: &ConnectionTo<Client>,

        terminal_supported: bool,
        form_supported: bool,
    ) -> agent_client_protocol::Result<Vec<SessionConfigOption>> {
        let id = session_id.to_string();
        let cwd = validate_cwd(cwd)?;

        reject_additional_directories(additional_directories)?;
        let mcp_servers = session_mcp_servers(servers)?;
        self.reserve(&id).await?;
        let result = async {
            let actor = self
                .open_actor(
                    id.clone(),
                    cwd,
                    mcp_servers,
                    true,
                    connection,
                    terminal_supported,
                    form_supported,
                )
                .await?;
            let activation = async {
                actor.attach(connection, &session_id, replay).await?;
                self.activate(id.clone(), Arc::clone(&actor)).await
            }
            .await;
            if let Err(error) = activation {
                shutdown_actor(&actor).await.map_err(|cleanup| {
                    internal(format!(
                        "{error}; opened session cleanup also failed: {cleanup}"
                    ))
                })?;
                return Err(error);
            }
            Ok(())
        }
        .await;
        if result.is_err() {
            self.release_reservation(&id).await;
        }
        result?;
        Ok(self.actor(&session_id).await?.config_options())
    }

    async fn open_reserved(
        &self,
        id: String,
        cwd: PathBuf,
        mcp_servers: Vec<SessionMcpServer>,
        restore: bool,

        connection: &ConnectionTo<Client>,
        terminal_supported: bool,
        form_supported: bool,
    ) -> agent_client_protocol::Result<()> {
        let actor = self
            .open_actor(
                id.clone(),
                cwd,
                mcp_servers,
                restore,
                connection,
                terminal_supported,
                form_supported,
            )
            .await?;
        let activation = async {
            actor
                .attach(connection, &SessionId::new(id.clone()), false)
                .await?;
            self.activate(id, Arc::clone(&actor)).await
        }
        .await;
        if let Err(error) = activation {
            let rollback = if restore {
                Ok(())
            } else {
                actor
                    .controller
                    .rollback_persisted_creation()
                    .await
                    .map_err(internal)
            };
            let cleanup = shutdown_actor(&actor).await;
            return match (rollback, cleanup) {
                (Ok(()), Ok(())) => Err(error),
                (rollback, cleanup) => Err(internal(format!(
                    "{error}; rollback={}; cleanup={}",
                    rollback
                        .err()
                        .map_or_else(|| "ok".to_string(), |error| error.to_string()),
                    cleanup
                        .err()
                        .map_or_else(|| "ok".to_string(), |error| error.to_string())
                ))),
            };
        }
        Ok(())
    }

    async fn open_actor(
        &self,
        id: String,
        cwd: PathBuf,
        mcp_servers: Vec<SessionMcpServer>,
        restore: bool,

        connection: &ConnectionTo<Client>,
        terminal_supported: bool,
        form_supported: bool,
    ) -> agent_client_protocol::Result<Arc<SessionClient>> {
        // Retain initialization and rollback state on the heap across suspension.
        Box::pin(async move {
            let store = self.runtime.config_store();
            let (mut config, config_warnings) = SessionConfig::for_cwd_with_launch_options(
                store,
                &cwd,
                self.args.project_trust_override,
                crate::trust::ProjectTrustInteraction::Headless,
            );
            config.id.clone_from(&id);

            if restore {
                let memory = mimir_memory::JsonlSessionStore::with_cwd(&config.dir, &cwd);
                ensure_persisted_cwd(&memory, &id, &cwd).await?;
            }
            for warning in config_warnings {
                eprintln!("ACP config warning: {warning}");
            }

            let terminal = terminal_supported.then(|| {
                self.runtime
                    .sessions
                    .get(&id)
                    .and_then(|attachment| {
                        attachment
                            .controller
                            .tool_extensions
                            .get::<AcpTerminalRuntime>()
                    })
                    .map_or_else(
                        || AcpTerminalRuntime::new(connection.clone(), SessionId::new(id.clone())),
                        |terminal| (*terminal).clone(),
                    )
            });
            let previous_form = self.runtime.sessions.get(&id).and_then(|attachment| {
                attachment.controller.tool_extensions.get::<FormResponder>()
            });
            let tool_extensions = terminal.as_ref().map_or_else(
                mimir_tools::Extensions::default,
                AcpTerminalRuntime::extensions,
            );
            tool_extensions.insert(super::QuestionPolicy(form_supported));
            if form_supported {
                let form = FormResponder::new(connection.clone(), SessionId::new(id.clone()));
                tool_extensions.insert(form.clone());
                tool_extensions
                    .insert::<mimir_tools::ask_user::UserResponderHandle>(Arc::new(form));
            }

            let (attachment, host_warnings, _) = self
                .runtime
                .open_controller(
                    SessionHostOpen {
                        session_config: config,
                        mode: SessionMode::Build,

                        frontend: SessionFrontend::Acp,
                        interactive: false,
                        connection: None,

                        resolve_default: true,
                        mcp_servers: mcp_servers.clone(),
                        require_trace: false,

                        tool_extensions: tool_extensions.fork(),
                    },
                    restore,
                )
                .await
                .map_err(super::error::configuration)?;
            for warning in host_warnings {
                eprintln!("ACP session warning: {warning}");
            }

            let warnings = attachment
                .controller
                .mcp
                .set_session_servers(mcp_servers)
                .await
                .map_err(|_| internal("MCP setup failed; check MCP configuration and logs on the host running Mimir."))?;
            for warning in warnings {
                eprintln!("ACP MCP warning: {warning}");
            }
            if let Some(previous) = previous_form {
                previous.detach();
            }
            attachment
                .controller
                .tool_extensions
                .remove::<FormResponder>();
            attachment
                .controller
                .tool_extensions
                .remove::<mimir_tools::ask_user::UserResponderHandle>();
            attachment
                .controller
                .tool_extensions
                .extend(&tool_extensions);
            attachment.controller.refresh_capabilities();
            let (cwd, _) = attachment.controller.input_context().map_err(internal)?;
            let context_window = attachment.controller.context_window();
            Ok(Arc::new(SessionClient::new(
                attachment,
                cwd,
                context_window,
                terminal,
            )))
        })
        .await
    }

    async fn reserve(&self, id: &str) -> agent_client_protocol::Result<()> {
        mimir_memory::validate_session_id(id)
            .map_err(|error| invalid_params(format!("invalid session id: {error}")))?;
        if !self.inner.lock().await.reserve(id) {
            return Err(invalid_request(
                "session is already active on this connection",
            ));
        }
        Ok(())
    }

    async fn activate(
        &self,
        id: String,
        actor: Arc<SessionClient>,
    ) -> agent_client_protocol::Result<()> {
        if self.inner.lock().await.activate(id, actor).is_err() {
            return Err(invalid_request("session activation race was rejected"));
        }
        Ok(())
    }

    async fn release_reservation(&self, id: &str) {
        self.inner.lock().await.rollback_reservation(id);
    }

    pub(super) async fn acquire_prompt(
        &self,
        request: &agent_client_protocol::schema::v1::PromptRequest,
    ) -> agent_client_protocol::Result<super::actor::PromptLease> {
        self.actor(&request.session_id)
            .await?
            .acquire_prompt(request)
    }

    pub(super) async fn command_snapshot(
        &self,
        session_id: &SessionId,
    ) -> agent_client_protocol::Result<crate::commands::CommandSnapshot> {
        self.actor(session_id)
            .await?
            .controller
            .command_snapshot()
            .map_err(internal)
    }

    pub(super) async fn command_updates(
        &self,
        session_id: &SessionId,
    ) -> agent_client_protocol::Result<tokio::sync::watch::Receiver<u64>> {
        self.actor(session_id)
            .await?
            .controller
            .command_updates()
            .map_err(internal)
    }

    pub(super) async fn set_config_option(
        &self,
        request: SetSessionConfigOptionRequest,
    ) -> agent_client_protocol::Result<SetSessionConfigOptionResponse> {
        self.actor(&request.session_id)
            .await?
            .set_config_option(&request)
            .await
    }

    pub(super) async fn cancel(&self, session_id: &SessionId) {
        if let Some(actor) = self
            .inner
            .lock()
            .await
            .actor(&session_id.to_string())
            .cloned()
        {
            actor.controller.cancel();
        }
    }

    pub(super) async fn close(
        &self,
        session_id: &SessionId,
        connection: &ConnectionTo<Client>,
    ) -> agent_client_protocol::Result<CloseSessionResponse> {
        let id = session_id.to_string();
        let actor = {
            let mut inner = self.inner.lock().await;
            inner.begin_close(&id).map_err(close_transition_error)?
        };
        let result = tokio::time::timeout(CLEANUP_TIMEOUT, actor.close(connection, session_id))
            .await
            .unwrap_or_else(|_| Err(internal("session cleanup exceeded the lifecycle deadline")));
        self.inner
            .lock()
            .await
            .finish_retirement_attempt(&id, result.is_ok());
        result?;
        Ok(CloseSessionResponse::new())
    }

    pub(super) async fn delete(
        &self,
        session_id: &SessionId,
    ) -> agent_client_protocol::Result<DeleteSessionResponse> {
        let id = session_id.to_string();
        let actor = {
            let mut inner = self.inner.lock().await;
            inner.begin_delete(&id).map_err(delete_transition_error)?
        };
        let result = async {
            let deletion = self.runtime.sessions.begin_delete(&id).map_err(internal)?;
            deletion.shutdown().await.map_err(internal)?;
            if let Some(actor) = &actor {
                shutdown_actor(actor).await?;
            }
            let info = mimir_memory::JsonlSessionStore::discover_session(
                mimir_memory::sessions_root(),
                &id,
                None,
            )
            .await
            .map_err(|error| internal(format!("failed to discover session: {error}")))?;

            if let Some(info) = info {
                let cwd = info
                    .cwd
                    .ok_or_else(|| invalid_request("persisted session has no working directory"))?;
                let root = info
                    .path
                    .as_deref()
                    .and_then(Path::parent)
                    .ok_or_else(|| internal("persisted session has no transcript path"))?;

                PlanStore::for_cwd(&cwd)
                    .delete_for_session(&id)
                    .map_err(|error| {
                        internal(format!("failed to delete session plans: {error}"))
                    })?;
                delete_tool_output_artifacts(root, &id).map_err(|error| {
                    internal(format!("failed to delete session tool artifacts: {error}"))
                })?;
                mimir_memory::JsonlSessionStore::with_cwd(root, &cwd)
                    .delete_session(&id)
                    .await
                    .map_err(|error| internal(format!("failed to delete session: {error}")))?;
            }

            mimir_memory::DelegationStore::delete_session(mimir_memory::sessions_root(), &id)
                .await
                .map_err(|error| {
                    internal(format!(
                        "failed to delete session delegation journal: {error}"
                    ))
                })?;
            deletion.commit();
            Ok(DeleteSessionResponse::new())
        }
        .await;
        self.inner
            .lock()
            .await
            .finish_retirement_attempt(&id, result.is_ok());
        result
    }

    pub(super) async fn list(
        &self,
        cwd: Option<PathBuf>,
        cursor: Option<String>,
    ) -> agent_client_protocol::Result<ListSessionsResponse> {
        let cwd = cwd.map(validate_cwd).transpose()?;
        let listing = mimir_memory::JsonlSessionStore::discover_sessions(
            mimir_memory::sessions_root(),
            mimir_memory::SessionListRequest {
                cwd,
                cursor,
                limit: 50,
            },
        )
        .await
        .map_err(|error| invalid_request(format!("failed to list sessions: {error}")))?;
        for diagnostic in &listing.diagnostics {
            eprintln!(
                "ACP session discovery warning: {}: {}",
                diagnostic.path.display(),
                diagnostic.message
            );
        }
        let sessions = listing
            .sessions
            .into_iter()
            .filter_map(|info| {
                let cwd = info.cwd?;
                Some(
                    SessionInfo::new(info.id, cwd)
                        .title((!info.title.is_empty()).then_some(info.title))
                        .updated_at(info.updated_at.to_rfc3339()),
                )
            })
            .collect();
        Ok(ListSessionsResponse::new(sessions).next_cursor(listing.next_cursor))
    }

    pub(super) async fn shutdown_all(&self) {
        let mut pending = {
            let mut inner = self.inner.lock().await;
            let actors = inner.drain();
            for actor in &actors {
                actor.controller.retire();
            }
            actors
        };
        let deadline = tokio::time::Instant::now() + CLEANUP_TIMEOUT;
        while !pending.is_empty() && tokio::time::Instant::now() < deadline {
            let mut tasks = tokio::task::JoinSet::new();
            for actor in pending.drain(..) {
                tasks.spawn(async move {
                    let result = actor.shutdown().await;
                    (actor, result)
                });
            }
            let round = async {
                let mut retry = Vec::new();
                while let Some(result) = tasks.join_next().await {
                    match result {
                        Ok((_actor, Ok(()))) => {}
                        Ok((actor, Err(error))) => {
                            eprintln!("ACP cleanup warning: {error}");
                            retry.push(actor);
                        }
                        Err(error) => {
                            eprintln!("ACP cleanup warning: cleanup task failed: {error}");
                        }
                    }
                }
                retry
            };
            if let Ok(retry) = tokio::time::timeout_at(deadline, round).await {
                pending = retry;
            } else {
                tasks.abort_all();
                eprintln!("ACP cleanup warning: session cleanup exceeded the connection deadline");
                return;
            }
        }
        if !pending.is_empty() {
            eprintln!("ACP cleanup warning: session cleanup did not settle before disconnect");
        }
    }

    pub(super) async fn actor(
        &self,
        id: &SessionId,
    ) -> agent_client_protocol::Result<Arc<SessionClient>> {
        self.inner
            .lock()
            .await
            .actor(&id.to_string())
            .cloned()
            .ok_or_else(|| invalid_request("unknown or not-yet-active session"))
    }
}

fn close_transition_error(error: TransitionError) -> agent_client_protocol::Error {
    match error {
        TransitionError::Busy => invalid_request("session is already changing lifecycle state"),
        TransitionError::Inactive => invalid_request("session is not active on this connection"),
    }
}

fn delete_transition_error(error: TransitionError) -> agent_client_protocol::Error {
    match error {
        TransitionError::Busy => invalid_request("session is already changing lifecycle state"),
        TransitionError::Inactive => {
            debug_assert!(false, "delete transition cannot require an active actor");
            invalid_request("session is not active on this connection")
        }
    }
}

async fn shutdown_actor(actor: &Arc<SessionClient>) -> agent_client_protocol::Result<()> {
    tokio::time::timeout(CLEANUP_TIMEOUT, actor.shutdown())
        .await
        .map_err(|_| internal("session cleanup exceeded the lifecycle deadline"))?
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the request boundary consumes the supplied path and returns its canonical replacement"
)]
fn validate_cwd(cwd: PathBuf) -> agent_client_protocol::Result<PathBuf> {
    if !cwd.is_absolute() {
        return Err(invalid_params("session cwd must be absolute"));
    }
    let cwd = cwd
        .canonicalize()
        .map_err(|_| invalid_params("session cwd must exist"))?;
    if !cwd.is_dir() {
        return Err(invalid_params("session cwd must be a directory"));
    }
    Ok(cwd)
}

fn reject_additional_directories(directories: &[PathBuf]) -> agent_client_protocol::Result<()> {
    if directories.is_empty() {
        Ok(())
    } else {
        Err(invalid_params("additional directories are not supported"))
    }
}

async fn ensure_persisted_cwd(
    memory: &mimir_memory::JsonlSessionStore,
    id: &str,
    requested_cwd: &Path,
) -> agent_client_protocol::Result<()> {
    let listing = memory
        .sessions()
        .await
        .map_err(|error| internal(format!("failed to inspect persisted session: {error}")))?;
    let session = listing
        .sessions
        .into_iter()
        .find(|session| session.id == id)
        .ok_or_else(|| invalid_request("persisted session was not found in the requested cwd"))?;
    let persisted = session
        .cwd
        .ok_or_else(|| invalid_request("persisted session has no working directory"))?;
    let persisted = persisted
        .canonicalize()
        .map_err(|_| invalid_request("persisted session cwd no longer exists"))?;
    if persisted != requested_cwd {
        return Err(invalid_request(
            "persisted session cwd does not match the request",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cwd_validation_requires_an_absolute_existing_directory() {
        assert!(validate_cwd(PathBuf::from("relative")).is_err());
        let temp = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            validate_cwd(temp.path().to_path_buf()).expect("valid cwd"),
            temp.path().canonicalize().expect("canonical cwd")
        );
    }
}
