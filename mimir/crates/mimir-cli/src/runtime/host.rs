use std::{collections::HashMap, sync::Arc};

use crate::plan::PlanDocument;
use color_eyre::eyre::{Result, eyre};
use mimir_agent::{ExecutionWindow, RunInput, SessionMode, events::SessionEvent};
use mimir_provider::registry::ProviderCredential;
use tokio::sync::mpsc;

use crate::{
    agent::{self, ParentAgentBuild},
    config::ConfigStore,
    llm::connection::{self, Connection},
    mcp::{McpRuntime, SessionMcpServer},
    observability::AgentTraceRecorder,
    plan::PlanStore,
    session::{MimirSession, SessionConfig},
    subagents::runs::{
        COMPLETION_FOLLOW_UP_MAX_ITEMS, SubagentCompletion, SubagentRuns, SubagentStatus,
    },
};

use super::SessionEventPersistence;

/// Inputs needed to compose one non-interactive Mimir session.
pub(crate) struct SessionHostOpen {
    pub(crate) session_config: SessionConfig,
    pub(crate) mode: SessionMode,
    pub(crate) interactive: bool,
    pub(crate) connection: Option<Connection>,
    pub(crate) mcp_servers: Vec<SessionMcpServer>,
    pub(crate) require_trace: bool,

    pub(crate) tool_extensions: mimir_tools::Extensions,
}

/// Result of waiting for Mimir-native background subagents after a turn.
#[derive(Debug)]
pub(crate) enum SessionHostFollowUp {
    Ready(Vec<mimir_agent::PromptCommandSubagentCompletion>),
    Finished,
}

/// Aggregate result of a bounded host cleanup attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SessionHostShutdownOutcome {
    pub(crate) parent: mimir_agent::HostCleanupStatus,
    pub(crate) subagents_settled: bool,
    pub(crate) mcp_settled: bool,
}

impl SessionHostShutdownOutcome {
    pub(crate) const fn completed(&self) -> bool {
        matches!(self.parent, mimir_agent::HostCleanupStatus::Completed)
            && self.subagents_settled
            && self.mcp_settled
    }

    const fn already_completed() -> Self {
        Self {
            parent: mimir_agent::HostCleanupStatus::Completed,
            subagents_settled: true,
            mcp_settled: true,
        }
    }
}

/// Product-level composition root shared by non-interactive frontends.
///
/// Protocol adapters own ordering and presentation. This host owns the Mimir
/// runtime resources for exactly one working directory and persisted session.
pub(crate) struct SessionHost {
    config: SessionConfig,
    mode: SessionMode,
    connection: Connection,
    trace_recorder: Option<AgentTraceRecorder>,
    memory: Arc<mimir_memory::JsonlSessionStore>,
    session: MimirSession,
    plan_store: PlanStore,
    event_persistence: SessionEventPersistence,
    subagents: SubagentRuns,
    mcp: McpRuntime,
    completion_rx: mpsc::UnboundedReceiver<SubagentCompletion>,
    shutdown: bool,
}

impl SessionHost {
    /// Resolves configuration and composes a complete parent-agent session.
    pub(crate) async fn open(
        config_store: &ConfigStore,
        mut request: SessionHostOpen,
    ) -> Result<(Self, Vec<String>)> {
        let (credentials, mut warnings) = config_store.load_auth();
        let (connection, resolution_warnings) = match request.connection.take() {
            Some(connection) => (connection, Vec::new()),
            None => {
                resolve_default_connection(config_store, &mut request.session_config, &credentials)
                    .await?
            }
        };
        warnings.extend(resolution_warnings);
        let classifier_connection = match connection::classifier_connection(
            &connection,
            &request.session_config,
            &credentials,
        ) {
            Ok(connection) => connection,
            Err(error) => {
                warnings.push(format!("classifier disabled: {error}"));
                None
            }
        };
        let (mcp, mcp_warnings, required_mcp) = McpRuntime::load_for_session(
            config_store.agent_dir(),
            &request.session_config.cwd,
            request.session_config.project_trusted,
            request.mcp_servers,
        )
        .map_err(|error| eyre!(error))?;
        if let Err(error) = mcp.connect_required(&required_mcp).await {
            mcp.shutdown().await;
            return Err(eyre!(error));
        }
        warnings.extend(
            mcp_warnings
                .into_iter()
                .map(|warning| format!("MCP configuration: {warning}")),
        );
        let (builder, summary_warning) = agent::MimirAgentBuilder::for_session(
            request.session_config.clone(),
            mcp.clone(),
            config_store,
            &credentials,
        );
        let builder = builder.with_tool_extensions(request.tool_extensions.clone());
        if let Some(warning) = summary_warning {
            warnings.push(warning);
        }

        let (completion_tx, completion_rx) = mpsc::unbounded_channel();
        let subagents = SubagentRuns::new(
            request.session_config.id.clone(),
            request.session_config.subagents.max_concurrent,
            move |completion| {
                let _ = completion_tx.send(completion);
            },
        );

        let delegation_store = mimir_memory::DelegationStore::new(
            request.session_config.dir.join("delegations"),
            &request.session_config.id,
        )?;
        subagents.set_journal(delegation_store.clone());
        warnings.extend(
            crate::subagents::runtime::configure(
                &subagents,
                &connection,
                &builder,
                &credentials,
                request.interactive,
            )
            .into_iter()
            .map(|warning| format!("subagent configuration: {warning}")),
        );

        subagents.restore(delegation_store.load()?);

        let trace_recorder = match AgentTraceRecorder::start(&request.session_config) {
            Ok(recorder) => recorder,
            Err(error) => {
                mcp.shutdown().await;
                return Err(error);
            }
        };
        if request.require_trace && trace_recorder.is_none() {
            mcp.shutdown().await;
            return Err(eyre!("agent trace did not start"));
        }
        let memory = Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
            request.session_config.dir.clone(),
            &request.session_config.cwd,
        ));
        let agent = match builder.build_parent(ParentAgentBuild {
            connection: &connection,
            classifier_connection: classifier_connection.as_ref(),
            mode: request.mode,
            trace_recorder: trace_recorder.clone(),
            interactive: request.interactive,
            session_memory: Arc::clone(&memory),
            subagents: Some(subagents.clone()),
        }) {
            Ok(agent) => agent,
            Err(error) => {
                mcp.shutdown().await;
                return Err(error);
            }
        };
        let mut session = MimirSession::new();
        session.attach_agent(Arc::new(agent));
        session.set_mode(request.mode);
        let plan_store = PlanStore::for_cwd(&request.session_config.cwd);
        mcp.start_connecting();

        Ok((
            Self {
                config: request.session_config,
                mode: request.mode,
                connection,
                trace_recorder,
                memory,
                session,
                plan_store,
                event_persistence: SessionEventPersistence::default(),
                subagents,
                mcp,
                completion_rx,
                shutdown: false,
            },
            warnings,
        ))
    }

    pub(crate) fn config(&self) -> &SessionConfig {
        &self.config
    }

    pub(crate) fn connection(&self) -> &Connection {
        &self.connection
    }

    pub(crate) fn trace_recorder(&self) -> Option<&AgentTraceRecorder> {
        self.trace_recorder.as_ref()
    }

    pub(crate) fn memory(&self) -> &mimir_memory::JsonlSessionStore {
        self.memory.as_ref()
    }

    pub(crate) fn subagents(&self) -> &SubagentRuns {
        &self.subagents
    }

    pub(crate) fn session(&self) -> &MimirSession {
        &self.session
    }

    pub(crate) fn session_mut(&mut self) -> &mut MimirSession {
        &mut self.session
    }

    pub(crate) fn start(
        &mut self,
        input: RunInput,
        execution_window: Option<&ExecutionWindow>,
    ) -> Result<()> {
        let input = match execution_window {
            Some(window) => input.with_execution_window(window.clone()),
            None => input,
        }
        .with_active_subagents(self.subagents.active_background_presentations());
        self.session.start(input)
    }

    pub(crate) async fn next_event(&mut self) -> Option<SessionEvent> {
        self.session.next_event().await
    }

    /// Applies durable product-level side effects for a runtime event.
    pub(crate) async fn record_event(
        &mut self,
        event: &SessionEvent,
    ) -> Result<Option<PlanDocument>> {
        self.event_persistence
            .apply(
                event,
                self.mode,
                &self.config,
                &self.plan_store,
                self.memory.as_ref(),
            )
            .await
    }

    /// Restores the active Mimir runtime state from durable branch projection.
    pub(crate) async fn restore(
        &self,
        target: mimir_memory::SessionLeafTarget,
    ) -> Result<mimir_memory::SessionProjectionSnapshot> {
        let projection = self.memory.project_session(&self.config.id, target).await?;
        let agent = self
            .session
            .agent()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        agent.restore_session_projection(&projection);
        Ok((*projection).clone())
    }

    /// Persists ready Plan-mode completion notices and stops remaining children.
    pub(crate) async fn finish_plan_turn(&mut self) -> Result<()> {
        let completions = self.ready_plan_completions();
        for batch in completions.chunks(COMPLETION_FOLLOW_UP_MAX_ITEMS) {
            let command_id = format!("prompt-headless-{}", mimir_memory::new_session_id());
            let command = RunInput::subagent_completion_follow_up(batch.to_vec())
                .prompt_command(command_id, mimir_memory::PromptCommandStatus::Started);
            self.session.append_prompt_command(command).await?;
        }
        let _ = self.stop_active_subagents();
        Ok(())
    }

    pub(crate) async fn next_subagent_follow_up(
        &mut self,
        execution_window: Option<&ExecutionWindow>,
    ) -> SessionHostFollowUp {
        next_subagent_follow_up_for(
            &self.subagents,
            &mut self.completion_rx,
            &self.config.id,
            execution_window,
        )
        .await
    }

    /// Cancels active work and deterministically retires all host-owned resources.
    pub(crate) async fn shutdown(&mut self) -> SessionHostShutdownOutcome {
        if self.shutdown {
            return SessionHostShutdownOutcome::already_completed();
        }
        self.session.hard_cancel();
        let parent = if let Some(agent) = self.session.agent() {
            agent
                .shutdown_for_host(std::time::Duration::from_secs(5))
                .await
                .cleanup
        } else {
            mimir_agent::HostCleanupStatus::Completed
        };
        let subagent_ids = self.stop_active_subagents();
        let wait_for_subagents = async {
            for id in subagent_ids {
                let _ = self.subagents.wait(&id).await;
            }
        };
        let subagents_settled =
            tokio::time::timeout(std::time::Duration::from_secs(5), wait_for_subagents)
                .await
                .is_ok();
        let mcp_settled = self.mcp.shutdown().await;
        let outcome = SessionHostShutdownOutcome {
            parent,
            subagents_settled,
            mcp_settled,
        };
        self.shutdown = outcome.completed();
        outcome
    }

    fn ready_plan_completions(&mut self) -> Vec<mimir_agent::PromptCommandSubagentCompletion> {
        let mut completions = Vec::new();
        while let Ok(completion) = self.completion_rx.try_recv() {
            if let Some(context) =
                claimed_completion_context(&self.subagents, &self.config.id, &completion)
            {
                completions.push(context);
            }
        }
        completions
    }

    fn stop_active_subagents(&self) -> Vec<String> {
        let active = self
            .subagents
            .snapshots()
            .into_iter()
            .filter(|snapshot| {
                matches!(
                    snapshot.status,
                    SubagentStatus::Queued | SubagentStatus::Running
                )
            })
            .map(|snapshot| snapshot.id)
            .collect::<Vec<_>>();
        for id in &active {
            let _ = self.subagents.stop(id);
        }
        active
    }
}
pub(crate) async fn next_subagent_follow_up_for(
    subagents: &SubagentRuns,
    completion_rx: &mut mpsc::UnboundedReceiver<SubagentCompletion>,
    session_id: &str,
    execution_window: Option<&ExecutionWindow>,
) -> SessionHostFollowUp {
    let first = match completion_rx.try_recv() {
        Ok(completion) => completion,
        Err(mpsc::error::TryRecvError::Empty) if subagents.has_background_work() => {
            if let Some(window) = execution_window {
                let wait = window.remaining();
                if wait.is_zero() {
                    return SessionHostFollowUp::Finished;
                }
                tokio::select! {
                    biased;
                    completion = completion_rx.recv() => {
                        let Some(completion) = completion else {
                            return SessionHostFollowUp::Finished;
                        };
                        completion
                    }
                    () = tokio::time::sleep(wait) => return SessionHostFollowUp::Finished,
                }
            } else {
                let Some(completion) = completion_rx.recv().await else {
                    return SessionHostFollowUp::Finished;
                };
                completion
            }
        }
        Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected) => {
            return SessionHostFollowUp::Finished;
        }
    };
    let mut completed = vec![first];
    while completed.len() < COMPLETION_FOLLOW_UP_MAX_ITEMS
        && let Ok(completion) = completion_rx.try_recv()
    {
        completed.push(completion);
    }
    let completions = completed
        .into_iter()
        .filter_map(|completion| claimed_completion_context(subagents, session_id, &completion))
        .collect();
    SessionHostFollowUp::Ready(completions)
}

fn claimed_completion_context(
    subagents: &SubagentRuns,
    session_id: &str,
    completion: &SubagentCompletion,
) -> Option<mimir_agent::PromptCommandSubagentCompletion> {
    if completion.session_id != session_id || !subagents.claim_completion(&completion.run_id) {
        return None;
    }
    subagents
        .outcome(&completion.run_id)
        .ok()
        .flatten()
        .and_then(|outcome| {
            crate::subagents::runs::completion_context(
                &outcome,
                crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
            )
        })
}

async fn resolve_default_connection(
    store: &ConfigStore,
    session: &mut SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<(Connection, Vec<String>)> {
    let cancellation = tokio_util::sync::CancellationToken::new();
    let (saved, warnings) = connection::saved_default_connection_with_discovery(
        store,
        session,
        credentials,
        &cancellation,
    )
    .await
    .map_err(|error| eyre!(error))?;
    if let Some(connection) = saved {
        return Ok((connection, warnings));
    }
    resolve_connection(session, credentials)
        .map(|connection| (connection, warnings))
        .map_err(|error| eyre!(error))
}

fn resolve_connection(
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<Connection, String> {
    connection::saved_default_connection(session, credentials)
        .ok()
        .flatten()
        .or_else(|| connection::first_available_connection(session, credentials))
        .map_or_else(
            || connection::environment_default_connection_for_session(session),
            Ok,
        )
}

#[cfg(test)]
mod shutdown_outcome_tests {
    use super::*;

    #[test]
    fn completion_requires_parent_subagents_and_mcp_to_settle() {
        let completed = SessionHostShutdownOutcome::already_completed();
        assert!(completed.completed());
        for outcome in [
            SessionHostShutdownOutcome {
                parent: mimir_agent::HostCleanupStatus::TimedOut,
                ..completed.clone()
            },
            SessionHostShutdownOutcome {
                parent: mimir_agent::HostCleanupStatus::Failed("failed".into()),
                ..completed.clone()
            },
            SessionHostShutdownOutcome {
                subagents_settled: false,
                ..completed.clone()
            },
            SessionHostShutdownOutcome {
                mcp_settled: false,
                ..completed.clone()
            },
        ] {
            assert!(!outcome.completed());
        }
    }

    #[tokio::test]
    async fn shared_headless_and_acp_resolver_discovers_live_explicit_default() {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test server should bind");
        let address = listener.local_addr().expect("test server address");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("listing request");
            let mut request = [0_u8; 2048];
            let read = stream
                .read(&mut request)
                .await
                .expect("request should be readable");
            assert!(String::from_utf8_lossy(&request[..read]).starts_with("GET /v1/models "));
            let body = r#"{"data":[{"id":"live-explicit"}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .await
                .expect("response should be written");
        });

        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = ConfigStore::from_agent_dir(tempdir.path());
        std::fs::create_dir_all(store.models_dev_cache_path().parent().unwrap())
            .expect("cache directory should be created");
        std::fs::write(
            store.models_dev_cache_path(),
            format!(
                r#"{{"providers":{{"host-provider":{{"id":"host-provider","name":"Host Provider","env":["HOST_PROVIDER_KEY"],"api":"http://{address}/v1","npm":"@ai-sdk/openai-compatible","models":{{"catalog-only":{{"name":"Catalog Only","tool_call":true,"modalities":{{"input":["text"],"output":["text"]}}}}}}}}}},"models":{{"vendor/live-explicit":{{"name":"Live Explicit","tool_call":true,"modalities":{{"input":["text"],"output":["text"]}},"limit":{{"context":131072,"output":8192}}}}}}}}"#
            ),
        )
        .expect("combined catalog should be written");
        store
            .save_global_default_model("host-provider", "live-explicit")
            .expect("saved default should be written");
        let (settings, warnings) = store.load_global_settings();
        assert!(
            warnings.is_empty(),
            "unexpected settings warnings: {warnings:?}"
        );
        let mut session = SessionConfig::with_id(tempdir.path(), "shared-host-resolution");
        session.apply_settings(settings);
        let credentials = HashMap::from([(
            "host-provider".to_string(),
            ProviderCredential::api_key("test-key"),
        )]);

        let (connection, warnings) = resolve_default_connection(&store, &mut session, &credentials)
            .await
            .expect("shared host resolver should discover the explicit default");

        assert!(
            warnings.is_empty(),
            "unexpected resolution warnings: {warnings:?}"
        );
        assert_eq!(connection.provider_id(), "host-provider");
        assert_eq!(connection.model(), "live-explicit");
        assert_eq!(connection.context_window(), 131_072);
        assert_eq!(connection.max_output_tokens(), Some(8192));
        server.await.expect("test server should finish");
    }
}
