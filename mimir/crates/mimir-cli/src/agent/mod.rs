pub(crate) mod command_interception;

pub(crate) mod guest_interception;

pub(crate) mod guest_interception_codec;
pub(crate) mod guest_presentation_codec;

pub(crate) mod guest_tools;

pub(crate) mod tools;

#[cfg(test)]
mod tests;

use crate::config::ConfigStore;

use crate::llm::connection::Connection;
use crate::mcp::{McpRuntime, McpToolAccess};
use crate::observability::AgentTraceRecorder;
use crate::session::SessionConfig;
use crate::subagents::{
    definition::{McpServerScope, ToolPolicy},
    runs::{SubagentBuildRequest, SubagentRuns},
};

use mimir_agent::{
    SessionMode,
    turn_mode::{BuildSubmode, ModeCandidates, TurnMode},
};
use mimir_memory::{JsonlSessionStore, UsageJournal};
use mimir_provider::ProviderCapabilities;
use std::{path::Path, sync::Arc};

#[cfg(test)]
use self::tools::session_tool_catalog;
use self::tools::{
    catalog_installed_tool_names, catalog_model_visible_tool_names, tool_view_for_agent,
};

#[derive(Clone)]
pub(crate) struct MimirAgentBuilder {
    session: SessionConfig,

    explicit_summary_connection: Option<Connection>,

    usage_journal: Arc<UsageJournal>,
    mcp: McpRuntime,

    tool_catalog: mimir_tools::ToolCatalog,

    prompt_context: mimir_tools::prompt_context::PromptContextRegistry,

    observation_broker: mimir_agent::SessionObservationBroker,

    interception: mimir_agent::AgentInterception,

    tool_extensions: mimir_tools::Extensions,
    tool_runtime: Option<Arc<mimir_agent::ToolExecutionRuntime>>,
    #[cfg(test)]
    provider_overrides: std::collections::HashMap<String, Arc<dyn mimir_provider::Provider>>,
}

impl std::fmt::Debug for MimirAgentBuilder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MimirAgentBuilder")
            .field("session_id", &self.session.id)
            .finish_non_exhaustive()
    }
}

impl MimirAgentBuilder {
    fn new_with_catalog(
        session: SessionConfig,
        mcp: McpRuntime,
        tool_catalog: mimir_tools::ToolCatalog,
        prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
    ) -> Self {
        let artifact_sessions = session.dir.join("artifacts").join("sessions");
        if let Err(error) =
            mimir_agent::recover_pending_artifact_deletions(&artifact_sessions, &session.dir)
        {
            tracing::warn!(
                target: "mimir_cli",
                error = %error,
                "artifact tombstone startup recovery failed"
            );
        }
        let usage_journal = Arc::new(UsageJournal::new(session.dir.join("usage.jsonl")));
        Self {
            session,
            explicit_summary_connection: None,
            usage_journal,
            mcp,
            tool_catalog,

            prompt_context,

            observation_broker: mimir_agent::SessionObservationBroker::new(),
            interception: mimir_agent::AgentInterception::default(),
            tool_extensions: mimir_tools::Extensions::default(),
            tool_runtime: None,
            #[cfg(test)]
            provider_overrides: std::collections::HashMap::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn new(
        session: SessionConfig,
        mcp: McpRuntime,
        prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
    ) -> Self {
        let runs = SubagentRuns::new(session.id.clone(), session.subagents.max_concurrent, |_| {});
        let tools = session_tool_catalog(&session, runs, mcp.clone());
        Self::new_with_catalog(session, mcp, tools.catalog, prompt_context)
    }

    pub(crate) fn with_tool_runtime(
        mut self,
        runtime: Arc<mimir_agent::ToolExecutionRuntime>,
    ) -> Self {
        self.tool_runtime = Some(runtime);
        self
    }

    pub(crate) fn with_tool_extensions(mut self, extensions: mimir_tools::Extensions) -> Self {
        self.tool_extensions = extensions;
        self
    }

    fn agent_tool_extensions(&self) -> mimir_tools::Extensions {
        self.tool_extensions.fork()
    }

    pub(crate) fn for_session(
        session: SessionConfig,
        mcp: McpRuntime,
        tool_catalog: mimir_tools::ToolCatalog,
        prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
        config_store: &ConfigStore,
        credentials: &std::collections::HashMap<
            String,
            mimir_provider::registry::ProviderCredential,
        >,
    ) -> (Self, Option<String>) {
        let (explicit_summary_connection, warning) =
            crate::llm::connection::configured_summary_connection(&session, credentials);
        let mut builder = Self::new_with_catalog(session, mcp, tool_catalog, prompt_context);
        builder.usage_journal = Arc::new(UsageJournal::new(config_store.usage_journal_path()));
        builder.explicit_summary_connection = explicit_summary_connection;
        (builder, warning)
    }
    #[cfg(test)]
    pub(crate) fn with_provider_override(
        mut self,
        provider_id: impl Into<String>,
        provider: Arc<dyn mimir_provider::Provider>,
    ) -> Self {
        self.provider_overrides.insert(provider_id.into(), provider);
        self
    }

    pub(crate) fn session(&self) -> &SessionConfig {
        &self.session
    }

    pub(crate) fn mcp_runtime(&self) -> McpRuntime {
        self.mcp.clone()
    }

    pub(crate) fn tool_catalog(&self) -> &mimir_tools::ToolCatalog {
        &self.tool_catalog
    }

    pub(crate) fn prompt_context_snapshot(
        &self,
    ) -> mimir_tools::prompt_context::PromptContextSnapshot {
        self.prompt_context.snapshot()
    }

    pub(crate) fn with_observation_broker(
        mut self,
        broker: mimir_agent::SessionObservationBroker,
    ) -> Self {
        self.observation_broker = broker;
        self
    }

    pub(crate) fn with_agent_interception(
        mut self,
        interception: mimir_agent::AgentInterception,
    ) -> Self {
        self.interception = interception;
        self
    }

    pub(crate) fn build_parent(
        &self,
        request: ParentAgentBuild<'_>,
    ) -> color_eyre::Result<mimir_agent::Agent> {
        self.build(AgentBuild {
            connection: request.connection,
            classifier_connection: request.classifier_connection,
            mode: request.mode,
            trace_recorder: request.trace_recorder,
            interactive: request.interactive,
            session_memory: request.session_memory,
            subagents: request.subagents,
            tool_policy: None,
            mcp_access: Some(McpToolAccess::all(false)),
            role_prompt: None,

            report_role: None,
            report_sink: None,
            thinking_effort: None,
            artifact_dir: self.session.tool_output_artifact_dir()?,

            session_id: self.session.id.clone(),

            observation_agent_id: self.session.id.clone(),
            observation_parent_agent_id: None,
            cache_scope_id: workspace_cache_scope(&self.session.cwd),
        })
    }

    pub(crate) fn build_subagent(
        &self,
        request: SubagentBuildRequest,
    ) -> color_eyre::Result<mimir_agent::Agent> {
        let SubagentBuildRequest { run_id, launch } = request;
        let artifact_dir = self.session.subagent_tool_output_artifact_dir(&run_id)?;

        let thinking_effort = launch
            .reasoning_level
            .as_deref()
            .and_then(crate::session::ThinkingEffort::parse);
        let policy = ToolPolicy::only(launch.effective_tools, std::iter::empty::<String>());
        let mcp_access = self.mcp_access(&launch.mcp_servers)?;
        let role_prompt = subagent_role_prompt(
            &launch.role_prompt,
            launch.role.is_some(),
            &launch.mode_selection,
        );
        self.build(AgentBuild {
            connection: &launch.connection,
            classifier_connection: None,
            mode: SessionMode::Build,
            trace_recorder: None,
            interactive: false,
            session_memory: Arc::new(JsonlSessionStore::with_cwd(
                self.session.dir.join("subagents").join(&self.session.id),
                &self.session.cwd,
            )),
            subagents: None,
            tool_policy: Some(&policy),
            mcp_access,
            role_prompt: Some(&role_prompt),

            report_role: launch.role,
            report_sink: launch.report_sink.clone(),
            thinking_effort,
            artifact_dir,
            session_id: run_id.clone(),
            observation_agent_id: run_id,
            observation_parent_agent_id: Some(self.session.id.clone()),
            cache_scope_id: workspace_cache_scope(&self.session.cwd),
        })
    }

    fn mcp_access(&self, scope: &McpServerScope) -> color_eyre::Result<Option<McpToolAccess>> {
        match scope {
            McpServerScope::None => Ok(None),
            McpServerScope::All => Ok(Some(McpToolAccess::all(false))),
            McpServerScope::Named(names) => {
                let configured = self.mcp.configured_names();
                let unknown = names.difference(&configured).cloned().collect::<Vec<_>>();
                if !unknown.is_empty() {
                    return Err(color_eyre::eyre::eyre!(
                        "subagent references unconfigured MCP server(s): {}",
                        unknown.join(", ")
                    ));
                }
                Ok(Some(McpToolAccess::named(names.clone(), false)))
            }
        }
    }
}

pub(crate) struct ParentAgentBuild<'a> {
    pub(crate) connection: &'a Connection,
    pub(crate) classifier_connection: Option<&'a Connection>,
    pub(crate) mode: SessionMode,
    pub(crate) trace_recorder: Option<AgentTraceRecorder>,
    pub(crate) interactive: bool,
    pub(crate) session_memory: Arc<JsonlSessionStore>,
    pub(crate) subagents: Option<SubagentRuns>,
}

struct AgentBuild<'a> {
    connection: &'a Connection,
    classifier_connection: Option<&'a Connection>,
    mode: SessionMode,
    trace_recorder: Option<AgentTraceRecorder>,
    interactive: bool,
    session_memory: Arc<JsonlSessionStore>,
    subagents: Option<SubagentRuns>,
    tool_policy: Option<&'a ToolPolicy>,
    mcp_access: Option<McpToolAccess>,
    role_prompt: Option<&'a str>,

    report_role: Option<mimir_types::SubagentRole>,
    report_sink: Option<mimir_tools::subagent_report::SubagentReportSink>,
    thinking_effort: Option<crate::session::ThinkingEffort>,
    artifact_dir: std::path::PathBuf,

    session_id: String,

    observation_agent_id: String,
    observation_parent_agent_id: Option<String>,
    cache_scope_id: String,
}

impl MimirAgentBuilder {
    #[expect(
        clippy::too_many_lines,
        reason = "one composition root keeps provider, tools, cache, and hooks auditable"
    )]
    fn build(&self, request: AgentBuild<'_>) -> color_eyre::Result<mimir_agent::Agent> {
        let AgentBuild {
            connection,
            classifier_connection,
            mode,
            trace_recorder,
            interactive,
            session_memory,
            subagents,
            tool_policy,
            mcp_access,
            role_prompt,

            report_role,
            report_sink,
            thinking_effort,
            artifact_dir,

            session_id,

            observation_agent_id,
            observation_parent_agent_id,
            cache_scope_id,
        } = request;
        let session = &self.session;
        let session_provider = |connection: &Connection| {
            connection.provider_for_session(
                &session.cwd,
                Some(&session_id),
                Some(Arc::clone(&session_memory)),
            )
        };
        #[cfg(test)]
        let provider = self
            .provider_overrides
            .get(connection.provider_id())
            .cloned()
            .unwrap_or_else(|| session_provider(connection));
        #[cfg(not(test))]
        let provider: Arc<dyn mimir_provider::Provider> = session_provider(connection);
        let summary_connection = self
            .explicit_summary_connection
            .as_ref()
            .unwrap_or(connection);
        let summary_provider = if self.explicit_summary_connection.is_some() {
            #[cfg(test)]
            if let Some(provider) = self
                .provider_overrides
                .get(summary_connection.provider_id())
            {
                Arc::clone(provider)
            } else {
                session_provider(summary_connection)
            }
            #[cfg(not(test))]
            session_provider(summary_connection)
        } else {
            Arc::clone(&provider)
        };
        let summary_options = reasoning_options_for_connection(
            summary_connection,
            summary_provider.capabilities(summary_connection.model()),
            self.explicit_summary_connection.as_ref().and_then(|_| {
                session
                    .summary_model
                    .as_ref()
                    .and_then(|settings| settings.thinking_effort)
            }),
        );

        let classifier_router = classifier_connection.map(|connection| {
            #[cfg(test)]
            let provider = self
                .provider_overrides
                .get(connection.provider_id())
                .cloned()
                .unwrap_or_else(|| session_provider(connection));
            #[cfg(not(test))]
            let provider = session_provider(connection);
            let options = reasoning_options_for_connection(
                connection,
                provider.capabilities(connection.model()),
                session
                    .classifier
                    .as_ref()
                    .and_then(|settings| settings.thinking_effort),
            );
            (connection, provider, options)
        });
        let model = connection.model();
        let capabilities = provider.capabilities(model);
        let has_subagents = subagents.is_some();
        let mcp_access = mcp_access.map(|access| access.with_vision_support(capabilities.vision));
        let mcp_enabled = mcp_access.is_some();
        let catalog = &self.tool_catalog;
        let root = session_id == self.session.id;
        let can_ask_user = root
            && (interactive
                || self
                    .tool_extensions
                    .get::<mimir_tools::ask_user::UserResponderHandle>()
                    .is_some());
        let tool_view = tool_view_for_agent(
            catalog,
            can_ask_user,
            capabilities.vision,
            has_subagents,
            tool_policy,
            report_role.is_some(),
            mcp_enabled,
        );
        let installed_tool_names = catalog_installed_tool_names(&tool_view);
        let available_tools = catalog_model_visible_tool_names(mode, &tool_view);
        let brainstorm_mode_enabled = session.brainstorm_mode_enabled && interactive;

        let mut builder = mimir_agent::Agent::builder()
            .shared_provider(provider)
            .execution_provider_id(connection.provider_id())
            .shared_summary_provider(
                summary_provider,
                summary_connection.model(),
                summary_connection.max_output_tokens(),
                summary_options,
            )
            .model(model)
            .tool_catalog(tool_view)
            .prompt_context_registry(self.prompt_context.clone())
            .working_dir(session.cwd.clone())
            .shared_memory(session_memory)
            .shared_usage_journal(Arc::clone(&self.usage_journal))
            .root_session_id(session.id.clone())
            .brainstorm_mode_enabled(brainstorm_mode_enabled)
            .tool_output_artifact_dir(artifact_dir)
            .cache_scope_id(cache_scope_id)
            .session_id(session_id.clone())
            .observation_broker(
                self.observation_broker.clone(),
                observation_agent_id.clone(),
                observation_parent_agent_id,
            )
            .agent_interception(self.interception.clone());

        if let Some(runs) = subagents {
            builder = builder
                .boundary_input_source(Arc::new(move || runs.take_pending_completion_input()));
        }

        if session_id == self.session.id
            && let Some(runtime) = &self.tool_runtime
        {
            builder = builder.tool_runtime(runtime.clone());
        }
        let tool_extensions = self.agent_tool_extensions();
        if !root {
            tool_extensions.remove::<mimir_tools::ask_user::UserResponderHandle>();
        }
        if let Some(access) = mcp_access {
            tool_extensions.insert(access);
        }
        builder = builder.tool_extensions(tool_extensions);

        if let (Some(role), Some(sink)) = (report_role, report_sink) {
            builder = builder.subagent_report(role, sink);
        }
        if root && let Some(policy) = self.tool_extensions.get::<crate::acp::QuestionPolicy>() {
            builder = builder.role_prompt(format!(
                "{}\n\n{}",
                role_prompt.unwrap_or_default(),
                policy.guidance()
            ));
        } else if let Some(role_prompt) = role_prompt {
            builder = builder.role_prompt(role_prompt);
        }

        if let Some(tokens) = connection.max_output_tokens() {
            builder = builder.max_tokens(tokens);
        }

        if let Some((classifier_connection, classifier_provider, classifier_options)) =
            classifier_router
        {
            builder = builder.mode_router(
                classifier_provider,
                classifier_connection.model().to_string(),
                classifier_options,
            );
        }

        builder =
            with_reasoning_limits(builder, session, connection, capabilities, thinking_effort);

        builder = with_trace(
            builder,
            trace_recorder,
            &self.observation_broker,
            &installed_tool_names,
            &available_tools,
        );

        Ok(builder.build()?)
    }
}

fn subagent_role_prompt(instructions: &str, built_in: bool, selection: &ModeCandidates) -> String {
    if built_in {
        return instructions.trim().to_string();
    }
    let outcome = if selection.single_mode() == Some(TurnMode::Build(BuildSubmode::Investigate)) {
        "Return concise findings with concrete evidence and any remaining concerns. Do not modify files."
    } else {
        "Return a concise result that names changed files, verification performed, and any remaining concerns."
    };
    format!(
        "You share the parent agent's working tree. A launch starts a fresh conversation; a continuation reuses retained or restored conversation history.\n\n{}\n\nStay within the delegated scope and preserve existing user changes. {outcome}",
        instructions.trim()
    )
}

fn with_reasoning_limits(
    mut builder: mimir_agent::AgentBuilder,
    session: &SessionConfig,
    connection: &Connection,
    capabilities: ProviderCapabilities,
    requested_effort: Option<crate::session::ThinkingEffort>,
) -> mimir_agent::AgentBuilder {
    let options = reasoning_options_for_connection(
        connection,
        capabilities,
        Some(requested_effort.unwrap_or(session.thinking_effort)),
    );
    if let Some(effort) = options.reasoning_effort {
        builder = builder.reasoning_effort(effort);
    }
    if let Some(tokens) = options.thinking_budget {
        builder = builder.thinking_budget(tokens);
    }
    builder
}

pub(crate) fn reasoning_options_for_connection(
    connection: &Connection,
    capabilities: ProviderCapabilities,
    requested_effort: Option<crate::session::ThinkingEffort>,
) -> mimir_provider::ProviderOptions {
    let Some(requested_effort) = requested_effort else {
        return mimir_provider::ProviderOptions::default();
    };
    let thinking_effort = requested_effort.clamp_for_model(
        capabilities.thinking,
        connection
            .resolved()
            .and_then(|resolved| resolved.model.thinking_level_map.as_ref()),
    );
    mimir_provider::ProviderOptions {
        thinking_budget: thinking_effort.thinking_budget_tokens(),
        reasoning_effort: capabilities
            .thinking
            .then_some(thinking_effort.reasoning_effort()),
        ..mimir_provider::ProviderOptions::default()
    }
}

fn with_trace(
    builder: mimir_agent::AgentBuilder,
    trace_recorder: Option<AgentTraceRecorder>,
    observation_broker: &mimir_agent::SessionObservationBroker,
    installed_tools: &[String],
    available_tools: &[String],
) -> mimir_agent::AgentBuilder {
    if let Some(trace) = trace_recorder {
        let installed_tools = installed_tools.to_vec();
        let available_tools = available_tools.to_vec();
        observation_broker.enqueue_after_drain(move || {
            trace.record_agent_rebuilt(&installed_tools, &available_tools);
        });
    }
    builder
}

fn workspace_cache_scope(cwd: &Path) -> String {
    cwd.canonicalize()
        .unwrap_or_else(|_| cwd.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn guideline_context(cwd: &Path) -> String {
    let files = mimir_memory::instructions::load_all_instruction_files(cwd);
    mimir_memory::instructions::build_instruction_prompt(&files)
}
