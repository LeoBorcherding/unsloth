pub(crate) mod tools;

#[cfg(test)]
mod tests;

use crate::config::ConfigStore;

use crate::llm::connection::Connection;
use crate::mcp::{McpRuntime, McpTool};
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

use self::tools::{mimir_toolset, model_visible_tool_names};

#[derive(Clone)]
pub(crate) struct MimirAgentBuilder {
    session: SessionConfig,

    explicit_summary_connection: Option<Connection>,

    summary_provider: Arc<std::sync::OnceLock<Arc<dyn mimir_provider::Provider>>>,

    usage_journal: Arc<UsageJournal>,
    mcp: McpRuntime,

    tool_extensions: mimir_tools::Extensions,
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
    pub(crate) fn new(session: SessionConfig, mcp: McpRuntime) -> Self {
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

            summary_provider: Arc::new(std::sync::OnceLock::new()),

            usage_journal,
            mcp,

            tool_extensions: mimir_tools::Extensions::default(),
            #[cfg(test)]
            provider_overrides: std::collections::HashMap::new(),
        }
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
        config_store: &ConfigStore,
        credentials: &std::collections::HashMap<
            String,
            mimir_provider::registry::ProviderCredential,
        >,
    ) -> (Self, Option<String>) {
        let (explicit_summary_connection, warning) =
            crate::llm::connection::configured_summary_connection(&session, credentials);
        let mut builder = Self::new(session, mcp);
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
            mcp_tool: Some(McpTool::new(self.mcp.clone())),
            role_prompt: None,

            report_role: None,
            report_sink: None,
            thinking_effort: None,
            artifact_dir: self.session.tool_output_artifact_dir()?,

            session_id: self.session.id.clone(),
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
        let mcp_tool = self.mcp_tool(&launch.mcp_servers)?;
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
            mcp_tool,
            role_prompt: Some(&role_prompt),

            report_role: launch.role,
            report_sink: launch.report_sink.clone(),
            thinking_effort,
            artifact_dir,
            session_id: run_id,
            cache_scope_id: workspace_cache_scope(&self.session.cwd),
        })
    }

    fn mcp_tool(&self, scope: &McpServerScope) -> color_eyre::Result<Option<McpTool>> {
        match scope {
            McpServerScope::None => Ok(None),
            McpServerScope::All => Ok(Some(McpTool::new(self.mcp.clone()))),
            McpServerScope::Named(names) => {
                let configured = self.mcp.configured_names();
                let unknown = names.difference(&configured).cloned().collect::<Vec<_>>();
                if !unknown.is_empty() {
                    return Err(color_eyre::eyre::eyre!(
                        "subagent references unconfigured MCP server(s): {}",
                        unknown.join(", ")
                    ));
                }
                Ok(Some(
                    McpTool::new(self.mcp.clone()).with_servers(names.clone()),
                ))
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
    mcp_tool: Option<McpTool>,
    role_prompt: Option<&'a str>,

    report_role: Option<mimir_types::SubagentRole>,
    report_sink: Option<mimir_tools::subagent_report::SubagentReportSink>,
    thinking_effort: Option<crate::session::ThinkingEffort>,
    artifact_dir: std::path::PathBuf,

    session_id: String,
    cache_scope_id: String,
}

impl MimirAgentBuilder {
    fn shared_summary_provider(
        &self,
        connection: &Connection,
    ) -> Arc<dyn mimir_provider::Provider> {
        if let Some(provider) = self.summary_provider.get() {
            return Arc::clone(provider);
        }
        let built = Arc::from(connection.build_provider());
        let _ = self.summary_provider.set(Arc::clone(&built));
        self.summary_provider.get().map_or(built, Arc::clone)
    }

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
            mcp_tool,
            role_prompt,

            report_role,
            report_sink,
            thinking_effort,
            artifact_dir,

            session_id,
            cache_scope_id,
        } = request;
        let session = &self.session;
        #[cfg(test)]
        let provider = self
            .provider_overrides
            .get(connection.provider_id())
            .cloned()
            .unwrap_or_else(|| Arc::from(connection.build_provider()));
        #[cfg(not(test))]
        let provider: Arc<dyn mimir_provider::Provider> = Arc::from(connection.build_provider());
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
                self.shared_summary_provider(summary_connection)
            }
            #[cfg(not(test))]
            self.shared_summary_provider(summary_connection)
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
            let provider = connection.build_provider();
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
        let mcp_tool = mcp_tool.map(|tool| tool.with_vision_support(capabilities.vision));
        let mut toolset = mimir_toolset(
            session,
            interactive,
            capabilities.vision,
            subagents,
            tool_policy,
            mcp_tool,
        );
        if let Some(role) = report_role {
            toolset.tools.push(Box::new(
                mimir_tools::subagent_report::ReportSubagentResultTool::new(role),
            ));
            toolset.installed_tool_names = self::tools::installed_tool_names(&toolset.tools);
        }
        let guideline_context = guideline_context(&session.cwd);
        let available_tools = model_visible_tool_names(mode, &toolset.tools);
        let available_skills = crate::skills::skill_summaries_for_session(session);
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
            .tools(toolset.tools)
            .system_prompt(guideline_context)
            .working_dir(session.cwd.clone())
            .shared_memory(session_memory)
            .shared_usage_journal(Arc::clone(&self.usage_journal))
            .root_session_id(session.id.clone())
            .available_skills(available_skills)
            .brainstorm_mode_enabled(brainstorm_mode_enabled)
            .tool_output_artifact_dir(artifact_dir)
            .cache_scope_id(cache_scope_id)
            .session_id(session_id);

        builder = builder.tool_extensions(self.agent_tool_extensions());

        if let Some(sink) = report_sink {
            builder = builder.subagent_report_sink(sink);
        }
        if let Some(role_prompt) = role_prompt {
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

        builder = with_hooks_and_trace(
            builder,
            session,
            trace_recorder,
            &toolset.installed_tool_names,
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
        "You have a fresh conversation but share the parent agent's working tree.\n\n{}\n\nStay within the delegated scope and preserve existing user changes. {outcome}",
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

fn reasoning_options_for_connection(
    connection: &Connection,
    capabilities: ProviderCapabilities,
    requested_effort: Option<crate::session::ThinkingEffort>,
) -> mimir_provider::ProviderOptions {
    let Some(requested_effort) = requested_effort else {
        return mimir_provider::ProviderOptions::default();
    };
    let thinking_effort = requested_effort.clamp_for_model(
        capabilities.thinking,
        connection.resolved().model.thinking_level_map.as_ref(),
    );
    mimir_provider::ProviderOptions {
        thinking_budget: thinking_effort.thinking_budget_tokens(),
        reasoning_effort: capabilities
            .thinking
            .then_some(thinking_effort.reasoning_effort()),
        ..mimir_provider::ProviderOptions::default()
    }
}

fn with_hooks_and_trace(
    mut builder: mimir_agent::AgentBuilder,
    session: &SessionConfig,
    trace_recorder: Option<AgentTraceRecorder>,
    installed_tools: &[String],
    available_tools: &[String],
) -> mimir_agent::AgentBuilder {
    let (configured_hooks, hook_warnings) =
        ConfigStore::from_env().load_configured_hooks(&session.cwd, session.project_trusted);
    for warning in hook_warnings {
        tracing::warn!(warning, "Hook configuration warning");
    }
    for hook in configured_hooks {
        builder = builder.hook(hook);
    }
    if let Some(trace) = &trace_recorder {
        trace.record_agent_rebuilt(installed_tools, available_tools);
    }
    if let Some(trace) = trace_recorder {
        builder = builder.on_event(move |event| trace.record(event));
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
