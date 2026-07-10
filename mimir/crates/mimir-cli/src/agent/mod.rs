mod memory_tools;

mod provider;
pub(crate) mod tools;

#[cfg(test)]
mod tests;

use crate::config::ConfigStore;

use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
use crate::session::SessionConfig;
use crate::subagents::{
    definition::ToolPolicy,
    runs::{SubagentLaunch, SubagentRuns, subagent_turn_limit},
};

use cersei_agent::{
    SessionMode,
    turn_mode::{BuildSubmode, ModeSelection, TurnMode},
};
use cersei_memory::{InMemorySessionStore, MimirMemory, SessionStore};
use cersei_provider::ProviderCapabilities;
use cersei_tools::permissions::AllowAll;
use std::{path::Path, sync::Arc};

use self::provider::provider_for_session;
use self::tools::{mimir_toolset, model_visible_tool_names};

#[derive(Clone)]
pub(crate) struct MimirAgentBuilder {
    session: SessionConfig,
    mimir_memory: MimirMemory,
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
    pub(crate) fn new(session: SessionConfig, mimir_memory: MimirMemory) -> Self {
        Self {
            session,
            mimir_memory,
        }
    }

    pub(crate) fn session(&self) -> &SessionConfig {
        &self.session
    }

    pub(crate) fn mimir_memory(&self) -> MimirMemory {
        self.mimir_memory.clone()
    }

    pub(crate) async fn build_parent(
        &self,
        request: ParentAgentBuild<'_>,
    ) -> color_eyre::Result<cersei_agent::Agent> {
        self.build(AgentBuild {
            connection: request.connection,
            classifier_connection: request.classifier_connection,
            mode: request.mode,
            trace_recorder: request.trace_recorder,
            interactive: request.interactive,
            session_memory: request.session_memory,
            subagents: request.subagents,
            tool_policy: None,
            role_prompt: None,
            turn_limit: None,
            thinking_effort: None,
            session_id: self.session.id.clone(),
        })
        .await
    }

    pub(crate) async fn build_subagent(
        &self,
        launch: SubagentLaunch,
    ) -> color_eyre::Result<cersei_agent::Agent> {
        let thinking_effort = launch
            .reasoning_level
            .as_deref()
            .and_then(crate::session::ThinkingEffort::parse);
        let policy = ToolPolicy::only(launch.effective_tools, std::iter::empty::<String>());
        let role_prompt = subagent_role_prompt(&launch.role_prompt, &launch.mode_selection);
        self.build(AgentBuild {
            connection: &launch.connection,
            classifier_connection: None,
            mode: SessionMode::Build,
            trace_recorder: None,
            interactive: false,
            session_memory: Arc::new(InMemorySessionStore::new()),
            subagents: None,
            tool_policy: Some(&policy),
            role_prompt: Some(&role_prompt),
            turn_limit: Some(subagent_turn_limit(launch.max_turns)),
            thinking_effort,
            session_id: format!("subagent-{}", cersei_memory::new_session_id()),
        })
        .await
    }
}

pub(crate) struct ParentAgentBuild<'a> {
    pub(crate) connection: &'a Connection,
    pub(crate) classifier_connection: Option<&'a Connection>,
    pub(crate) mode: SessionMode,
    pub(crate) trace_recorder: Option<AgentTraceRecorder>,
    pub(crate) interactive: bool,
    pub(crate) session_memory: Arc<dyn SessionStore>,
    pub(crate) subagents: Option<SubagentRuns>,
}

struct AgentBuild<'a> {
    connection: &'a Connection,
    classifier_connection: Option<&'a Connection>,
    mode: SessionMode,
    trace_recorder: Option<AgentTraceRecorder>,
    interactive: bool,
    session_memory: Arc<dyn SessionStore>,
    subagents: Option<SubagentRuns>,
    tool_policy: Option<&'a ToolPolicy>,
    role_prompt: Option<&'a str>,
    turn_limit: Option<cersei_agent::TurnLimit>,
    thinking_effort: Option<crate::session::ThinkingEffort>,
    session_id: String,
}

impl MimirAgentBuilder {
    async fn build(&self, request: AgentBuild<'_>) -> color_eyre::Result<cersei_agent::Agent> {
        let AgentBuild {
            connection,
            classifier_connection,
            mode,
            trace_recorder,
            interactive,
            session_memory,
            subagents,
            tool_policy,
            role_prompt,
            turn_limit,
            thinking_effort,
            session_id,
        } = request;
        let session = &self.session;
        let provider = provider_for_session(connection)?;
        let classifier_router = classifier_connection
            .map(|connection| {
                provider_for_session(connection).map(|provider| (connection, provider))
            })
            .transpose()?;
        let model = connection.model();
        let capabilities = provider.capabilities(model);
        let tool_runtime = cersei_tools::ToolRuntimeState::new();
        let toolset = mimir_toolset(
            session,
            interactive,
            self.mimir_memory.clone(),
            capabilities.vision,
            subagents,
            tool_policy,
        );
        let guideline_context = guideline_context(&session.cwd);
        let available_tools = model_visible_tool_names(mode, &toolset.tools);
        let available_skills = crate::skills::skill_summaries_for_session(session);
        let brainstorm_mode_enabled = session.brainstorm_mode_enabled && interactive;

        let mut builder = cersei_agent::Agent::builder()
            .provider_boxed(provider)
            .model(model)
            .tools(toolset.tools)
            .system_prompt(guideline_context)
            .permission_policy(AllowAll)
            .working_dir(session.cwd.clone())
            .shared_memory(session_memory)
            .mimir_memory(self.mimir_memory.clone())
            .project_trusted(session.project_trusted)
            .inherited_tool_runtime(tool_runtime)
            .available_skills(available_skills)
            .brainstorm_mode_enabled(brainstorm_mode_enabled)
            .tool_output_artifact_dir(session.dir.clone())
            .session_id(session_id)
            .cache_environment_bit("provider_id", connection.provider_id().to_string())
            .cache_environment_bit(
                "classifier_enabled",
                classifier_router.is_some().to_string(),
            )
            .cache_environment_bit("brainstorm_enabled", brainstorm_mode_enabled.to_string())
            .cache_environment_bit("project_trusted", session.project_trusted.to_string());

        if let Some(role_prompt) = role_prompt {
            builder = builder.role_prompt(role_prompt);
        }

        if let Some(tokens) = connection.max_output_tokens() {
            builder = builder.max_tokens(tokens);
        }

        if let Some((classifier_connection, classifier_provider)) = classifier_router {
            builder = builder
                .mode_router(
                    classifier_provider,
                    classifier_connection.model().to_string(),
                )
                .cache_environment_bit(
                    "classifier_provider_id",
                    classifier_connection.provider_id().to_string(),
                )
                .cache_environment_bit(
                    "classifier_model",
                    classifier_connection.model().to_string(),
                );
        }

        builder =
            with_reasoning_limits(builder, session, connection, capabilities, thinking_effort);
        if let Some(turn_limit) = turn_limit {
            builder = builder.turn_limit(turn_limit);
        }

        builder = with_hooks_and_trace(
            builder,
            session,
            trace_recorder,
            &toolset.installed_tool_names,
            &available_tools,
        );

        Ok(builder.build().await?)
    }
}

fn subagent_role_prompt(instructions: &str, selection: &ModeSelection) -> String {
    let outcome = if selection.single_mode() == Some(TurnMode::Build(BuildSubmode::AdvancedChat)) {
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
    mut builder: cersei_agent::AgentBuilder,
    session: &SessionConfig,
    connection: &Connection,
    capabilities: ProviderCapabilities,
    requested_effort: Option<crate::session::ThinkingEffort>,
) -> cersei_agent::AgentBuilder {
    let thinking_effort = requested_effort
        .unwrap_or(session.thinking_effort)
        .clamp_for_model(
            capabilities.thinking,
            connection.resolved().model.thinking_level_map.as_ref(),
        );
    if capabilities.thinking {
        builder = builder.reasoning_effort(thinking_effort.reasoning_effort());
    }
    if let Some(tokens) = thinking_budget_for_capabilities(thinking_effort, capabilities) {
        builder = builder.thinking_budget(tokens);
    }
    builder
}

fn with_hooks_and_trace(
    mut builder: cersei_agent::AgentBuilder,
    session: &SessionConfig,
    trace_recorder: Option<AgentTraceRecorder>,
    installed_tools: &[String],
    available_tools: &[String],
) -> cersei_agent::AgentBuilder {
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

pub(crate) fn guideline_context(cwd: &Path) -> String {
    let files = cersei_memory::instructions::load_all_instruction_files(cwd);
    cersei_memory::instructions::build_instruction_prompt(&files)
}

fn thinking_budget_for_capabilities(
    effort: crate::session::ThinkingEffort,
    capabilities: ProviderCapabilities,
) -> Option<u32> {
    if capabilities.thinking {
        effort.thinking_budget_tokens()
    } else {
        None
    }
}
