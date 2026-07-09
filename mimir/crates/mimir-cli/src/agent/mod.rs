mod memory_tools;

mod provider;
pub(crate) mod tools;

#[cfg(test)]
mod tests;

use crate::config::ConfigStore;

use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
use crate::session::SessionConfig;

use cersei_agent::SessionMode;
use cersei_memory::{JsonlSessionStore, MimirMemory};
use cersei_provider::ProviderCapabilities;
use cersei_tools::permissions::AllowAll;
use std::path::Path;

use self::provider::provider_for_session;
use self::tools::{mimir_toolset, model_visible_tool_names};

pub(crate) struct AgentMemoryStores {
    pub(crate) session: JsonlSessionStore,
    pub(crate) mimir: MimirMemory,
}

pub async fn build_agent(
    connection: &Connection,
    classifier_connection: Option<&Connection>,
    session: &SessionConfig,
    mode: SessionMode,
    trace_recorder: Option<AgentTraceRecorder>,
    interactive: bool,
    memory_stores: AgentMemoryStores,
) -> color_eyre::Result<cersei_agent::Agent> {
    let provider = provider_for_session(connection)?;
    let classifier_router = classifier_connection
        .map(|connection| provider_for_session(connection).map(|provider| (connection, provider)))
        .transpose()?;
    let model = connection.model();
    let model_spec = &connection.resolved().model;
    let capabilities = provider.capabilities(model);
    let tool_runtime = cersei_tools::ToolRuntimeState::new();
    let toolset = mimir_toolset(
        session,
        interactive,
        memory_stores.mimir.clone(),
        capabilities.vision,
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
        .memory(memory_stores.session)
        .mimir_memory(memory_stores.mimir)
        .project_trusted(session.project_trusted)
        .inherited_tool_runtime(tool_runtime)
        .available_skills(available_skills)
        .brainstorm_mode_enabled(brainstorm_mode_enabled)
        .tool_output_artifact_dir(session.dir.clone())
        .session_id(session.id.clone())
        .cache_environment_bit("provider_id", connection.provider_id().to_string())
        .cache_environment_bit(
            "classifier_enabled",
            classifier_router.is_some().to_string(),
        )
        .cache_environment_bit("brainstorm_enabled", brainstorm_mode_enabled.to_string())
        .cache_environment_bit("project_trusted", session.project_trusted.to_string());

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

    let thinking_effort = session.thinking_effort.clamp_for_model(
        capabilities.thinking,
        model_spec.thinking_level_map.as_ref(),
    );

    if capabilities.thinking {
        builder = builder.reasoning_effort(thinking_effort.reasoning_effort());
    }

    if let Some(tokens) = thinking_budget_for_capabilities(thinking_effort, capabilities) {
        builder = builder.thinking_budget(tokens);
    }

    let (configured_hooks, hook_warnings) =
        ConfigStore::from_env().load_configured_hooks(&session.cwd, session.project_trusted);
    for warning in hook_warnings {
        tracing::warn!(warning, "Hook configuration warning");
    }
    for hook in configured_hooks {
        builder = builder.hook(hook);
    }

    if let Some(trace) = &trace_recorder {
        trace.record_agent_rebuilt(&toolset.installed_tool_names, &available_tools);
    }

    if let Some(trace) = trace_recorder {
        builder = builder.on_event(move |event| trace.record(event));
    }

    Ok(builder.build().await?)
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
