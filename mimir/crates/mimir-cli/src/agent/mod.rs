mod provider;
pub(crate) mod tools;

#[cfg(test)]
mod tests;

use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
use crate::session::SessionConfig;

use cersei_agent::SessionMode;
use cersei_memory::{JsonlSessionStore, MimirMemory, ProjectIdentity, SnapshotRequest};
use cersei_provider::ProviderCapabilities;
use cersei_tools::permissions::AllowAll;
use std::path::Path;

use self::provider::provider_for_session;
use self::tools::{mimir_toolset, model_visible_tool_names};


pub async fn build_agent(
    connection: &Connection,
    classifier_connection: Option<&Connection>,
    session: &SessionConfig,
    mode: SessionMode,
    trace_recorder: Option<AgentTraceRecorder>,
    interactive: bool,
    memory: JsonlSessionStore,

    mimir_memory: MimirMemory,
) -> color_eyre::Result<cersei_agent::Agent> {
    let provider = provider_for_session(connection, session)?;
    let classifier_router = classifier_connection
        .map(|connection| {
            connection
                .build_provider()
                .map(|provider| (connection, provider))
        })
        .transpose()?;
    let model = connection.model();
    let capabilities = provider.capabilities(model);
    let tool_runtime = cersei_tools::ToolRuntimeState::new();
    let toolset = mimir_toolset(session, interactive, mimir_memory.clone());
    let guideline_context = guideline_context(&session.cwd);
    let memory_snapshot = session_memory_snapshot(&mimir_memory, session)?;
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
        .memory(memory)
        .mimir_memory(mimir_memory)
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

    if let Some(memory_snapshot) = memory_snapshot {
        builder = builder.memory_snapshot(memory_snapshot);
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

    if let Some(tokens) =
        thinking_budget_for_capabilities(session.model.thinking_effort, capabilities)
    {
        builder = builder.thinking_budget(tokens);
    }

    if let Some(trace) = &trace_recorder {
        let compression_level = "off".to_string();
        trace.record_agent_rebuilt(
            &compression_level,
            &toolset.installed_tool_names,
            &available_tools,
        );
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

pub(crate) fn session_memory_snapshot(
    memory: &MimirMemory,
    session: &SessionConfig,
) -> color_eyre::Result<Option<String>> {
    if !session.project_trusted {
        return Ok(None);
    }
    let project = ProjectIdentity::for_cwd(&session.cwd);
    let snapshot = memory.snapshot_for_session(SnapshotRequest {
        session_id: session.id.clone(),
        project: Some(project),
        project_trusted: session.project_trusted,
    })?;
    Ok((!snapshot.rendered.trim().is_empty()).then_some(snapshot.rendered))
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
