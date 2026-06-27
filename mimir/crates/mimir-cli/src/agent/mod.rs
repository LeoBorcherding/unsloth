mod provider;
pub(crate) mod tools;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
use crate::session::SessionConfig;
use cersei_agent::SessionMode;
use cersei_memory::SessionLeafTarget;
use cersei_provider::ProviderCapabilities;
use cersei_tools::permissions::{AllowAll, AllowReadOnly, PermissionPolicy};

use self::provider::provider_for_session;
use self::tools::{mimir_toolset, model_visible_tool_names};

// Unknown or tiny context windows keep the historical conservative cap.
const MIMIR_MIN_TOOL_RESULT_BUDGET_CHARS: usize = 50_000;
// Tool output can be dense source text; use the same rough estimate used for
// context-frame sizing to turn context tokens into characters.
const MIMIR_TOOL_RESULT_CHARS_PER_TOKEN: u64 = 4;
// Keep tool output bounded to a quarter of the effective context window.
const MIMIR_TOOL_RESULT_CONTEXT_PERCENT: u64 = 25;
const PERCENT_SCALE: u64 = 100;
// Large-context models should not let tool history dominate the prompt.
const MIMIR_MAX_TOOL_RESULT_BUDGET_CHARS: usize = 1_000_000;

pub async fn build_agent(
    connection: &Connection,
    classifier_connection: Option<&Connection>,
    session: &SessionConfig,
    mode: SessionMode,
    trace_recorder: Option<AgentTraceRecorder>,
    interactive: bool,
    active_leaf: SessionLeafTarget,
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
    let tool_result_budget = mimir_tool_result_budget_chars(provider.context_window(model));
    let memory = cersei_memory::JsonlMemory::with_cwd(session.dir.clone(), &session.cwd);
    if !matches!(active_leaf, SessionLeafTarget::Default) {
        memory
            .set_active_leaf_target(&session.id, active_leaf)
            .await?;
    }
    let tool_runtime = cersei_tools::ToolRuntimeState::new();
    let toolset = mimir_toolset(session, interactive);
    let guideline_context = cersei_memory::MemoryStack::new(&session.cwd).build_context();
    let available_tools = model_visible_tool_names(mode, &toolset.tools);
    let available_skills = crate::skills::skill_summaries_for_session(session);
    let brainstorm_mode_enabled = session.brainstorm_mode_enabled && interactive;

    let mut builder = cersei_agent::Agent::builder()
        .provider_boxed(provider)
        .model(model)
        .tools(toolset.tools)
        .system_prompt(guideline_context)
        .permission_policy_arc(permission_policy_for_session(session))
        .working_dir(session.cwd.clone())
        .memory(memory)
        .inherited_tool_runtime(tool_runtime)
        .available_skills(available_skills)
        .brainstorm_mode_enabled(brainstorm_mode_enabled)
        .tool_result_budget(tool_result_budget)
        .tool_output_artifact_dir(session.dir.clone())
        .session_id(session.id.clone())
        .cache_environment_bit("provider_id", connection.provider_id().to_string())
        .cache_environment_bit(
            "classifier_enabled",
            classifier_router.is_some().to_string(),
        )
        .cache_environment_bit("brainstorm_enabled", brainstorm_mode_enabled.to_string())
        .cache_environment_bit("project_trusted", session.project_trusted.to_string())
        .cache_environment_bit("yolo", session.yolo.to_string());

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
            tool_result_budget,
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

#[must_use]
fn mimir_tool_result_budget_chars(context_window_tokens: u64) -> usize {
    if context_window_tokens == 0 {
        return MIMIR_MIN_TOOL_RESULT_BUDGET_CHARS;
    }

    let budget_chars = context_window_tokens
        .saturating_mul(MIMIR_TOOL_RESULT_CHARS_PER_TOKEN)
        .saturating_mul(MIMIR_TOOL_RESULT_CONTEXT_PERCENT)
        / PERCENT_SCALE;

    usize::try_from(budget_chars).unwrap_or(usize::MAX).clamp(
        MIMIR_MIN_TOOL_RESULT_BUDGET_CHARS,
        MIMIR_MAX_TOOL_RESULT_BUDGET_CHARS,
    )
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

fn permission_policy_for_session(session: &SessionConfig) -> Arc<dyn PermissionPolicy> {
    if session.project_trusted || session.yolo {
        Arc::new(AllowAll)
    } else {
        Arc::new(AllowReadOnly)
    }
}
