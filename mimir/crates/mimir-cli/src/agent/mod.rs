mod provider;
pub(crate) mod tools;

#[cfg(test)]
mod tests;

use std::{collections::HashMap, hash::BuildHasher, sync::Arc};

use crate::app::events::Event;
use crate::llm::connection::{self, Connection};
use crate::observability::AgentTraceRecorder;
use crate::session::SessionConfig;
use cersei_agent::SessionMode;
use cersei_memory::SessionLeafTarget;
use cersei_provider::ProviderCapabilities;
use cersei_tools::permissions::{AllowAll, AllowReadOnly, PermissionPolicy};
use tokio::sync::mpsc;

use self::provider::provider_for_session;
use self::tools::{mimir_toolset, model_visible_tool_names};

const AGENT_BUILDER_DEFAULT_TOOL_RESULT_BUDGET: usize = 50_000;

pub async fn build_agent<S: BuildHasher>(
    connection: &Connection,
    session: &SessionConfig,
    mode: SessionMode,
    trace_recorder: Option<AgentTraceRecorder>,
    permission_events: Option<mpsc::UnboundedSender<Event>>,
    active_leaf: SessionLeafTarget,
    auth_keys: &HashMap<String, String, S>,
) -> color_eyre::Result<cersei_agent::Agent> {
    let provider = provider_for_session(connection, session)?;
    let model = connection.model();
    let capabilities = provider.capabilities(model);
    let memory = cersei_memory::JsonlMemory::with_cwd(session.dir.clone(), &session.cwd);
    if !matches!(active_leaf, SessionLeafTarget::Default) {
        memory
            .set_active_leaf_target(&session.id, active_leaf)
            .await?;
    }
    let interactive = permission_events.is_some();
    let tool_runtime = cersei_tools::ToolRuntimeState::new();
    let toolset = mimir_toolset(session, interactive);
    let guideline_context = cersei_memory::MemoryStack::new(&session.cwd).build_context();
    let available_tools = model_visible_tool_names(mode, &toolset.tools);
    let available_skills = crate::skills::skill_summaries_for_session(session);

    let mut builder = cersei_agent::Agent::builder()
        .provider_boxed(provider)
        .model(model)
        .tools(toolset.tools)
        .system_prompt(guideline_context)
        .permission_policy_arc(permission_policy_for_session(session, permission_events))
        .working_dir(session.cwd.clone())
        .memory(memory)
        .inherited_tool_runtime(tool_runtime)
        .available_skills(available_skills)
        .tool_output_artifact_dir(session.dir.clone())
        .session_id(session.id.clone());

    if let Some(tokens) =
        thinking_budget_for_capabilities(session.model.thinking_effort, capabilities)
    {
        builder = builder.thinking_budget(tokens);
    }

    if let Some(classifier) = turn_classifier_for_session(session, auth_keys) {
        builder = builder.turn_classifier(classifier);
    }

    if let Some(trace) = &trace_recorder {
        let compression_level = "off".to_string();
        trace.record_agent_rebuilt(
            AGENT_BUILDER_DEFAULT_TOOL_RESULT_BUDGET,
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

fn turn_classifier_for_session<S: BuildHasher>(
    session: &SessionConfig,
    auth_keys: &HashMap<String, String, S>,
) -> Option<cersei_agent::turn_mode::TurnClassifierRuntime> {
    if !session.classifier.enabled {
        return None;
    }
    let provider_id = session
        .classifier
        .provider
        .as_deref()
        .unwrap_or("openrouter");
    let model = session
        .classifier
        .model
        .as_deref()
        .unwrap_or("openai/gpt-4.1-mini");

    let connection = match connection::connection_for_saved_model(
        provider_id,
        model,
        &session.custom_providers,
        auth_keys,
    ) {
        Ok(connection) => connection,
        Err(error) => {
            return Some(cersei_agent::turn_mode::TurnClassifierRuntime::unavailable(
                provider_id,
                model,
                error,
            ));
        }
    };
    match connection.build_provider() {
        Ok(provider) => Some(cersei_agent::turn_mode::TurnClassifierRuntime::provider(
            provider,
            provider_id,
            model,
        )),
        Err(error) => Some(cersei_agent::turn_mode::TurnClassifierRuntime::unavailable(
            provider_id,
            model,
            error.to_string(),
        )),
    }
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

fn permission_policy_for_session(
    session: &SessionConfig,
    _permission_events: Option<mpsc::UnboundedSender<Event>>,
) -> Arc<dyn PermissionPolicy> {
    if session.project_trusted || session.yolo {
        Arc::new(AllowAll)
    } else {
        Arc::new(AllowReadOnly)
    }
}
