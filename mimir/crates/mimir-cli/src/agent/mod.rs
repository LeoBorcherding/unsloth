mod provider;
mod runtime;
pub(crate) mod tools;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::app::events::Event;
use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
use crate::session::SessionConfig;
use cersei::SessionMode;
use cersei::provider::ProviderCapabilities;
use cersei::tools::permissions::{AllowAll, PermissionPolicy};
use tokio::sync::mpsc;

use self::provider::provider_for_session;
use self::runtime::{mimir_permission_policy, mimir_runtime_options};
use self::tools::{mimir_toolset, model_visible_tool_names};

pub async fn build_agent(
    connection: &Connection,
    session: &SessionConfig,
    mode: SessionMode,
    graph_mcp_manager: Option<Arc<cersei::mcp::McpManager>>,
    trace_recorder: Option<AgentTraceRecorder>,
    permission_events: Option<mpsc::UnboundedSender<Event>>,
) -> color_eyre::Result<cersei::Agent> {
    let provider = provider_for_session(connection, session)?;
    let model = connection.model();
    let capabilities = provider.capabilities(model);
    let memory = cersei::memory::JsonlMemory::with_cwd(session.dir.clone(), &session.cwd);
    let interactive = permission_events.is_some();
    let tool_runtime = cersei::tools::ToolRuntimeState::new();
    let toolset = mimir_toolset(session, mode, interactive);
    tool_runtime.set_graph_mode(&session.id, toolset.profile.is_graph());
    let guideline_context = cersei::memory::MemoryStack::new(&session.cwd).build_context();
    let runtime_options = mimir_runtime_options(session);
    let available_tools = model_visible_tool_names(mode, &toolset.tools);

    let mut builder = cersei::Agent::builder()
        .provider_boxed(provider)
        .model(model)
        .tools(toolset.tools)
        .system_prompt(guideline_context)
        .permission_policy_arc(permission_policy_for_session(session, permission_events))
        .working_dir(session.cwd.clone())
        .memory(memory)
        .inherited_tool_runtime(tool_runtime)
        .session_id(session.id.clone());

    builder = runtime_options.apply_to(builder);

    if let Some(tokens) =
        thinking_budget_for_capabilities(session.model.thinking_effort, capabilities)
    {
        builder = builder.thinking_budget(tokens);
    }

    if let Some(manager) = graph_mcp_manager {
        builder = builder.mcp_manager(manager);
    }

    if let Some(trace) = &trace_recorder {
        let compression_level = "off".to_string();
        trace.record_agent_rebuilt(
            session.tool_profile.is_graph(),
            runtime_options.effective_tool_result_budget(),
            &compression_level,
            &toolset.active_names,
            &available_tools,
        );
    }

    if let Some(trace) = trace_recorder {
        builder = builder.on_event(move |event| trace.record(event));
    }

    Ok(builder.build().await?)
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
    permission_events: Option<mpsc::UnboundedSender<Event>>,
) -> Arc<dyn PermissionPolicy> {
    if session.yolo {
        Arc::new(AllowAll)
    } else {
        mimir_permission_policy(permission_events)
    }
}
