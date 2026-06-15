mod prompt;
mod provider;
mod runtime;
mod tools;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::app::events::Event;
use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
use crate::session::SessionConfig;
use tokio::sync::mpsc;

use self::prompt::build_system_prompt;
use self::provider::provider_for_session;
use self::runtime::{mimir_permission_policy, mimir_runtime_options};
use self::tools::{available_tool_names, mimir_tools};

pub async fn build_agent(
    connection: &Connection,
    session: &SessionConfig,
    codebase_mcp_manager: Option<Arc<cersei::mcp::McpManager>>,
    trace_recorder: Option<AgentTraceRecorder>,
    permission_events: Option<mpsc::UnboundedSender<Event>>,
) -> color_eyre::Result<cersei::Agent> {
    let provider = provider_for_session(connection, session)?;
    let model = connection.model();
    let memory = cersei::memory::JsonlMemory::with_cwd(session.dir.clone(), &session.cwd);
    let tool_runtime = cersei::tools::ToolRuntimeState::new();
    tool_runtime.set_codebase_mode(&session.id, session.codebase.enabled);
    let tools = mimir_tools(session);
    let system_prompt = build_system_prompt(model, session, &tools).await;
    let runtime_options = mimir_runtime_options(session);
    let available_tools = available_tool_names(&tools);

    let mut builder = cersei::Agent::builder()
        .provider_boxed(provider)
        .model(model)
        .tools(tools)
        .system_prompt(system_prompt)
        .permission_policy_arc(mimir_permission_policy(permission_events))
        .working_dir(session.cwd.clone())
        .memory(memory)
        .inherited_tool_runtime(tool_runtime)
        .session_id(session.id.clone());

    builder = runtime_options.apply_to(builder);

    if let Some(manager) = codebase_mcp_manager {
        builder = builder.mcp_manager(manager);
    }

    if let Some(trace) = &trace_recorder {
        let compression_level = "off".to_string();
        trace.record_agent_rebuilt(
            session.codebase.enabled,
            runtime_options.effective_tool_result_budget(),
            &compression_level,
            &available_tools,
        );
    }

    if let Some(trace) = trace_recorder {
        builder = builder.on_event(move |event| trace.record(event));
    }

    Ok(builder.build().await?)
}
