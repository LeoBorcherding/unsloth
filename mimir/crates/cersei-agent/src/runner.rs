//! Agent runner: the core agentic loop.

mod compaction;
mod context_events;
mod guidance;
mod history;
mod model_hooks;
mod output;
mod reference_context;
mod request;
mod run_loop;
mod stop;
mod tool_events;
mod tool_hooks;
mod tool_invocation;
mod tool_output;
mod tool_pipeline;
mod tool_plan_events;
mod tool_policy;
mod tool_result_guards;
mod tool_results;
#[cfg(test)]
mod tool_runtime_tests;
mod tool_state;

use crate::{Agent, ToolCallRecord};

pub use run_loop::{run_agent, run_agent_streaming};
pub use tool_output::budget::apply_tool_result_budget;

pub(crate) async fn execute_tool_once(
    agent: &Agent,
    tool_name: String,
    tool_input: serde_json::Value,
) -> ToolCallRecord {
    tool_pipeline::execute_tool_once(agent, tool_name, tool_input).await
}
