//! Agent runner: the core agentic loop.

mod cancel;
mod compaction;
mod context;
mod context_events;
mod context_frame;
mod guidance;
mod history;
mod manual_compaction;
mod output;
mod reference_context;
mod request;
mod run_loop;

mod runtime_awareness;
mod stop;
mod tool_events;
mod tool_hooks;
mod tool_invocation;
mod tool_output;
mod tool_pipeline;
mod tool_plan_events;
pub(crate) mod tool_policy;
mod tool_result_guards;
mod tool_results;
#[cfg(test)]
mod tool_runtime_tests;
mod tool_state;
mod tree_navigation;

use std::future::Future;

use cersei_types::Result;

use crate::{Agent, ToolCallRecord};

pub use run_loop::{run_agent, run_agent_streaming};

pub(crate) use manual_compaction::compact_context_streaming;
pub(crate) use tree_navigation::navigate_tree_streaming;

pub(crate) fn execute_tool_once(
    agent: &Agent,
    tool_name: String,
    tool_input: serde_json::Value,
) -> impl Future<Output = Result<ToolCallRecord>> + '_ {
    let reservation = cancel::install_active_run_cancel(agent)
        .map(|run_cancel| (run_cancel, cancel::ActiveRunGuard::new(agent)));
    async move {
        let (run_cancel, _active_run) = reservation?;
        let tool_cancel = cancel::combined_cancellation(
            agent.runtime.cancel_token.clone(),
            run_cancel,
            tokio_util::sync::CancellationToken::new(),
        );
        Ok(tool_pipeline::execute_tool_once(agent, tool_name, tool_input, tool_cancel).await)
    }
}
