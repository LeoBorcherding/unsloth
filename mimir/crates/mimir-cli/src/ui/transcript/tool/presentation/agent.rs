use crate::state::{SubagentToolInput, ToolCall, ToolStatus};
use crate::ui::subagents::{display_agent_name, presentation_work_metrics};

use super::{ToolHeading, lifecycle_label, lifecycle_title};

pub(super) fn agent_heading(tool: &ToolCall) -> ToolHeading {
    match tool.input.subagent.as_ref() {
        Some(SubagentToolInput::Launch {
            agent,
            description,
            background,
            ..
        }) => launch_heading(tool, agent.as_deref(), description.as_deref(), *background),
        Some(SubagentToolInput::Result { wait, .. }) => result_heading(tool, *wait),
        Some(SubagentToolInput::Message { .. }) => message_heading(tool),
        None => ToolHeading::plain(lifecycle_title(tool, "Agent")),
    }
}

fn launch_heading(
    tool: &ToolCall,
    agent: Option<&str>,
    description: Option<&str>,
    background: bool,
) -> ToolHeading {
    if let Some(run) = tool.presentation.subagent.as_ref() {
        let title = launch_run_title(tool.status, run, background);
        return ToolHeading::plain(title).with_colon_summary(agent_run_summary(
            run,
            !background && !run.status.is_terminal(),
        ));
    }
    let title = if background && tool.status == ToolStatus::Done {
        agent.map_or_else(
            || "Agent started".to_string(),
            |agent| format!("{} started", display_agent_name(agent)),
        )
    } else {
        agent.map_or_else(|| lifecycle_title(tool, "Agent"), display_agent_name)
    };
    ToolHeading::plain(title).with_colon_summary(description.map(ToOwned::to_owned))
}

fn launch_run_title(
    status: ToolStatus,
    run: &mimir_types::SubagentRunPresentation,
    background: bool,
) -> String {
    if background && status == ToolStatus::Done {
        format!("{} started", display_agent_name(&run.agent))
    } else if run.status.is_terminal() {
        format!("{} {}", display_agent_name(&run.agent), run.status.as_str())
    } else if status.is_error() {
        format!("{} failed", display_agent_name(&run.agent))
    } else {
        display_agent_name(&run.agent)
    }
}

fn result_heading(tool: &ToolCall, wait: bool) -> ToolHeading {
    let run = tool.presentation.subagent.as_ref();
    let title = result_title(tool, run, wait);
    ToolHeading::plain(title).with_colon_summary(
        run.and_then(|run| agent_run_summary(run, false))
            .or_else(|| non_empty_presentation_summary(tool)),
    )
}

fn result_title(
    tool: &ToolCall,
    run: Option<&mimir_types::SubagentRunPresentation>,
    wait: bool,
) -> String {
    match (tool.status, run) {
        (ToolStatus::Preparing | ToolStatus::Running, Some(run)) if wait => {
            format!("Waiting for {}", display_agent_name(&run.agent))
        }
        (ToolStatus::Preparing | ToolStatus::Running, Some(run)) => {
            format!("Checking {}", display_agent_name(&run.agent))
        }
        (ToolStatus::Done | ToolStatus::Error, Some(run)) if run.status.is_terminal() => {
            format!(
                "{} {} · result received",
                display_agent_name(&run.agent),
                run.status.as_str()
            )
        }
        (status, Some(run)) if status.is_finished() => {
            format!(
                "{} is {}",
                display_agent_name(&run.agent),
                run.status.as_str()
            )
        }
        (ToolStatus::Preparing | ToolStatus::Running, None) if wait => {
            "Waiting for agent".to_string()
        }
        (ToolStatus::Preparing | ToolStatus::Running, None) => "Checking agent".to_string(),
        (status, None) if status.is_finished() => {
            lifecycle_label(tool).unwrap_or("Agent result").to_string()
        }
        _ => "Agent result".to_string(),
    }
}

fn message_heading(tool: &ToolCall) -> ToolHeading {
    let run = tool.presentation.subagent.as_ref();
    let title = run.map_or_else(
        || lifecycle_title(tool, "Steering agent"),
        |run| format!("Steering {}", display_agent_name(&run.agent)),
    );
    ToolHeading::plain(title).with_colon_summary(
        run.and_then(|run| agent_run_summary(run, false))
            .or_else(|| non_empty_presentation_summary(tool)),
    )
}

fn agent_run_summary(
    run: &mimir_types::SubagentRunPresentation,
    include_metrics: bool,
) -> Option<String> {
    let description = run
        .description
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let metrics = include_metrics.then(|| presentation_work_metrics(run));
    match (description.is_empty(), metrics) {
        (true, None) => None,
        (true, Some(metrics)) => Some(metrics),
        (false, None) => Some(description),
        (false, Some(metrics)) => Some(format!("{description} · {metrics}")),
    }
}

fn non_empty_presentation_summary(tool: &ToolCall) -> Option<String> {
    tool.presentation
        .summary
        .as_deref()
        .filter(|summary| !summary.is_empty())
        .map(ToOwned::to_owned)
}
