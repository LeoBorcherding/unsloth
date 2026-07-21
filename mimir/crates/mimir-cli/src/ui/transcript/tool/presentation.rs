use cersei_tools::ToolResultState;
use cersei_tools::status_update::{StatusItem, StatusItemStatus};
use cersei_tools::{ToolDisplayKind, ToolOutputProfile, ToolPreviewPolicy};

use crate::state::{McpInvocation, SubagentToolInput, ToolCall, ToolStatus};
use crate::ui::subagents::{
    display_agent_name, presentation_identity, presentation_label, presentation_metric_candidates,
};

use super::ToolOutputMode;
use super::activity::{ToolActivity, activity_from_tool};
use super::metadata::{
    FileReadView, file_change_profile, file_read_path, file_read_summary, file_read_view, tool_path,
};
use super::shell_activity::shell_activity;

const READ_LEAD_MAX_FILES: usize = 5;

pub(super) struct ToolHeading {
    pub(super) title: String,
    pub(super) title_style: ToolHeadingTitleStyle,
    pub(super) summary: Option<ToolHeadingSummary>,
}

impl ToolHeading {
    pub(super) fn plain(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            title_style: ToolHeadingTitleStyle::Plain,
            summary: None,
        }
    }

    fn activity(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            title_style: ToolHeadingTitleStyle::Activity,
            summary: None,
        }
    }

    fn with_summary(mut self, summary: Option<ToolHeadingSummary>) -> Self {
        self.summary = summary;
        self
    }

    fn with_colon_summary(self, summary: Option<String>) -> Self {
        self.with_summary(ToolHeadingSummary::colon(summary))
    }

    fn with_inline_text_summary(self, summary: Option<String>) -> Self {
        self.with_summary(ToolHeadingSummary::inline(summary))
    }

    fn with_quoted_summary(self, summary: Option<&str>) -> Self {
        self.with_summary(summary.map(ToolHeadingSummary::quoted))
    }

    fn with_mcp_invocation(self, invocation: Option<&McpInvocation>) -> Self {
        self.with_summary(invocation.cloned().map(ToolHeadingSummary::McpInvocation))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolHeadingTitleStyle {
    Plain,
    Activity,
}

pub(super) enum ToolHeadingSummary {
    Colon(String),
    Inline(String),
    Quoted(String),
    McpInvocation(McpInvocation),
}

impl ToolHeadingSummary {
    fn colon(summary: Option<String>) -> Option<Self> {
        summary.map(Self::Colon)
    }

    fn inline(summary: Option<String>) -> Option<Self> {
        summary.map(Self::Inline)
    }

    fn quoted(summary: &str) -> Self {
        Self::Quoted(summary.to_string())
    }
}

pub(super) struct ToolTranscriptView {
    pub(super) heading: ToolHeading,
    pub(super) activities: Vec<ToolActivity>,
    pub(super) detail_policy: ToolDetailPolicy,
    pub(super) grouping: ToolGrouping,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolDetailPolicy {
    Hidden,
    DefaultOutput,
    SearchResults,
    WebSearchSummary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolGrouping {
    Explore,
    Standalone,
}

pub(super) fn tool_transcript_view(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> ToolTranscriptView {
    let activities = tool_activities(tool, kind);
    let grouping = tool_grouping(&activities);
    let detail_policy = detail_policy(tool, kind, output_mode);

    let heading = match kind {
        ToolDisplayKind::Shell if grouping == ToolGrouping::Explore => {
            ToolHeading::plain(exploration_title(tool.status))
        }
        ToolDisplayKind::Mcp if tool.input.mcp_invocation.is_some() => mcp_heading(tool),
        ToolDisplayKind::Mcp => ToolHeading::plain(lifecycle_label(tool).unwrap_or(&tool.name))
            .with_colon_summary(non_empty_summary(tool)),
        ToolDisplayKind::Shell | ToolDisplayKind::Generic => {
            ToolHeading::plain(lifecycle_label(tool).unwrap_or(&tool.name))
                .with_colon_summary(non_empty_summary(tool))
        }
        ToolDisplayKind::Web => web_heading(tool),
        ToolDisplayKind::FileRead => ToolHeading::plain(read_title(tool)),
        ToolDisplayKind::ImageView => image_heading(tool),
        ToolDisplayKind::FileChange => ToolHeading::plain(lifecycle_title(tool, "Edited files")),
        ToolDisplayKind::FileContentSearch => search_heading(tool, SearchPresentationKind::Content),
        ToolDisplayKind::FilePathSearch => search_heading(tool, SearchPresentationKind::Path),
        ToolDisplayKind::Status => ToolHeading::plain(lifecycle_label(tool).unwrap_or(&tool.name))
            .with_colon_summary(status_inline_summary(tool).or_else(|| non_empty_summary(tool))),
        ToolDisplayKind::Plan => plan_heading(tool),
        ToolDisplayKind::Answer => ToolHeading::plain(lifecycle_title(tool, "Answering")),
        ToolDisplayKind::UserRequest => ToolHeading::plain(lifecycle_title(tool, "Asked user"))
            .with_colon_summary(
                tool.input
                    .question
                    .clone()
                    .or_else(|| non_empty_summary(tool)),
            ),
        ToolDisplayKind::Agent => agent_heading(tool),
    };

    ToolTranscriptView {
        heading,
        activities,
        detail_policy,
        grouping,
    }
}

fn plan_heading(tool: &ToolCall) -> ToolHeading {
    let title = if tool.input.plan_update && tool.status == ToolStatus::Done {
        "Submitted updated plan".to_string()
    } else {
        lifecycle_title(tool, "Submitted plan")
    };
    let summary = tool.input.plan_name.clone().or_else(|| {
        if tool.input.plan_update {
            None
        } else {
            non_empty_summary(tool)
        }
    });
    ToolHeading::plain(title).with_colon_summary(summary)
}

fn mcp_heading(tool: &ToolCall) -> ToolHeading {
    let title = match tool.status {
        ToolStatus::Preparing | ToolStatus::Running => "Calling",
        ToolStatus::Done => "Called",
        ToolStatus::Error => "MCP call failed",
        ToolStatus::Interrupted => "MCP call interrupted",
        ToolStatus::MetadataUnavailable => "MCP call metadata unavailable",
    };
    ToolHeading::plain(title).with_mcp_invocation(tool.input.mcp_invocation.as_ref())
}
fn image_heading(tool: &ToolCall) -> ToolHeading {
    let title = match tool.status {
        ToolStatus::Preparing | ToolStatus::Running => "Viewing Image",
        ToolStatus::Done => tool
            .presentation
            .labels
            .success
            .as_deref()
            .unwrap_or("Viewed Image"),
        ToolStatus::Error => tool
            .presentation
            .labels
            .error
            .as_deref()
            .unwrap_or("View Image Failed"),
        ToolStatus::Interrupted => "Image viewing interrupted",
        ToolStatus::MetadataUnavailable => "Image metadata unavailable",
    };
    ToolHeading::plain(title).with_inline_text_summary(tool.presentation.summary.clone().or_else(
        || {
            tool.input
                .path
                .as_deref()
                .map(image_basename)
                .map(ToOwned::to_owned)
        },
    ))
}

fn image_basename(path: &str) -> &str {
    path.trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .filter(|name| !name.is_empty())
        .unwrap_or(path)
}

fn agent_heading(tool: &ToolCall) -> ToolHeading {
    let run = tool.presentation.subagent.as_ref();
    match tool.input.subagent.as_ref() {
        Some(SubagentToolInput::Launch {
            agent,
            description,
            background,
        }) => {
            if let Some(run) = run {
                let title = if *background && tool.status == ToolStatus::Done {
                    format!("{} started", presentation_identity(run))
                } else if tool.status.is_error() {
                    format!("{} failed", presentation_identity(run))
                } else if run.status.is_terminal() {
                    format!("{} {}", presentation_identity(run), run.status.as_str())
                } else {
                    presentation_label(run)
                };
                return ToolHeading::plain(title).with_colon_summary(agent_run_summary(
                    run,
                    !*background && !run.status.is_terminal(),
                ));
            }
            let title = if *background && tool.status == ToolStatus::Done {
                agent.as_deref().map_or_else(
                    || "Agent started".to_string(),
                    |agent| format!("{} started", display_agent_name(agent)),
                )
            } else {
                agent
                    .as_deref()
                    .map_or_else(|| lifecycle_title(tool, "Agent"), display_agent_name)
            };
            ToolHeading::plain(title).with_colon_summary(description.clone())
        }
        Some(SubagentToolInput::Result { wait }) => {
            let title = match (tool.status, run) {
                (ToolStatus::Preparing | ToolStatus::Running, Some(run)) if *wait => {
                    format!("Waiting for {}", presentation_identity(run))
                }
                (ToolStatus::Preparing | ToolStatus::Running, Some(run)) => {
                    format!("Checking {}", presentation_identity(run))
                }
                (status, Some(run)) if status.is_finished() && run.status.is_terminal() => {
                    format!("{} {}", presentation_identity(run), run.status.as_str())
                }
                (status, Some(run)) if status.is_finished() => {
                    format!("{} is {}", presentation_identity(run), run.status.as_str())
                }
                (ToolStatus::Preparing | ToolStatus::Running, None) if *wait => {
                    "Waiting for agent".to_string()
                }
                (ToolStatus::Preparing | ToolStatus::Running, None) => "Checking agent".to_string(),
                (status, None) if status.is_finished() => {
                    lifecycle_label(tool).unwrap_or("Agent result").to_string()
                }
                _ => "Agent result".to_string(),
            };
            ToolHeading::plain(title).with_colon_summary(
                run.and_then(|run| agent_run_summary(run, !run.status.is_terminal()))
                    .or_else(|| non_empty_presentation_summary(tool)),
            )
        }
        Some(SubagentToolInput::Message) => {
            let title = run.map_or_else(
                || lifecycle_title(tool, "Steering agent"),
                |run| format!("Steering {}", presentation_identity(run)),
            );
            ToolHeading::plain(title).with_colon_summary(
                run.and_then(|run| agent_run_summary(run, false))
                    .or_else(|| non_empty_presentation_summary(tool)),
            )
        }
        None => ToolHeading::plain(lifecycle_title(tool, "Agent")),
    }
}

fn agent_run_summary(
    run: &cersei_types::SubagentRunPresentation,
    include_metrics: bool,
) -> Option<String> {
    let description = run
        .description
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let metrics = include_metrics.then(|| presentation_metric_candidates(run)[0].clone());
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

pub(super) fn tool_activities(tool: &ToolCall, kind: ToolDisplayKind) -> Vec<ToolActivity> {
    if let Some(activity) = shell_activity(tool, kind) {
        return activity.activities().to_vec();
    }
    vec![activity_from_tool(tool, kind)]
}

fn detail_policy(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> ToolDetailPolicy {
    match kind {
        ToolDisplayKind::Agent
            if tool.status == ToolStatus::Done
                && matches!(
                    tool.input.subagent,
                    Some(SubagentToolInput::Launch {
                        background: true,
                        ..
                    })
                ) =>
        {
            ToolDetailPolicy::Hidden
        }

        ToolDisplayKind::Agent
            if tool.status.is_finished()
                && match tool.input.subagent.as_ref() {
                    Some(SubagentToolInput::Launch {
                        background: false, ..
                    }) => true,
                    Some(SubagentToolInput::Result { wait }) => {
                        *wait
                            || tool
                                .presentation
                                .subagent
                                .as_ref()
                                .is_some_and(|run| run.status.is_terminal())
                    }
                    _ => false,
                } =>
        {
            ToolDetailPolicy::DefaultOutput
        }
        ToolDisplayKind::FileRead if output_mode == ToolOutputMode::Preview => {
            ToolDetailPolicy::Hidden
        }
        ToolDisplayKind::FileRead => ToolDetailPolicy::DefaultOutput,
        ToolDisplayKind::ImageView if tool.status != ToolStatus::Error => ToolDetailPolicy::Hidden,
        ToolDisplayKind::FileChange if file_change_profile(tool).is_some() => {
            ToolDetailPolicy::DefaultOutput
        }
        ToolDisplayKind::FileContentSearch | ToolDisplayKind::FilePathSearch
            if has_retrieval_rows(tool) =>
        {
            ToolDetailPolicy::SearchResults
        }
        ToolDisplayKind::Web
            if output_mode == ToolOutputMode::Preview
                && tool.name == cersei_tools::tool_names::WEB_FETCH =>
        {
            ToolDetailPolicy::Hidden
        }
        ToolDisplayKind::Web
            if output_mode == ToolOutputMode::Preview
                && tool.input.query.is_some()
                && tool.status == ToolStatus::Done =>
        {
            ToolDetailPolicy::WebSearchSummary
        }
        _ if output_mode == ToolOutputMode::Preview
            && tool.status != ToolStatus::Error
            && tool.presentation.preview == ToolPreviewPolicy::Compact =>
        {
            ToolDetailPolicy::Hidden
        }
        ToolDisplayKind::Plan if tool.status != ToolStatus::Error => ToolDetailPolicy::Hidden,
        ToolDisplayKind::UserRequest => ToolDetailPolicy::Hidden,
        ToolDisplayKind::Shell
            if shell_activity(tool, kind).is_some() && output_mode == ToolOutputMode::Preview =>
        {
            ToolDetailPolicy::Hidden
        }
        ToolDisplayKind::Answer
        | ToolDisplayKind::Generic
        | ToolDisplayKind::Mcp
        | ToolDisplayKind::Agent
        | ToolDisplayKind::Shell
        | ToolDisplayKind::ImageView
        | ToolDisplayKind::FileChange
        | ToolDisplayKind::FileContentSearch
        | ToolDisplayKind::FilePathSearch
        | ToolDisplayKind::Status
        | ToolDisplayKind::Plan
        | ToolDisplayKind::Web => ToolDetailPolicy::DefaultOutput,
    }
}

pub(super) fn tool_grouping(activities: &[ToolActivity]) -> ToolGrouping {
    if !activities.is_empty() && activities.iter().all(ToolActivity::is_exploration) {
        ToolGrouping::Explore
    } else {
        ToolGrouping::Standalone
    }
}

pub(super) fn exploration_title(status: ToolStatus) -> &'static str {
    match status {
        ToolStatus::Preparing | ToolStatus::Running => "Exploring",
        ToolStatus::Done => "Explored",
        ToolStatus::Error | ToolStatus::Interrupted | ToolStatus::MetadataUnavailable => {
            "Exploration failed"
        }
    }
}

pub(super) fn standalone_lead(tool: &ToolCall, kind: ToolDisplayKind) -> StandaloneLead {
    match kind {
        ToolDisplayKind::FileRead => {
            read_lead(tool).map_or(StandaloneLead::None, StandaloneLead::Text)
        }
        ToolDisplayKind::FileChange if file_change_profile(tool).is_some() => {
            StandaloneLead::FileChangeProfile
        }
        ToolDisplayKind::FileChange => {
            file_change_lead(tool).map_or(StandaloneLead::None, StandaloneLead::Text)
        }
        ToolDisplayKind::UserRequest => tool
            .input
            .question
            .clone()
            .map_or(StandaloneLead::None, StandaloneLead::Text),
        ToolDisplayKind::ImageView
        | ToolDisplayKind::Generic
        | ToolDisplayKind::Mcp
        | ToolDisplayKind::Agent
        | ToolDisplayKind::Shell
        | ToolDisplayKind::FileContentSearch
        | ToolDisplayKind::FilePathSearch
        | ToolDisplayKind::Status
        | ToolDisplayKind::Plan
        | ToolDisplayKind::Answer
        | ToolDisplayKind::Web => StandaloneLead::None,
    }
}

pub(super) enum StandaloneLead {
    None,
    Text(String),
    FileChangeProfile,
}

fn has_retrieval_rows(tool: &ToolCall) -> bool {
    matches!(
        tool.output_profile.as_ref(),
        Some(ToolOutputProfile::Retrieval(profile)) if !profile.anchors.is_empty()
    )
}

fn search_heading(tool: &ToolCall, kind: SearchPresentationKind) -> ToolHeading {
    let query = match kind {
        SearchPresentationKind::Content => content_search_summary(tool),
        SearchPresentationKind::Path => path_search_summary(tool),
    };
    let inline_summary = search_query_scope_summary(tool, query);
    if tool.status == ToolStatus::Done
        && tool.presentation.result_state == ToolResultState::Normal
        && let Some(summary) = inline_summary
    {
        return ToolHeading::plain(search_lifecycle_title(tool, kind))
            .with_inline_text_summary(Some(summary));
    }

    ToolHeading::plain(search_lifecycle_title(tool, kind)).with_colon_summary(inline_summary)
}

fn non_empty_summary(tool: &ToolCall) -> Option<String> {
    summary_text(tool).map(ToOwned::to_owned)
}

fn summary_text(tool: &ToolCall) -> Option<&str> {
    tool.presentation
        .summary
        .as_deref()
        .filter(|summary| !summary.is_empty())
        .or_else(|| (!tool.input.summary.is_empty()).then_some(tool.input.summary.as_str()))
}

fn web_heading(tool: &ToolCall) -> ToolHeading {
    if let Some(query) = tool.input.query.as_deref() {
        return ToolHeading::activity(lifecycle_title(tool, "Searched web for"))
            .with_quoted_summary(Some(query));
    }

    ToolHeading::plain(lifecycle_title(tool, "Web tool"))
        .with_colon_summary(tool.input.url.clone().or_else(|| non_empty_summary(tool)))
}

fn content_search_summary(tool: &ToolCall) -> Option<&str> {
    tool.input
        .pattern
        .as_deref()
        .or(tool.input.query.as_deref())
        .or_else(|| summary_text(tool))
}

fn path_search_summary(tool: &ToolCall) -> Option<&str> {
    tool.input.pattern.as_deref().or_else(|| summary_text(tool))
}

#[derive(Debug, Clone, Copy)]
enum SearchPresentationKind {
    Content,
    Path,
}

fn search_lifecycle_title(tool: &ToolCall, kind: SearchPresentationKind) -> String {
    match (tool.status, tool.presentation.result_state, kind) {
        (ToolStatus::Preparing | ToolStatus::Running, _, SearchPresentationKind::Content) => {
            "Searching text".to_string()
        }
        (ToolStatus::Preparing | ToolStatus::Running, _, SearchPresentationKind::Path) => {
            "Matching files".to_string()
        }
        (ToolStatus::Done, ToolResultState::Normal, _) => "Found".to_string(),
        (
            ToolStatus::Done,
            ToolResultState::NoMatches | ToolResultState::Empty,
            SearchPresentationKind::Content,
        ) => "No text matches".to_string(),
        (
            ToolStatus::Done,
            ToolResultState::NoMatches | ToolResultState::Empty,
            SearchPresentationKind::Path,
        ) => "No files matched".to_string(),
        (ToolStatus::Error | ToolStatus::Interrupted | ToolStatus::MetadataUnavailable, _, _) => {
            lifecycle_title(tool, "Search failed")
        }
    }
}

fn lifecycle_title(tool: &ToolCall, fallback: &str) -> String {
    lifecycle_label(tool).unwrap_or(fallback).to_string()
}

fn lifecycle_label(tool: &ToolCall) -> Option<&str> {
    let labels = &tool.presentation.labels;
    match tool.status {
        ToolStatus::Preparing | ToolStatus::Running => None,
        ToolStatus::Interrupted => Some("Tool interrupted"),
        ToolStatus::MetadataUnavailable => Some("Tool metadata unavailable"),
        ToolStatus::Error => labels.error.as_deref().or(Some("Tool failed")),
        ToolStatus::Done => match tool.presentation.result_state {
            ToolResultState::NoMatches => {
                labels.no_matches.as_deref().or(labels.success.as_deref())
            }
            ToolResultState::Empty => labels.empty.as_deref().or(labels.success.as_deref()),
            ToolResultState::Normal => labels.success.as_deref(),
        },
    }
}

fn read_title(tool: &ToolCall) -> String {
    if tool.status == ToolStatus::Done
        && tool.presentation.result_state == ToolResultState::Normal
        && file_read_view(tool).is_some_and(FileReadView::is_multi_file)
    {
        return "Read files".to_string();
    }
    lifecycle_title(tool, "Read file")
}

fn read_lead(tool: &ToolCall) -> Option<String> {
    if let Some(view) = file_read_view(tool)
        && let Some(lead) = read_profile_lead(view, !tool.model_compactions.is_empty())
    {
        return Some(lead);
    }

    let mut lead = file_read_path(tool).map(ToOwned::to_owned)?;
    if !tool.model_compactions.is_empty() {
        lead.push_str(" · compacted");
    }
    Some(lead)
}

fn read_profile_lead(view: FileReadView<'_>, compacted: bool) -> Option<String> {
    let mut lines = view
        .files
        .iter()
        .take(READ_LEAD_MAX_FILES)
        .map(file_read_summary)
        .collect::<Vec<_>>();
    if lines.is_empty() {
        return None;
    }
    if let Some(first) = lines.first_mut()
        && compacted
    {
        first.push_str(" · compacted");
    }
    let hidden = view.files.len().saturating_sub(READ_LEAD_MAX_FILES);
    if hidden > 0 {
        lines.push(format!("+{hidden} files"));
    }
    Some(lines.join("\n"))
}

fn file_change_lead(tool: &ToolCall) -> Option<String> {
    if tool.input.patch.is_some() {
        return match tool.input.patch_paths.len() {
            0 => non_empty_summary(tool),
            1 => tool.input.patch_paths.first().cloned(),
            len => Some(format!("{len} files")),
        };
    }

    tool_path(tool).map(ToOwned::to_owned)
}

fn search_query_scope_summary(tool: &ToolCall, query: Option<&str>) -> Option<String> {
    let mut lead = query
        .filter(|query| !query.is_empty())
        .map(quote_summary)
        .unwrap_or_default();

    if let Some(path) = tool.input.search_path.as_deref() {
        if lead.is_empty() {
            lead.push_str("in ");
            lead.push_str(path);
        } else {
            lead.push_str(" in ");
            lead.push_str(path);
        }
    }

    let mut parts = Vec::new();
    if !lead.is_empty() {
        parts.push(lead);
    }
    if let Some(glob) = tool.input.glob.as_deref() {
        parts.push(glob.to_string());
    }

    (!parts.is_empty()).then(|| parts.join(" · "))
}

fn quote_summary(summary: &str) -> String {
    format!("\"{summary}\"")
}

fn status_inline_summary(tool: &ToolCall) -> Option<String> {
    let items = tool.input.status_items.as_deref()?;
    if let Some(item) = first_status_item_with_status(items, StatusItemStatus::InProgress) {
        return Some(format!("→ {}", item.step));
    }
    if let Some(item) = first_status_item_with_status(items, StatusItemStatus::Pending) {
        return Some(format!("○ {}", item.step));
    }
    if let Some(item) = first_status_item_with_status(items, StatusItemStatus::Failed) {
        return Some(format!("! {}", item.step));
    }

    if let Some(item) = first_status_item_with_status(items, StatusItemStatus::Cancelled) {
        return Some(format!("⊘ {}", item.step));
    }
    items.last().map(|item| format!("✓ {}", item.step))
}

fn first_status_item_with_status(
    items: &[StatusItem],
    status: StatusItemStatus,
) -> Option<&StatusItem> {
    items.iter().find(|item| item.status == status)
}
