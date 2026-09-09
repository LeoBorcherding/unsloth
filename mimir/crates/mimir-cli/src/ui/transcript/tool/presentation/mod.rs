use crate::state::{ToolCall, ToolStatus};
use mimir_tools::ToolDisplayKind;

use super::ToolOutputMode;

mod policy;

use super::activity::{ToolActivity, activity_from_tool};
use super::metadata::{
    FileReadView, file_change_profile, file_read_path, file_read_summary, file_read_view, tool_path,
};
use super::shell_activity::shell_activity;
use policy::detail_policy;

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

    fn with_colon_summary(mut self, summary: Option<String>) -> Self {
        self.summary = summary.map(ToolHeadingSummary::Colon);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolHeadingTitleStyle {
    Plain,
}

pub(super) enum ToolHeadingSummary {
    Colon(String),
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

    let title = match tool.status {
        ToolStatus::Preparing => format!("Preparing · {}", single_line(&tool.presentation.title)),
        ToolStatus::Running => single_line(
            tool.presentation
                .running_title
                .as_deref()
                .unwrap_or(&tool.presentation.title),
        ),
        _ => single_line(&tool.presentation.title),
    };
    let summary = non_empty_summary(tool)
        .or_else(|| {
            matches!(tool.status, ToolStatus::Preparing | ToolStatus::Running)
                .then(|| match kind {
                    ToolDisplayKind::FileContentSearch | ToolDisplayKind::FilePathSearch => tool
                        .input
                        .pattern
                        .clone()
                        .or_else(|| tool.input.glob.clone())
                        .unwrap_or_else(|| tool.input.summary.clone()),
                    ToolDisplayKind::Web => tool
                        .input
                        .query
                        .clone()
                        .or_else(|| tool.input.url.clone())
                        .unwrap_or_else(|| tool.input.summary.clone()),
                    // External owners alone decide whether arguments are displayable.
                    ToolDisplayKind::Generic | ToolDisplayKind::Mcp => String::new(),
                    _ => tool.input.summary.clone(),
                })
                .filter(|summary| !summary.is_empty())
        })
        .map(|summary| single_line(&summary))
        .filter(|summary| !title.contains(summary));
    let heading = ToolHeading::plain(title).with_colon_summary(summary);

    ToolTranscriptView {
        heading,
        activities,
        detail_policy,
        grouping,
    }
}

fn single_line(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(super) fn tool_activities(tool: &ToolCall, kind: ToolDisplayKind) -> Vec<ToolActivity> {
    if let Some(activity) = shell_activity(tool, kind) {
        return activity.activities().to_vec();
    }
    vec![activity_from_tool(tool, kind)]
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
        ToolStatus::Error | ToolStatus::Interrupted => "Exploration failed",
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

pub(super) fn non_empty_summary(tool: &ToolCall) -> Option<String> {
    tool.presentation
        .summary
        .as_ref()
        .filter(|summary| !summary.trim().is_empty())
        .cloned()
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
