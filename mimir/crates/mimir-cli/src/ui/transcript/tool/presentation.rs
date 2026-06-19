use cersei::tools::RetrievalKind;
use cersei::tools::ToolDisplayKind;
use cersei::tools::ToolOutputProfile;
use cersei::tools::ToolResultState;
use cersei::tools::status_update::{StatusItem, StatusItemStatus};

use crate::state::{ToolCall, ToolStatus};

use super::super::formatting::{normalize_tool_output_line, parse_numbered_line};
use super::metadata::{file_read_view, format_count, tool_path};

pub(super) struct ToolHeading {
    pub(super) title: String,
    pub(super) inline_summary: Option<String>,
}

pub(super) struct ToolRenderPresentation {
    pub(super) heading: ToolHeading,
    pub(super) lead: Option<String>,
}

pub(super) fn tool_presentation(tool: &ToolCall, kind: ToolDisplayKind) -> ToolRenderPresentation {
    match kind {
        ToolDisplayKind::Shell | ToolDisplayKind::Generic => ToolRenderPresentation {
            heading: ToolHeading {
                title: lifecycle_label(tool).unwrap_or(&tool.name).to_string(),
                inline_summary: non_empty_summary(tool),
            },
            lead: None,
        },
        ToolDisplayKind::Web => {
            let heading = web_heading(tool);
            ToolRenderPresentation {
                heading,
                lead: None,
            }
        }
        ToolDisplayKind::Graph => ToolRenderPresentation {
            heading: codebase_heading(tool),
            lead: codebase_lead(tool),
        },
        ToolDisplayKind::FileOpen => ToolRenderPresentation {
            heading: ToolHeading {
                title: lifecycle_title(tool, "Opened file"),
                inline_summary: None,
            },
            lead: read_lead(tool),
        },
        ToolDisplayKind::FileChange => ToolRenderPresentation {
            heading: ToolHeading {
                title: lifecycle_title(tool, "Edited files"),
                inline_summary: None,
            },
            lead: file_change_lead(tool),
        },
        ToolDisplayKind::FileContentSearch => ToolRenderPresentation {
            heading: search_heading(tool, SearchPresentationKind::Content),
            lead: None,
        },
        ToolDisplayKind::FilePathSearch => ToolRenderPresentation {
            heading: search_heading(tool, SearchPresentationKind::Path),
            lead: None,
        },
        ToolDisplayKind::Status => ToolRenderPresentation {
            heading: ToolHeading {
                title: lifecycle_label(tool).unwrap_or(&tool.name).to_string(),
                inline_summary: status_inline_summary(tool).or_else(|| non_empty_summary(tool)),
            },
            lead: None,
        },
        ToolDisplayKind::Plan => ToolRenderPresentation {
            heading: ToolHeading {
                title: lifecycle_title(tool, "Submitted plan"),
                inline_summary: tool
                    .input
                    .plan_name
                    .clone()
                    .or_else(|| non_empty_summary(tool)),
            },
            lead: None,
        },
        ToolDisplayKind::UserRequest => ToolRenderPresentation {
            heading: ToolHeading {
                title: lifecycle_title(tool, "Asked user"),
                inline_summary: tool
                    .input
                    .question
                    .clone()
                    .or_else(|| non_empty_summary(tool)),
            },
            lead: tool.input.question.clone(),
        },
    }
}

fn labeled_heading(tool: &ToolCall, fallback: &str) -> ToolHeading {
    ToolHeading {
        title: lifecycle_title(tool, fallback),
        inline_summary: non_empty_summary(tool),
    }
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
        return ToolHeading {
            title: format!("{} {summary}", search_lifecycle_title(tool, kind)),
            inline_summary: None,
        };
    }

    ToolHeading {
        title: search_lifecycle_title(tool, kind),
        inline_summary,
    }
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
        return ToolHeading {
            title: quoted_summary_title(tool, "Searched web for", Some(query)),
            inline_summary: None,
        };
    }

    ToolHeading {
        title: lifecycle_title(tool, "Web tool"),
        inline_summary: tool.input.url.clone().or_else(|| non_empty_summary(tool)),
    }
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

fn quoted_summary_title(tool: &ToolCall, fallback: &str, summary: Option<&str>) -> String {
    let label = lifecycle_title(tool, fallback);
    summary.map_or(label.clone(), |summary| format!("{label} \"{summary}\""))
}

#[derive(Debug, Clone, Copy)]
enum SearchPresentationKind {
    Content,
    Path,
}

fn search_lifecycle_title(tool: &ToolCall, kind: SearchPresentationKind) -> String {
    match (tool.status, tool.presentation.result_state, kind) {
        (ToolStatus::Running, _, SearchPresentationKind::Content) => "Searching text".to_string(),
        (ToolStatus::Running, _, SearchPresentationKind::Path) => "Matching files".to_string(),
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
        (ToolStatus::Error, _, _) => lifecycle_title(tool, "Search failed"),
    }
}

fn codebase_heading(tool: &ToolCall) -> ToolHeading {
    if is_codebase_search(tool)
        && let Some(summary) = codebase_search_summary(tool)
    {
        return ToolHeading {
            title: codebase_search_lifecycle_title(tool),
            inline_summary: Some(summary),
        };
    }

    labeled_heading(tool, "Graph tool")
}

fn is_codebase_search(tool: &ToolCall) -> bool {
    matches!(tool.name.as_str(), "find_code" | "search_text")
        || matches!(
            tool.output_profile.as_ref(),
            Some(ToolOutputProfile::Retrieval(profile)) if profile.kind == RetrievalKind::Search
        )
}

fn codebase_search_lifecycle_title(tool: &ToolCall) -> String {
    match tool.status {
        ToolStatus::Running => "Searching graph".to_string(),
        ToolStatus::Error => lifecycle_title(tool, "Graph search failed"),
        ToolStatus::Done if tool.presentation.result_state == ToolResultState::NoMatches => {
            "No graph matches".to_string()
        }
        ToolStatus::Done => "Searched graph".to_string(),
    }
}

fn codebase_search_summary(tool: &ToolCall) -> Option<String> {
    search_query_scope_summary(
        tool,
        tool.input
            .query
            .as_deref()
            .or(tool.input.pattern.as_deref()),
    )
    .or_else(|| {
        codebase_profile_subject(tool)
            .or_else(|| summary_text(tool).map(ToOwned::to_owned))
            .map(|subject| quote_summary(&subject))
    })
}

fn lifecycle_title(tool: &ToolCall, fallback: &str) -> String {
    lifecycle_label(tool).unwrap_or(fallback).to_string()
}

fn lifecycle_label(tool: &ToolCall) -> Option<&str> {
    let labels = &tool.presentation.labels;
    match tool.status {
        ToolStatus::Running => labels.running.as_deref(),
        ToolStatus::Error => labels.error.as_deref().or(labels.success.as_deref()),
        ToolStatus::Done => match tool.presentation.result_state {
            ToolResultState::NoMatches => {
                labels.no_matches.as_deref().or(labels.success.as_deref())
            }
            ToolResultState::Empty => labels.empty.as_deref().or(labels.success.as_deref()),
            ToolResultState::Normal => labels.success.as_deref(),
        },
    }
}

fn read_lead(tool: &ToolCall) -> Option<String> {
    let view = file_read_view(tool);
    let path = tool_path(tool)
        .or_else(|| view.map(|view| view.path))
        .map(ToOwned::to_owned)?;
    let mut lead = match read_line_range(tool) {
        Some((start, end)) => match view.and_then(|view| view.total_lines) {
            Some(total) => format!("{path} [{start} – {end} of {}]", format_count(total)),
            None => format!("{path} [{start} – {end}]"),
        },
        None => path,
    };
    if !tool.model_compactions.is_empty() {
        lead.push_str(" · compacted");
    }
    Some(lead)
}

fn read_line_range(tool: &ToolCall) -> Option<(usize, usize)> {
    profile_line_range(tool)
        .or_else(|| numbered_output_range(tool.output_full().unwrap_or_default()))
        .or_else(|| argument_line_range(tool))
}

fn profile_line_range(tool: &ToolCall) -> Option<(usize, usize)> {
    let view = file_read_view(tool)?;
    Some((
        usize::try_from(view.start_line?).ok()?,
        usize::try_from(view.end_line?).ok()?,
    ))
}

fn numbered_output_range(output: &str) -> Option<(usize, usize)> {
    let mut first = None;
    let mut last = None;
    for line in output.lines() {
        let Some((gutter, _)) = parse_numbered_line(&normalize_tool_output_line(line)) else {
            continue;
        };
        let Ok(number) = gutter.trim().parse::<usize>() else {
            continue;
        };
        first.get_or_insert(number);
        last = Some(number);
    }

    Some((first?, last?))
}

fn argument_line_range(tool: &ToolCall) -> Option<(usize, usize)> {
    let offset = tool.input.offset?;
    let limit = tool.input.limit?;
    if limit == 0 {
        return None;
    }
    let start = offset.saturating_add(1);
    Some((start, offset.saturating_add(limit)))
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

fn codebase_lead(tool: &ToolCall) -> Option<String> {
    tool.presentation
        .primary_anchor
        .clone()
        .or_else(|| codebase_profile_anchor(tool))
}

fn codebase_profile_anchor(tool: &ToolCall) -> Option<String> {
    let ToolOutputProfile::Retrieval(profile) = tool.output_profile.as_ref()? else {
        return None;
    };
    let anchor = profile.anchors.first()?;
    anchor
        .read_hint()
        .or_else(|| anchor.label.clone())
        .or_else(|| anchor.open_handle.clone())
}

fn codebase_profile_subject(tool: &ToolCall) -> Option<String> {
    let ToolOutputProfile::Retrieval(profile) = tool.output_profile.as_ref()? else {
        return None;
    };
    (!profile.subject.trim().is_empty()).then(|| profile.subject.clone())
}

fn status_inline_summary(tool: &ToolCall) -> Option<String> {
    let items = tool.input.status_items.as_deref()?;
    if let Some(item) = first_status_item_with_status(items, StatusItemStatus::InProgress) {
        return Some(format!("→ {}", item.step));
    }
    if let Some(item) = first_status_item_with_status(items, StatusItemStatus::Pending) {
        return Some(format!("○ {}", item.step));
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
