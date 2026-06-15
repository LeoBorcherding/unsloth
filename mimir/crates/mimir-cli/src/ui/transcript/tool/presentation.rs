use cersei::tools::ToolDisplayKind;
use cersei::tools::ToolResultState;
use cersei::tools::todo_write::{TodoItem, TodoStatus};

use crate::state::{ToolCall, ToolStatus};

use super::super::formatting::{normalize_tool_output_line, parse_numbered_line};
use super::metadata::{file_read_view, format_count, is_apply_patch_tool, tool_path};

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
                title: tool.name.clone(),
                inline_summary: non_empty_summary(tool),
            },
            lead: None,
        },
        ToolDisplayKind::Web => ToolRenderPresentation {
            heading: web_heading(tool),
            lead: None,
        },
        ToolDisplayKind::Codebase => ToolRenderPresentation {
            heading: codebase_heading(tool),
            lead: codebase_lead(tool),
        },
        ToolDisplayKind::FileOpen => ToolRenderPresentation {
            heading: ToolHeading {
                title: "Opened file".to_string(),
                inline_summary: None,
            },
            lead: read_lead(tool),
        },
        ToolDisplayKind::FileChange => ToolRenderPresentation {
            heading: ToolHeading {
                title: file_change_title(&tool.name).to_string(),
                inline_summary: None,
            },
            lead: file_change_lead(tool),
        },
        ToolDisplayKind::FileContentSearch => ToolRenderPresentation {
            heading: ToolHeading {
                title: file_content_search_title(tool),
                inline_summary: None,
            },
            lead: search_scope_lead(tool),
        },
        ToolDisplayKind::FilePathSearch => ToolRenderPresentation {
            heading: ToolHeading {
                title: file_path_search_title(tool),
                inline_summary: None,
            },
            lead: search_scope_lead(tool),
        },
        ToolDisplayKind::Todo => ToolRenderPresentation {
            heading: ToolHeading {
                title: tool.name.clone(),
                inline_summary: todo_inline_summary(tool).or_else(|| non_empty_summary(tool)),
            },
            lead: None,
        },
        ToolDisplayKind::Plan => ToolRenderPresentation {
            heading: ToolHeading {
                title: if tool.status == ToolStatus::Error {
                    tool.name.clone()
                } else {
                    "Submitted plan".to_string()
                },
                inline_summary: tool
                    .input
                    .plan_name
                    .clone()
                    .or_else(|| non_empty_summary(tool)),
            },
            lead: None,
        },
    }
}

fn codebase_heading(tool: &ToolCall) -> ToolHeading {
    ToolHeading {
        title: codebase_title(tool).to_string(),
        inline_summary: non_empty_summary(tool),
    }
}

fn codebase_title(tool: &ToolCall) -> &'static str {
    let name = tool.name.to_ascii_lowercase();
    match (name.as_str(), tool.status, tool_result_is_no_matches(tool)) {
        ("find_code", ToolStatus::Running, _) => "Searching code graph",
        ("find_code", _, true) => "No code graph matches",
        ("find_code", _, false) => "Searched code graph",
        ("search_text", ToolStatus::Running, _) => "Searching text",
        ("search_text", _, true) => "No text matches",
        ("search_text", _, false) => "Searched text",
        ("open_symbol", ToolStatus::Running, _) => "Opening symbol",
        ("open_symbol", _, _) => "Opened symbol",
        ("trace_symbol", ToolStatus::Running, _) => "Tracing symbol",
        ("trace_symbol", _, true) => "No trace results",
        ("trace_symbol", _, false) => "Traced symbol",
        _ => "Codebase tool",
    }
}

fn codebase_lead(tool: &ToolCall) -> Option<String> {
    (tool.status == ToolStatus::Error).then(|| tool.name.clone())
}

fn non_empty_summary(tool: &ToolCall) -> Option<String> {
    if tool.input.summary.is_empty() {
        None
    } else {
        Some(tool.input.summary.clone())
    }
}

fn file_change_title(name: &str) -> &'static str {
    match name.to_ascii_lowercase().as_str() {
        "write" => "Wrote file",
        "applypatch" | "apply_patch" => "Applied patch",
        _ => "Edited file",
    }
}

fn web_heading(tool: &ToolCall) -> ToolHeading {
    match tool.name.to_ascii_lowercase().as_str() {
        "webfetch" => ToolHeading {
            title: if tool.status == ToolStatus::Running {
                "Fetching URL".to_string()
            } else {
                "Fetched URL".to_string()
            },
            inline_summary: tool.input.url.clone().or_else(|| non_empty_summary(tool)),
        },
        "websearch" | "exasearch" => ToolHeading {
            title: web_search_title(tool),
            inline_summary: None,
        },
        _ => ToolHeading {
            title: tool.name.clone(),
            inline_summary: non_empty_summary(tool),
        },
    }
}

fn web_search_title(tool: &ToolCall) -> String {
    let verb = if tool.status == ToolStatus::Running {
        "Searching web for"
    } else {
        "Searched web for"
    };
    tool.input
        .query
        .as_deref()
        .map_or_else(|| verb.to_string(), |query| format!("{verb} \"{query}\""))
}

fn file_content_search_title(tool: &ToolCall) -> String {
    let summary = tool
        .input
        .pattern
        .clone()
        .or_else(|| tool.input.query.clone())
        .or_else(|| non_empty_summary(tool));
    let verb = if tool.status == ToolStatus::Running {
        "Searching"
    } else if tool_result_is_no_matches(tool) {
        "No matches for"
    } else {
        "Searched"
    };
    summary.as_deref().map_or_else(
        || format!("{verb} files"),
        |summary| format!("{verb} \"{summary}\""),
    )
}

fn file_path_search_title(tool: &ToolCall) -> String {
    let pattern = tool
        .input
        .pattern
        .clone()
        .or_else(|| non_empty_summary(tool));
    let title = if tool.status == ToolStatus::Running {
        "Matching files for"
    } else if tool_result_is_no_matches(tool) {
        "No files matched"
    } else {
        "Matched files for"
    };
    pattern.as_deref().map_or_else(
        || title.to_string(),
        |pattern| format!("{title} \"{pattern}\""),
    )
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
    if is_apply_patch_tool(&tool.name) && tool.input.patch.is_some() {
        return match tool.input.patch_paths.len() {
            0 => non_empty_summary(tool),
            1 => tool.input.patch_paths.first().cloned(),
            len => Some(format!("{len} files")),
        };
    }

    tool_path(tool).map(ToOwned::to_owned)
}

fn search_scope_lead(tool: &ToolCall) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(path) = tool.input.search_path.as_deref() {
        parts.push(format!("in {path}"));
    }
    if let Some(glob) = tool.input.glob.as_deref() {
        parts.push(glob.to_string());
    }

    (!parts.is_empty()).then(|| parts.join(" • "))
}

fn todo_inline_summary(tool: &ToolCall) -> Option<String> {
    let todos = tool.input.todos.as_deref()?;
    if let Some(todo) = first_todo_with_status(todos, TodoStatus::InProgress) {
        return Some(format!("→ {}", todo.content));
    }
    if let Some(todo) = first_todo_with_status(todos, TodoStatus::Pending) {
        return Some(format!("○ {}", todo.content));
    }
    if let Some(todo) = first_todo_with_status(todos, TodoStatus::Cancelled) {
        return Some(format!("⊘ {}", todo.content));
    }
    todos.last().map(|todo| format!("✓ {}", todo.content))
}

fn first_todo_with_status(todos: &[TodoItem], status: TodoStatus) -> Option<&TodoItem> {
    todos.iter().find(|todo| todo.status == status)
}

fn tool_result_is_no_matches(tool: &ToolCall) -> bool {
    tool.presentation.result_state == ToolResultState::NoMatches
}
