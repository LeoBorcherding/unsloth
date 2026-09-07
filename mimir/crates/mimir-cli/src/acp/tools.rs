use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::{Path, PathBuf},
};

use agent_client_protocol::schema::v1::{
    BlobResourceContents, ContentBlock as AcpContentBlock, Diff,
    EmbeddedResource as AcpEmbeddedResource, EmbeddedResourceResource, ImageContent,
    ResourceLink as AcpResourceLink, TextResourceContents, ToolCall, ToolCallContent,
    ToolCallLocation, ToolCallStatus, ToolCallUpdate, ToolCallUpdateFields, ToolKind,
};
use mimir_agent::FinishedTool;
use mimir_tools::{
    FileChangeFile, FileChangeLineKind, FileChangeStatus, MAX_FILE_CHANGE_CONTENT_BYTES,
    ToolDisplayKind, ToolOutputProfile, ToolPresentation,
};
use rmcp::model::{ContentBlock as McpContentBlock, ResourceContents as McpResourceContents};

const TRUNCATION_NOTICE: &str = "\n…[truncated]";

use crate::observability::{redact_text, redact_value};
const MAX_TEXT: usize = MAX_FILE_CHANGE_CONTENT_BYTES;
const MAX_TITLE: usize = 512;

const MAX_SHELL_PREVIEW_LINES: usize = 3;
const MAX_SHELL_PREVIEW_CHARS: usize = 120;

const MAX_LOCATIONS: usize = 128;
const MAX_LOCATION_BYTES: usize = MAX_TEXT / 4;

pub(crate) fn started_tool(
    cwd: &Path,
    name: &str,
    id: &str,
    input: &serde_json::Value,
    presentation: &ToolPresentation,
) -> ToolCall {
    ToolCall::new(id.to_string(), semantic_title(name, input, presentation))
        .kind(tool_kind(presentation.display_kind))
        .status(ToolCallStatus::InProgress)
        .content(vec![ToolCallContent::from("In progress")])
        .locations(input_locations(cwd, input))
        .raw_input(external_raw_value(input))
}

pub(crate) fn terminal_attachment(id: &str, terminal_id: &str) -> ToolCallUpdate {
    ToolCallUpdate::new(
        id.to_string(),
        ToolCallUpdateFields::new().content(vec![ToolCallContent::Terminal(
            agent_client_protocol::schema::v1::Terminal::new(terminal_id.to_string()),
        )]),
    )
}

pub(crate) fn interrupted_tool(id: &str, reason: &str) -> ToolCallUpdate {
    ToolCallUpdate::new(
        id.to_string(),
        ToolCallUpdateFields::new()
            .status(ToolCallStatus::Failed)
            .content(vec![ToolCallContent::from(bounded(
                &redact_text(reason),
                MAX_TEXT,
            ))]),
    )
}

pub(crate) fn subagent_update(
    cwd: &Path,
    id: &str,
    run: &mimir_types::SubagentRunPresentation,
    completion: Option<&mimir_types::PromptCommandSubagentCompletion>,
) -> ToolCallUpdate {
    let status = match run.status {
        mimir_types::SubagentRunStatus::Queued | mimir_types::SubagentRunStatus::Running => {
            ToolCallStatus::InProgress
        }
        mimir_types::SubagentRunStatus::Completed => ToolCallStatus::Completed,
        mimir_types::SubagentRunStatus::Failed
        | mimir_types::SubagentRunStatus::Deadline
        | mimir_types::SubagentRunStatus::Stopped
        | mimir_types::SubagentRunStatus::Interrupted => ToolCallStatus::Failed,
    };
    let mut fields = ToolCallUpdateFields::new()
        .title(subagent_title(run))
        .status(status);
    if let Some(completion) = completion {
        let mut result = redact_text(&completion.result_preview);
        if completion.result_truncated && !result.ends_with(TRUNCATION_NOTICE) {
            result.push_str(TRUNCATION_NOTICE);
        }
        if !result.is_empty() {
            fields = fields.content(vec![ToolCallContent::from(bounded(&result, MAX_TEXT))]);
        }
        fields = fields.locations(bounded_locations(
            completion
                .changed_files
                .iter()
                .map(|path| (absolute(cwd, path), None)),
        ));
        fields = fields.raw_output(external_raw_value(
            &serde_json::to_value(completion).unwrap_or(serde_json::Value::Null),
        ));
    } else {
        fields = fields.raw_output(external_raw_value(
            &serde_json::to_value(run).unwrap_or(serde_json::Value::Null),
        ));
    }
    ToolCallUpdate::new(id.to_string(), fields)
}

fn subagent_title(run: &mimir_types::SubagentRunPresentation) -> String {
    let role = display_role(&run.agent);
    bounded(
        &redact_text(&format!("{role}: {}", run.description.trim())),
        MAX_TITLE,
    )
}

fn display_role(role: &str) -> String {
    let role = role.trim();
    let mut chars = role.chars();
    let Some(first) = chars.next() else {
        return "Agent".to_string();
    };
    first.to_uppercase().chain(chars).collect()
}

pub(crate) fn finished_tool(cwd: &Path, tool: &FinishedTool) -> ToolCallUpdate {
    let mut remaining = MAX_TEXT;
    let (mut content, fully_structured_change) =
        file_diffs(cwd, &tool.output_profile, &mut remaining);
    if tool.name == crate::mcp::TOOL_NAME {
        content = mcp_result_content(&tool.details);
    }
    let has_rich_mcp_content = tool.name == crate::mcp::TOOL_NAME && !content.is_empty();
    let retain_result = !tool.result.is_empty()
        && remaining > 0
        && !has_rich_mcp_content
        && (!fully_structured_change || tool.is_error || has_diagnostic_text(&tool.result));
    if retain_result {
        let result = bounded(&redact_text(&tool.result), remaining);
        if !result.is_empty() {
            content.push(ToolCallContent::from(result));
        }
    }
    let title = if tool.name == mimir_tools::tool_names::SHELL {
        completed_shell_title(tool)
    } else if tool.presentation.display_kind == ToolDisplayKind::Generic
        && let Some(label) = tool.presentation.completion_label(tool.is_error)
    {
        let title = match tool
            .presentation
            .summary
            .as_deref()
            .filter(|text| !text.is_empty())
        {
            Some(summary) => format!("{label}: {summary}"),
            None => label.to_owned(),
        };
        bounded(&redact_text(&title), MAX_TITLE)
    } else {
        semantic_title(&tool.name, &tool.input, &tool.presentation)
    };
    let mut fields = ToolCallUpdateFields::new()
        .title(title)
        .status(if tool.is_error {
            ToolCallStatus::Failed
        } else {
            ToolCallStatus::Completed
        })
        .content(content)
        .locations(combined_locations(cwd, &tool.input, &tool.output_profile));
    if tool.name == mimir_tools::tool_names::SHELL {
        fields = fields.raw_output(external_raw_value(&tool.details));
    } else if tool.name == crate::mcp::TOOL_NAME {
        fields = fields.raw_output(external_raw_value(&crate::mcp::diagnostic_details(
            &tool.details,
        )));
    }
    ToolCallUpdate::new(tool.id.clone(), fields)
}

fn mcp_result_content(details: &serde_json::Value) -> Vec<ToolCallContent> {
    crate::mcp::display_content_from_details(details)
        .into_iter()
        .filter_map(mcp_content_block)
        .collect()
}

fn mcp_content_block(block: McpContentBlock) -> Option<ToolCallContent> {
    let block = match block {
        McpContentBlock::Text(content) => {
            AcpContentBlock::Text(agent_client_protocol::schema::v1::TextContent::new(
                bounded(&redact_text(&content.text), MAX_TEXT),
            ))
        }
        McpContentBlock::Image(image) => {
            AcpContentBlock::Image(ImageContent::new(image.data, image.mime_type))
        }
        McpContentBlock::Resource(resource) => {
            let resource = match resource.resource {
                McpResourceContents::TextResourceContents {
                    uri,
                    mime_type,
                    text,
                    ..
                } => EmbeddedResourceResource::TextResourceContents(
                    TextResourceContents::new(
                        bounded(&redact_text(&text), MAX_TEXT),
                        redact_text(&uri),
                    )
                    .mime_type(mime_type.map(|value| redact_text(&value))),
                ),
                McpResourceContents::BlobResourceContents {
                    uri,
                    mime_type,
                    blob,
                    ..
                } => EmbeddedResourceResource::BlobResourceContents(
                    BlobResourceContents::new(blob, redact_text(&uri))
                        .mime_type(mime_type.map(|value| redact_text(&value))),
                ),
                _ => return None,
            };
            AcpContentBlock::Resource(AcpEmbeddedResource::new(resource))
        }
        McpContentBlock::ResourceLink(resource) => {
            let mut link =
                AcpResourceLink::new(redact_text(&resource.name), redact_text(&resource.uri))
                    .title(resource.title.map(|value| redact_text(&value)))
                    .description(
                        resource
                            .description
                            .map(|value| bounded(&redact_text(&value), MAX_TEXT)),
                    )
                    .mime_type(resource.mime_type.map(|value| redact_text(&value)));
            link.size = resource.size.and_then(|size| i64::try_from(size).ok());
            AcpContentBlock::ResourceLink(link)
        }
        McpContentBlock::Audio(_) | _ => return None,
    };
    Some(ToolCallContent::from(block))
}

pub(crate) fn semantic_title(
    name: &str,
    input: &serde_json::Value,
    presentation: &ToolPresentation,
) -> String {
    let value = semantic_title_unbounded(name, input, presentation);
    bounded(&redact_text(&value), MAX_TITLE)
}

fn semantic_title_unbounded(
    name: &str,
    input: &serde_json::Value,
    presentation: &ToolPresentation,
) -> String {
    use mimir_tools::tool_names;

    if presentation.display_kind == ToolDisplayKind::Agent
        && let Some(run) = presentation.subagent.as_ref()
    {
        return subagent_title(run);
    }

    let string = |key: &str| input.get(key).and_then(serde_json::Value::as_str);
    let paths = input_paths(input);
    match name {
        tool_names::SHELL => string("command").map_or_else(
            || "Run command".to_string(),
            |command| shell_lifecycle_title("Run", command),
        ),
        tool_names::READ_FILE => path_title("Read", &paths, "files"),
        tool_names::GREP => string("pattern").map_or_else(
            || "Search file contents".to_string(),
            |pattern| format!("Search contents: {pattern}"),
        ),
        tool_names::GLOB => string("pattern").map_or_else(
            || "Find files".to_string(),
            |pattern| format!("Find files: {pattern}"),
        ),
        tool_names::EDIT_FILE => path_title("Edit", &paths, "files"),
        tool_names::WRITE_FILE => path_title("Write", &paths, "files"),
        tool_names::WEB_SEARCH => string("query").map_or_else(
            || "Search web".to_string(),
            |query| format!("Search web: {query}"),
        ),
        tool_names::WEB_FETCH => string("url").map_or_else(
            || "Fetch URL".to_string(),
            |url| format!("Fetch URL: {url}"),
        ),
        "agent" => {
            let agent = input
                .pointer("/operation/agent")
                .and_then(serde_json::Value::as_str)
                .or_else(|| presentation.subagent.as_ref().map(|run| run.agent.as_str()))
                .unwrap_or("agent");
            let description = string("description")
                .or_else(|| {
                    presentation
                        .subagent
                        .as_ref()
                        .map(|run| run.description.as_str())
                })
                .or(presentation.summary.as_deref());
            let agent = display_role(agent);
            description.map_or_else(
                || format!("Delegate to {agent}"),
                |description| format!("{agent}: {description}"),
            )
        }
        _ if presentation.display_kind == ToolDisplayKind::Mcp || name == "mcp" => {
            match (string("server"), string("tool"), string("action")) {
                (Some(server), Some(tool), _) => format!("MCP {server}.{tool}"),
                (Some(server), None, Some(action)) => format!("MCP {server}: {action}"),
                (None, None, Some(action)) => format!("MCP {action}"),
                _ => presentation.summary.clone().map_or_else(
                    || "Call MCP tool".to_string(),
                    |summary| format!("MCP {summary}"),
                ),
            }
        }
        _ => presentation.summary.clone().unwrap_or_else(|| {
            format!(
                "{}: {name}",
                presentation.display_kind.active_summary(input)
            )
        }),
    }
}

fn completed_shell_title(tool: &FinishedTool) -> String {
    let metadata = mimir_tools::ShellExecutionMetadata::from_details(&tool.details);
    let command = tool
        .input
        .get("command")
        .and_then(serde_json::Value::as_str)
        .filter(|command| !command.is_empty())
        .or_else(|| metadata.as_ref().map(|metadata| metadata.command.as_str()))
        .unwrap_or_default();
    let metadata = mimir_tools::ShellExecutionMetadata::from_details(&tool.details);
    let termination_reason = tool
        .details
        .get("terminationReason")
        .and_then(serde_json::Value::as_str);
    let label = match metadata.as_ref() {
        Some(metadata) if metadata.timed_out || termination_reason == Some("timeout") => {
            "Timed out".to_string()
        }
        Some(metadata) if metadata.status == Some(mimir_tools::RetainedTerminalStatus::Running) => {
            "Still running".to_string()
        }
        Some(_) if termination_reason == Some("cancelled") => "Cancelled".to_string(),
        Some(metadata) if let Some(exit_code) = metadata.exit_code => {
            if exit_code == 0 {
                "Exited 0".to_string()
            } else {
                format!("Failed (exit {exit_code})")
            }
        }
        Some(metadata)
            if metadata.status == Some(mimir_tools::RetainedTerminalStatus::Terminated) =>
        {
            "Terminated".to_string()
        }
        Some(metadata) if metadata.status == Some(mimir_tools::RetainedTerminalStatus::Failed) => {
            "Failed (signal)".to_string()
        }
        Some(metadata)
            if metadata.status == Some(mimir_tools::RetainedTerminalStatus::Completed) =>
        {
            "Completed".to_string()
        }
        _ if tool.is_error => tool
            .presentation
            .completion_label(true)
            .unwrap_or("Command failed")
            .to_string(),
        _ => "Command completed".to_string(),
    };
    bounded(
        &redact_text(&shell_lifecycle_title(&label, command)),
        MAX_TITLE,
    )
}

fn shell_lifecycle_title(label: &str, command: &str) -> String {
    let preview = shell_command_preview(command);
    if preview.is_empty() {
        label.to_string()
    } else {
        format!("{label}: {preview}")
    }
}

fn shell_command_preview(command: &str) -> String {
    let normalized = command.replace("\r\n", "\n").replace('\r', "\n");
    let lines = normalized.split('\n').collect::<Vec<_>>();
    let mut preview = lines
        .iter()
        .take(MAX_SHELL_PREVIEW_LINES)
        .map(|line| bounded_chars(line, MAX_SHELL_PREVIEW_CHARS))
        .collect::<Vec<_>>();
    if lines.len() > MAX_SHELL_PREVIEW_LINES {
        preview.push(format!(
            "… +{} lines",
            lines.len() - MAX_SHELL_PREVIEW_LINES
        ));
    }
    preview.join("\n")
}

fn bounded_chars(value: &str, max_chars: usize) -> String {
    let mut chars = value.chars();
    let prefix = chars.by_ref().take(max_chars).collect::<String>();
    if chars.next().is_none() {
        return prefix;
    }
    if max_chars == 0 {
        return String::new();
    }
    prefix
        .chars()
        .take(max_chars - 1)
        .chain(std::iter::once('…'))
        .collect()
}

fn path_title(action: &str, paths: &[&str], plural: &str) -> String {
    match paths {
        [] => format!("{action} {plural}"),
        [path] => format!("{action}: {path}"),
        _ => format!("{action} {} {plural}", paths.len()),
    }
}

pub(crate) fn inferred_presentation(name: &str) -> ToolPresentation {
    use mimir_tools::tool_names;
    let kind = match name {
        tool_names::SHELL => ToolDisplayKind::Shell,
        tool_names::READ_FILE => ToolDisplayKind::FileRead,
        tool_names::WRITE_FILE | tool_names::EDIT_FILE => ToolDisplayKind::FileChange,
        tool_names::GREP => ToolDisplayKind::FileContentSearch,
        tool_names::GLOB => ToolDisplayKind::FilePathSearch,
        tool_names::WEB_FETCH | tool_names::WEB_SEARCH => ToolDisplayKind::Web,
        "agent" | "get_subagent_result" | "send_subagent_message" => ToolDisplayKind::Agent,
        "mcp" => ToolDisplayKind::Mcp,
        _ => ToolDisplayKind::Generic,
    };
    ToolPresentation::new(kind)
}

fn tool_kind(kind: ToolDisplayKind) -> ToolKind {
    match kind {
        ToolDisplayKind::FileRead | ToolDisplayKind::ImageView => ToolKind::Read,
        ToolDisplayKind::FileChange => ToolKind::Edit,
        ToolDisplayKind::FileContentSearch | ToolDisplayKind::FilePathSearch => ToolKind::Search,
        ToolDisplayKind::Shell => ToolKind::Execute,
        ToolDisplayKind::Web => ToolKind::Fetch,
        ToolDisplayKind::Status | ToolDisplayKind::Plan | ToolDisplayKind::Answer => {
            ToolKind::Think
        }
        ToolDisplayKind::Generic
        | ToolDisplayKind::UserRequest
        | ToolDisplayKind::Agent
        | ToolDisplayKind::Mcp => ToolKind::Other,
    }
}

fn input_locations(cwd: &Path, input: &serde_json::Value) -> Vec<ToolCallLocation> {
    let line = input.get("start_line").and_then(serde_json::Value::as_u64);
    bounded_locations(
        input_paths(input)
            .into_iter()
            .map(|path| (absolute(cwd, path), line)),
    )
}

fn input_paths(input: &serde_json::Value) -> Vec<&str> {
    let mut paths = Vec::new();
    for key in ["path", "file_path"] {
        if let Some(path) = input.get(key).and_then(serde_json::Value::as_str) {
            paths.push(path);
        }
    }
    if let Some(values) = input.get("paths").and_then(serde_json::Value::as_array) {
        paths.extend(values.iter().filter_map(serde_json::Value::as_str));
    }
    if let Some(files) = input.get("files").and_then(serde_json::Value::as_array) {
        paths.extend(
            files
                .iter()
                .filter_map(|file| file.get("path").and_then(serde_json::Value::as_str)),
        );
    }
    paths
}

fn output_locations(cwd: &Path, profile: &ToolOutputProfile) -> Vec<ToolCallLocation> {
    let locations = match profile {
        ToolOutputProfile::FileChange(profile) => profile
            .files
            .iter()
            .map(|file| (absolute(cwd, &file.path), None))
            .collect(),
        ToolOutputProfile::FileRead(profile) => profile
            .files
            .iter()
            .map(|file| (absolute(cwd, &file.path), file.start_line))
            .collect(),
        ToolOutputProfile::Retrieval(profile) => profile
            .anchors
            .iter()
            .filter_map(|anchor| {
                anchor
                    .read_path
                    .as_deref()
                    .map(|path| (absolute(cwd, path), anchor.start_line))
            })
            .collect(),
        ToolOutputProfile::Generic => Vec::new(),
    };
    bounded_locations(locations)
}

fn combined_locations(
    cwd: &Path,
    input: &serde_json::Value,
    profile: &ToolOutputProfile,
) -> Vec<ToolCallLocation> {
    let locations = input_locations(cwd, input)
        .into_iter()
        .chain(output_locations(cwd, profile))
        .map(|location| {
            (
                location.path,
                location.line.map(|line| u64::from(line).saturating_add(1)),
            )
        });
    bounded_locations(locations)
}

fn bounded_locations(
    locations: impl IntoIterator<Item = (PathBuf, Option<u64>)>,
) -> Vec<ToolCallLocation> {
    let mut by_path = BTreeMap::<PathBuf, Option<u64>>::new();
    for (path, line) in locations {
        by_path
            .entry(path)
            .and_modify(|saved| {
                if saved.is_none() {
                    *saved = line;
                }
            })
            .or_insert(line);
    }
    let locations = by_path.into_iter();
    let mut bytes: usize = 0;
    locations
        .into_iter()
        .take(MAX_LOCATIONS)
        .take_while(|(path, _)| {
            bytes = bytes.saturating_add(path.to_string_lossy().len());
            bytes <= MAX_LOCATION_BYTES
        })
        .map(|(path, line)| {
            ToolCallLocation::new(path)
                .line(line.and_then(|line| u32::try_from(line.saturating_sub(1)).ok()))
        })
        .collect()
}

#[expect(
    clippy::similar_names,
    reason = "these names distinguish established domain concepts whose spelling is naturally similar"
)]
fn file_diffs(
    cwd: &Path,
    profile: &ToolOutputProfile,
    remaining: &mut usize,
) -> (Vec<ToolCallContent>, bool) {
    let ToolOutputProfile::FileChange(profile) = profile else {
        return (Vec::new(), false);
    };
    let mut content = Vec::new();
    let mut fully_structured = !profile.files.is_empty();
    for file in &profile.files {
        if *remaining == 0 {
            fully_structured = false;
            break;
        }
        let path = absolute(cwd, &file.path);
        if let Some((old, new)) = complete_file_diff(file) {
            let bytes = path
                .to_string_lossy()
                .len()
                .saturating_add(old.as_ref().map_or(0, String::len))
                .saturating_add(new.len());
            if bytes <= *remaining {
                *remaining -= bytes;
                content.push(ToolCallContent::Diff(Diff::new(path, new).old_text(old)));
                continue;
            }
        }
        fully_structured = false;
        let patch = bounded(&redact_text(&render_patch_hunks(cwd, file)), *remaining);
        *remaining = remaining.saturating_sub(patch.len());
        if !patch.is_empty() {
            content.push(ToolCallContent::from(patch));
        }
    }
    (content, fully_structured)
}

fn has_diagnostic_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    ["warning", "error", "failed", "partial", "note:"]
        .iter()
        .any(|marker| lower.contains(marker))
}

fn complete_file_diff(file: &FileChangeFile) -> Option<(Option<String>, String)> {
    let contents = file.complete.as_ref()?;
    let valid = match file.status {
        FileChangeStatus::Created => contents.old_text.is_none(),
        FileChangeStatus::Updated => contents.old_text.is_some(),
        FileChangeStatus::Deleted => contents.old_text.is_some() && contents.new_text.is_empty(),
    };
    valid.then(|| {
        (
            contents.old_text.as_deref().map(redact_text),
            redact_text(&contents.new_text),
        )
    })
}

fn render_patch_hunks(cwd: &Path, file: &FileChangeFile) -> String {
    let status = match file.status {
        FileChangeStatus::Created => "created",
        FileChangeStatus::Updated => "updated",
        FileChangeStatus::Deleted => "deleted",
    };
    let mut patch = format!(
        "Reported patch hunks for {} ({status}, +{} -{}):\n",
        absolute(cwd, &file.path).display(),
        file.additions,
        file.deletions
    );
    if file.hunks.is_empty() {
        patch.push_str("(no patch lines reported)\n");
    }
    for (index, hunk) in file.hunks.iter().enumerate() {
        let old_start = hunk.lines.iter().find_map(|line| line.old_line);
        let new_start = hunk.lines.iter().find_map(|line| line.new_line);
        let _ = writeln!(
            patch,
            "@@ hunk {} (old line {}, new line {}) @@",
            index + 1,
            old_start.map_or_else(|| "-".to_string(), |line| line.to_string()),
            new_start.map_or_else(|| "-".to_string(), |line| line.to_string())
        );
        for line in &hunk.lines {
            let prefix = match line.kind {
                FileChangeLineKind::Context => ' ',
                FileChangeLineKind::Removed => '-',
                FileChangeLineKind::Added => '+',
            };
            let _ = write!(
                patch,
                "{prefix} old:{} new:{} | {}",
                line.old_line
                    .map_or_else(|| "-".to_string(), |line| line.to_string()),
                line.new_line
                    .map_or_else(|| "-".to_string(), |line| line.to_string()),
                line.content
            );
            if !line.content.ends_with('\n') {
                patch.push('\n');
            }
        }
    }
    patch
}

fn absolute(cwd: &Path, path: &str) -> PathBuf {
    let path = Path::new(path);
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    absolute
        .components()
        .fold(PathBuf::new(), |mut redacted, component| {
            redacted.push(redact_text(&component.as_os_str().to_string_lossy()));
            redacted
        })
}

fn bounded(value: &str, max: usize) -> String {
    if value.len() <= max {
        return value.to_string();
    }
    if max == 0 {
        return String::new();
    }
    if max <= TRUNCATION_NOTICE.len() {
        let mut end = max;
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        return value[..end].to_string();
    }
    let mut end = max - TRUNCATION_NOTICE.len();
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{}", &value[..end], TRUNCATION_NOTICE)
}

pub(crate) fn external_raw_value(input: &serde_json::Value) -> serde_json::Value {
    let redacted = redact_value(input);
    let rendered = serde_json::to_string(&redacted).unwrap_or_else(|_| "null".to_string());
    if rendered.len() <= MAX_TEXT {
        return redacted;
    }

    let mut preview_limit = MAX_TEXT;
    loop {
        let candidate = serde_json::json!({
            "_mimir_truncated": true,
            "preview": bounded(&rendered, preview_limit),
        });
        let candidate_len =
            serde_json::to_string(&candidate).map_or(usize::MAX, |value| value.len());
        if candidate_len <= MAX_TEXT {
            return candidate;
        }
        preview_limit = preview_limit.saturating_sub(candidate_len.saturating_sub(MAX_TEXT).max(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::schema::v1::ContentBlock;
    use mimir_tools::{FileChangeFile, FileChangeProfile};

    fn finished_file_change(file: FileChangeFile) -> FinishedTool {
        FinishedTool {
            name: "edit_file".into(),
            id: "call".into(),
            input: serde_json::json!({}),
            result: "done".into(),
            model_result: "done".into(),
            is_error: false,
            details: serde_json::Value::Null,
            output_profile: ToolOutputProfile::FileChange(FileChangeProfile::single(file)),
            presentation: ToolPresentation::new(ToolDisplayKind::FileChange),
            duration: std::time::Duration::ZERO,
        }
    }

    fn text_content(content: &ToolCallContent) -> Option<&str> {
        let ToolCallContent::Content(content) = content else {
            return None;
        };
        let ContentBlock::Text(text) = &content.content else {
            return None;
        };
        Some(&text.text)
    }

    #[test]
    fn capability_guest_completion_labels_reach_acp_without_native_tool_aliases() {
        let mut tool = FinishedTool {
            name: "diagnostics".into(),
            id: "call".into(),
            input: serde_json::json!({}),
            result: "No diagnostics".into(),
            model_result: "No diagnostics".into(),
            is_error: false,
            details: serde_json::Value::Null,
            output_profile: ToolOutputProfile::Generic,
            presentation: ToolPresentation::new(ToolDisplayKind::Generic)
                .with_labels(
                    mimir_tools::ToolDisplayLabels::new()
                        .success("Diagnosed")
                        .error("Diagnosis failed"),
                )
                .with_summary("src/main.rs"),
            duration: std::time::Duration::ZERO,
        };
        assert_eq!(
            finished_tool(Path::new("/repo"), &tool)
                .fields
                .title
                .as_deref(),
            Some("Diagnosed: src/main.rs")
        );
        tool.is_error = true;
        assert_eq!(
            finished_tool(Path::new("/repo"), &tool)
                .fields
                .title
                .as_deref(),
            Some("Diagnosis failed: src/main.rs")
        );
        tool.name = "shell".into();
        tool.input = serde_json::json!({"command":"printf denied"});
        tool.presentation = ToolPresentation::new(ToolDisplayKind::Shell)
            .with_labels(mimir_tools::ToolDisplayLabels::new().error("Blocked"));
        assert_eq!(completed_shell_title(&tool), "Blocked: printf denied");
    }

    fn finished_shell(
        command: &str,
        status: mimir_tools::RetainedTerminalStatus,
        exit_code: Option<i32>,
        timed_out: bool,
        termination_reason: &str,
    ) -> FinishedTool {
        let execution = mimir_tools::ShellExecutionMetadata {
            command: command.to_string(),
            exit_code,
            timed_out,
            requested_timeout_seconds: Some(120),
            cwd: Some("/repo".to_string()),
            new_cwd: None,
            duration_ms: Some(1),
            session_id: None,
            status: Some(status),
            wait_outcome: Some(mimir_tools::ShellWaitOutcome::ProcessExited),
            requested_yield_time_ms: Some(10_000),
            effective_yield_time_ms: Some(10_000),
        };
        let mut details = serde_json::json!({"terminationReason": termination_reason});
        execution.write_to_details(&mut details);
        FinishedTool {
            name: mimir_tools::tool_names::SHELL.into(),
            id: "shell-call".into(),
            input: serde_json::json!({"command": command}),
            result: "output".into(),
            model_result: "output".into(),
            is_error: status == mimir_tools::RetainedTerminalStatus::Failed,
            details,
            output_profile: ToolOutputProfile::Generic,
            presentation: ToolPresentation::new(ToolDisplayKind::Shell),
            duration: std::time::Duration::ZERO,
        }
    }

    #[test]
    fn complete_created_file_has_absolute_structured_diff() {
        let cwd = Path::new("/repo");
        let file = FileChangeFile::from_text_diff(
            "src/lib.rs",
            FileChangeStatus::Created,
            "",
            "new\n",
            None,
            1,
        );
        let mut tool = finished_file_change(file);
        let update = finished_tool(cwd, &tool);
        assert_eq!(update.fields.status, Some(ToolCallStatus::Completed));
        assert!(matches!(
            update.fields.content.as_ref().unwrap()[0],
            ToolCallContent::Diff(ref diff)
                if diff.path == Path::new("/repo/src/lib.rs")
                    && diff.old_text.is_none()
                    && diff.new_text == "new\n"
        ));

        tool.is_error = true;
        assert_eq!(
            finished_tool(cwd, &tool).fields.status,
            Some(ToolCallStatus::Failed)
        );
    }

    #[test]
    fn complete_updated_file_has_absolute_structured_diff() {
        let file = FileChangeFile::from_text_diff(
            "src/lib.rs",
            FileChangeStatus::Updated,
            "old\n",
            "new\n",
            Some(1),
            1,
        );

        let update = finished_tool(Path::new("/repo"), &finished_file_change(file));
        assert!(matches!(
            update.fields.content.as_ref().unwrap()[0],
            ToolCallContent::Diff(ref diff)
                if diff.path == Path::new("/repo/src/lib.rs")
                    && diff.old_text.as_deref() == Some("old\n")
                    && diff.new_text == "new\n"
        ));
    }

    #[test]
    fn sparse_multi_hunk_change_uses_truthful_text_patch_instead_of_diff() {
        let old = "top\nold-a\ngap-1\ngap-2\ngap-3\ngap-4\nold-b\nbottom\n";
        let new = "top\nnew-a\ngap-1\ngap-2\ngap-3\ngap-4\nnew-b\nbottom\n";
        let mut file = FileChangeFile::from_text_diff(
            "src/lib.rs",
            FileChangeStatus::Updated,
            old,
            new,
            Some(2),
            1,
        );
        file.complete = None;
        assert_eq!(file.hunks.len(), 2, "fixture must produce sparse hunks");

        let update = finished_tool(Path::new("/repo"), &finished_file_change(file));
        let content = update.fields.content.as_ref().unwrap();
        assert!(
            content
                .iter()
                .all(|item| !matches!(item, ToolCallContent::Diff(_)))
        );
        let patch = content
            .iter()
            .filter_map(text_content)
            .find(|text| text.contains("Reported patch hunks"))
            .expect("sparse changes should retain a textual patch");
        assert!(patch.contains("/repo/src/lib.rs"));
        assert!(patch.contains("old-a"));
        assert!(patch.contains("new-b"));
        assert!(patch.contains("hunk 2"));
    }
    #[test]
    fn complete_deleted_file_has_absolute_structured_diff() {
        let file = FileChangeFile::from_text_diff(
            "/repo/old.txt",
            FileChangeStatus::Deleted,
            "old\n",
            "",
            None,
            1,
        );

        let update = finished_tool(Path::new("/elsewhere"), &finished_file_change(file));
        assert!(matches!(
            update.fields.content.as_ref().unwrap()[0],
            ToolCallContent::Diff(ref diff)
                if diff.path == Path::new("/repo/old.txt")
                    && diff.old_text.as_deref() == Some("old\n")
                    && diff.new_text.is_empty()
        ));
    }

    #[test]
    fn oversized_whole_file_change_uses_bounded_text_patch_instead_of_diff() {
        let new = "x".repeat(MAX_TEXT + 1);
        let file = FileChangeFile::from_text_diff(
            "large.txt",
            FileChangeStatus::Created,
            "",
            &new,
            None,
            1,
        );

        let update = finished_tool(Path::new("/repo"), &finished_file_change(file));
        let content = update.fields.content.as_ref().unwrap();
        assert!(
            content
                .iter()
                .all(|item| !matches!(item, ToolCallContent::Diff(_)))
        );
        let patch = content
            .iter()
            .filter_map(text_content)
            .find(|text| text.contains("Reported patch hunks"))
            .expect("oversized changes should retain a textual patch");
        assert!(patch.ends_with("…[truncated]"));
        assert!(patch.len() <= MAX_TEXT);
    }
    #[test]
    fn shell_titles_use_bounded_source_line_previews_without_changing_raw_input() {
        let command = format!(
            "first\r\n\r\n{}suffix\nfourth\nfifth",
            "界".repeat(MAX_SHELL_PREVIEW_CHARS)
        );
        let started = started_tool(
            Path::new("/repo"),
            mimir_tools::tool_names::SHELL,
            "shell-call",
            &serde_json::json!({"command": command}),
            &ToolPresentation::new(ToolDisplayKind::Shell),
        );
        let expected_third = format!("{}…", "界".repeat(MAX_SHELL_PREVIEW_CHARS - 1));
        assert_eq!(
            started.title,
            format!("Run: first\n\n{expected_third}\n… +2 lines")
        );
        assert_eq!(
            started.raw_input.as_ref().unwrap()["command"],
            serde_json::Value::String(command.clone())
        );
        assert_eq!(started.title.chars().filter(|ch| *ch == '界').count(), 119);

        let huge = "界".repeat(1_000);
        let title = semantic_title(
            mimir_tools::tool_names::SHELL,
            &serde_json::json!({"command": huge}),
            &ToolPresentation::new(ToolDisplayKind::Shell),
        );
        assert_eq!(title.chars().count(), "Run: ".chars().count() + 120);
        assert!(title.ends_with('…'));
    }

    #[test]
    fn shell_completion_titles_report_terminal_outcomes() {
        let cases = [
            (
                finished_shell(
                    "echo ok",
                    mimir_tools::RetainedTerminalStatus::Completed,
                    Some(0),
                    false,
                    "completed",
                ),
                "Exited 0: echo ok",
            ),
            (
                finished_shell(
                    "exit 7",
                    mimir_tools::RetainedTerminalStatus::Failed,
                    Some(7),
                    false,
                    "failed",
                ),
                "Failed (exit 7): exit 7",
            ),
            (
                finished_shell(
                    "sleep 30",
                    mimir_tools::RetainedTerminalStatus::Terminated,
                    None,
                    true,
                    "timeout",
                ),
                "Timed out: sleep 30",
            ),
            (
                finished_shell(
                    "sleep 30",
                    mimir_tools::RetainedTerminalStatus::Terminated,
                    None,
                    false,
                    "cancelled",
                ),
                "Cancelled: sleep 30",
            ),
            (
                finished_shell(
                    "sleep 30",
                    mimir_tools::RetainedTerminalStatus::Running,
                    None,
                    false,
                    "running",
                ),
                "Still running: sleep 30",
            ),
            (
                finished_shell(
                    "kill -9 $$",
                    mimir_tools::RetainedTerminalStatus::Failed,
                    None,
                    false,
                    "failed",
                ),
                "Failed (signal): kill -9 $$",
            ),
        ];
        for (tool, expected) in cases {
            let update = finished_tool(Path::new("/repo"), &tool);
            assert_eq!(update.fields.title.as_deref(), Some(expected));
            assert_eq!(
                update.fields.status,
                Some(if tool.is_error {
                    ToolCallStatus::Failed
                } else {
                    ToolCallStatus::Completed
                })
            );
            assert_eq!(
                update
                    .fields
                    .content
                    .as_ref()
                    .and_then(|content| content.first())
                    .and_then(text_content),
                Some("output")
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
    )]
    fn semantic_titles_and_locations_are_stable_across_lifecycle() {
        let cases = [
            (
                "shell",
                serde_json::json!({"command": "cargo test"}),
                "Run: cargo test",
            ),
            (
                "read_file",
                serde_json::json!({"paths": ["src/lib.rs"]}),
                "Read: src/lib.rs",
            ),
            (
                "search_contents_by_grep",
                serde_json::json!({"pattern": "needle"}),
                "Search contents: needle",
            ),
            (
                "search_paths_by_glob",
                serde_json::json!({"pattern": "**/*.rs"}),
                "Find files: **/*.rs",
            ),
            (
                "fetch_url",
                serde_json::json!({"url": "https://example.com"}),
                "Fetch URL: https://example.com",
            ),
            (
                "web_search",
                serde_json::json!({"query": "rust ACP"}),
                "Search web: rust ACP",
            ),
            (
                "mcp",
                serde_json::json!({"server": "docs", "tool": "lookup"}),
                "MCP docs.lookup",
            ),
            (
                "mcp",
                serde_json::json!({"server": "docs", "action": "list_tools"}),
                "MCP docs: list_tools",
            ),
            (
                "agent",
                serde_json::json!({"operation": {"kind": "launch", "agent": "explore"}, "description": "Trace callers"}),
                "Explore: Trace callers",
            ),
        ];
        for (name, input, expected) in cases {
            let presentation = inferred_presentation(name);
            let started = started_tool(Path::new("/repo"), name, "call", &input, &presentation);
            assert_eq!(started.title, expected);

            assert_eq!(
                started.content.first().and_then(text_content),
                Some("In progress")
            );
            assert_ne!(started.title, "In progress");
            let tool = FinishedTool {
                name: name.into(),
                id: "call".into(),
                input,
                result: "done".into(),
                model_result: "done".into(),
                is_error: false,
                details: serde_json::Value::Null,
                output_profile: ToolOutputProfile::Generic,
                presentation,
                duration: std::time::Duration::ZERO,
            };
            let completed_title = if name == mimir_tools::tool_names::SHELL {
                "Command completed: cargo test"
            } else {
                expected
            };
            assert_eq!(
                finished_tool(Path::new("/repo"), &tool)
                    .fields
                    .title
                    .as_deref(),
                Some(completed_title)
            );
        }

        let edit = started_tool(
            Path::new("/repo"),
            "edit_file",
            "edit",
            &serde_json::json!({"files": [{"path": "src/lib.rs", "edits": []}, {"path": "src/lib.rs", "edits": []}, {"path": "src/main.rs", "edits": []}]}),
            &inferred_presentation("edit_file"),
        );
        assert_eq!(edit.title, "Edit 3 files");
        assert_eq!(edit.locations.len(), 2);
        assert!(
            edit.locations
                .iter()
                .all(|location| location.path.is_absolute())
        );

        let read = started_tool(
            Path::new("/repo"),
            "read_file",
            "read",
            &serde_json::json!({"paths": ["src/lib.rs"], "start_line": 10}),
            &inferred_presentation("read_file"),
        );
        assert_eq!(read.locations[0].line, Some(9));

        let secret = started_tool(
            Path::new("/repo"),
            "read_file",
            "secret-read",
            &serde_json::json!({"paths": ["token=sk-private/file.rs"]}),
            &inferred_presentation("read_file"),
        );
        assert!(secret.locations[0].path.is_absolute());
        assert_eq!(
            secret.locations[0].path,
            Path::new("/repo/[redacted]/file.rs")
        );
        assert!(!secret.title.contains("sk-private"));
    }

    #[test]
    fn live_payloads_redact_and_bound_aggregate_content() {
        let input = serde_json::json!({
            "path": "src/lib.rs",
            "api_key": "input-secret",
            "provider_data": {"opaque": "provider-secret"},
            "nested": {"value": "Bearer token-secret"},
            "padding": "x".repeat(MAX_TEXT),
        });
        let started = started_tool(
            Path::new("/repo"),
            "read_file",
            "call",
            &input,
            &ToolPresentation::new(ToolDisplayKind::FileRead),
        );
        let raw = started
            .raw_input
            .expect("live starts should retain inspectable input");
        let serialized = serde_json::to_string(&raw).expect("raw input should serialize");
        assert!(serialized.len() <= MAX_TEXT);
        assert!(!serialized.contains("input-secret"));
        assert!(!serialized.contains("provider-secret"));
        assert!(!serialized.contains("token-secret"));
        assert!(serialized.contains("[redacted]") || serialized.contains("redacted"));

        let mut tool = finished_file_change(FileChangeFile::from_text_diff(
            "src/lib.rs",
            FileChangeStatus::Created,
            "",
            &"x".repeat(MAX_TEXT + 1),
            None,
            1,
        ));
        tool.result = serde_json::json!({"password": "output-secret"}).to_string();
        let update = finished_tool(Path::new("/repo"), &tool);
        let content = update.fields.content.as_ref().expect("finished content");
        let aggregate = content
            .iter()
            .map(|item| match item {
                ToolCallContent::Diff(diff) => {
                    diff.path.to_string_lossy().len()
                        + diff.old_text.as_ref().map_or(0, String::len)
                        + diff.new_text.len()
                }
                item => text_content(item).map_or(0, str::len),
            })
            .sum::<usize>();
        assert!(aggregate <= MAX_TEXT);
        let serialized = serde_json::to_string(content).expect("content should serialize");
        assert!(!serialized.contains("output-secret"));
        let many_paths = (0..(MAX_LOCATIONS + 20))
            .map(|index| format!("src/{index:04}-{}.rs", "x".repeat(200)))
            .collect::<Vec<_>>();
        let started = started_tool(
            Path::new("/repo"),
            "read_file",
            "many-locations",
            &serde_json::json!({"paths": many_paths}),
            &ToolPresentation::new(ToolDisplayKind::FileRead),
        );
        let locations = started.locations;
        assert!(locations.len() <= MAX_LOCATIONS);
        assert!(
            locations
                .iter()
                .map(|location| location.path.to_string_lossy().len())
                .sum::<usize>()
                <= MAX_LOCATION_BYTES
        );

        tool.output_profile = ToolOutputProfile::Generic;
        let update = finished_tool(Path::new("/repo"), &tool);
        let content = update.fields.content.as_ref().expect("redacted result");
        assert_eq!(
            content.first().and_then(text_content),
            Some("{\"password\":\"[redacted]\"}")
        );
    }

    #[test]
    fn shell_completion_exposes_redacted_authoritative_raw_output() {
        let tool = FinishedTool {
            name: mimir_tools::tool_names::SHELL.into(),
            id: "shell-call".into(),
            input: serde_json::json!({"command": "echo ok"}),
            result: "ok".into(),
            model_result: "ok".into(),
            is_error: false,
            details: serde_json::json!({
                "exitCode": 0,
                "terminationReason": "completed",
                "password": "secret-value"
            }),
            output_profile: ToolOutputProfile::Generic,
            presentation: ToolPresentation::new(ToolDisplayKind::Shell),
            duration: std::time::Duration::ZERO,
        };

        let output = finished_tool(Path::new("/repo"), &tool)
            .fields
            .raw_output
            .expect("shell raw output");
        assert_eq!(output["exitCode"], 0);
        assert_eq!(output["terminationReason"], "completed");
        assert_eq!(output["password"], "[redacted]");
    }
}
