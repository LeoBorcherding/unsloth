use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::{Path, PathBuf},
};

use agent_client_protocol::schema::v1::{
    Diff, ToolCall, ToolCallContent, ToolCallLocation, ToolCallStatus, ToolCallUpdate,
    ToolCallUpdateFields, ToolKind,
};
use cersei_agent::FinishedTool;
use cersei_tools::{
    FileChangeFile, FileChangeLineKind, FileChangeStatus, MAX_FILE_CHANGE_CONTENT_BYTES,
    ToolDisplayKind, ToolOutputProfile, ToolPresentation,
};

const TRUNCATION_NOTICE: &str = "\n…[truncated]";

use crate::observability::{redact_text, redact_value};
const MAX_TEXT: usize = MAX_FILE_CHANGE_CONTENT_BYTES;
const MAX_TITLE: usize = 512;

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
        .locations(input_locations(cwd, input))
        .raw_input(external_raw_value(input))
}

pub(crate) fn progress_update(id: &str, text: &str) -> ToolCallUpdate {
    ToolCallUpdate::new(
        id.to_string(),
        ToolCallUpdateFields::new().content(vec![ToolCallContent::from(bounded(
            &redact_text(text),
            MAX_TEXT,
        ))]),
    )
}

pub(crate) fn finished_tool(cwd: &Path, tool: &FinishedTool) -> ToolCallUpdate {
    let mut remaining = MAX_TEXT;
    let (mut content, fully_structured_change) =
        file_diffs(cwd, &tool.output_profile, &mut remaining);
    let retain_result = !tool.result.is_empty()
        && remaining > 0
        && (!fully_structured_change || tool.is_error || has_diagnostic_text(&tool.result));
    if retain_result {
        let result = bounded(&redact_text(&tool.result), remaining);
        if !result.is_empty() {
            content.push(ToolCallContent::from(result));
        }
    }
    let mut fields = ToolCallUpdateFields::new()
        .title(semantic_title(&tool.name, &tool.input, &tool.presentation))
        .status(if tool.is_error {
            ToolCallStatus::Failed
        } else {
            ToolCallStatus::Completed
        })
        .content(content)
        .locations(combined_locations(cwd, &tool.input, &tool.output_profile));
    if tool.name == cersei_tools::tool_names::SHELL {
        fields = fields.raw_output(external_raw_value(&tool.details));
    }
    ToolCallUpdate::new(tool.id.clone(), fields)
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
    use cersei_tools::tool_names;

    let string = |key: &str| input.get(key).and_then(serde_json::Value::as_str);
    let paths = input_paths(input);
    match name {
        tool_names::SHELL => string("command").map_or_else(
            || "Run command".to_string(),
            |command| format!("Run: {command}"),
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
        tool_names::CREATE => path_title("Create", &paths, "files"),
        tool_names::WEB_SEARCH => string("query").map_or_else(
            || "Search web".to_string(),
            |query| format!("Search web: {query}"),
        ),
        tool_names::WEB_FETCH => string("url").map_or_else(
            || "Fetch URL".to_string(),
            |url| format!("Fetch URL: {url}"),
        ),
        "agent" => {
            let agent = string("agent")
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
                _ => presentation
                    .summary
                    .clone()
                    .map(|summary| format!("MCP {summary}"))
                    .unwrap_or_else(|| "Call MCP tool".to_string()),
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

fn path_title(action: &str, paths: &[&str], plural: &str) -> String {
    match paths {
        [] => format!("{action} {plural}"),
        [path] => format!("{action}: {path}"),
        _ => format!("{action} {} {plural}", paths.len()),
    }
}

pub(crate) fn inferred_presentation(name: &str) -> ToolPresentation {
    use cersei_tools::tool_names;
    let kind = match name {
        tool_names::SHELL => ToolDisplayKind::Shell,
        tool_names::READ_FILE => ToolDisplayKind::FileRead,
        tool_names::CREATE | tool_names::EDIT_FILE => ToolDisplayKind::FileChange,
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
    use cersei_tools::{FileChangeFile, FileChangeProfile};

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
                serde_json::json!({"agent": "explore", "description": "Trace callers"}),
                "explore: Trace callers",
            ),
        ];
        for (name, input, expected) in cases {
            let presentation = inferred_presentation(name);
            let started = started_tool(Path::new("/repo"), name, "call", &input, &presentation);
            assert_eq!(started.title, expected);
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
            assert_eq!(
                finished_tool(Path::new("/repo"), &tool)
                    .fields
                    .title
                    .as_deref(),
                Some(expected)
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

        let progress = progress_update("call", "Authorization: Bearer progress-secret");
        let progress = progress
            .fields
            .content
            .as_ref()
            .and_then(|content| content.first())
            .and_then(text_content)
            .expect("progress should include text");
        assert_eq!(progress, "[redacted]");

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
            name: cersei_tools::tool_names::SHELL.into(),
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
