use std::{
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
    ToolCall::new(
        id.to_string(),
        bounded(
            &redact_text(&tool_title(name, input, presentation)),
            MAX_TITLE,
        ),
    )
    .kind(tool_kind(presentation.display_kind))
    .status(ToolCallStatus::InProgress)
    .locations(input_locations(cwd, input))
    .raw_input(external_raw_input(input))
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
    let mut content = file_diffs(cwd, &tool.output_profile, &mut remaining);
    if !tool.result.is_empty() && remaining > 0 {
        let result = bounded(&redact_text(&tool.result), remaining);
        if !result.is_empty() {
            content.push(ToolCallContent::from(result));
        }
    }
    let locations = output_locations(cwd, &tool.output_profile);
    let title = tool
        .presentation
        .summary
        .as_deref()
        .or({
            if tool.is_error {
                tool.presentation.labels.error.as_deref()
            } else {
                tool.presentation.labels.success.as_deref()
            }
        })
        .unwrap_or(&tool.name);
    ToolCallUpdate::new(
        tool.id.clone(),
        ToolCallUpdateFields::new()
            .title(bounded(&redact_text(title), MAX_TITLE))
            .status(if tool.is_error {
                ToolCallStatus::Failed
            } else {
                ToolCallStatus::Completed
            })
            .content(content)
            .locations(locations),
    )
}

fn tool_title(name: &str, input: &serde_json::Value, presentation: &ToolPresentation) -> String {
    presentation.summary.clone().unwrap_or_else(|| {
        format!(
            "{}: {}",
            presentation.display_kind.active_summary(input),
            name
        )
    })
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
    let mut paths = Vec::new();
    for key in ["path", "file_path"] {
        if let Some(path) = input.get(key).and_then(serde_json::Value::as_str) {
            paths.push(absolute(cwd, path));
        }
    }
    if let Some(values) = input.get("paths").and_then(serde_json::Value::as_array) {
        paths.extend(
            values
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(|path| absolute(cwd, path)),
        );
    }
    bounded_locations(paths)
}

fn output_locations(cwd: &Path, profile: &ToolOutputProfile) -> Vec<ToolCallLocation> {
    let paths = match profile {
        ToolOutputProfile::FileChange(profile) => profile
            .files
            .iter()
            .map(|file| file.path.as_str())
            .collect(),
        ToolOutputProfile::FileRead(profile) => profile
            .files
            .iter()
            .map(|file| file.path.as_str())
            .collect(),
        ToolOutputProfile::Retrieval(profile) => profile
            .anchors
            .iter()
            .filter_map(|anchor| anchor.read_path.as_deref())
            .collect(),
        ToolOutputProfile::Generic => Vec::new(),
    };
    bounded_locations(paths.into_iter().map(|path| absolute(cwd, path)))
}

fn bounded_locations(paths: impl IntoIterator<Item = PathBuf>) -> Vec<ToolCallLocation> {
    let mut paths: Vec<_> = paths.into_iter().collect();
    paths.sort();
    paths.dedup();
    let mut bytes: usize = 0;
    paths
        .into_iter()
        .take(MAX_LOCATIONS)
        .take_while(|path| {
            bytes = bytes.saturating_add(path.to_string_lossy().len());
            bytes <= MAX_LOCATION_BYTES
        })
        .map(ToolCallLocation::new)
        .collect()
}

fn file_diffs(
    cwd: &Path,
    profile: &ToolOutputProfile,
    remaining: &mut usize,
) -> Vec<ToolCallContent> {
    let ToolOutputProfile::FileChange(profile) = profile else {
        return Vec::new();
    };
    let mut content = Vec::new();
    for file in &profile.files {
        if *remaining == 0 {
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
        let patch = bounded(&redact_text(&render_patch_hunks(cwd, file)), *remaining);
        *remaining = remaining.saturating_sub(patch.len());
        if !patch.is_empty() {
            content.push(ToolCallContent::from(patch));
        }
    }
    content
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
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }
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

pub(crate) fn external_raw_input(input: &serde_json::Value) -> serde_json::Value {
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
}
