use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::{Path, PathBuf},
};

use agent_client_protocol::schema::v1::{
    AudioContent, BlobResourceContents, ContentBlock as AcpContentBlock, Diff,
    EmbeddedResource as AcpEmbeddedResource, EmbeddedResourceResource, ImageContent,
    ResourceLink as AcpResourceLink, TextResourceContents, ToolCall, ToolCallContent,
    ToolCallLocation, ToolCallStatus, ToolCallUpdate, ToolCallUpdateFields, ToolKind,
};
use mimir_agent::FinishedTool;
use mimir_tools::{
    FileChangeFile, FileChangeLineKind, FileChangeStatus, MAX_FILE_CHANGE_CONTENT_BYTES,
    ToolDisplayKind, ToolOutputProfile, ToolPresentation,
};
use mimir_types::{DisplayContent, ToolLocation, ToolPreviewPolicy};

const TRUNCATION_NOTICE: &str = "\n…[truncated]";

const MAX_TEXT: usize = MAX_FILE_CHANGE_CONTENT_BYTES;
const MAX_TITLE: usize = 256;
const MAX_PREVIEW: usize = 4 * 1024;
const MAX_COMPACT_PREVIEW: usize = 512;
const MAX_DIAGNOSTIC: usize = 8 * 1024;
const PREVIEW_NOTICE: &str = "\n…[preview truncated; inspect raw output or the retained artifact]";

const SEMANTIC_CONTENT_META_KEY: &str = "mimir.dev/tool-content";

const MAX_LOCATIONS: usize = 128;
const MAX_LOCATION_BYTES: usize = MAX_TEXT / 4;

pub(crate) fn started_tool(
    cwd: &Path,
    id: &str,
    input: &serde_json::Value,
    presentation: &ToolPresentation,
) -> ToolCall {
    ToolCall::new(id.to_string(), semantic_title(presentation))
        .kind(tool_kind(presentation.display_kind))
        .status(ToolCallStatus::InProgress)
        .locations(presentation_locations(cwd, &presentation.locations))
        .raw_input(external_raw_value(input))
        .meta(semantic_content_meta(presentation))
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
            .content(vec![ToolCallContent::from(preview_text(
                reason,
                MAX_DIAGNOSTIC,
                32,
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
        .kind(ToolKind::Other)
        .status(status);
    if let Some(completion) = completion {
        let mut result = if status == ToolCallStatus::Failed {
            diagnostic_preview(&completion.result_preview, true)
        } else {
            preview_text(&completion.result_preview, MAX_PREVIEW, 12)
        };
        if completion.result_truncated && !result.contains("truncated") {
            result = bounded(&format!("{result}{TRUNCATION_NOTICE}"), MAX_PREVIEW);
        }
        fields = fields.content(vec![ToolCallContent::from(result)]);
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
        let progress = format!(
            "{} · {} turns · {} tool calls",
            single_line(&run.phase, MAX_TITLE),
            run.turns,
            run.tool_uses
        );
        fields = fields.content(vec![ToolCallContent::from(
            progress.trim_start_matches(" · ").to_string(),
        )]);
        fields = fields.raw_output(external_raw_value(
            &serde_json::to_value(run).unwrap_or(serde_json::Value::Null),
        ));
    }
    ToolCallUpdate::new(id.to_string(), fields)
}

fn subagent_title(run: &mimir_types::SubagentRunPresentation) -> String {
    let role = display_role(&run.agent);
    single_line(&format!("{role}: {}", run.description.trim()), MAX_TITLE)
}

fn display_role(role: &str) -> String {
    let role = role.trim();
    let mut chars = role.chars();
    let Some(first) = chars.next() else {
        return "Agent".to_string();
    };
    first.to_uppercase().chain(chars).collect()
}

pub(crate) fn finished_tool(
    cwd: &Path,
    tool: &FinishedTool,
    terminal_id: Option<&str>,
) -> ToolCallUpdate {
    // Reserve diagnostic space before projecting a large diff or rich result.
    let summary = tool
        .presentation
        .summary
        .as_deref()
        .filter(|text| !text.trim().is_empty());
    let diagnostic_source = if tool.result.trim().is_empty() {
        summary.unwrap_or_default()
    } else {
        &tool.result
    };
    let diagnostic = if let Some(shell) =
        terminal_id.and_then(|_| mimir_tools::ShellExecutionMetadata::from_details(&tool.details))
    {
        let status = shell.status.map_or("unknown", |status| status.as_str());
        let identity = shell
            .session_id
            .map_or_else(String::new, |id| format!(" · session {id}"));
        let exit = shell
            .exit_code
            .map_or_else(String::new, |code| format!(" · exit {code}"));
        format!("Process {status}{identity}{exit}")
    } else {
        diagnostic_preview(diagnostic_source, tool.is_error)
    };
    let mut remaining = MAX_TEXT.saturating_sub(diagnostic.len());
    let preview_limit = if tool.presentation.display_kind == ToolDisplayKind::Shell {
        remaining
    } else {
        match tool.presentation.preview {
            ToolPreviewPolicy::Full => MAX_PREVIEW,
            ToolPreviewPolicy::Compact => MAX_COMPACT_PREVIEW,
        }
    };
    let mut content = if let Some(terminal_id) = terminal_id {
        vec![ToolCallContent::Terminal(
            agent_client_protocol::schema::v1::Terminal::new(terminal_id.to_string()),
        )]
    } else {
        let mut content = file_diffs(cwd, &tool.output_profile, &mut remaining);
        if content.is_empty() {
            content = display_content(&tool.display_content, &mut remaining, preview_limit);
        }
        if content.is_empty()
            && (diagnostic.is_empty() || tool.presentation.display_kind == ToolDisplayKind::Shell)
        {
            let result = if tool.result.is_empty() {
                summary.unwrap_or_default()
            } else {
                &tool.result
            };
            let preview = bounded_public_text(result, preview_limit);
            if !preview.is_empty() {
                content.push(ToolCallContent::from(preview));
            }
        }
        content
    };
    if !diagnostic.is_empty()
        && !content.iter().any(|item| {
            matches!(item, ToolCallContent::Content(content)
            if matches!(&content.content, AcpContentBlock::Text(text) if text.text.contains(&diagnostic)))
        })
    {
        content.push(ToolCallContent::from(diagnostic));
    }
    if !tool.is_error
        && tool.presentation.display_kind == ToolDisplayKind::Plan
        && let Some(proposal) = mimir_tools::submit::proposal_from_details(&tool.details)
    {
        // This embedded document belongs to the real submit call. Its stable URI
        // identifies the saved invocation; clients need no custom document API.
        content = super::plans::proposal_content(
            &proposal,
            &format!("urn:mimir:proposal:{}", tool.invocation_id),
        );
    }

    let mut details = tool.details.clone();
    if let Some(details) = details.as_object_mut() {
        // Raw inspection is still a public view, not the model's recovery context.
        for key in [
            mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY,
            "context_visibility",
            "transcript_group_id",
            "tool_output_projection",
            "workspace_runtime_state",
            "provider_data",
            "provider_metadata",
        ] {
            details.remove(key);
        }
    }

    let fields = ToolCallUpdateFields::new()
        .title(semantic_title(&tool.presentation))
        .kind(tool_kind(tool.presentation.display_kind))
        .status(if tool.is_error {
            ToolCallStatus::Failed
        } else {
            ToolCallStatus::Completed
        })
        .content(content)
        .locations(presentation_locations(cwd, &tool.presentation.locations))
        .raw_output(external_raw_value(&serde_json::json!({
            "result": tool.result,
            "details": details,
        })));
    ToolCallUpdate::new(tool.invocation_id.clone(), fields)
        .meta(semantic_content_meta(&tool.presentation))
}

fn semantic_content_meta(
    presentation: &ToolPresentation,
) -> Option<agent_client_protocol::schema::v1::Meta> {
    let kind = match presentation.semantic_content? {
        mimir_types::ToolSemanticContent::AnswerMarkdown => "answer",
        mimir_types::ToolSemanticContent::ReportMarkdown => "report",
    };
    Some(serde_json::Map::from_iter([(
        SEMANTIC_CONTENT_META_KEY.to_string(),
        serde_json::json!({"version": 1, "format": "markdown", "kind": kind}),
    )]))
}

fn display_content(
    blocks: &[DisplayContent],
    remaining: &mut usize,
    preview_limit: usize,
) -> Vec<ToolCallContent> {
    let blocks = mimir_types::bounded_display_content(blocks.to_vec());
    let visible_bytes = blocks
        .iter()
        .map(|block| match block {
            DisplayContent::Text { text } => text.len(),
            DisplayContent::ResourceLink {
                description: Some(text),
                ..
            } => text.len(),
            _ => 0,
        })
        .sum::<usize>();
    let truncated = visible_bytes > preview_limit;
    let mut preview_remaining =
        preview_limit.saturating_sub(if truncated { PREVIEW_NOTICE.len() } else { 0 });
    let mut content: Vec<_> = blocks
        .into_iter()
        .filter_map(|block| display_block(block, remaining, &mut preview_remaining))
        .collect();
    if truncated {
        content.push(ToolCallContent::from(
            PREVIEW_NOTICE.trim_start().to_string(),
        ));
    }
    content
}

fn display_block(
    block: DisplayContent,
    remaining: &mut usize,
    preview_remaining: &mut usize,
) -> Option<ToolCallContent> {
    let block = match block {
        DisplayContent::Text { text } => {
            let text = bounded_public_text(&text, (*remaining).min(*preview_remaining));
            *preview_remaining = preview_remaining.saturating_sub(text.len());
            *remaining = remaining.saturating_sub(text.len());
            if text.is_empty() {
                return None;
            }
            AcpContentBlock::Text(agent_client_protocol::schema::v1::TextContent::new(text))
        }
        DisplayContent::Image { source } => match (source.data, source.media_type, source.url) {
            (Some(data), Some(mime), url) => {
                AcpContentBlock::Image(ImageContent::new(data, mime).uri(url))
            }
            (_, _, Some(url)) => AcpContentBlock::ResourceLink(AcpResourceLink::new("Image", url)),
            _ => return None,
        },
        DisplayContent::Audio { data, mime_type } => {
            AcpContentBlock::Audio(AudioContent::new(data, mime_type))
        }
        DisplayContent::ResourceText {
            uri,
            mime_type,
            text,
        } => {
            let text = bounded(&text, *remaining);
            *remaining = remaining.saturating_sub(text.len());
            AcpContentBlock::Resource(AcpEmbeddedResource::new(
                EmbeddedResourceResource::TextResourceContents(
                    TextResourceContents::new(text, uri).mime_type(mime_type),
                ),
            ))
        }
        DisplayContent::ResourceBlob {
            uri,
            mime_type,
            blob,
        } => AcpContentBlock::Resource(AcpEmbeddedResource::new(
            EmbeddedResourceResource::BlobResourceContents(
                BlobResourceContents::new(blob, uri).mime_type(mime_type),
            ),
        )),
        DisplayContent::ResourceLink {
            uri,
            name,
            title,
            description,
            mime_type,
            size,
        } => {
            let description = description.map(|value| {
                let text = preview_text(
                    &value,
                    (*remaining)
                        .min(*preview_remaining)
                        .min(MAX_COMPACT_PREVIEW),
                    3,
                );
                *preview_remaining = preview_remaining.saturating_sub(text.len());
                *remaining = remaining.saturating_sub(text.len());
                text
            });
            let mut link = AcpResourceLink::new(name, uri)
                .title(title.map(|value| single_line(&value, MAX_TITLE)))
                .description(description)
                .mime_type(mime_type);
            link.size = size.and_then(|size| i64::try_from(size).ok());
            AcpContentBlock::ResourceLink(link)
        }
    };
    Some(ToolCallContent::from(block))
}

pub(crate) fn semantic_title(presentation: &ToolPresentation) -> String {
    single_line(&presentation.title, MAX_TITLE)
}

fn single_line(text: &str, max: usize) -> String {
    bounded(&text.split_whitespace().collect::<Vec<_>>().join(" "), max).replace('\n', " ")
}

fn bounded_public_text(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    if max <= PREVIEW_NOTICE.len() {
        return bounded(text, max);
    }
    format!(
        "{}{PREVIEW_NOTICE}",
        mimir_types::text::prefix_bytes_on_char_boundary(text, max - PREVIEW_NOTICE.len())
    )
}

fn preview_text(text: &str, max: usize, max_lines: usize) -> String {
    let mut lines = text.lines();
    let preview = lines
        .by_ref()
        .take(max_lines)
        .collect::<Vec<_>>()
        .join("\n");
    if preview.len() <= max && lines.next().is_none() {
        return preview;
    }
    if max <= PREVIEW_NOTICE.len() {
        return bounded(&preview, max);
    }
    let end =
        mimir_types::text::prefix_bytes_on_char_boundary(&preview, max - PREVIEW_NOTICE.len())
            .len();
    format!("{}{PREVIEW_NOTICE}", &preview[..end])
}

fn diagnostic_preview(result: &str, is_error: bool) -> String {
    let diagnostics = result
        .lines()
        .filter(|line| has_diagnostic_text(line))
        .collect::<Vec<_>>()
        .join("\n");
    if !diagnostics.is_empty() {
        preview_text(&diagnostics, MAX_DIAGNOSTIC, 32)
    } else if is_error {
        let preview = preview_text(result, MAX_DIAGNOSTIC, 32);
        if preview.is_empty() {
            "Tool failed without a diagnostic message.".into()
        } else {
            preview
        }
    } else {
        String::new()
    }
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

fn presentation_locations(cwd: &Path, locations: &[ToolLocation]) -> Vec<ToolCallLocation> {
    bounded_locations(
        locations
            .iter()
            .map(|location| (absolute(cwd, &location.path), location.line.map(u64::from))),
    )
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
            ToolCallLocation::new(path).line(line.and_then(|line| u32::try_from(line).ok()))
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
        let patch = bounded(&render_patch_hunks(cwd, file), *remaining);
        *remaining = remaining.saturating_sub(patch.len());
        if !patch.is_empty() {
            content.push(ToolCallContent::from(patch));
        }
    }
    content
}

fn has_diagnostic_text(text: &str) -> bool {
    let lower = text.trim_start().to_ascii_lowercase();
    [
        "warning:", "warning[", "error:", "error[", "failed:", "partial:", "note:",
    ]
    .iter()
    .any(|marker| lower.starts_with(marker))
}

fn complete_file_diff(file: &FileChangeFile) -> Option<(Option<String>, String)> {
    let contents = file.complete.as_ref()?;
    let valid = match file.status {
        FileChangeStatus::Created => contents.old_text.is_none(),
        FileChangeStatus::Updated => contents.old_text.is_some(),
        FileChangeStatus::Deleted => contents.old_text.is_some() && contents.new_text.is_empty(),
    };
    valid.then(|| (contents.old_text.clone(), contents.new_text.clone()))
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

pub(crate) fn external_raw_value(input: &serde_json::Value) -> serde_json::Value {
    let rendered = serde_json::to_string(input).unwrap_or_else(|_| "null".to_string());
    if rendered.len() <= MAX_TEXT {
        return input.clone();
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
    use mimir_types::{ImageSource, ToolPresentationOverride};

    #[test]
    fn bounded_locations_preserve_source_lines() {
        for line in [1, 3, 10] {
            let locations = bounded_locations([(PathBuf::from("/repo/file.rs"), Some(line))]);
            assert_eq!(locations[0].line, Some(u32::try_from(line).unwrap()));
        }
    }

    fn finished(presentation: ToolPresentation) -> FinishedTool {
        FinishedTool {
            name: "diagnostics".into(),
            id: "provider-call".into(),
            invocation_id: "host-invocation".into(),
            display_content: Vec::new(),
            input: serde_json::json!({}),
            result: "No diagnostics".into(),
            model_result: "No diagnostics".into(),
            is_error: false,
            details: serde_json::Value::Null,
            output_profile: ToolOutputProfile::Generic,
            presentation,
            duration: std::time::Duration::ZERO,
        }
    }

    #[test]
    fn shell_public_output_wins_over_summary_without_line_clipping() {
        let mut tool = finished(ToolPresentation::new(ToolDisplayKind::Shell, "Run command"));
        tool.presentation.summary = Some("printf example".into());
        tool.presentation.preview = ToolPreviewPolicy::Compact;
        tool.result = format!("token=example\n{}", "ordinary output\n".repeat(40));
        let update = finished_tool(Path::new("/repo"), &tool, None);
        assert_eq!(content_text(&update), tool.result);
        tool.display_content = vec![DisplayContent::text(&tool.result)];
        assert_eq!(
            content_text(&finished_tool(Path::new("/repo"), &tool, None)),
            tool.result
        );
    }

    #[test]
    fn raw_result_excludes_model_guidance_and_host_bookkeeping() {
        let mut tool = finished(ToolPresentation::new(
            ToolDisplayKind::Generic,
            "Checked project",
        ));
        tool.details = serde_json::json!({
            "model_guidance": "PRIVATE_MODEL_INSTRUCTIONS",
            "context_visibility": "internal",
            "transcript_group_id": "private-group",
            "tool_output_projection": {"model_text": "PRIVATE_MODEL_TEXT"},
            "workspace_runtime_state": {"revision": 7, "mutations": [], "validations": []},
            "exit_code": 2,
            "diagnostic": "Useful failure detail"
        });
        let update = finished_tool(Path::new("/repo"), &tool, None);
        let raw = update.fields.raw_output.expect("inspectable raw output");
        assert_eq!(raw["result"], "No diagnostics");
        assert_eq!(
            raw["details"],
            serde_json::json!({
                "exit_code": 2, "diagnostic": "Useful failure detail"
            })
        );
        assert!(
            tool.details.get("model_guidance").is_some(),
            "model source stays intact"
        );
    }

    #[test]
    fn submitted_document_is_attached_to_the_actual_invocation() {
        let mut tool = finished(ToolPresentation::new(
            ToolDisplayKind::Plan,
            "Review proposal",
        ));
        tool.details = serde_json::json!({"plan": {
            "name": "semantic-ux",
            "tabs": [{"title": "Design", "body": "Detailed proposal prose"}],
            "delivery_steps": [{"title": "Ship", "body": "Verify the change"}]
        }});
        let update = finished_tool(Path::new("/repo"), &tool, None);
        assert_eq!(update.tool_call_id.to_string(), tool.invocation_id);
        let content = update.fields.content.expect("document content");
        assert_eq!(content.len(), 2);
        assert!(
            !text_content(&content[0])
                .unwrap()
                .contains("Detailed proposal prose")
        );
        let rendered = serde_json::to_value(&content[1]).unwrap().to_string();
        assert!(rendered.contains("Detailed proposal prose"));
        assert!(rendered.contains("urn:mimir:proposal:host-invocation"));
        assert_eq!(update.fields.status, Some(ToolCallStatus::Completed));
    }

    fn finished_file_change(file: FileChangeFile) -> FinishedTool {
        let mut tool = finished(
            ToolPresentation::new(ToolDisplayKind::FileChange, "Edited source").with_locations(
                vec![ToolLocation {
                    path: file.path.clone(),
                    line: None,
                }],
            ),
        );
        tool.name = "edit_file".into();
        tool.result = "done".into();
        tool.output_profile = ToolOutputProfile::FileChange(FileChangeProfile::single(file));
        tool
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

    fn content_text(update: &ToolCallUpdate) -> String {
        update
            .fields
            .content
            .as_ref()
            .unwrap()
            .iter()
            .filter_map(text_content)
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn authored_metadata_wins_even_when_a_plugin_takes_over_a_native_name() {
        for name in [
            "shell",
            "read_file",
            "edit_file",
            "write_file",
            "search_contents_by_grep",
            "search_paths_by_glob",
            "fetch_url",
            "web_search",
            "agent",
            "mcp",
            "diagnostics",
        ] {
            let mut tool = finished(ToolPresentation::new(
                ToolDisplayKind::Generic,
                "Diagnose source",
            ));
            tool.name = name.into();
            tool.input = serde_json::json!({"command": "cargo test", "path": "not-a-location",
                "paths": ["ignored.rs"], "pattern": "needle", "query": "ignored", "server": "ignored"});
            let started = started_tool(
                Path::new("/repo"),
                &tool.invocation_id,
                &tool.input,
                &tool.presentation,
            );
            assert_eq!(started.title, "Diagnose source", "{name}");
            assert_eq!(started.kind, ToolKind::Other);
            assert!(started.locations.is_empty());
            assert!(started.content.is_empty(), "no redundant In progress body");
            let update = finished_tool(Path::new("/repo"), &tool, None);
            assert_eq!(update.tool_call_id.to_string(), "host-invocation");
            assert_eq!(update.fields.title.as_deref(), Some("Diagnose source"));
            assert_eq!(update.fields.kind, Some(ToolKind::Other));
            assert_eq!(content_text(&update), "No diagnostics");
        }
    }

    #[test]
    fn completion_replaces_title_kind_and_locations_including_explicit_empty_locations() {
        let start = ToolPresentation::new(ToolDisplayKind::FileRead, "Inspect source")
            .with_locations(vec![ToolLocation {
                path: "old.rs".into(),
                line: Some(10),
            }]);
        let started = started_tool(
            Path::new("/repo"),
            "host-invocation",
            &serde_json::json!({}),
            &start,
        );
        assert_eq!(started.kind, ToolKind::Read);
        assert_eq!(started.locations[0].path, Path::new("/repo/old.rs"));
        assert_eq!(started.locations[0].line, Some(10));
        let final_presentation = ToolPresentationOverride {
            title: Some("Updated generated file".into()),
            display_kind: Some(ToolDisplayKind::FileChange),
            locations: Some(vec![ToolLocation {
                path: "new.rs".into(),
                line: Some(3),
            }]),
            ..ToolPresentationOverride::default()
        }
        .resolve(start);
        let mut tool = finished(final_presentation);
        let update = finished_tool(Path::new("/repo"), &tool, None);
        assert_eq!(update.fields.kind, Some(ToolKind::Edit));
        assert_eq!(
            update.fields.title.as_deref(),
            Some("Updated generated file")
        );
        let locations = update.fields.locations.unwrap();
        assert_eq!(locations.len(), 1);
        assert_eq!(locations[0].path, Path::new("/repo/new.rs"));
        assert_eq!(locations[0].line, Some(3));
        tool.presentation = ToolPresentationOverride {
            display_kind: Some(ToolDisplayKind::Generic),
            locations: Some(Vec::new()),
            ..ToolPresentationOverride::default()
        }
        .resolve(tool.presentation);
        let update = finished_tool(Path::new("/repo"), &tool, None);
        assert_eq!(update.fields.kind, Some(ToolKind::Other));
        assert!(update.fields.locations.unwrap().is_empty());
    }

    #[test]
    fn semantic_markdown_metadata_is_explicit_on_start_and_completion() {
        for (semantic, expected) in [
            (mimir_types::ToolSemanticContent::AnswerMarkdown, "answer"),
            (mimir_types::ToolSemanticContent::ReportMarkdown, "report"),
        ] {
            let presentation = ToolPresentation::new(ToolDisplayKind::Generic, "Semantic result")
                .with_semantic_content(semantic);
            let started = started_tool(
                Path::new("/repo"),
                "semantic",
                &serde_json::json!({"padding": "x".repeat(MAX_TEXT * 2)}),
                &presentation,
            );
            assert_eq!(
                serde_json::to_value(&started).unwrap()["_meta"]["mimir.dev/tool-content"],
                serde_json::json!({"version": 1, "format": "markdown", "kind": expected})
            );

            let completed = finished_tool(Path::new("/repo"), &finished(presentation), None);
            assert_eq!(
                serde_json::to_value(&completed).unwrap()["_meta"]["mimir.dev/tool-content"],
                serde_json::json!({"version": 1, "format": "markdown", "kind": expected})
            );
        }

        let ordinary = started_tool(
            Path::new("/repo"),
            "ordinary",
            &serde_json::json!({}),
            &ToolPresentation::new(ToolDisplayKind::Answer, "Not semantic"),
        );
        assert!(ordinary.meta.is_none());
    }

    #[test]
    fn failed_semantic_report_keeps_the_real_diagnostic() {
        let mut tool = finished(
            ToolPresentation::new(ToolDisplayKind::Agent, "Report findings")
                .with_semantic_content(mimir_types::ToolSemanticContent::ReportMarkdown),
        );
        tool.is_error = true;
        tool.result = "Invalid subagent report: missing field `summary`".into();
        tool.input = serde_json::json!({
            "role": "explore",
            "summary": "Submitted content must not replace the error"
        });

        let update = finished_tool(Path::new("/repo"), &tool, None);
        assert_eq!(
            content_text(&update),
            "Invalid subagent report: missing field `summary`"
        );
        assert_eq!(update.fields.status, Some(ToolCallStatus::Failed));
        assert_eq!(
            serde_json::to_value(&update).unwrap()["_meta"]["mimir.dev/tool-content"]["kind"],
            "report"
        );
    }

    #[test]
    fn titles_are_bounded_single_line_utf8_without_changing_raw_input() {
        let title = format!("Inspect\r\n\t{}", "界".repeat(MAX_TITLE));
        let input = serde_json::json!({"command": "first\nsecond\nthird"});
        let started = started_tool(
            Path::new("/repo"),
            "host",
            &input,
            &ToolPresentation::new(ToolDisplayKind::Shell, title),
        );
        assert!(started.title.len() <= MAX_TITLE);
        assert!(!started.title.contains(['\r', '\n', '\t']));
        assert!(started.title.ends_with("…[truncated]"));
        assert_eq!(started.raw_input.unwrap(), input);
    }

    #[test]
    fn success_previews_and_raw_details_are_bounded_without_scrubbing_public_text() {
        let mut tool = finished(ToolPresentation::new(
            ToolDisplayKind::Generic,
            "Read diagnostics",
        ));
        tool.result = "password=output-secret".into();
        tool.details =
            serde_json::json!({"api_key": "detail-secret", "provider_data": {"opaque": "private"}});
        let public = finished_tool(Path::new("/repo"), &tool, None);
        assert_eq!(content_text(&public), tool.result);
        assert_eq!(
            public.fields.raw_output.as_ref().unwrap(),
            &serde_json::json!({
                "result": tool.result, "details": {"api_key": "detail-secret"}
            })
        );

        // Oversized raw JSON is a prefix preview, not a guarantee that later
        // fields survive. Verify its byte bound independently of redaction.

        tool.result = format!("password=output-secret\n{}", "界".repeat(MAX_TEXT));
        tool.details = serde_json::json!({"api_key": "detail-secret", "provider_data": {"opaque": "private"}, "padding": "x".repeat(MAX_TEXT)});
        let update = finished_tool(Path::new("/repo"), &tool, None);
        let preview = content_text(&update);
        assert!(preview.len() <= MAX_PREVIEW);
        assert!(preview.ends_with(PREVIEW_NOTICE));
        let raw = serde_json::to_string(update.fields.raw_output.as_ref().unwrap()).unwrap();
        assert!(raw.len() <= MAX_TEXT);
        assert!(raw.contains("_mimir_truncated"));
        let wire = serde_json::to_string(&update).unwrap();
        assert!(wire.contains("output-secret"));
        assert!(raw.contains("output-secret"));
        assert!(!wire.contains("private"));
        tool.presentation.preview = ToolPreviewPolicy::Compact;
        assert!(
            content_text(&finished_tool(Path::new("/repo"), &tool, None)).len()
                <= MAX_COMPACT_PREVIEW
        );
    }

    #[test]
    fn complete_created_file_has_absolute_structured_diff() {
        let file = FileChangeFile::from_text_diff(
            "src/lib.rs",
            FileChangeStatus::Created,
            "",
            "new\n",
            None,
            1,
        );
        let mut tool = finished_file_change(file);
        let update = finished_tool(Path::new("/repo"), &tool, None);
        assert_eq!(update.fields.status, Some(ToolCallStatus::Completed));
        let content = update.fields.content.unwrap();
        assert_eq!(
            content.len(),
            1,
            "do not repeat the result beside a complete diff"
        );
        assert!(matches!(&content[0], ToolCallContent::Diff(diff)
            if diff.path == Path::new("/repo/src/lib.rs") && diff.old_text.is_none() && diff.new_text == "new\n"));
        tool.is_error = true;
        assert_eq!(
            finished_tool(Path::new("/repo"), &tool, None).fields.status,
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
        let update = finished_tool(Path::new("/repo"), &finished_file_change(file), None);
        assert!(
            matches!(&update.fields.content.unwrap()[0], ToolCallContent::Diff(diff)
            if diff.path == Path::new("/repo/src/lib.rs") && diff.old_text.as_deref() == Some("old\n") && diff.new_text == "new\n")
        );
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
        let update = finished_tool(Path::new("/repo"), &finished_file_change(file), None);
        assert!(
            update
                .fields
                .content
                .as_ref()
                .unwrap()
                .iter()
                .all(|item| !matches!(item, ToolCallContent::Diff(_)))
        );
        let patch = content_text(&update);
        for expected in [
            "Reported patch hunks",
            "/repo/src/lib.rs",
            "old-a",
            "new-b",
            "hunk 2",
        ] {
            assert!(patch.contains(expected));
        }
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
        let update = finished_tool(Path::new("/elsewhere"), &finished_file_change(file), None);
        assert!(
            matches!(&update.fields.content.unwrap()[0], ToolCallContent::Diff(diff)
            if diff.path == Path::new("/repo/old.txt") && diff.old_text.as_deref() == Some("old\n") && diff.new_text.is_empty())
        );
    }

    #[test]
    fn oversized_whole_file_change_retains_patch_and_failure_diagnostics() {
        let file = FileChangeFile::from_text_diff(
            "large.txt",
            FileChangeStatus::Created,
            "",
            &"界".repeat(MAX_TEXT),
            None,
            1,
        );
        let mut tool = finished_file_change(file);
        tool.is_error = true;
        tool.result = "Error: only part of the change was applied".into();
        let update = finished_tool(Path::new("/repo"), &tool, None);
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
            .unwrap();
        assert!(patch.ends_with("…[truncated]"));
        assert!(
            content
                .iter()
                .filter_map(text_content)
                .map(str::len)
                .sum::<usize>()
                <= MAX_TEXT
        );
        assert!(content_text(&update).contains("Error: only part of the change was applied"));
    }

    #[test]
    fn terminal_status_uses_typed_facts_without_stdout_duplication() {
        for (status, exit, is_error) in [
            ("running", None, false),
            ("completed", Some(0), false),
            ("failed", Some(7), true),
        ] {
            let mut tool = finished(ToolPresentation::new(ToolDisplayKind::Shell, "Run command"));
            tool.result = "public stdout".into();
            tool.display_content = vec![DisplayContent::text(&tool.result)];
            tool.is_error = is_error;
            mimir_tools::ShellExecutionMetadata::from_metadata(&serde_json::json!({
                "command": "printf example", "sessionId": 1234, "status": status, "exitCode": exit
            }))
            .unwrap()
            .write_to_details(&mut tool.details);
            let update = finished_tool(Path::new("/repo"), &tool, Some("terminal"));
            assert_eq!(
                update.fields.status,
                Some(if is_error {
                    ToolCallStatus::Failed
                } else {
                    ToolCallStatus::Completed
                })
            );
            let text = content_text(&update);
            assert!(text.contains(status));
            assert!(text.contains("1234"));
            assert!(!text.contains("public stdout"));
            assert!(!text.contains("printf example"));
            if let Some(exit) = exit {
                assert!(text.contains(&format!("exit {exit}")));
            }
        }
    }

    #[test]
    fn terminal_is_primary_and_failures_remain_visible_without_repeated_stdout() {
        let mut tool = finished(ToolPresentation::new(ToolDisplayKind::Shell, "Exited 0"));
        tool.result = "ordinary stdout".into();
        tool.details = serde_json::json!({"exitCode": 0, "terminationReason": "completed", "password": "secret-value"});
        let update = finished_tool(Path::new("/repo"), &tool, Some("terminal"));
        let content = update.fields.content.as_ref().unwrap();
        assert_eq!(content.len(), 1);
        assert!(
            matches!(&content[0], ToolCallContent::Terminal(terminal) if terminal.terminal_id.to_string() == "terminal")
        );
        let raw = update.fields.raw_output.unwrap();
        assert_eq!(raw["details"]["exitCode"], 0);
        assert_eq!(raw["details"]["terminationReason"], "completed");
        assert_eq!(raw["details"]["password"], "secret-value");
        tool.is_error = true;
        tool.presentation.title = "Command failed".into();
        tool.result = "ordinary stdout\nError: command exceeded its deadline".into();
        let update = finished_tool(Path::new("/repo"), &tool, Some("terminal"));
        assert_eq!(update.fields.status, Some(ToolCallStatus::Failed));
        assert!(content_text(&update).contains("deadline"));
        assert!(!content_text(&update).contains("ordinary stdout"));
        let replay = finished_tool(Path::new("/repo"), &tool, None);
        assert!(
            replay
                .fields
                .content
                .unwrap()
                .iter()
                .all(|item| !matches!(item, ToolCallContent::Terminal(_)))
        );
    }

    #[test]
    fn rich_content_is_typed_and_not_duplicated_by_model_result_text() {
        let mut tool = finished(ToolPresentation::new(
            ToolDisplayKind::Mcp,
            "Retrieved rich result",
        ));
        tool.result = "MODEL RESULT MUST NOT BE REPEATED".into();
        tool.display_content = vec![
            DisplayContent::text("Useful summary"),
            DisplayContent::Image {
                source: ImageSource::base64("image/png", "aW1hZ2U=", None),
            },
            DisplayContent::Audio {
                data: "YXVkaW8=".into(),
                mime_type: "audio/wav".into(),
            },
            DisplayContent::ResourceText {
                uri: "file:///repo/report.md".into(),
                mime_type: Some("text/markdown".into()),
                text: "password=resource-secret".into(),
            },
            DisplayContent::ResourceBlob {
                uri: "file:///repo/report.bin".into(),
                mime_type: Some("application/octet-stream".into()),
                blob: "YmxvYg==".into(),
            },
            DisplayContent::ResourceLink {
                uri: "https://example.com/report".into(),
                name: "Report".into(),
                title: None,
                description: Some("Readable resource".into()),
                mime_type: None,
                size: Some(42),
            },
        ];
        let update = finished_tool(Path::new("/repo"), &tool, None);
        let content = update.fields.content.as_ref().unwrap();
        assert_eq!(content.len(), 6);
        assert_eq!(content_text(&update), "Useful summary");
        let wire = serde_json::to_value(content).unwrap();
        assert_eq!(wire[1]["content"]["type"], "image");
        assert_eq!(wire[1]["content"]["data"], "aW1hZ2U=");
        assert_eq!(wire[2]["content"]["type"], "audio");
        assert_eq!(wire[4]["content"]["resource"]["blob"], "YmxvYg==");
        assert_eq!(wire[5]["content"]["size"], 42);
        assert!(wire.to_string().contains("resource-secret"));
        assert!(!wire.to_string().contains("MODEL RESULT"));
    }

    #[test]
    fn oversized_rich_content_has_explicit_truncation_without_partial_binary() {
        let mut tool = finished(ToolPresentation::new(
            ToolDisplayKind::Generic,
            "Media result",
        ));
        tool.display_content = vec![
            DisplayContent::text("界".repeat(MAX_TEXT)),
            DisplayContent::Audio {
                data: "A".repeat(mimir_types::MAX_DISPLAY_BYTES),
                mime_type: "audio/wav".into(),
            },
        ];
        let update = finished_tool(Path::new("/repo"), &tool, None);
        let content = serde_json::to_string(update.fields.content.as_ref().unwrap()).unwrap();
        assert!(content.contains("truncated"));
        assert!(!content.contains("audio/wav"));
        assert!(content.len() < MAX_TEXT);
    }

    #[test]
    fn errors_beyond_the_success_preview_and_empty_failures_are_visible() {
        let mut tool = finished(ToolPresentation::new(
            ToolDisplayKind::Generic,
            "Check failed",
        ));
        tool.is_error = true;
        tool.result = format!(
            "{}Error: retained tail diagnostic",
            "chatter\n".repeat(MAX_PREVIEW)
        );
        let update = finished_tool(Path::new("/repo"), &tool, None);
        assert!(content_text(&update).contains("retained tail diagnostic"));
        assert!(content_text(&update).len() <= MAX_DIAGNOSTIC);
        tool.result.clear();
        assert_eq!(
            content_text(&finished_tool(Path::new("/repo"), &tool, None)),
            "Tool failed without a diagnostic message."
        );
    }

    #[test]
    fn input_and_location_payloads_are_public_bounded_and_deduplicated() {
        let input = serde_json::json!({"api_key": "input-secret", "provider_data": {"opaque": "provider-secret"},
            "nested": {"value": "Bearer token-secret"}});
        let mut locations = vec![
            ToolLocation {
                path: "token=sk-private/file.rs".into(),
                line: None,
            },
            ToolLocation {
                path: "token=sk-private/file.rs".into(),
                line: Some(10),
            },
        ];
        locations.extend((0..MAX_LOCATIONS + 20).map(|index| ToolLocation {
            path: format!("zsrc/{index:04}-{}.rs", "x".repeat(200)),
            line: None,
        }));
        let presentation =
            ToolPresentation::new(ToolDisplayKind::FileRead, "Inspect token=sk-private")
                .with_locations(locations);
        let started = started_tool(Path::new("/repo"), "host", &input, &presentation);
        let raw = serde_json::to_string(started.raw_input.as_ref().unwrap()).unwrap();
        assert!(raw.len() <= MAX_TEXT);
        let wire = serde_json::to_string(&started).unwrap();
        for secret in [
            "input-secret",
            "provider-secret",
            "token-secret",
            "sk-private",
        ] {
            assert!(wire.contains(secret));
        }
        assert!(started.locations.len() <= MAX_LOCATIONS);
        assert!(
            started
                .locations
                .iter()
                .map(|location| location.path.to_string_lossy().len())
                .sum::<usize>()
                <= MAX_LOCATION_BYTES
        );
        assert_eq!(
            started
                .locations
                .iter()
                .filter(|location| location.path == Path::new("/repo/token=sk-private/file.rs"))
                .count(),
            1
        );
        assert_eq!(started.locations[0].line, Some(10));
    }
}
