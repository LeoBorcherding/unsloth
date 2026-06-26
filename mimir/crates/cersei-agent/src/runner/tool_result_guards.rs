use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;

use cersei_tools::{
    FileChangeProfile, ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile,
    ToolPresentation, ToolResult, ToolRetryPolicy,
};
use sha2::{Digest, Sha256};

use super::tool_state::{ToolExecutionState, VisibleAnchorWordsByPath};

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;

pub(super) fn read_before_edit_preflight(
    visible_anchor_words: &VisibleAnchorWordsByPath,
    runtime_anchor_paths: &HashSet<String>,
    tool_ctx: &ToolContext,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> Option<ToolResult> {
    if tool_name == cersei_tools::tool_names::EDIT_FILE {
        return anchored_read_before_edit_preflight(
            visible_anchor_words,
            runtime_anchor_paths,
            tool_ctx,
            tool_input,
        );
    }
    None
}

fn anchored_read_before_edit_preflight(
    visible_anchor_words: &VisibleAnchorWordsByPath,
    runtime_anchor_paths: &HashSet<String>,
    tool_ctx: &ToolContext,
    tool_input: &serde_json::Value,
) -> Option<ToolResult> {
    let files = tool_input
        .get("files")
        .and_then(serde_json::Value::as_array)?;
    for file in files {
        let Some(path) = file.get("path").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let resolved_path = cersei_tools::permissions::resolve_path(path, &tool_ctx.working_dir);
        if !resolved_path.exists() {
            continue;
        }
        let resolved_key = tool_path_key(
            resolved_path.to_string_lossy().as_ref(),
            &tool_ctx.working_dir,
        );
        let Some(visible_words) = visible_anchor_words.get(&resolved_key) else {
            return Some(read_required_error(path, true));
        };
        if let Some(error) = hidden_anchor_error(path, file, visible_words) {
            return Some(error);
        }
        if runtime_anchor_paths.contains(&resolved_key) {
            continue;
        }
        return Some(read_required_error(path, false));
    }
    None
}

fn read_required_error(path: &str, mention_visibility: bool) -> ToolResult {
    let guidance = if mention_visibility {
        format!(
            "Call read_file on `{path}` with include_anchors=true before retrying edit_file. Do not retry the same edit_file call unchanged; once anchors are current and visible, batch only independent non-overlapping edits you are confident about."
        )
    } else {
        format!(
            "Call read_file on `{path}` with include_anchors=true before retrying edit_file. Do not retry the same edit_file call unchanged; once anchors are current, batch only independent non-overlapping edits you are confident about."
        )
    };
    ToolResult::error(format!(
        "read_file {path} with include_anchors=true before using edit_file."
    ))
    .with_retry_policy(ToolRetryPolicy::ContractRejected)
    .with_model_guidance(guidance)
    .with_presentation(
        ToolPresentation::new(ToolDisplayKind::FileChange)
            .with_labels(ToolDisplayLabels::new().error("edit_file needs anchored read first"))
            .with_summary(path),
    )
}

fn hidden_anchor_error(
    path: &str,
    file_input: &serde_json::Value,
    visible_words: &std::collections::HashSet<String>,
) -> Option<ToolResult> {
    for anchor in file_anchor_values(file_input) {
        let Ok(parsed) = cersei_tools::line_anchors::parse_raw_anchor(&anchor) else {
            continue;
        };
        if visible_words.contains(&parsed.word) {
            continue;
        }
        return Some(
            ToolResult::error(format!(
                "edit_file anchor {} for {path} was not visible in the current model context.",
                parsed.word
            ))
            .with_retry_policy(ToolRetryPolicy::ContractRejected)
            .with_model_guidance(format!(
                "Rerun read_file on `{path}` with include_anchors=true for the exact affected range before retrying edit_file. Use only anchors from the latest visible read_file or edit_file output."
            ))
            .with_presentation(
                ToolPresentation::new(ToolDisplayKind::FileChange)
                    .with_labels(ToolDisplayLabels::new().error("edit_file needs visible anchors"))
                    .with_summary(path),
            ),
        );
    }
    None
}

fn file_anchor_values(file_input: &serde_json::Value) -> impl Iterator<Item = String> + '_ {
    file_input
        .get("edits")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|edit| {
            let anchor = edit.get("anchor").and_then(serde_json::Value::as_str)?;
            Some(
                std::iter::once(anchor).chain(
                    (edit.get("edit_type").and_then(serde_json::Value::as_str) == Some("replace"))
                        .then(|| edit.get("end_anchor").and_then(serde_json::Value::as_str))
                        .flatten(),
                ),
            )
        })
        .flatten()
        .map(ToString::to_string)
}

pub(super) fn record_visible_anchor_observation(
    state: &mut ToolExecutionState,
    tool_name: &str,
    result: &ToolResult,
    visible_content: &str,
) {
    if result.is_error {
        return;
    }

    match &result.output_profile {
        ToolOutputProfile::FileRead(profile)
            if tool_name == cersei_tools::tool_names::READ_FILE =>
        {
            if model_visible_read_matches_profile(profile, visible_content) {
                record_read_file_anchor_words(state, profile, visible_content);
            }
        }
        ToolOutputProfile::FileChange(profile)
            if tool_name == cersei_tools::tool_names::EDIT_FILE =>
        {
            record_file_change_anchor_words(state, profile, visible_content);
        }
        ToolOutputProfile::Generic
        | ToolOutputProfile::Retrieval(_)
        | ToolOutputProfile::FileRead(_)
        | ToolOutputProfile::FileChange(_) => {}
    }
}

fn record_read_file_anchor_words(
    state: &mut ToolExecutionState,
    profile: &cersei_tools::FileReadProfile,
    visible_content: &str,
) {
    let anchor_words_by_path = super::context::visible_anchor_words_by_path(visible_content);
    for file in profile.files.iter().filter(|file| file.include_anchors) {
        let Some(anchor_words) = anchor_words_by_path.get(&file.path) else {
            continue;
        };
        if anchor_words.is_empty() {
            continue;
        }
        let resolved =
            cersei_tools::permissions::resolve_path(&file.path, &state.tool_ctx.working_dir);
        state.visible_anchor_words.insert(
            tool_path_key(
                resolved.to_string_lossy().as_ref(),
                &state.tool_ctx.working_dir,
            ),
            anchor_words.clone(),
        );
    }
}

fn record_file_change_anchor_words(
    state: &mut ToolExecutionState,
    profile: &FileChangeProfile,
    visible_content: &str,
) {
    let anchor_words_by_path =
        super::context::visible_anchor_words_for_file_change(profile, visible_content);
    for (path, anchor_words) in anchor_words_by_path {
        if anchor_words.is_empty() {
            continue;
        }
        let resolved = cersei_tools::permissions::resolve_path(&path, &state.tool_ctx.working_dir);
        state.visible_anchor_words.insert(
            tool_path_key(
                resolved.to_string_lossy().as_ref(),
                &state.tool_ctx.working_dir,
            ),
            anchor_words,
        );
    }
}

pub(super) fn model_visible_read_matches_profile(
    profile: &cersei_tools::FileReadProfile,
    visible_content: &str,
) -> bool {
    profile.includes_anchors()
        && profile.content_fingerprint == sha256_hex(visible_content.as_bytes())
}

fn is_file_read_tool(tool_name: &str) -> bool {
    tool_name == cersei_tools::tool_names::READ_FILE
}

pub(super) fn annotate_tool_error_counts(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &mut ToolResult,
) {
    let key = tool_error_count_key(tool_name, tool_input, &state.tool_ctx.working_dir);
    if !result.is_error {
        state.tool_error_counts.remove(&key);
        return;
    }

    match result.retry_policy {
        ToolRetryPolicy::Retryable => {
            let count = state.tool_error_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            let remaining = MAX_TOOL_ERRORS_PER_TOOL.saturating_sub(*count);
            let guidance = if is_file_read_tool(tool_name) && *count >= 2 {
                format!(
                    "Tool '{tool_name}' failed {count} time(s) with the same paths/range. {remaining} attempts remaining. Do not retry this exact paths/range again; correct the path set or line range before calling '{tool_name}' again."
                )
            } else {
                format!(
                    "Tool '{tool_name}' failed {count} time(s). {remaining} attempts remaining. Analyze the error and try a different approach."
                )
            };
            append_model_guidance(result, guidance);
        }
        ToolRetryPolicy::ContractRejected if tool_name == cersei_tools::tool_names::EDIT_FILE => {
            let count = state.tool_error_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            append_model_guidance(
                result,
                format!(
                    "Tool '{tool_name}' rejected the call contract {count} time(s). Use corrected arguments or refresh anchors; do not retry the same call unchanged."
                ),
            );
            if *count >= 2 {
                append_model_guidance(
                    result,
                    edit_file_recovery_guidance(tool_input, result, *count, &state.tool_ctx),
                );
            }
        }
        ToolRetryPolicy::ContractRejected => {
            state.tool_error_counts.remove(&key);
            append_model_guidance(
                result,
                format!(
                    "Tool '{tool_name}' rejected the call contract. Use the tool's requested prerequisite or corrected arguments; do not retry the same call unchanged."
                ),
            );
        }
        ToolRetryPolicy::PolicyDenied => {
            state.tool_error_counts.remove(&key);
            append_model_guidance(
                result,
                format!(
                    "Tool '{tool_name}' is unavailable in the current mode or policy. Use a visible allowed tool instead."
                ),
            );
        }
    }
}

fn append_model_guidance(result: &mut ToolResult, guidance: String) {
    result.model_guidance = match result.model_guidance.take() {
        Some(existing) if !existing.trim().is_empty() => Some(format!("{existing}\n{guidance}")),
        _ => Some(guidance),
    };
}

fn edit_file_recovery_guidance(
    tool_input: &serde_json::Value,
    result: &ToolResult,
    count: u32,
    tool_ctx: &ToolContext,
) -> String {
    if edit_file_shape_is_bad(tool_input) {
        return format!(
            "Repeated malformed edit_file call ({count} failures). Required JSON shape: {{\"files\":[{{\"path\":\"src/lib.rs\",\"edits\":[{{\"edit_type\":\"replace\",\"anchor\":\"Beacon§old line\",\"end_anchor\":\"Beacon§old line\",\"text\":\"new line\"}}]}}]}}. The top-level `files` value must be an array, each file must include `path`, and each edit must include `edit_type`, `anchor`, and `text`."
        );
    }

    if edit_file_anchor_schema_is_bad(tool_input, result) {
        return "Repeated edit_file anchor/schema failure. Anchors and end_anchor must each be exactly one full Anchor§line from the latest anchored read. For a full rewrite, use write_to_file with complete final content; otherwise split the work into smaller anchored edits."
            .to_string();
    }

    if edit_file_anchor_state_is_missing(tool_input, result, tool_ctx) {
        return "Repeated edit_file anchor failure. Rerun read_file for the affected file or exact range with include_anchors=true before retrying edit_file so the model has the latest anchors."
            .to_string();
    }

    "Repeated edit_file contract failure. Rerun read_file for the latest affected range with include_anchors=true, then retry with smaller non-overlapping edits or use write_to_file for a complete file rewrite."
        .to_string()
}

fn edit_file_shape_is_bad(tool_input: &serde_json::Value) -> bool {
    let Some(files) = tool_input
        .get("files")
        .and_then(serde_json::Value::as_array)
    else {
        return true;
    };
    files.iter().any(|file| {
        file.get("path")
            .and_then(serde_json::Value::as_str)
            .is_none()
            || file
                .get("edits")
                .and_then(serde_json::Value::as_array)
                .is_none()
    })
}

fn edit_file_anchor_state_is_missing(
    tool_input: &serde_json::Value,
    result: &ToolResult,
    tool_ctx: &ToolContext,
) -> bool {
    let content = result.content.to_lowercase();
    if content.contains("missing anchored read")
        || content.contains("include_anchors=true")
        || content.contains("not found in the file")
        || content.contains("line content does not match")
    {
        return true;
    }

    edit_file_paths(tool_input).any(|path| {
        let resolved = cersei_tools::permissions::resolve_path(&path, &tool_ctx.working_dir);
        !tool_ctx
            .tool_runtime
            .has_line_anchor_state(&tool_ctx.session_id, &resolved)
    })
}

fn edit_file_anchor_schema_is_bad(tool_input: &serde_json::Value, result: &ToolResult) -> bool {
    let content = result.content.to_lowercase();
    content.contains("anchor is invalid")
        || content.contains("missing delimiter")
        || content.contains("contains a newline")
        || content.contains("invalid type")
        || edit_file_anchor_values(tool_input).any(|anchor| anchor.contains(['\n', '\r']))
}

fn edit_file_paths(tool_input: &serde_json::Value) -> impl Iterator<Item = String> + '_ {
    tool_input
        .get("files")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|file| file.get("path").and_then(serde_json::Value::as_str))
        .map(ToString::to_string)
}

fn edit_file_anchor_values(tool_input: &serde_json::Value) -> impl Iterator<Item = String> + '_ {
    tool_input
        .get("files")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|file| file.get("edits").and_then(serde_json::Value::as_array))
        .flatten()
        .flat_map(|edit| {
            ["anchor", "end_anchor"]
                .into_iter()
                .filter_map(|field| edit.get(field).and_then(serde_json::Value::as_str))
        })
        .map(ToString::to_string)
}

fn tool_error_count_key(
    tool_name: &str,
    tool_input: &serde_json::Value,
    working_dir: &Path,
) -> String {
    if tool_name == cersei_tools::tool_names::EDIT_FILE
        && let Some(paths) = edit_file_input_paths_key(tool_input, working_dir)
    {
        return format!("{tool_name}:paths:{paths}:input:{tool_input}");
    }

    if let Some(path) = tool_input
        .get("file_path")
        .or_else(|| tool_input.get("path"))
        .and_then(serde_json::Value::as_str)
    {
        return format!("{tool_name}:path:{}", tool_path_key(path, working_dir));
    }

    let input = serde_json::to_string(tool_input).unwrap_or_else(|_| tool_input.to_string());
    format!("{tool_name}:input:{input}")
}

fn edit_file_input_paths_key(tool_input: &serde_json::Value, working_dir: &Path) -> Option<String> {
    let files = tool_input.get("files")?.as_array()?;
    let mut paths = files
        .iter()
        .filter_map(|file| file.get("path").and_then(serde_json::Value::as_str))
        .map(|path| tool_path_key(path, working_dir))
        .collect::<Vec<_>>();
    if paths.is_empty() {
        return None;
    }
    paths.sort();
    Some(paths.join("|"))
}

pub(super) fn tool_path_key(path: &str, working_dir: &Path) -> String {
    let resolved = cersei_tools::permissions::resolve_path(path, working_dir);
    let canonical = resolved.canonicalize().unwrap_or(resolved);
    canonical.to_string_lossy().replace('\\', "/")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(output, "{byte:02x}");
    }
    output
}
