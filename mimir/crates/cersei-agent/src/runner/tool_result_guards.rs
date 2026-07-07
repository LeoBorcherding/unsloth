use std::fmt::Write as _;
use std::path::Path;

use cersei_tools::{
    FileChangeProfile, RetrievalProfile, ToolOutputProfile, ToolResult, ToolResultState,
    ToolRetryPolicy,
};
use sha2::{Digest, Sha256};

use super::tool_state::ToolExecutionState;

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;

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
        ToolOutputProfile::Retrieval(profile) if tool_name == cersei_tools::tool_names::GREP => {
            record_retrieval_anchor_words(state, profile, visible_content);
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

fn record_retrieval_anchor_words(
    state: &mut ToolExecutionState,
    profile: &RetrievalProfile,
    visible_content: &str,
) {
    let anchor_words_by_path = super::context::visible_anchor_words_by_path(visible_content);
    for read_path in profile
        .anchors
        .iter()
        .filter_map(|anchor| anchor.read_path.as_deref())
    {
        let Some(anchor_words) = anchor_words_by_path.get(read_path) else {
            continue;
        };
        if anchor_words.is_empty() {
            continue;
        }
        let resolved =
            cersei_tools::permissions::resolve_path(read_path, &state.tool_ctx.working_dir);
        state.visible_anchor_words.insert(
            tool_path_key(
                resolved.to_string_lossy().as_ref(),
                &state.tool_ctx.working_dir,
            ),
            anchor_words.clone(),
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
                    edit_file_recovery_guidance(tool_input, result, *count),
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

pub(super) fn tool_outcome_guidance(tool_name: &str, result: &ToolResult) -> Option<String> {
    if !result.is_error && !tool_result_has_no_matches(result) {
        return None;
    }
    let guidance = result.model_guidance.as_deref()?.trim();
    if guidance.is_empty() {
        return None;
    }
    Some(format!("{tool_name}: {guidance}"))
}

fn tool_result_has_no_matches(result: &ToolResult) -> bool {
    result
        .presentation
        .as_ref()
        .is_some_and(|presentation| presentation.result_state == ToolResultState::NoMatches)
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
) -> String {
    if edit_file_shape_is_bad(tool_input) {
        return format!(
            "Repeated malformed edit_file call ({count} failures). Required JSON shape: {{\"files\":[{{\"path\":\"src/lib.rs\",\"edits\":[{{\"edit_type\":\"replace\",\"anchor\":\"Beacon§old line\",\"end_anchor\":\"Beacon§old line\",\"text\":\"new line\"}}]}}]}}. The top-level `files` value must be an array, each file must include `path`, and each edit must include `edit_type`, `anchor`, and `text`."
        );
    }

    if edit_file_anchor_schema_is_bad(tool_input, result) {
        return "Repeated edit_file anchor/schema failure. Anchors and end_anchor must each be exactly one full visible Anchor§line copied from anchored output. For a new file, use create with complete final content; otherwise split the work into smaller anchored edits."
            .to_string();
    }

    if edit_file_anchor_resolution_failed(result) {
        return "Repeated edit_file anchor failure. Rerun read_file for the affected file or exact range with include_anchors=true before retrying edit_file so the model can supply anchors whose word and line content match the current file."
            .to_string();
    }

    "Repeated edit_file contract failure. Rerun read_file for the affected range with include_anchors=true, then retry with smaller anchored edits or use create only when making a new file."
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

fn edit_file_anchor_resolution_failed(result: &ToolResult) -> bool {
    let content = result.content.to_lowercase();
    content.contains("include_anchors=true")
        || content.contains("not found in the file")
        || content.contains("line content does not match")
}

fn edit_file_anchor_schema_is_bad(tool_input: &serde_json::Value, result: &ToolResult) -> bool {
    let content = result.content.to_lowercase();
    content.contains("anchor is invalid")
        || content.contains("missing delimiter")
        || content.contains("contains a newline")
        || content.contains("invalid type")
        || edit_file_anchor_values(tool_input).any(|anchor| anchor.contains(['\n', '\r']))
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
