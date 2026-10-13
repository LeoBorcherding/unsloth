//! One bounded public projection for live and persisted reported file effects.
//! No filesystem reads, private details decoding, or reconstruction from contents.
use super::{prefix, presentation};
use serde_json::{Value, json};

const MAX_FILES: usize = 16;
const MAX_HUNKS: usize = 32;
const MAX_LINES: usize = 256;
const MAX_LINE_BYTES: usize = 4096;
// The profile bound is composed with the complete result budget below.
const MAX_PROFILE_BYTES: usize = 3072;
const MAX_RESULT_BYTES: usize = super::MAX_ENTRY_BYTES - 512;

/// One final-result budget for live and saved rows. Reserve 512 bytes for the
/// journal/request envelope; that envelope must not change preview selection.
/// Exact identities and reported metadata are indivisible. If those alone exceed
/// the budget, retain them rather than silently replacing the effect with a notice.
/// Native entry-read and transport frame limits still bound the input/output.
pub(super) fn finish(row: &mut Value, profile: Option<&presentation::ToolOutputProfile>) {
    let tool = &mut row["tool"];
    tool["output_profile"] = project(profile);
    let public = tool["output"].as_str().unwrap().to_owned();
    let (value, clipped) = prefix(&public, 512);
    tool["output"] = json!(value);
    tool["clipped"] = json!(tool["clipped"] == true || clipped);

    // Remove trailing preview lines only, never file identities, totals or flags.
    while result_bytes(tool) > MAX_RESULT_BYTES && trim_line(&mut tool["output_profile"]) {}
    if result_bytes(tool) > MAX_RESULT_BYTES {
        // Escaping can turn a 512-byte public prefix into several KiB. Select a
        // UTF-8 prefix against serialized bytes, not unescaped source length.
        let public = tool["output"].as_str().unwrap().to_owned();
        let (mut low, mut high) = (0, public.len());
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            tool["output"] = json!(prefix(&public, middle).0);
            if result_bytes(tool) <= MAX_RESULT_BYTES {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        tool["output"] = json!(prefix(&public, low).0);
        tool["clipped"] = json!(true);
    }
}

fn result_bytes(tool: &Value) -> usize {
    let mut canonical = tool.clone();
    canonical["historical"] = json!(false);
    canonical["request_id"] = Value::Null;
    serde_json::to_vec(&canonical).unwrap().len()
}

fn trim_line(profile: &mut Value) -> bool {
    let Some(files) = profile.get_mut("files").and_then(Value::as_array_mut) else {
        return false;
    };
    for file in files.iter_mut().rev() {
        let hunks = file["hunks"].as_array_mut().unwrap();
        if let Some(hunk) = hunks.last_mut() {
            let lines = hunk["lines"].as_array_mut().unwrap();
            lines.pop();
            if lines.is_empty() {
                hunks.pop();
            }
            file["truncated"] = json!(true);
            profile["truncated"] = json!(true);
            return true;
        }
    }
    false
}

pub(super) fn project(profile: Option<&presentation::ToolOutputProfile>) -> Value {
    let Some(presentation::ToolOutputProfile::FileChange(profile)) = profile else {
        return Value::Null;
    };
    let mut result = json!({"kind":"file_change","files":[],"truncated":false,
        "omitted_files":profile.files.len()});
    let mut lines_left = MAX_LINES;
    for file in profile.files.iter().take(MAX_FILES) {
        let unavailable = file.unavailable
            || (!file.binary
                && file.hunks.is_empty()
                && (file.additions != Some(0) || file.deletions != Some(0)));
        let mut record = json!({"path":file.path,"status":file.status,
            "additions":file.additions,"deletions":file.deletions,"replacements":file.replacements,
            "binary":file.binary,"partial":file.partial,"truncated":file.truncated,
            "unavailable":unavailable,"hunks":[]});
        // Exact identities are never shortened. Omit an oversized file as a whole.
        result["files"].as_array_mut().unwrap().push(record.clone());
        if serde_json::to_vec(&result).unwrap().len() > MAX_PROFILE_BYTES {
            result["files"].as_array_mut().unwrap().pop();
            break;
        }
        let index = result["files"].as_array().unwrap().len() - 1;
        let mut clipped = false;
        if !file.binary && !unavailable {
            'hunks: for hunk in file.hunks.iter().take(MAX_HUNKS) {
                record["hunks"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"lines":[]}));
                let hunk_index = record["hunks"].as_array().unwrap().len() - 1;
                for line in &hunk.lines {
                    if lines_left == 0 {
                        clipped = true;
                        break 'hunks;
                    }
                    let (content, cut) = prefix(&line.content, MAX_LINE_BYTES);
                    record["hunks"][hunk_index]["lines"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!({
                        "old_line":line.old_line,"new_line":line.new_line,
                        "kind":line.kind,"content":content}));
                    result["files"][index] = record.clone();
                    if serde_json::to_vec(&result).unwrap().len() > MAX_PROFILE_BYTES {
                        record["hunks"][hunk_index]["lines"]
                            .as_array_mut()
                            .unwrap()
                            .pop();
                        clipped = true;
                        break 'hunks;
                    }
                    lines_left -= 1;
                    clipped |= cut;
                }
            }
            clipped |= file.hunks.len() > MAX_HUNKS;
        }
        // Empty hunks carry no line information, including a rejected first line.
        record["hunks"]
            .as_array_mut()
            .unwrap()
            .retain(|hunk| !hunk["lines"].as_array().unwrap().is_empty());
        record["truncated"] = json!(file.truncated || clipped);
        result["files"][index] = record;
        result["truncated"] = json!(result["truncated"] == true || file.truncated || clipped);
    }
    let omitted = profile.files.len() - result["files"].as_array().unwrap().len();
    result["omitted_files"] = json!(omitted);
    result["truncated"] = json!(result["truncated"] == true || omitted > 0);
    result
}
