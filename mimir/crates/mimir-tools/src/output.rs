use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum aggregate bytes retained for complete before/after file contents.
pub const MAX_FILE_CHANGE_CONTENT_BYTES: usize = 64 * 1024;

// ─── Tool result ─────────────────────────────────────────────────────────────

/// Recoverable anchors preserved in structured retrieval metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievalAnchor {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
}

/// Structured summary of a retrieval result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievalProfile {
    pub subject: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shown: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchors: Vec<RetrievalAnchor>,
}

/// Structured summary of file changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FileChangeProfile {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<FileChangeFile>,
}

impl FileChangeProfile {
    /// Creates a profile for one changed file.
    #[must_use]
    pub fn single(file: FileChangeFile) -> Self {
        Self { files: vec![file] }
    }
}

/// Structured summary of one changed file.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent serialized flags of a wire record; each defaults separately"
)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeFile {
    pub path: String,
    pub status: FileChangeStatus,
    /// Supplied total counts. None means unavailable, never zero.
    pub additions: Option<u64>,
    pub deletions: Option<u64>,
    #[serde(default)]
    pub binary: bool,
    /// The producer supplied only a partial record of the change.
    #[serde(default)]
    pub partial: bool,
    /// The producer clipped retained diff content.
    #[serde(default)]
    pub truncated: bool,
    /// No textual diff is available (independently of counts).
    #[serde(default)]
    pub unavailable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replacements: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complete: Option<FileChangeContents>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hunks: Vec<FileChangeHunk>,
}

impl FileChangeFile {
    /// Builds a file-change summary from old and new text.
    ///
    /// Complete contents are retained only when their aggregate size is within
    /// [`MAX_FILE_CHANGE_CONTENT_BYTES`] and they agree with `status`.
    #[must_use]
    pub fn from_text_diff(
        path: impl Into<String>,
        status: FileChangeStatus,
        old: &str,
        new: &str,
        replacements: Option<u64>,
        context_lines: usize,
    ) -> Self {
        let complete = FileChangeContents::bounded(status, old, new);
        let hunks = crate::tool_primitives::diff::hunked_line_diff(old, new, context_lines)
            .into_iter()
            .map(|lines| FileChangeHunk {
                lines: lines.into_iter().map(FileChangeLine::from).collect(),
            })
            .collect::<Vec<_>>();
        let additions = hunks
            .iter()
            .flat_map(|hunk| &hunk.lines)
            .filter(|line| line.kind == FileChangeLineKind::Added)
            .count();
        let deletions = hunks
            .iter()
            .flat_map(|hunk| &hunk.lines)
            .filter(|line| line.kind == FileChangeLineKind::Removed)
            .count();
        Self {
            path: path.into(),
            status,
            additions: Some(u64::try_from(additions).unwrap_or(u64::MAX)),
            deletions: Some(u64::try_from(deletions).unwrap_or(u64::MAX)),
            binary: false,
            partial: false,
            truncated: false,
            unavailable: false,
            replacements,
            complete,
            hunks,
        }
    }
}

/// Final state of a changed file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileChangeStatus {
    Created,
    Updated,
    Deleted,
}

/// Bounded complete contents for one file operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeContents {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_text: Option<String>,
    pub new_text: String,
}

impl FileChangeContents {
    fn bounded(status: FileChangeStatus, old: &str, new: &str) -> Option<Self> {
        if old.len().saturating_add(new.len()) > MAX_FILE_CHANGE_CONTENT_BYTES {
            return None;
        }
        let old_text = match status {
            FileChangeStatus::Created if old.is_empty() => None,
            FileChangeStatus::Updated => Some(old.to_string()),
            FileChangeStatus::Deleted if new.is_empty() => Some(old.to_string()),
            FileChangeStatus::Created | FileChangeStatus::Deleted => return None,
        };
        Some(Self {
            old_text,
            new_text: new.to_string(),
        })
    }
}

/// Structured hunk in a file change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FileChangeHunk {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lines: Vec<FileChangeLine>,
}

/// One line in a file-change hunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeLine {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_line: Option<u64>,
    pub kind: FileChangeLineKind,
    pub content: String,
}

impl From<crate::tool_primitives::diff::DiffLine> for FileChangeLine {
    fn from(line: crate::tool_primitives::diff::DiffLine) -> Self {
        let kind = match line.tag {
            crate::tool_primitives::diff::ChangeTag::Added => FileChangeLineKind::Added,
            crate::tool_primitives::diff::ChangeTag::Removed => FileChangeLineKind::Removed,
            crate::tool_primitives::diff::ChangeTag::Unchanged => FileChangeLineKind::Context,
        };

        Self {
            old_line: line.old_line_u64(),
            new_line: line.new_line_u64(),
            kind,
            content: line.content,
        }
    }
}

/// Kind of line in a file-change hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileChangeLineKind {
    Context,
    Added,
    Removed,
}

/// Why a retained-terminal shell call stopped waiting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellWaitOutcome {
    Yielded,
    WaitExpired,
    ProcessExited,
    Cancelled,
}

impl ShellWaitOutcome {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Yielded => "yielded",
            Self::WaitExpired => "wait_expired",
            Self::ProcessExited => "process_exited",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "yielded" => Some(Self::Yielded),
            "wait_expired" => Some(Self::WaitExpired),
            "process_exited" => Some(Self::ProcessExited),
            "cancelled" => Some(Self::Cancelled),
            _ => None,
        }
    }
}

/// Typed execution facts emitted by the shell tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShellExecutionMetadata {
    pub command: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub timed_out: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_timeout_seconds: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub launch_id: Option<uuid::Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_empty: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<crate::RetainedTerminalStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wait_outcome: Option<ShellWaitOutcome>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_yield_time_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_yield_time_ms: Option<u64>,
}

impl ShellExecutionMetadata {
    pub const DETAILS_KEY: &'static str = "shell_execution";

    /// Reads typed shell facts from the shell tool's raw metadata.
    #[must_use]
    pub fn from_metadata(metadata: &Value) -> Option<Self> {
        Some(Self {
            command: metadata.get("command")?.as_str()?.to_string(),
            exit_code: metadata
                .get("exitCode")
                .and_then(Value::as_i64)
                .and_then(|value| i32::try_from(value).ok()),
            timed_out: metadata
                .get("timedOut")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            requested_timeout_seconds: metadata
                .get("requestedTimeoutSeconds")
                .and_then(Value::as_u64),
            cwd: metadata
                .get("cwd")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            new_cwd: metadata
                .get("newCwd")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            duration_ms: metadata.get("duration_ms").and_then(Value::as_u64),
            session_id: metadata
                .get("sessionId")
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok()),
            launch_id: metadata
                .get("launchId")
                .and_then(Value::as_str)
                .and_then(|id| id.parse().ok()),
            output_empty: metadata.get("outputEmpty").and_then(Value::as_bool),
            status: metadata
                .get("status")
                .and_then(Value::as_str)
                .and_then(crate::RetainedTerminalStatus::from_str),
            wait_outcome: metadata
                .get("waitOutcome")
                .and_then(Value::as_str)
                .and_then(ShellWaitOutcome::parse),
            requested_yield_time_ms: metadata.get("requestedYieldTimeMs").and_then(Value::as_u64),
            effective_yield_time_ms: metadata.get("effectiveYieldTimeMs").and_then(Value::as_u64),
        })
    }

    /// Reads typed shell facts persisted in tool-result details.
    #[must_use]
    pub fn from_details(details: &Value) -> Option<Self> {
        serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()
    }

    /// Writes typed shell facts into tool-result details.
    pub fn write_to_details(&self, details: &mut Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(value) = serde_json::to_value(self)
        {
            map.insert(Self::DETAILS_KEY.to_string(), value);
        }
    }
}

/// Typed output profile for a tool result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "profile", rename_all = "snake_case")]
pub enum ToolOutputProfile {
    #[default]
    Generic,
    FileRead(FileReadProfile),
    FileChange(FileChangeProfile),
    Retrieval(RetrievalProfile),
}

/// Structured metadata for one `read_file` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileReadProfile {
    pub files: Vec<FileReadEntry>,
    pub content_fingerprint: String,
}

/// Structured metadata for one file in a `read_file` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileReadEntry {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
    pub total_lines: u64,
    pub lines_returned: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_end_line: Option<u64>,
    pub content_fingerprint: String,
}

impl ToolOutputProfile {
    pub const DETAILS_KEY: &'static str = "output_profile";

    /// Reads a profile previously stored in tool-result details.
    #[must_use]
    pub fn from_details(details: &Value) -> Option<Self> {
        serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()
    }

    /// Writes this profile into a details object.
    pub fn write_to_details(&self, details: &mut Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(profile) = serde_json::to_value(self)
        {
            map.insert(Self::DETAILS_KEY.to_string(), profile);
        }
    }

    /// Stable label for diagnostics.
    #[must_use]
    pub const fn diagnostic_kind(&self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::FileRead(_) => "file_read",
            Self::FileChange(_) => "file_change",
            Self::Retrieval(_) => "retrieval",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_file_contents_cover_operations_and_round_trip() {
        let cases = [
            (FileChangeStatus::Created, "", "created\n", None),
            (FileChangeStatus::Updated, "old\n", "new\n", Some("old\n")),
            (
                FileChangeStatus::Deleted,
                "deleted\n",
                "",
                Some("deleted\n"),
            ),
        ];

        for (status, old, new, expected_old) in cases {
            let profile = ToolOutputProfile::FileChange(FileChangeProfile::single(
                FileChangeFile::from_text_diff("file.txt", status, old, new, None, 1),
            ));
            let mut details = Value::Null;
            profile.write_to_details(&mut details);
            let restored = ToolOutputProfile::from_details(&details)
                .expect("serialized profile should deserialize");
            let ToolOutputProfile::FileChange(restored) = restored else {
                panic!("restored profile should remain a file change");
            };
            let contents = restored.files[0]
                .complete
                .as_ref()
                .expect("bounded complete contents should survive persistence");
            assert_eq!(contents.old_text.as_deref(), expected_old);
            assert_eq!(contents.new_text, new);
        }
    }
    #[test]
    fn complete_contents_live_on_file_without_synthetic_hunks() {
        let file =
            FileChangeFile::from_text_diff("empty.txt", FileChangeStatus::Created, "", "", None, 1);

        assert!(file.complete.is_some());
        assert!(file.hunks.is_empty());
        let serialized = serde_json::to_value(&file).expect("file change should serialize");
        assert!(serialized.get("complete").is_some());
        assert!(serialized.get("hunks").is_none());
    }

    #[test]
    fn persisted_legacy_counts_and_explicit_availability_round_trip() {
        let legacy = serde_json::json!({"output_profile": {"profile":"file_change", "files":[{
            "path":"exact/file.rs", "status":"updated", "additions":2, "deletions":1,
            "hunks":[{"lines":[{"kind":"added", "content":"reported", "new_line":3}]}]
        }]}, "generic":"preserved"});
        let ToolOutputProfile::FileChange(profile) =
            ToolOutputProfile::from_details(&legacy).unwrap()
        else {
            panic!("file change")
        };
        let file = &profile.files[0];
        assert_eq!(file.additions, Some(2));
        assert_eq!(file.deletions, Some(1));
        assert!(!(file.binary || file.partial || file.truncated || file.unavailable));
        let explicit = serde_json::json!({"output_profile": {"profile":"file_change", "files":[{
            "path":"asset.bin", "status":"updated", "additions":null, "deletions":null,
            "binary":true, "partial":true, "truncated":true, "unavailable":true
        }]}, "generic":"preserved"});
        let restored = ToolOutputProfile::from_details(&explicit).unwrap();
        let ToolOutputProfile::FileChange(profile) = &restored else {
            panic!("file change")
        };
        assert_eq!(profile.files[0].additions, None);
        assert_eq!(profile.files[0].deletions, None);
        assert!(
            profile.files[0].binary
                && profile.files[0].partial
                && profile.files[0].truncated
                && profile.files[0].unavailable
        );
        let mut details = explicit.clone();
        restored.write_to_details(&mut details);
        assert_eq!(details["generic"], "preserved");
        assert_eq!(ToolOutputProfile::from_details(&details), Some(restored));
    }

    #[test]
    fn oversized_complete_contents_are_not_retained() {
        let new = "x".repeat(MAX_FILE_CHANGE_CONTENT_BYTES + 1);
        let file = FileChangeFile::from_text_diff(
            "large.txt",
            FileChangeStatus::Created,
            "",
            &new,
            None,
            1,
        );

        assert!(file.complete.is_none());
    }
}
