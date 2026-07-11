use serde::{Deserialize, Serialize};
use serde_json::Value;

// ─── Tool result ─────────────────────────────────────────────────────────────

/// Recoverable anchors preserved when tool output is compacted.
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

impl RetrievalAnchor {
    /// Returns a compact model-facing anchor line.
    #[must_use]
    pub fn compact_line(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(label) = self.label.as_deref().filter(|label| !label.is_empty()) {
            parts.push(label.to_string());
        }
        if let Some(read_path) = self.read_hint() {
            parts.push(format!("read_file: {read_path}"));
        }

        (!parts.is_empty()).then(|| parts.join("; "))
    }

    /// Returns the file-read hint for this anchor.
    #[must_use]
    pub fn read_hint(&self) -> Option<String> {
        let path = self.read_path.as_deref().filter(|path| !path.is_empty())?;
        Some(match (self.start_line, self.end_line) {
            (Some(start), Some(end)) if start != end => format!("{path}:{start}-{end}"),
            (Some(line), _) | (_, Some(line)) => format!("{path}:{line}"),
            (None, None) => path.to_string(),
        })
    }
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeFile {
    pub path: String,
    pub status: FileChangeStatus,
    pub additions: u64,
    pub deletions: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replacements: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hunks: Vec<FileChangeHunk>,
}

impl FileChangeFile {
    /// Builds a file-change summary from old and new text.
    #[must_use]
    pub fn from_text_diff(
        path: impl Into<String>,
        status: FileChangeStatus,
        old: &str,
        new: &str,
        replacements: Option<u64>,
        context_lines: usize,
    ) -> Self {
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
            additions: u64::try_from(additions).unwrap_or(u64::MAX),
            deletions: u64::try_from(deletions).unwrap_or(u64::MAX),
            replacements,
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
    pub timeout_seconds: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(default)]
    pub background: bool,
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
            timeout_seconds: metadata.get("timeoutSeconds").and_then(Value::as_u64),
            cwd: metadata
                .get("cwd")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            new_cwd: metadata
                .get("newCwd")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            duration_ms: metadata.get("duration_ms").and_then(Value::as_u64),
            background: metadata
                .get("background")
                .and_then(Value::as_bool)
                .unwrap_or(false),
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
    pub include_anchors: bool,
    pub file_hash: String,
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

impl FileReadProfile {
    /// Returns the first file entry in this read, if any.
    #[must_use]
    pub fn first_file(&self) -> Option<&FileReadEntry> {
        self.files.first()
    }

    /// Returns true when all file entries were full-file reads.
    #[must_use]
    pub fn is_full_file_read(&self) -> bool {
        !self.files.is_empty()
            && self.files.iter().all(|file| {
                file.requested_start_line.is_none() && file.requested_end_line.is_none()
            })
    }

    /// Returns true when at least one file entry used line anchors.
    #[must_use]
    pub fn includes_anchors(&self) -> bool {
        self.files.iter().any(|file| file.include_anchors)
    }
}

impl ToolOutputProfile {
    pub const DETAILS_KEY: &'static str = "output_profile";

    /// Returns true when this profile carries no structured compaction data.
    #[must_use]
    pub const fn is_generic(&self) -> bool {
        matches!(self, Self::Generic)
    }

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

    /// Returns a compact replacement preserving recovery instructions.
    #[must_use]
    pub fn compact_replacement(&self, tool_name: &str, max_anchors: usize) -> Option<String> {
        match self {
            Self::Generic => None,
            Self::FileRead(profile) => Some(compact_file_read(profile)),
            Self::FileChange(profile) => Some(compact_file_change(profile)),
            Self::Retrieval(profile) => Some(compact_retrieval(tool_name, profile, max_anchors)),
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

fn compact_file_read(profile: &FileReadProfile) -> String {
    let anchors = profile.files.iter().any(|file| file.include_anchors);
    let hints = profile
        .files
        .iter()
        .map(|file| {
            RetrievalAnchor {
                label: None,
                read_path: Some(file.path.clone()),
                start_line: file.start_line,
                end_line: file.end_line,
            }
            .read_hint()
            .unwrap_or_else(|| file.path.clone())
        })
        .collect::<Vec<_>>()
        .join(", ");
    let anchor = if hints.is_empty() {
        "unknown read_file result".to_string()
    } else {
        hints
    };
    if anchors {
        format!(
            "Anchored file content was compacted before model context: {anchor}.\nRecovery: do not repeat the same full read. Rerun read_file with start_line and end_line for the exact range needed, and keep include_anchors=true when you need current full-line anchors for edit_file."
        )
    } else {
        format!(
            "File content was compacted before model context: {anchor}.\nRecovery: do not repeat the same full read. Rerun read_file with start_line and end_line for the exact range needed; use search first if you need line numbers. Do not claim these contents were inspected until that specific range is visible."
        )
    }
}

fn compact_file_change(profile: &FileChangeProfile) -> String {
    let changed = profile.files.len();
    let paths = profile
        .files
        .iter()
        .map(|file| file.path.as_str())
        .take(5)
        .collect::<Vec<_>>()
        .join(", ");
    let suffix = if changed > 5 { ", ..." } else { "" };
    let target = if paths.is_empty() {
        "no file paths".to_string()
    } else {
        format!("{paths}{suffix}")
    };
    format!(
        "File changes compacted: {changed} file(s), {target}.\nRecovery: inspect the changed file paths if the contents are needed again."
    )
}

fn compact_retrieval(tool_name: &str, profile: &RetrievalProfile, max_anchors: usize) -> String {
    let label = if tool_name.trim().is_empty() {
        "RetrievalSearch"
    } else {
        tool_name.trim()
    };
    let subject = profile.subject.trim();
    let counts = match (profile.total, profile.shown) {
        (Some(total), Some(shown)) => format!(" total={total}; shown={shown}"),
        (Some(total), None) => format!(" total={total}"),
        (None, Some(shown)) => format!(" shown={shown}"),
        (None, None) => String::new(),
    };
    let mut summary_parts = Vec::new();
    if !subject.is_empty() {
        summary_parts.push(subject.to_string());
    }
    if !counts.trim().is_empty() {
        summary_parts.push(counts.trim().to_string());
    }
    let mut lines = if summary_parts.is_empty() {
        vec![format!("{label} compacted.")]
    } else {
        vec![format!("{label} compacted: {}.", summary_parts.join("; "))]
    };

    for anchor in profile
        .anchors
        .iter()
        .filter_map(RetrievalAnchor::compact_line)
        .take(max_anchors)
    {
        if !lines.iter().any(|line| line == &anchor) {
            lines.push(anchor);
        }
    }

    let retry = format!("rerun {tool_name} with a narrower query");
    lines.push(format!(
        "Recovery: narrow the request with the shown path/scope, read_file the referenced path/range, or {retry}."
    ));
    lines.join("\n")
}
