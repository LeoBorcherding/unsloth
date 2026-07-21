use std::{
    collections::HashSet,
    io::{Error, ErrorKind, Write as _},
    path::{Component, Path, PathBuf},
    time::Duration,
};

use cersei_tools::{
    FileChangeStatus, RetrievalProfile, ShellExecutionMetadata, ToolOutputProfile, ToolResult,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use tokio::io::AsyncWriteExt;

use crate::{Agent, ArtifactFilesystem};

pub(crate) fn open_artifact_filesystem(
    path: &Path,
    session_id: &str,
) -> std::io::Result<ArtifactFilesystem> {
    let root = ContainedDir::open(path, true)?
        .ok_or_else(|| artifact_path_error("artifact root could not be created"))?;
    let file = root.open_lock(ARTIFACT_LIFECYCLE_LOCK)?;
    fs2::FileExt::lock_shared(&file)?;
    root.ensure_still_named()?;

    match root.read(ARTIFACT_SESSION_MARKER) {
        Ok(marker) if marker == session_id.as_bytes() => {}
        Ok(_) => {
            return Err(artifact_path_error(
                "artifact root belongs to a different session",
            ));
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {
            fs2::FileExt::unlock(&file)?;
            fs2::FileExt::lock_exclusive(&file)?;
            match root.read(ARTIFACT_SESSION_MARKER) {
                Ok(marker) if marker == session_id.as_bytes() => {}
                Ok(_) => {
                    return Err(artifact_path_error(
                        "artifact root belongs to a different session",
                    ));
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    let mut marker = root.create_new(ARTIFACT_SESSION_MARKER)?;
                    marker.write_all(session_id.as_bytes())?;
                    marker.flush()?;
                    marker.sync_data()?;
                    root.validate_mutable_file(&marker)?;
                    root.sync()?;
                }
                Err(error) => return Err(error),
            }
        }
        Err(error) => return Err(error),
    }
    root.ensure_still_named()?;
    drop(file);
    Ok(ArtifactFilesystem { root })
}
use cersei_memory::contained_fs::ContainedDir;

const ARTIFACT_LIFECYCLE_LOCK: &str = ".lifecycle.lock";
const ARTIFACT_SESSION_MARKER: &str = ".session-id";

const ARTIFACT_ROOT: &str = "artifacts/tool-output";
const MAX_MODEL_TEXT_CHARS: usize = 20_000;
/// Why a model-visible result differs from the exact tool output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputReductionKind {
    /// A hard safety limit produced a transparent head/tail excerpt.
    GenericExcerpt,
}

impl OutputReductionKind {
    #[must_use]
    pub const fn is_excerpt(self) -> bool {
        true
    }
}

/// Provenance for one hard output bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputReduction {
    pub kind: OutputReductionKind,
    pub strategy: String,
    pub detail: String,
    pub original_bytes: u64,
    pub reduced_bytes: u64,
    pub lossy: bool,
}

impl OutputReduction {
    #[must_use]
    pub fn new(
        kind: OutputReductionKind,
        strategy: impl Into<String>,
        detail: impl Into<String>,
        original_bytes: usize,
        reduced_bytes: usize,
        lossy: bool,
    ) -> Self {
        Self {
            kind,
            strategy: strategy.into(),
            detail: detail.into(),
            original_bytes: usize_to_u64(original_bytes),
            reduced_bytes: usize_to_u64(reduced_bytes),
            lossy,
        }
    }

    #[must_use]
    pub const fn saved_bytes(&self) -> u64 {
        self.original_bytes.saturating_sub(self.reduced_bytes)
    }
}
// Retention is intentionally bounded so deterministic failure facts cannot become a second log.
const MAX_CRITICAL_FAILURE_LINES: usize = 32;
const MAX_CRITICAL_FAILURE_CHARS: usize = 8_000;

pub(crate) fn recover_pending_artifact_deletions(
    artifact_sessions_dir: &Path,
    transcript_dir: &Path,
) -> std::io::Result<usize> {
    let Some(artifact_sessions) = ContainedDir::open(artifact_sessions_dir, false)? else {
        return Ok(0);
    };
    let transcripts = ContainedDir::open(transcript_dir, false)?;
    let mut recovered = 0usize;

    for name in artifact_sessions.entry_names("")? {
        let Some(session_id) = name.to_str() else {
            continue;
        };
        if !cersei_memory::is_valid_session_id(session_id) {
            continue;
        }
        let root = match artifact_sessions.open_child(&name) {
            Ok(root) => root,
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::NotFound | ErrorKind::NotADirectory | ErrorKind::InvalidData
                ) =>
            {
                continue;
            }
            Err(error) => return Err(error),
        };
        let marker = match root.read(ARTIFACT_SESSION_MARKER) {
            Ok(marker) => marker,
            Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::InvalidData) => {
                continue;
            }
            Err(error) => return Err(error),
        };
        let tombstone = match root.metadata(".delete-pending") {
            Ok(tombstone) => tombstone,
            Err(error) if error.kind() == ErrorKind::InvalidData => continue,
            Err(error) => return Err(error),
        };
        if marker != session_id.as_bytes() || tombstone.is_none() {
            continue;
        }
        let filesystem = ArtifactFilesystem { root };
        let lifecycle = lock_artifact_lifecycle_blocking(&filesystem, true)?;
        let transcript_exists = transcripts
            .as_ref()
            .map(|root| root.metadata(format!("{session_id}.jsonl")))
            .transpose()?
            .flatten()
            .is_some();
        if transcript_exists {
            match filesystem.root.remove_file(".delete-pending") {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
            continue;
        }

        drop(lifecycle);
        match filesystem.root.remove_self() {
            Ok(()) => recovered = recovered.saturating_add(1),
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(recovered)
}

/// Result of one raw-artifact reachability cleanup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArtifactCleanupOutcome {
    pub deleted: usize,
    pub preserved: usize,
}

/// Availability of the rich transcript projection after session restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDisplayAvailability {
    Persisted,
    RawArtifactPreferred,
    CanonicalMessage,
}

/// User-facing tool output, independent from the model projection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDisplayProjection {
    pub text: String,
    pub availability: ToolDisplayAvailability,
}

/// One content-addressed copy of exact raw tool output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawOutputArtifact {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    #[serde(default)]
    pub publication_id: String,
}

/// Deterministic shell facts retained independently from reduced prose.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedShellFacts {
    pub command: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub timeout_seconds: Option<u64>,
    pub cwd: Option<String>,
    pub new_cwd: Option<String>,
    pub duration_ms: u64,
    pub background: bool,
}

/// One source read retained for later structural history compression.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedSourceRead {
    pub path: String,
    pub include_anchors: bool,
    pub start_line: Option<u64>,
    pub end_line: Option<u64>,
    pub total_lines: u64,
    pub content_fingerprint: String,
}

/// One changed path retained independently from rendered edit output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedFileChange {
    pub path: String,
    pub status: FileChangeStatus,
    pub additions: u64,
    pub deletions: u64,
    pub replacements: Option<u64>,
}

/// Failure state and bounded diagnostics retained from exact raw output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolFailureFacts {
    pub is_error: bool,
    pub retry_policy: String,
    pub critical_lines: Vec<String>,
}

/// Typed facts that structural history compression must retain deterministically.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolRetentionFacts {
    pub shell: Option<RetainedShellFacts>,
    pub source_reads: Vec<RetainedSourceRead>,
    pub file_changes: Vec<RetainedFileChange>,
    pub retrieval: Option<RetrievalProfile>,
    pub failure: ToolFailureFacts,
}

/// Complete transient projection for one raw tool execution result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOutputProjection {
    pub display: ToolDisplayProjection,
    pub model_text: String,
    pub raw_artifact: Option<RawOutputArtifact>,
    pub reductions: Vec<OutputReduction>,
    pub retention: ToolRetentionFacts,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PersistedToolOutputProjection {
    #[serde(skip_serializing_if = "Option::is_none")]
    display_fallback: Option<String>,
    display_availability: ToolDisplayAvailability,
    raw_artifact: Option<RawOutputArtifact>,
    reductions: Vec<OutputReduction>,
    retention: ToolRetentionFacts,
}

/// Source selected while restoring rich transcript output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoredToolDisplaySource {
    RawArtifact,
    PersistedDisplay,
    ModelProjection,
}

/// Resolved transcript text plus explicit fallback provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredToolDisplay {
    pub text: String,
    pub source: RestoredToolDisplaySource,
    pub artifact_path: Option<PathBuf>,
}

impl ToolOutputProjection {
    pub const DETAILS_KEY: &'static str = "tool_output_projection";

    /// Reads projection metadata using canonical tool-result message content.
    #[must_use]
    pub fn from_details(
        details: &serde_json::Value,
        model_text: impl Into<String>,
    ) -> Option<Self> {
        let persisted: PersistedToolOutputProjection =
            serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()?;
        let model_text = model_text.into();
        Some(Self {
            display: ToolDisplayProjection {
                text: persisted
                    .display_fallback
                    .unwrap_or_else(|| model_text.clone()),
                availability: persisted.display_availability,
            },
            model_text,
            raw_artifact: persisted.raw_artifact,
            reductions: persisted.reductions,
            retention: persisted.retention,
        })
    }

    /// Persists projection metadata without duplicating canonical model content.
    pub fn write_to_details(&self, details: &mut serde_json::Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        let (display_availability, display_fallback) =
            if self.display.availability == ToolDisplayAvailability::RawArtifactPreferred {
                (ToolDisplayAvailability::RawArtifactPreferred, None)
            } else if self.display.text.is_empty() || self.display.text == self.model_text {
                (ToolDisplayAvailability::CanonicalMessage, None)
            } else {
                (
                    ToolDisplayAvailability::Persisted,
                    Some(self.display.text.clone()),
                )
            };
        let persisted = PersistedToolOutputProjection {
            display_fallback,
            display_availability,
            raw_artifact: self.raw_artifact.clone(),
            reductions: self.reductions.clone(),
            retention: self.retention.clone(),
        };
        if let Some(map) = details.as_object_mut()
            && let Ok(value) = serde_json::to_value(persisted)
        {
            map.insert(Self::DETAILS_KEY.to_string(), value);
        }
    }

    /// Resolves rich restored display text, preferring the exact artifact when valid.
    #[must_use]
    pub fn restored_display_text(&self, artifact_root: Option<&Path>) -> RestoredToolDisplay {
        let root = artifact_root.and_then(|path| ContainedDir::open(path, false).ok().flatten());
        self.restored_display_text_from_root(root.as_ref())
    }

    fn restored_display_text_from_root(
        &self,
        artifact_root: Option<&ContainedDir>,
    ) -> RestoredToolDisplay {
        if self.display.availability == ToolDisplayAvailability::RawArtifactPreferred
            && let (Some(root), Some(artifact)) = (artifact_root, self.raw_artifact.as_ref())
            && let Some(VerifiedArtifact { path, bytes }) = verified_artifact(root, artifact)
            && let Ok(text) = String::from_utf8(bytes)
        {
            return RestoredToolDisplay {
                text,
                source: RestoredToolDisplaySource::RawArtifact,
                artifact_path: Some(path),
            };
        }
        if self.display.availability == ToolDisplayAvailability::Persisted {
            return RestoredToolDisplay {
                text: self.display.text.clone(),
                source: RestoredToolDisplaySource::PersistedDisplay,
                artifact_path: None,
            };
        }
        RestoredToolDisplay {
            text: self.model_text.clone(),
            source: RestoredToolDisplaySource::ModelProjection,
            artifact_path: None,
        }
    }

    fn runtime_model_text(&self, artifact_root: &ContainedDir) -> String {
        let Some(artifact) = self.raw_artifact.as_ref() else {
            return self.model_text.clone();
        };
        let persisted_hint = artifact_hint(artifact);
        let Some(runtime_hint) = runtime_artifact_hint_at_root(artifact_root, artifact) else {
            return self.model_text.clone();
        };
        let runtime_hint_chars = runtime_hint.chars().count();
        if runtime_hint_chars.saturating_add(2) >= MAX_MODEL_TEXT_CHARS {
            return self.model_text.clone();
        }
        let Some(hint_start) = self.model_text.find(&persisted_hint) else {
            return self.model_text.clone();
        };
        let mut body = self.model_text.clone();
        body.replace_range(hint_start..hint_start + persisted_hint.len(), "");
        let body_budget = MAX_MODEL_TEXT_CHARS - runtime_hint_chars - 2;
        let body = generic_excerpt(body.trim_end(), body_budget);
        format!("{body}\n\n{runtime_hint}")
    }
}

pub(in crate::runner) async fn project_tool_output(
    agent: &Agent,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) -> ToolOutputProjection {
    let raw = result.content.as_str();
    let retention = retention_facts(tool_name, tool_input, result, duration);
    if matches!(result.output_profile, ToolOutputProfile::FileRead(_))
        || raw.chars().count() <= MAX_MODEL_TEXT_CHARS
    {
        return unchanged_projection(raw, retention);
    }

    let Some(written_artifact) = write_raw_output_artifact(agent, raw).await else {
        return unavailable_artifact_projection(raw.to_string(), Vec::new(), retention);
    };

    let hint = artifact_hint(&written_artifact);
    let target = MAX_MODEL_TEXT_CHARS.saturating_sub(hint.chars().count().saturating_add(2));
    let excerpt = generic_excerpt(raw, target);
    let reduction = OutputReduction::new(
        OutputReductionKind::GenericExcerpt,
        "hard-excerpt",
        "hard per-result safety bound",
        raw.len(),
        excerpt.len(),
        true,
    );
    let model_text = format!("{}\n\n{hint}", excerpt.trim_end());
    debug_assert!(model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);

    ToolOutputProjection {
        display: ToolDisplayProjection {
            text: raw.to_string(),
            availability: ToolDisplayAvailability::RawArtifactPreferred,
        },
        model_text,
        raw_artifact: Some(written_artifact),
        reductions: vec![reduction],
        retention,
    }
}

fn unavailable_artifact_projection(
    model_text: String,
    mut reductions: Vec<OutputReduction>,
    retention: ToolRetentionFacts,
) -> ToolOutputProjection {
    const NOTICE: &str = "[Exact raw recovery is unavailable: this result exceeded the hard model-result budget and no raw-output artifact could be stored; the following text is a lossy bounded projection]";

    let body_budget = MAX_MODEL_TEXT_CHARS.saturating_sub(NOTICE.chars().count().saturating_add(2));
    let bounded = if model_text.chars().count() > body_budget {
        let excerpt = generic_excerpt(&model_text, body_budget);
        reductions.push(OutputReduction::new(
            OutputReductionKind::GenericExcerpt,
            "hard-excerpt",
            "hard per-result budget without raw artifact",
            model_text.len(),
            excerpt.len(),
            true,
        ));
        excerpt
    } else {
        model_text
    };
    let model_text = format!("{NOTICE}\n\n{}", bounded.trim_end());
    debug_assert!(model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);

    ToolOutputProjection {
        display: ToolDisplayProjection {
            text: model_text.clone(),
            availability: ToolDisplayAvailability::CanonicalMessage,
        },
        model_text,
        raw_artifact: None,
        reductions,
        retention,
    }
}

fn unchanged_projection(raw: &str, retention: ToolRetentionFacts) -> ToolOutputProjection {
    ToolOutputProjection {
        display: ToolDisplayProjection {
            text: raw.to_string(),
            availability: ToolDisplayAvailability::Persisted,
        },
        model_text: raw.to_string(),
        raw_artifact: None,
        reductions: Vec::new(),
        retention,
    }
}

pub(crate) struct InFlightArtifact {
    _lifecycle_lock: std::fs::File,
    publications: HashSet<String>,
    owns_file: bool,
}

#[derive(Debug)]

struct WrittenArtifact {
    artifact: RawOutputArtifact,
    created: bool,
}

async fn write_raw_output_artifact(agent: &Agent, raw_output: &str) -> Option<RawOutputArtifact> {
    let filesystem = agent.runtime.artifact_filesystem.as_ref()?;
    let _lifecycle = agent.runtime.artifact_lifecycle.lock().await;
    let publication_lock = match lock_artifact_lifecycle(filesystem, false).await {
        Ok(lock) => lock,
        Err(error) => {
            tracing::warn!(
                target: "cersei_agent",
                error = %error,
                "failed to lock raw tool output publication; using bounded model projection"
            );
            return None;
        }
    };
    if filesystem
        .root
        .metadata(".delete-pending")
        .ok()
        .flatten()
        .is_some()
    {
        return None;
    }
    match write_content_addressed_artifact_at_root(&filesystem.root, raw_output).await {
        Ok(written) => {
            let path = PathBuf::from(&written.artifact.path);
            let mut in_flight = agent.runtime.in_flight_artifacts.lock();
            if let Some(publication) = in_flight.get_mut(&path) {
                publication
                    .publications
                    .insert(written.artifact.publication_id.clone());
                publication.owns_file |= written.created;
            } else {
                in_flight.insert(
                    path,
                    InFlightArtifact {
                        publications: HashSet::from([written.artifact.publication_id.clone()]),
                        _lifecycle_lock: publication_lock,
                        owns_file: written.created,
                    },
                );
            }
            Some(written.artifact)
        }
        Err(error) => {
            tracing::warn!(
                target: "cersei_agent",
                error = %error,
                "failed to write raw tool output artifact; using bounded model projection"
            );
            None
        }
    }
}

fn lock_artifact_lifecycle_blocking(
    filesystem: &ArtifactFilesystem,
    exclusive: bool,
) -> std::io::Result<std::fs::File> {
    filesystem.root.ensure_still_named()?;
    let file = filesystem.root.open_lock(ARTIFACT_LIFECYCLE_LOCK)?;
    if exclusive {
        fs2::FileExt::lock_exclusive(&file)?;
    } else {
        fs2::FileExt::lock_shared(&file)?;
    }
    filesystem.root.validate_mutable_file(&file)?;
    Ok(file)
}

async fn lock_artifact_lifecycle(
    filesystem: &ArtifactFilesystem,
    exclusive: bool,
) -> std::io::Result<std::fs::File> {
    let filesystem = filesystem.clone();
    tokio::task::spawn_blocking(move || lock_artifact_lifecycle_blocking(&filesystem, exclusive))
        .await
        .map_err(|error| Error::other(format!("artifact lifecycle lock task failed: {error}")))?
}

struct TemporaryArtifact {
    root: ContainedDir,
    path: PathBuf,
}

impl TemporaryArtifact {
    fn new(root: &ContainedDir, path: PathBuf) -> Self {
        Self {
            root: root.clone(),
            path,
        }
    }
}

impl Drop for TemporaryArtifact {
    fn drop(&mut self) {
        let _ = self.root.remove_file(&self.path);
    }
}

#[cfg(test)]
async fn write_content_addressed_artifact(
    artifact_dir: &Path,
    raw_output: &str,
) -> std::io::Result<WrittenArtifact> {
    let root = ContainedDir::open(artifact_dir, true)?
        .ok_or_else(|| artifact_path_error("artifact root could not be created"))?;
    write_content_addressed_artifact_at_root(&root, raw_output).await
}

async fn write_content_addressed_artifact_at_root(
    artifact_dir: &ContainedDir,
    raw_output: &str,
) -> std::io::Result<WrittenArtifact> {
    let sha256 = sha256_hex(raw_output.as_bytes());
    let prefix = sha256.get(..2).unwrap_or("00");
    let extension = artifact_extension(raw_output.as_bytes());
    let relative_path = format!("{ARTIFACT_ROOT}/{prefix}/{sha256}.{extension}");
    let relative = Path::new(&relative_path);
    let parent = relative
        .parent()
        .ok_or_else(|| artifact_path_error("artifact path has no parent"))?;
    artifact_dir.create_dir_all(parent)?;
    let temporary_path = parent.join(format!(".{sha256}.{}.tmp", uuid::Uuid::new_v4()));
    let temporary = TemporaryArtifact::new(artifact_dir, temporary_path.clone());
    let file = artifact_dir.create_new(&temporary_path)?;
    let mut file = tokio::fs::File::from_std(file);
    file.write_all(raw_output.as_bytes()).await?;
    file.flush().await?;
    file.sync_data().await?;
    let file = file.into_std().await;
    artifact_dir.validate_mutable_file(&file)?;
    drop(file);

    let created = match artifact_dir.hard_link(&temporary_path, relative) {
        Ok(()) => true,
        Err(error) if error.kind() == ErrorKind::AlreadyExists => false,
        Err(error) => return Err(error),
    };
    drop(temporary);

    artifact_dir.ensure_still_named()?;

    let existing = artifact_dir.read(relative)?;
    if existing != raw_output.as_bytes() {
        return Err(artifact_path_error(
            "existing content-addressed artifact does not match its digest",
        ));
    }

    Ok(WrittenArtifact {
        artifact: RawOutputArtifact {
            path: relative_path,
            sha256,
            bytes: usize_to_u64(raw_output.len()),
            publication_id: uuid::Uuid::new_v4().to_string(),
        },
        created,
    })
}

fn artifact_path_error(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

fn artifact_hint(artifact: &RawOutputArtifact) -> String {
    format!(
        "Full raw tool output artifact: `{}` (sha256 `{}`, {} bytes). Recovery: resolve relative path `{}` against the current session artifact root instead of loading the whole file.",
        artifact.path, artifact.sha256, artifact.bytes, artifact.path
    )
}

const CHECKPOINT_ARTIFACTS_DETAILS_KEY: &str = "checkpoint_artifacts";

pub(crate) fn checkpoint_artifact_details(artifacts: &[RawOutputArtifact]) -> serde_json::Value {
    serde_json::json!({ CHECKPOINT_ARTIFACTS_DETAILS_KEY: artifacts })
}

fn checkpoint_artifacts_from_details(details: &serde_json::Value) -> Vec<RawOutputArtifact> {
    details
        .get(CHECKPOINT_ARTIFACTS_DETAILS_KEY)
        .cloned()
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default()
}

#[cfg(test)]
fn runtime_artifact_hint(root: &Path, artifact: &RawOutputArtifact) -> Option<String> {
    let root = ContainedDir::open(root, false).ok().flatten()?;
    runtime_artifact_hint_at_root(&root, artifact)
}

fn runtime_artifact_hint_at_root(
    root: &ContainedDir,
    artifact: &RawOutputArtifact,
) -> Option<String> {
    let verified = verified_artifact(root, artifact)?;
    Some(format!(
        "Full raw tool output artifact: `{}` (sha256 `{}`, {} bytes). Recovery: use `read_file` with the absolute path `{}` and a bounded line range, or `search_contents_by_grep` with that path for targeted details.",
        artifact.path,
        artifact.sha256,
        artifact.bytes,
        verified.path.display()
    ))
}

#[cfg(test)]
pub(in crate::runner) fn hydrate_artifact_recovery_paths(
    messages: &mut [cersei_types::Message],
    artifact_root: Option<&Path>,
) {
    let filesystem = artifact_root
        .and_then(|path| ContainedDir::open(path, false).ok().flatten())
        .map(|root| ArtifactFilesystem { root });
    hydrate_artifact_recovery_paths_from_filesystem(messages, filesystem.as_ref());
}

pub(in crate::runner) fn hydrate_artifact_recovery_paths_from_filesystem(
    messages: &mut [cersei_types::Message],
    artifact_root: Option<&ArtifactFilesystem>,
) {
    let Some(filesystem) = artifact_root else {
        return;
    };
    for message in messages {
        match message {
            cersei_types::Message::ToolResult(result) => {
                let model_text = result.display_content_text();
                let Some(projection) =
                    ToolOutputProjection::from_details(&result.details, model_text)
                else {
                    continue;
                };
                let runtime_text = projection.runtime_model_text(&filesystem.root);
                if runtime_text != projection.model_text {
                    replace_tool_result_text(
                        &mut result.content,
                        &projection.model_text,
                        &runtime_text,
                    );
                }
            }
            cersei_types::Message::User(user) => {
                let hints = checkpoint_artifacts_from_details(&user.details)
                    .iter()
                    .filter_map(|artifact| {
                        runtime_artifact_hint_at_root(&filesystem.root, artifact)
                    })
                    .collect::<Vec<_>>();
                if hints.is_empty() {
                    continue;
                }
                let recovery = format!("\n\n## VERIFIED ARTIFACT RECOVERY\n{}", hints.join("\n"));
                match &mut user.content {
                    cersei_types::MessageContent::Text(text) => text.push_str(&recovery),
                    cersei_types::MessageContent::Blocks(blocks) => {
                        blocks.push(cersei_types::ContentBlock::ModelContext { text: recovery });
                    }
                }
            }
            cersei_types::Message::Assistant(_) | cersei_types::Message::System(_) => {}
        }
    }
}
pub(crate) async fn mark_artifacts_durable(agent: &Agent, messages: &[cersei_types::Message]) {
    let referenced = artifact_references_from_messages(messages);
    if referenced.is_empty() {
        return;
    }
    let _lifecycle = agent.runtime.artifact_lifecycle.lock().await;
    agent
        .runtime
        .in_flight_artifacts
        .lock()
        .retain(|path, _lock| !referenced.contains(path));
}
pub(crate) async fn release_unpersisted_artifacts(
    agent: &Agent,
    messages: &[cersei_types::Message],
) {
    let Some(filesystem) = agent.runtime.artifact_filesystem.as_ref() else {
        return;
    };
    let mut released = HashSet::new();
    let _lifecycle = agent.runtime.artifact_lifecycle.lock().await;
    {
        let mut in_flight = agent.runtime.in_flight_artifacts.lock();
        for (path, publication_id) in artifact_publications_from_messages(messages) {
            let Some(publication) = in_flight.get_mut(&path) else {
                continue;
            };
            if !publication.publications.remove(&publication_id) {
                continue;
            }
            if publication.publications.is_empty() && publication.owns_file {
                released.insert(path);
            }
        }
        in_flight.retain(|_, publication| !publication.publications.is_empty());
    }
    if released.is_empty() {
        return;
    }

    let result: cersei_types::Result<()> = async {
        let memory = agent.integrations.memory.as_ref().ok_or_else(|| {
            cersei_types::CerseiError::Config(
                "Artifact release requires an ordered session store".to_string(),
            )
        })?;
        let _cross_process = lock_artifact_lifecycle(filesystem, true).await?;
        let entries = memory.session_entries(agent.session_id()).await?;
        let durable = entries
            .iter()
            .filter_map(cersei_memory::SessionEntry::message)
            .flat_map(|message| artifact_references_from_messages(std::slice::from_ref(message)))
            .collect::<HashSet<_>>();
        for path in released.difference(&durable) {
            match filesystem.root.remove_file(path) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }
    .await;
    if let Err(error) = result {
        tracing::warn!(
            target: "cersei_agent",
            error = %error,
            "failed to release unpersisted raw tool output artifacts"
        );
    }
}

pub(crate) async fn recover_pending_artifact_deletion(agent: &Agent) -> cersei_types::Result<bool> {
    let Some(filesystem) = agent.runtime.artifact_filesystem.as_ref() else {
        return Ok(false);
    };
    if filesystem.root.metadata(".delete-pending")?.is_none() {
        return Ok(false);
    }
    let Some(memory) = agent.integrations.memory.as_ref() else {
        return Ok(false);
    };

    let _lifecycle = agent.runtime.artifact_lifecycle.lock().await;
    if !agent.runtime.in_flight_artifacts.lock().is_empty() {
        return Ok(false);
    }
    let cross_process = lock_artifact_lifecycle(filesystem, true).await?;
    let transcript_present = !memory.session_entries(agent.session_id()).await?.is_empty();
    if transcript_present {
        match filesystem.root.remove_file(".delete-pending") {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        return Ok(false);
    }

    drop(cross_process);
    match filesystem.root.remove_self() {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(true),
        Err(error) => Err(error.into()),
    }
}

pub(crate) async fn cleanup_artifacts(
    agent: &Agent,
) -> cersei_types::Result<ArtifactCleanupOutcome> {
    let Some(filesystem) = agent.runtime.artifact_filesystem.as_ref() else {
        if agent.runtime.tool_output_artifact_dir.is_some() {
            return Err(cersei_types::CerseiError::Config(
                "Artifact root is not a safe real directory".to_string(),
            ));
        }
        return Ok(ArtifactCleanupOutcome::default());
    };
    let Some(memory) = agent.integrations.memory.as_ref() else {
        return Ok(ArtifactCleanupOutcome::default());
    };

    let _lifecycle = agent.runtime.artifact_lifecycle.lock().await;
    if !agent.runtime.in_flight_artifacts.lock().is_empty() {
        return Ok(ArtifactCleanupOutcome::default());
    }
    let _cross_process = lock_artifact_lifecycle(filesystem, true).await?;

    let entries = memory.session_entries(agent.session_id()).await?;
    let preserved = entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::message)
        .flat_map(|message| artifact_references_from_messages(std::slice::from_ref(message)))
        .collect::<HashSet<_>>();

    prune_artifact_files(&filesystem.root, &preserved)
}

pub(crate) async fn delete_session(agent: &Agent) -> cersei_types::Result<()> {
    let memory = agent.integrations.memory.as_ref().ok_or_else(|| {
        cersei_types::CerseiError::Config(
            "Session deletion requires an ordered session store".to_string(),
        )
    })?;
    let _lifecycle = agent.runtime.artifact_lifecycle.lock().await;
    if agent.runtime.tool_output_artifact_dir.is_some()
        && agent.runtime.artifact_filesystem.is_none()
    {
        return Err(cersei_types::CerseiError::Config(
            "Artifact root is not a safe real directory".to_string(),
        ));
    }
    if !agent.runtime.in_flight_artifacts.lock().is_empty() {
        return Err(cersei_types::CerseiError::AlreadyRunning);
    }
    let cross_process = if let Some(filesystem) = agent.runtime.artifact_filesystem.as_ref() {
        Some(lock_artifact_lifecycle(filesystem, true).await?)
    } else {
        None
    };
    if let Some(filesystem) = agent.runtime.artifact_filesystem.as_ref() {
        match filesystem.root.create_new(".delete-pending") {
            Ok(file) => {
                file.sync_data()?;
                filesystem.root.validate_mutable_file(&file)?;
                filesystem.root.sync()?;
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    memory.delete_session(agent.session_id()).await?;
    #[cfg(test)]
    if agent
        .runtime
        .artifact_delete_fail_once
        .swap(false, std::sync::atomic::Ordering::SeqCst)
    {
        return Err(std::io::Error::other("injected artifact deletion failure").into());
    }
    drop(cross_process);
    if let Some(filesystem) = agent.runtime.artifact_filesystem.as_ref() {
        match filesystem.root.remove_self() {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }

    Ok(())
}

fn artifact_references_from_messages(messages: &[cersei_types::Message]) -> HashSet<PathBuf> {
    messages
        .iter()
        .flat_map(artifacts_from_message)
        .filter_map(|artifact| canonical_artifact_relative_path(&artifact).map(Path::to_path_buf))
        .collect()
}

fn artifact_publications_from_messages(
    messages: &[cersei_types::Message],
) -> HashSet<(PathBuf, String)> {
    messages
        .iter()
        .flat_map(artifacts_from_message)
        .filter_map(|artifact| {
            let path = canonical_artifact_relative_path(&artifact)?.to_path_buf();
            (!artifact.publication_id.is_empty()).then_some((path, artifact.publication_id))
        })
        .collect()
}

fn artifacts_from_message(message: &cersei_types::Message) -> Vec<RawOutputArtifact> {
    match message {
        cersei_types::Message::ToolResult(result) => {
            ToolOutputProjection::from_details(&result.details, result.display_content_text())
                .and_then(|projection| projection.raw_artifact)
                .into_iter()
                .collect()
        }
        cersei_types::Message::User(user) => {
            let mut artifacts = checkpoint_artifacts_from_details(&user.details);
            if let Some(artifact) =
                ToolOutputProjection::from_details(&user.details, message.display_text())
                    .and_then(|projection| projection.raw_artifact)
            {
                artifacts.push(artifact);
            }
            artifacts
        }
        cersei_types::Message::Assistant(_) | cersei_types::Message::System(_) => Vec::new(),
    }
}

fn prune_artifact_files(
    root: &ContainedDir,
    preserved: &HashSet<PathBuf>,
) -> cersei_types::Result<ArtifactCleanupOutcome> {
    let mut outcome = ArtifactCleanupOutcome::default();
    let prefixes = match root.entry_names(ARTIFACT_ROOT) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(outcome),
        Err(error) => return Err(error.into()),
    };
    for prefix in prefixes {
        let prefix_path = Path::new(ARTIFACT_ROOT).join(prefix);
        let files = match root.entry_names(&prefix_path) {
            Ok(entries) => entries,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        for file in files {
            let relative = prefix_path.join(file);
            let is_temporary = is_canonical_temporary_artifact_file(&relative);
            if !is_temporary && !is_canonical_artifact_file(&relative) {
                continue;
            }
            let metadata = match root.metadata(&relative) {
                Ok(Some(metadata)) => metadata,
                Ok(None) => continue,
                Err(error) if error.kind() == ErrorKind::InvalidData => continue,
                Err(error) => return Err(error.into()),
            };
            if !metadata.is_file() {
                continue;
            }
            if is_temporary {
                root.remove_file(&relative)?;
                outcome.deleted = outcome.deleted.saturating_add(1);
            } else if preserved.contains(&relative) {
                outcome.preserved = outcome.preserved.saturating_add(1);
            } else {
                root.remove_file(&relative)?;
                outcome.deleted = outcome.deleted.saturating_add(1);
            }
        }
    }
    Ok(outcome)
}
fn is_canonical_temporary_artifact_file(relative: &Path) -> bool {
    let components = relative.components().collect::<Vec<_>>();
    if components.len() != 4
        || components[0] != Component::Normal("artifacts".as_ref())
        || components[1] != Component::Normal("tool-output".as_ref())
    {
        return false;
    }
    let (Component::Normal(prefix), Component::Normal(filename)) = (components[2], components[3])
    else {
        return false;
    };
    let (Some(prefix), Some(filename)) = (prefix.to_str(), filename.to_str()) else {
        return false;
    };
    let Some(rest) = filename.strip_prefix('.') else {
        return false;
    };
    let Some((digest, suffix)) = rest.split_once('.') else {
        return false;
    };
    digest.len() == 64
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
        && prefix == &digest[..2]
        && suffix
            .strip_suffix(".tmp")
            .is_some_and(|id| uuid::Uuid::parse_str(id).is_ok())
}

fn is_canonical_artifact_file(relative: &Path) -> bool {
    let components = relative.components().collect::<Vec<_>>();
    if components.len() != 4
        || components[0] != Component::Normal("artifacts".as_ref())
        || components[1] != Component::Normal("tool-output".as_ref())
    {
        return false;
    }
    let (Component::Normal(prefix), Component::Normal(filename)) = (components[2], components[3])
    else {
        return false;
    };
    let Some(prefix) = prefix.to_str() else {
        return false;
    };
    let Some(filename) = filename.to_str() else {
        return false;
    };
    let Some((digest, extension)) = filename.rsplit_once('.') else {
        return false;
    };
    digest.len() == 64
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
        && prefix == &digest[..2]
        && matches!(extension, "txt" | "json")
}

fn replace_tool_result_text(
    content: &mut cersei_types::ToolResultContent,
    persisted_text: &str,
    runtime_text: &str,
) {
    match content {
        cersei_types::ToolResultContent::Text(text) => {
            *text = text.replace(persisted_text, runtime_text);
        }
        cersei_types::ToolResultContent::Blocks(blocks) => {
            for block in blocks {
                if let cersei_types::ContentBlock::Text { text, .. } = block {
                    *text = text.replace(persisted_text, runtime_text);
                }
            }
        }
    }
}

fn generic_excerpt(content: &str, target: usize) -> String {
    let total_chars = content.chars().count();
    if total_chars <= target {
        return content.to_string();
    }
    if target == 0 {
        return String::new();
    }

    let maximum_marker = format!("\n\n[... {total_chars} chars omitted ...]\n\n");
    let marker_budget = maximum_marker.chars().count();
    if marker_budget >= target {
        return content.chars().take(target).collect();
    }

    let content_budget = target - marker_budget;
    let head_chars = content_budget.saturating_mul(7) / 10;
    let tail_chars = content_budget.saturating_sub(head_chars);
    let omitted = total_chars.saturating_sub(head_chars.saturating_add(tail_chars));
    let head_end = byte_index_after_chars(content, head_chars);
    let tail_start = byte_index_after_chars(content, total_chars.saturating_sub(tail_chars));
    let excerpt = format!(
        "{}\n\n[... {omitted} chars omitted ...]\n\n{}",
        &content[..head_end],
        &content[tail_start..]
    );
    debug_assert!(excerpt.chars().count() <= target);
    excerpt
}

fn byte_index_after_chars(content: &str, chars: usize) -> usize {
    content
        .char_indices()
        .nth(chars)
        .map_or(content.len(), |(index, _)| index)
}

fn retention_facts(
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) -> ToolRetentionFacts {
    let shell = retained_shell_facts(tool_name, tool_input, result, duration);
    let (source_reads, file_changes, retrieval) = match &result.output_profile {
        ToolOutputProfile::Generic => (Vec::new(), Vec::new(), None),
        ToolOutputProfile::FileRead(profile) => (
            profile
                .files
                .iter()
                .map(|file| RetainedSourceRead {
                    path: file.path.clone(),
                    include_anchors: file.include_anchors,
                    start_line: file.start_line,
                    end_line: file.end_line,
                    total_lines: file.total_lines,
                    content_fingerprint: file.content_fingerprint.clone(),
                })
                .collect(),
            Vec::new(),
            None,
        ),
        ToolOutputProfile::FileChange(profile) => (
            Vec::new(),
            profile
                .files
                .iter()
                .map(|file| RetainedFileChange {
                    path: file.path.clone(),
                    status: file.status,
                    additions: file.additions,
                    deletions: file.deletions,
                    replacements: file.replacements,
                })
                .collect(),
            None,
        ),
        ToolOutputProfile::Retrieval(profile) => (Vec::new(), Vec::new(), Some(profile.clone())),
    };
    let shell_failed = shell.as_ref().is_some_and(|facts| {
        facts.timed_out || facts.exit_code.is_some_and(|exit_code| exit_code != 0)
    });
    let critical_lines = if result.is_error || shell_failed {
        critical_failure_lines(&result.content)
    } else {
        Vec::new()
    };

    ToolRetentionFacts {
        shell,
        source_reads,
        file_changes,
        retrieval,
        failure: ToolFailureFacts {
            is_error: result.is_error || shell_failed,
            retry_policy: result.retry_policy.as_str().to_string(),
            critical_lines,
        },
    }
}

fn retained_shell_facts(
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) -> Option<RetainedShellFacts> {
    if tool_name != cersei_tools::tool_names::SHELL {
        return None;
    }
    let typed = result
        .shell_execution
        .clone()
        .unwrap_or_else(|| ShellExecutionMetadata {
            command: tool_input
                .get("command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string(),
            exit_code: None,
            timed_out: false,
            timeout_seconds: tool_input
                .get("timeout_seconds")
                .and_then(serde_json::Value::as_u64),
            cwd: None,
            new_cwd: None,
            duration_ms: None,
            background: tool_input
                .get("background")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
        });
    Some(RetainedShellFacts {
        command: typed.command,
        exit_code: typed.exit_code,
        timed_out: typed.timed_out,
        timeout_seconds: typed.timeout_seconds,
        cwd: typed.cwd,
        new_cwd: typed.new_cwd,
        duration_ms: typed
            .duration_ms
            .unwrap_or_else(|| duration_millis(duration)),
        background: typed.background,
    })
}

fn critical_failure_lines(content: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut chars = 0usize;
    for (index, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || index > 0 && !is_critical_failure_line(trimmed) {
            continue;
        }
        if lines.iter().any(|existing| existing == trimmed) {
            continue;
        }
        let next_chars = chars.saturating_add(trimmed.len());
        if lines.len() >= MAX_CRITICAL_FAILURE_LINES || next_chars > MAX_CRITICAL_FAILURE_CHARS {
            break;
        }
        lines.push(trimmed.to_string());
        chars = next_chars;
    }
    lines
}

fn is_critical_failure_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    line.starts_with("---- ")
        || lower.starts_with("failures:")
        || lower.contains("... failed")
        || lower.contains("test result: failed")
        || lower.contains("error[")
        || lower.starts_with("error:")
        || lower.contains("panicked at")
        || lower.contains("assertion")
        || lower.contains("timed out")
        || lower.contains("exit code")
}

fn canonical_artifact_relative_path(artifact: &RawOutputArtifact) -> Option<&Path> {
    let digest = artifact.sha256.as_bytes();
    if digest.len() != 64
        || !digest
            .iter()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    {
        return None;
    }

    let prefix = artifact.sha256.get(..2)?;
    let txt_path = format!("{ARTIFACT_ROOT}/{prefix}/{}.txt", artifact.sha256);
    let json_path = format!("{ARTIFACT_ROOT}/{prefix}/{}.json", artifact.sha256);
    if artifact.path != txt_path && artifact.path != json_path {
        return None;
    }

    Some(Path::new(&artifact.path))
}

struct VerifiedArtifact {
    path: PathBuf,
    bytes: Vec<u8>,
}

fn verified_artifact(
    root: &ContainedDir,
    artifact: &RawOutputArtifact,
) -> Option<VerifiedArtifact> {
    let relative = canonical_artifact_relative_path(artifact)?;
    let bytes = root.read(relative).ok()?;
    if usize_to_u64(bytes.len()) != artifact.bytes || sha256_hex(&bytes) != artifact.sha256 {
        return None;
    }
    let expected_path = format!(
        "{ARTIFACT_ROOT}/{}/{}.{}",
        &artifact.sha256[..2],
        artifact.sha256,
        artifact_extension(&bytes)
    );
    if artifact.path != expected_path {
        return None;
    }
    let path = root.display_path().join(relative);
    Some(VerifiedArtifact { path, bytes })
}

#[cfg(test)]
fn read_verified_artifact(root: &Path, artifact: &RawOutputArtifact) -> Option<String> {
    let root = ContainedDir::open(root, false).ok().flatten()?;
    read_verified_artifact_at_root(&root, artifact)
}

#[cfg(test)]
fn read_verified_artifact_at_root(
    root: &ContainedDir,
    artifact: &RawOutputArtifact,
) -> Option<String> {
    String::from_utf8(verified_artifact(root, artifact)?.bytes).ok()
}

fn artifact_extension(bytes: &[u8]) -> &'static str {
    let is_json = std::str::from_utf8(bytes)
        .ok()
        .is_some_and(|text| serde_json::from_str::<serde_json::Value>(text).is_ok());
    if is_json { "json" } else { "txt" }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{
        FileReadEntry, FileReadProfile, RetrievalProfile, ShellExecutionMetadata,
        ToolOutputProfile, ToolRetryPolicy,
    };

    use cersei_memory::{
        JsonlSessionStore, SessionAppendItem, SessionAppendParent, SessionCompaction,
        SessionLeafTarget,
    };

    use super::*;

    struct NoopProvider;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            128_000
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            unreachable!("projection tests never call the provider")
        }
    }

    fn test_agent(root: &Path) -> Agent {
        Agent::builder()
            .provider(NoopProvider)
            .tool_output_artifact_dir(root)
            .build()
            .expect("agent should build")
    }

    fn test_agent_without_artifacts() -> Agent {
        Agent::builder()
            .provider(NoopProvider)
            .build()
            .expect("agent should build")
    }

    fn shell_result(raw: String, exit_code: i32) -> ToolResult {
        ToolResult::error(raw).with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "timeoutSeconds": 120,
            "cwd": "/repo",
            "newCwd": "/repo",
            "exitCode": exit_code,
            "timedOut": false,
            "background": false,
            "duration_ms": 321
        }))
    }

    fn exact_string_copies(value: &serde_json::Value, expected: &str) -> usize {
        match value {
            serde_json::Value::String(value) => usize::from(value == expected),
            serde_json::Value::Array(values) => values
                .iter()
                .map(|value| exact_string_copies(value, expected))
                .sum(),
            serde_json::Value::Object(values) => values
                .values()
                .map(|value| exact_string_copies(value, expected))
                .sum(),
            _ => 0,
        }
    }

    fn lifecycle_agent(root: &Path, memory: JsonlSessionStore) -> Agent {
        Agent::builder()
            .provider(NoopProvider)
            .tool_output_artifact_dir(root)
            .session_id("artifact-session")
            .memory(memory)
            .build()
            .expect("agent should build")
    }

    async fn artifact_message(
        agent: &Agent,
        label: &str,
    ) -> (cersei_types::Message, RawOutputArtifact) {
        let raw = format!("{label}\n{}", "large exact output\n".repeat(2_000));
        let projection = project_tool_output(
            agent,
            cersei_tools::tool_names::WEB_FETCH,
            &serde_json::json!({"url": "https://example.com"}),
            &ToolResult::success(raw),
            Duration::ZERO,
        )
        .await;
        let artifact = projection.raw_artifact.clone().expect("artifact expected");
        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        (
            cersei_types::Message::tool_result_with_details(
                format!("tool-{label}"),
                cersei_tools::tool_names::WEB_FETCH,
                cersei_types::ToolResultContent::Text(projection.model_text),
                false,
                details,
            ),
            artifact,
        )
    }

    #[tokio::test]
    async fn repeated_compaction_and_reopen_keep_referenced_raw_artifacts() {
        let root = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::temporary();
        let agent = lifecycle_agent(root.path(), memory.clone());
        let (inactive, inactive_artifact) = artifact_message(&agent, "inactive").await;
        memory
            .append_entries(
                "artifact-session",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(inactive.clone()),
                    SessionAppendItem::Message(inactive),
                ],
            )
            .await
            .unwrap();
        memory
            .set_active_leaf_target("artifact-session", SessionLeafTarget::Root)
            .await
            .unwrap();

        let (hidden, hidden_artifact) = artifact_message(&agent, "hidden").await;
        let hidden_outcome = memory
            .append_entries(
                "artifact-session",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(hidden)],
            )
            .await
            .unwrap();
        let hidden_entry_id = hidden_outcome.entry_ids[0].clone();
        let hidden_revision = memory.session_revision("artifact-session").await.unwrap();
        memory
            .append_entries(
                "artifact-session",
                SessionAppendParent::Active,
                &[SessionAppendItem::Compaction(SessionCompaction {
                    trigger: cersei_memory::SessionCompactionTrigger::Manual,
                    source_revision: hidden_revision,
                    source_boundary: hidden_entry_id,
                    messages: vec![cersei_types::Message::user(format!(
                        "History processor:\n## RAW ARTIFACTS\n{:?}",
                        hidden_artifact.path
                    ))],
                })],
            )
            .await
            .unwrap();
        let (active, active_artifact) = artifact_message(&agent, "active").await;

        let (_direct_tool, direct_artifact) = artifact_message(&agent, "direct-shell").await;
        let direct_shell = user_artifact_message(&direct_artifact);
        let active_outcome = memory
            .append_entries(
                "artifact-session",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(active),
                    SessionAppendItem::Message(direct_shell),
                ],
            )
            .await
            .unwrap();
        let latest_entry_id = active_outcome
            .entry_ids
            .last()
            .expect("artifact message should append")
            .clone();
        let latest_revision = memory.session_revision("artifact-session").await.unwrap();
        memory
            .append_entries(
                "artifact-session",
                SessionAppendParent::Active,
                &[SessionAppendItem::Compaction(SessionCompaction {
                    trigger: cersei_memory::SessionCompactionTrigger::Manual,
                    source_revision: latest_revision,
                    source_boundary: latest_entry_id,
                    messages: vec![cersei_types::Message::user(format!(
                        "History processor:\n## RAW ARTIFACTS\n{:?}\n{:?}",
                        active_artifact.path, direct_artifact.path
                    ))],
                })],
            )
            .await
            .unwrap();

        agent.runtime.in_flight_artifacts.lock().clear();
        let orphan = write_content_addressed_artifact(root.path(), &"orphan\n".repeat(4_000))
            .await
            .unwrap()
            .artifact;
        let reopened = lifecycle_agent(root.path(), memory);
        let outcome = cleanup_artifacts(&reopened).await.unwrap();

        assert_eq!(outcome.deleted, 1);
        for artifact in [
            inactive_artifact,
            hidden_artifact,
            active_artifact,
            direct_artifact,
        ] {
            assert!(root.path().join(artifact.path).is_file());
        }
        assert!(!root.path().join(orphan.path).exists());
    }

    fn inactive_artifact_message(artifact: &RawOutputArtifact) -> cersei_types::Message {
        let projection = ToolOutputProjection {
            display: ToolDisplayProjection {
                text: String::new(),
                availability: ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: String::new(),
            raw_artifact: Some(artifact.clone()),
            reductions: Vec::new(),
            retention: ToolRetentionFacts {
                shell: None,
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: ToolFailureFacts {
                    is_error: false,
                    retry_policy: "none".to_string(),
                    critical_lines: Vec::new(),
                },
            },
        };
        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        cersei_types::Message::tool_result_with_details(
            "durable",
            "test",
            cersei_types::ToolResultContent::Text(String::new()),
            false,
            details,
        )
    }

    fn user_artifact_message(artifact: &RawOutputArtifact) -> cersei_types::Message {
        let tool_message = inactive_artifact_message(artifact);
        let details = tool_message
            .as_tool_result()
            .expect("helper creates a tool result")
            .details
            .clone();
        cersei_types::Message::user_with_details("bounded direct shell output", details)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cleanup_ignores_malformed_external_and_symlink_paths() {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir().unwrap();
        let external = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(external.path(), "external").unwrap();
        let memory = JsonlSessionStore::temporary();
        let agent = lifecycle_agent(root.path(), memory.clone());
        let mut forged = inactive_artifact_message(&RawOutputArtifact {
            path: external.path().display().to_string(),
            sha256: "0".repeat(64),
            bytes: 8,
            publication_id: String::new(),
        });
        if let cersei_types::Message::ToolResult(result) = &mut forged {
            result.details[ToolOutputProjection::DETAILS_KEY]["raw_artifact"]["path"] =
                serde_json::json!("../../external");
        }
        memory
            .append_entries(
                "artifact-session",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(forged)],
            )
            .await
            .unwrap();
        let digest = "a".repeat(64);
        let prefix = root.path().join(ARTIFACT_ROOT).join("aa");
        std::fs::create_dir_all(&prefix).unwrap();
        let link = prefix.join(format!("{digest}.txt"));
        symlink(external.path(), &link).unwrap();

        let outcome = cleanup_artifacts(&agent).await.unwrap();

        assert_eq!(outcome.deleted, 0);
        assert_eq!(
            std::fs::read_to_string(external.path()).unwrap(),
            "external"
        );
        assert!(link.symlink_metadata().unwrap().file_type().is_symlink());
    }

    #[tokio::test]
    async fn in_flight_publication_survives_cleanup_and_delete_removes_only_session_root() {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("artifact-session");
        let sibling = parent.path().join("other-session");
        std::fs::create_dir_all(&sibling).unwrap();
        std::fs::write(sibling.join("keep"), "keep").unwrap();
        let memory = JsonlSessionStore::temporary();
        let agent = lifecycle_agent(&root, memory.clone());
        let (message, artifact) = artifact_message(&agent, "pending").await;

        let outcome = cleanup_artifacts(&agent).await.unwrap();
        assert_eq!(outcome.deleted, 0);
        assert!(root.join(&artifact.path).is_file());

        let concurrent_agent = std::sync::Arc::new(lifecycle_agent(&root, memory.clone()));
        let cleanup_agent = std::sync::Arc::clone(&concurrent_agent);
        let cleanup = tokio::spawn(async move { cleanup_artifacts(&cleanup_agent).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!cleanup.is_finished());

        memory
            .append_entries(
                "artifact-session",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(message.clone())],
            )
            .await
            .unwrap();
        mark_artifacts_durable(&agent, std::slice::from_ref(&message)).await;
        let concurrent_outcome = cleanup.await.unwrap().unwrap();
        assert_eq!(concurrent_outcome.deleted, 0);
        assert!(root.join(&artifact.path).is_file());
        agent.delete_session().await.unwrap();
        assert!(!root.exists());
        assert_eq!(
            std::fs::read_to_string(sibling.join("keep")).unwrap(),
            "keep"
        );
        assert!(
            memory
                .session_entries("artifact-session")
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn jsonl_cleanup_and_session_delete_use_all_entries_and_exact_subtree() {
        let parent = tempfile::tempdir().unwrap();
        let sessions = parent.path().join("sessions");
        let root = parent.path().join("artifact-session");
        let memory = JsonlSessionStore::new(&sessions);
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool_output_artifact_dir(&root)
            .session_id("artifact-session")
            .memory(memory.clone())
            .build()
            .unwrap();
        let (message, artifact) = artifact_message(&agent, "jsonl").await;
        memory
            .append_entries(
                "artifact-session",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(message)],
            )
            .await
            .unwrap();
        agent.runtime.in_flight_artifacts.lock().clear();
        let orphan = write_content_addressed_artifact(&root, &"jsonl orphan\n".repeat(3_000))
            .await
            .unwrap()
            .artifact;

        let outcome = agent.cleanup_tool_output_artifacts().await.unwrap();
        assert_eq!(outcome.deleted, 1);
        assert!(root.join(artifact.path).is_file());
        assert!(!root.join(orphan.path).exists());

        agent.delete_session().await.unwrap();
        assert!(!memory.session_path("artifact-session").exists());
        assert!(!root.exists());
        assert!(sessions.exists());
    }

    #[tokio::test]
    async fn failed_artifact_delete_is_retried_after_authoritative_transcript_delete() {
        let parent = tempfile::tempdir().unwrap();
        let sessions = parent.path().join("sessions");
        let root = parent.path().join("artifact-session");
        let memory = JsonlSessionStore::new(&sessions);
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool_output_artifact_dir(&root)
            .session_id("artifact-session")
            .memory(memory.clone())
            .build()
            .unwrap();
        let (message, artifact) = artifact_message(&agent, "recover-delete").await;
        memory
            .append_entries(
                "artifact-session",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(message)],
            )
            .await
            .unwrap();
        agent.runtime.in_flight_artifacts.lock().clear();
        agent
            .runtime
            .artifact_delete_fail_once
            .store(true, std::sync::atomic::Ordering::SeqCst);

        assert!(agent.delete_session().await.is_err());
        assert!(!memory.session_path("artifact-session").exists());
        assert!(root.join(artifact.path).exists());
        assert!(root.join(".delete-pending").exists());

        agent.delete_session().await.unwrap();
        assert!(!root.exists());
    }

    #[test]
    fn artifact_root_rejects_a_second_session_through_equivalent_spelling() {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("artifact-root");
        let first = Agent::builder()
            .provider(NoopProvider)
            .tool_output_artifact_dir(&root)
            .session_id("session-a")
            .build()
            .unwrap();

        let Err(error) = Agent::builder()
            .provider(NoopProvider)
            .tool_output_artifact_dir(parent.path().join("./artifact-root"))
            .session_id("session-b")
            .build()
        else {
            panic!("a second session must not share an artifact root");
        };

        assert!(error.to_string().contains("different session"));
        assert_eq!(
            std::fs::read(root.join(ARTIFACT_SESSION_MARKER)).unwrap(),
            b"session-a"
        );
        drop(first);
    }

    #[tokio::test]
    async fn exclusive_cleanup_prunes_crash_left_canonical_temporary_files() {
        let root = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::temporary();
        let agent = lifecycle_agent(root.path(), memory);
        let digest = "b".repeat(64);
        let prefix = root.path().join(ARTIFACT_ROOT).join("bb");
        std::fs::create_dir_all(&prefix).unwrap();
        let temporary = prefix.join(format!(".{digest}.{}.tmp", uuid::Uuid::new_v4()));
        std::fs::write(&temporary, b"crash-left").unwrap();

        let outcome = cleanup_artifacts(&agent).await.unwrap();

        assert_eq!(outcome.deleted, 1);
        assert!(!temporary.exists());
    }

    #[tokio::test]
    async fn fresh_runtime_recovers_tombstone_after_transcript_delete() {
        let parent = tempfile::tempdir().unwrap();
        let sessions = parent.path().join("sessions");
        let artifact_sessions = sessions.join("artifacts").join("sessions");
        let root = artifact_sessions.join("artifact-session");
        let memory = JsonlSessionStore::new(&sessions);
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool_output_artifact_dir(&root)
            .session_id("artifact-session")
            .memory(memory.clone())
            .build()
            .unwrap();
        let (message, artifact) = artifact_message(&agent, "fresh-recovery").await;
        memory
            .append_entries(
                "artifact-session",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(message)],
            )
            .await
            .unwrap();
        agent.runtime.in_flight_artifacts.lock().clear();
        agent
            .runtime
            .artifact_delete_fail_once
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(agent.delete_session().await.is_err());
        assert!(root.join(&artifact.path).exists());
        drop(agent);

        let recovered = recover_pending_artifact_deletions(&artifact_sessions, &sessions).unwrap();

        assert_eq!(recovered, 1);
        assert!(!root.exists());
    }

    #[tokio::test]
    async fn ordinary_cargo_failure_is_exact_and_retains_failure_facts() {
        let temp = tempfile::tempdir().unwrap();
        let raw = format!(
            "{}---- tests::fails stdout ----\nthread 'tests::fails' panicked at src/lib.rs:9\ntest result: FAILED. 0 passed; 1 failed\n",
            "   Compiling demo v0.1.0\n".repeat(200)
        );
        let result = shell_result(raw.clone(), 101);
        let projection = project_tool_output(
            &test_agent(temp.path()),
            cersei_tools::tool_names::SHELL,
            &serde_json::json!({"command": "cargo test -p demo"}),
            &result,
            Duration::from_millis(999),
        )
        .await;

        assert_eq!(projection.display.text, raw);
        assert_eq!(projection.model_text, projection.display.text);
        assert!(projection.reductions.is_empty());
        assert!(projection.raw_artifact.is_none());
        let shell = projection.retention.shell.as_ref().unwrap();
        assert_eq!(shell.command, "cargo test -p demo");
        assert_eq!(shell.exit_code, Some(101));
        assert_eq!(shell.cwd.as_deref(), Some("/repo"));
        assert_eq!(shell.duration_ms, 321);
        assert!(projection.retention.failure.is_error);
        assert!(
            projection
                .retention
                .failure
                .critical_lines
                .iter()
                .any(|line| line.contains("tests::fails"))
        );
    }

    #[tokio::test]
    async fn short_ansi_and_exact_limit_are_verbatim_but_overflow_is_bounded() {
        let temp = tempfile::tempdir().unwrap();
        let agent = test_agent(temp.path());
        for raw in [
            "\x1b[31mfatal: exact diagnostic\x1b[0m".to_string(),
            "x".repeat(MAX_MODEL_TEXT_CHARS),
            "界".repeat(MAX_MODEL_TEXT_CHARS),
        ] {
            let projection = project_tool_output(
                &agent,
                "generic",
                &serde_json::json!({}),
                &ToolResult::success(raw.clone()),
                Duration::ZERO,
            )
            .await;
            assert_eq!(projection.model_text, raw);
            assert!(projection.reductions.is_empty());
            assert!(projection.raw_artifact.is_none());
        }

        let raw = "界".repeat(MAX_MODEL_TEXT_CHARS + 1);
        let projection = project_tool_output(
            &agent,
            "generic",
            &serde_json::json!({}),
            &ToolResult::success(raw.clone()),
            Duration::ZERO,
        )
        .await;
        assert_ne!(projection.model_text, raw);

        assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
        assert!(projection.model_text.contains("chars omitted"));
        assert!(projection.raw_artifact.is_some());
        assert_eq!(projection.reductions.len(), 1);
    }

    #[tokio::test]
    async fn oversized_generic_output_without_artifact_root_is_bounded_and_explicit() {
        let raw = format!("{}tail-界", "row 界🙂 payload ".repeat(4_000));
        let projection = project_tool_output(
            &test_agent_without_artifacts(),
            "unrecognized_output",
            &serde_json::json!({}),
            &ToolResult::success(raw.clone()),
            Duration::ZERO,
        )
        .await;

        assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
        assert!(
            projection
                .model_text
                .contains("Exact raw recovery is unavailable")
        );
        assert!(projection.model_text.contains('界'));
        assert_ne!(projection.model_text, raw);
        assert!(
            !projection
                .model_text
                .contains("Full raw tool output artifact:")
        );
        assert!(!projection.model_text.contains(ARTIFACT_ROOT));
        assert!(projection.raw_artifact.is_none());
        assert_eq!(
            projection.display.availability,
            ToolDisplayAvailability::CanonicalMessage
        );
        assert_eq!(projection.display.text, projection.model_text);
        assert!(
            projection
                .reductions
                .iter()
                .any(|reduction| reduction.kind == OutputReductionKind::GenericExcerpt)
        );
    }

    #[tokio::test]
    async fn oversized_policy_and_contract_failures_are_bounded_with_recovery() {
        for retry_policy in [
            ToolRetryPolicy::ContractRejected,
            ToolRetryPolicy::PolicyDenied,
        ] {
            let temp = tempfile::tempdir().unwrap();
            let diagnostic = format!(
                "{} diagnostic: retry with corrected input",
                retry_policy.as_str()
            );
            let raw = format!(
                "{diagnostic}\n{}",
                "oversized failure payload\n".repeat(2_000)
            );
            let result = ToolResult::error(raw.clone()).with_retry_policy(retry_policy);
            let projection = project_tool_output(
                &test_agent(temp.path()),
                "rejected_tool",
                &serde_json::json!({}),
                &result,
                Duration::ZERO,
            )
            .await;

            assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
            assert_ne!(projection.model_text, raw);
            assert!(projection.model_text.contains(&diagnostic));
            assert_eq!(
                projection.retention.failure.retry_policy,
                retry_policy.as_str()
            );
            assert!(
                projection
                    .retention
                    .failure
                    .critical_lines
                    .iter()
                    .any(|line| line == &diagnostic)
            );
            let artifact = projection.raw_artifact.as_ref().unwrap();
            assert_eq!(
                std::fs::read_to_string(temp.path().join(&artifact.path)).unwrap(),
                raw
            );
        }

        let diagnostic = "contract_rejected diagnostic: preserve this retry guidance";
        let raw = format!("{diagnostic}\n{}", "unrecoverable payload\n".repeat(2_000));
        let result =
            ToolResult::error(raw.clone()).with_retry_policy(ToolRetryPolicy::ContractRejected);
        let projection = project_tool_output(
            &test_agent_without_artifacts(),
            "rejected_tool",
            &serde_json::json!({}),
            &result,
            Duration::ZERO,
        )
        .await;

        assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
        assert!(projection.model_text.contains(diagnostic));
        assert!(
            projection
                .model_text
                .contains("Exact raw recovery is unavailable")
        );
        assert!(projection.raw_artifact.is_none());
    }

    #[tokio::test]
    async fn concurrent_identical_projections_reuse_one_complete_artifact() {
        let temp = tempfile::tempdir().unwrap();
        let agent = test_agent(temp.path());
        let raw = (0..20_000)
            .map(|index| format!("record {index}: {}", "payload ".repeat(32)))
            .collect::<Vec<_>>()
            .join("\n");
        let result = ToolResult::success(raw.clone());
        let input = serde_json::json!({"url": "https://example.com"});
        let projections = futures::future::join_all((0..16).map(|_| {
            project_tool_output(
                &agent,
                cersei_tools::tool_names::WEB_FETCH,
                &input,
                &result,
                Duration::ZERO,
            )
        }))
        .await;

        let artifacts = projections
            .iter()
            .map(|projection| {
                projection
                    .raw_artifact
                    .as_ref()
                    .expect("artifact fallback is forbidden")
            })
            .collect::<Vec<_>>();
        assert!(artifacts.windows(2).all(|pair| {
            pair[0].path == pair[1].path
                && pair[0].sha256 == pair[1].sha256
                && pair[0].bytes == pair[1].bytes
        }));
        assert_eq!(
            artifacts
                .iter()
                .map(|artifact| &artifact.publication_id)
                .collect::<HashSet<_>>()
                .len(),
            artifacts.len()
        );
        let artifact_path = temp.path().join(&artifacts[0].path);
        assert_eq!(std::fs::read_to_string(&artifact_path).unwrap(), raw);
        assert_eq!(
            std::fs::read_dir(artifact_path.parent().unwrap())
                .unwrap()
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn oversized_shell_output_with_artifact_write_failure_is_bounded_and_retained() {
        let artifact_root = tempfile::tempdir().unwrap();
        let agent = test_agent(artifact_root.path());
        std::fs::write(artifact_root.path().join("artifacts"), b"not a directory").unwrap();
        let raw = format!(
            "{}error: compilation failed at 界🙂\ntest result: FAILED. 0 passed; 1 failed\n",
            "   Compiling 界🙂 demo v0.1.0\n".repeat(4_000)
        );
        let result = shell_result(raw.clone(), 101);
        let projection = project_tool_output(
            &agent,
            cersei_tools::tool_names::SHELL,
            &serde_json::json!({"command": "cargo test -p demo"}),
            &result,
            Duration::from_millis(999),
        )
        .await;

        assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
        assert!(
            projection
                .model_text
                .contains("Exact raw recovery is unavailable")
        );
        assert!(projection.model_text.contains('界'));
        assert!(
            !projection
                .model_text
                .contains("Full raw tool output artifact:")
        );
        assert!(!projection.model_text.contains(ARTIFACT_ROOT));
        assert!(projection.raw_artifact.is_none());
        assert_eq!(
            projection.display.availability,
            ToolDisplayAvailability::CanonicalMessage
        );
        assert_eq!(projection.display.text, projection.model_text);
        assert!(projection.retention.failure.is_error);
        assert!(
            projection
                .retention
                .failure
                .critical_lines
                .iter()
                .any(|line| line.contains("compilation failed"))
        );
        assert_eq!(
            projection.retention.shell.as_ref().unwrap().exit_code,
            Some(101)
        );
        assert!(
            projection
                .reductions
                .iter()
                .any(|reduction| reduction.kind == OutputReductionKind::GenericExcerpt)
        );
    }

    #[tokio::test]
    async fn oversized_projection_persists_bounded_fallback_and_one_artifact() {
        let temp = tempfile::tempdir().unwrap();
        let raw = (0..800)
            .map(|index| format!("web row {index}: {}", "detail ".repeat(80)))
            .collect::<Vec<_>>()
            .join("\n");
        let agent = test_agent(temp.path());
        let result = ToolResult::success(raw.clone());
        let projection = project_tool_output(
            &agent,
            cersei_tools::tool_names::WEB_FETCH,
            &serde_json::json!({"url": "https://example.com"}),
            &result,
            Duration::from_secs(1),
        )
        .await;

        assert_eq!(projection.display.text, raw);
        assert_eq!(
            projection
                .reductions
                .iter()
                .filter(|reduction| reduction.kind == OutputReductionKind::GenericExcerpt)
                .count(),
            1
        );
        let artifact = projection.raw_artifact.as_ref().unwrap();
        assert!(projection.model_text.contains(&artifact.path));
        assert_eq!(projection.model_text.matches(&artifact.path).count(), 2);
        assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
        let artifact_path = temp.path().join(&artifact.path);
        assert!(artifact_path.exists());
        assert_eq!(
            std::fs::read_dir(artifact_path.parent().unwrap())
                .unwrap()
                .count(),
            1
        );

        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        let persisted =
            ToolOutputProjection::from_details(&details, projection.model_text.clone()).unwrap();
        assert_eq!(
            persisted.display.availability,
            ToolDisplayAvailability::RawArtifactPreferred
        );
        assert_eq!(persisted.display.text, projection.model_text);

        assert_eq!(persisted.raw_artifact, projection.raw_artifact);
        assert_eq!(persisted.retention, projection.retention);
        assert!(
            details[ToolOutputProjection::DETAILS_KEY]
                .get("model_text")
                .is_none()
        );
        assert!(
            details[ToolOutputProjection::DETAILS_KEY]
                .get("display_fallback")
                .is_none()
        );
        let serialized_details = serde_json::to_string(&details).unwrap();
        assert!(serialized_details.len() < 50_000);
        assert!(!serialized_details.contains("web row 500:"));
        assert!(!serialized_details.contains(&temp.path().display().to_string()));

        let session_message = cersei_types::Message::tool_result_with_details(
            "tool-1",
            cersei_tools::tool_names::WEB_FETCH,
            cersei_types::ToolResultContent::Text(projection.model_text.clone()),
            false,
            details,
        );
        let session_line = serde_json::to_string(&session_message).unwrap();
        assert!(session_line.len() < 75_000);
        assert!(!session_line.contains("web row 500:"));
        assert!(!session_line.contains(&temp.path().display().to_string()));
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "one scenario verifies artifact relocation across persistence and display"
    )]
    async fn moved_artifact_root_rehydrates_current_model_path_and_verified_display() {
        let old_root = tempfile::tempdir().unwrap();
        let new_root = tempfile::tempdir().unwrap();
        let raw = (0..2_000)
            .map(|index| format!("record {index}: {}", "payload ".repeat(32)))
            .collect::<Vec<_>>()
            .join("\n");
        let projection = project_tool_output(
            &test_agent(old_root.path()),
            cersei_tools::tool_names::WEB_FETCH,
            &serde_json::json!({"url": "https://example.com"}),
            &ToolResult::success(raw.clone()),
            Duration::ZERO,
        )
        .await;
        let artifact = projection.raw_artifact.as_ref().unwrap();
        let old_path = old_root.path().join(&artifact.path);
        let new_path = new_root.path().join(&artifact.path);
        std::fs::create_dir_all(new_path.parent().unwrap()).unwrap();
        std::fs::copy(&old_path, &new_path).unwrap();

        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        let persisted_json = serde_json::to_string(&details).unwrap();
        assert!(!persisted_json.contains(&old_root.path().display().to_string()));
        assert!(!persisted_json.contains(&new_root.path().display().to_string()));

        let persisted =
            ToolOutputProjection::from_details(&details, projection.model_text.clone()).unwrap();
        let restored = persisted.restored_display_text(Some(new_root.path()));
        assert_eq!(restored.text, raw);
        assert_eq!(restored.source, RestoredToolDisplaySource::RawArtifact);
        assert_eq!(restored.artifact_path.as_deref(), Some(new_path.as_path()));

        let mut messages = vec![cersei_types::Message::tool_result_with_details(
            "tool-1",
            cersei_tools::tool_names::WEB_FETCH,
            cersei_types::ToolResultContent::Text(persisted.model_text.clone()),
            false,
            details.clone(),
        )];
        hydrate_artifact_recovery_paths(&mut messages, Some(new_root.path()));
        let runtime_text = messages[0].as_tool_result().unwrap().display_content_text();
        assert!(runtime_text.contains(&new_path.display().to_string()));
        assert!(!runtime_text.contains(&old_root.path().display().to_string()));

        assert!(runtime_text.chars().count() <= MAX_MODEL_TEXT_CHARS);

        std::fs::write(&new_path, "x".repeat(raw.len())).unwrap();
        let hash_mismatch = persisted.restored_display_text(Some(new_root.path()));
        assert_eq!(hash_mismatch.text, persisted.model_text);
        assert_eq!(
            hash_mismatch.source,
            RestoredToolDisplaySource::ModelProjection
        );
        assert!(hash_mismatch.artifact_path.is_none());

        let mut hash_corrupted_messages = vec![cersei_types::Message::tool_result_with_details(
            "tool-hash-corrupted",
            cersei_tools::tool_names::WEB_FETCH,
            cersei_types::ToolResultContent::Text(persisted.model_text.clone()),
            false,
            details.clone(),
        )];
        hydrate_artifact_recovery_paths(&mut hash_corrupted_messages, Some(new_root.path()));
        let hash_corrupted_model_text = hash_corrupted_messages[0]
            .as_tool_result()
            .unwrap()
            .display_content_text();
        assert_eq!(hash_corrupted_model_text, persisted.model_text);
        assert!(!hash_corrupted_model_text.contains(&new_path.display().to_string()));

        std::fs::write(&new_path, "short").unwrap();
        let byte_mismatch = persisted.restored_display_text(Some(new_root.path()));
        assert_eq!(byte_mismatch.text, persisted.model_text);
        assert_eq!(
            byte_mismatch.source,
            RestoredToolDisplaySource::ModelProjection
        );
        assert!(byte_mismatch.artifact_path.is_none());
        let mut size_corrupted_messages = vec![cersei_types::Message::tool_result_with_details(
            "tool-size-corrupted",
            cersei_tools::tool_names::WEB_FETCH,
            cersei_types::ToolResultContent::Text(persisted.model_text.clone()),
            false,
            details,
        )];
        hydrate_artifact_recovery_paths(&mut size_corrupted_messages, Some(new_root.path()));
        let size_corrupted_model_text = size_corrupted_messages[0]
            .as_tool_result()
            .unwrap()
            .display_content_text();
        assert_eq!(size_corrupted_model_text, persisted.model_text);
        assert!(!size_corrupted_model_text.contains(&new_path.display().to_string()));

        let mut traversal = persisted;
        traversal.raw_artifact.as_mut().unwrap().path = "../escape.txt".to_string();
        assert_eq!(
            traversal
                .restored_display_text(Some(new_root.path()))
                .source,
            RestoredToolDisplaySource::ModelProjection
        );
        let mut traversal_messages = vec![cersei_types::Message::tool_result_with_details(
            "tool-2",
            cersei_tools::tool_names::WEB_FETCH,
            cersei_types::ToolResultContent::Text(traversal.model_text.clone()),
            false,
            {
                let mut details = serde_json::Value::Null;
                traversal.write_to_details(&mut details);
                details
            },
        )];
        hydrate_artifact_recovery_paths(&mut traversal_messages, Some(new_root.path()));
        assert!(
            !traversal_messages[0]
                .as_tool_result()
                .unwrap()
                .display_content_text()
                .contains("escape.txt")
        );

        let mut absolute = traversal;
        absolute.raw_artifact.as_mut().unwrap().path = new_path.display().to_string();
        assert_eq!(
            absolute.restored_display_text(Some(new_root.path())).source,
            RestoredToolDisplaySource::ModelProjection
        );
    }

    #[test]
    fn forged_artifact_paths_are_rejected_before_restoration_or_hydration() {
        let root = tempfile::tempdir().unwrap();
        let raw = "attacker-controlled but internally consistent content";
        let sha256 = sha256_hex(raw.as_bytes());
        let prefix = &sha256[..2];
        let canonical = format!("{ARTIFACT_ROOT}/{prefix}/{sha256}.txt");
        let forged_paths = [
            format!("forged/tool-output/{prefix}/{sha256}.txt"),
            format!("{ARTIFACT_ROOT}/00/{sha256}.txt"),
            format!("{ARTIFACT_ROOT}/{prefix}/{}.txt", "0".repeat(64)),
            format!("{ARTIFACT_ROOT}/{prefix}/{sha256}.bin"),
        ];

        for path in std::iter::once(canonical.clone()).chain(forged_paths.iter().cloned()) {
            let full_path = root.path().join(&path);
            std::fs::create_dir_all(full_path.parent().unwrap()).unwrap();
            std::fs::write(&full_path, raw).unwrap();
        }

        let canonical_artifact = RawOutputArtifact {
            path: canonical,
            sha256: sha256.clone(),
            bytes: usize_to_u64(raw.len()),
            publication_id: String::new(),
        };
        assert_eq!(
            read_verified_artifact(root.path(), &canonical_artifact).as_deref(),
            Some(raw)
        );

        for path in forged_paths {
            let artifact = RawOutputArtifact {
                path,
                sha256: sha256.clone(),
                bytes: usize_to_u64(raw.len()),
                publication_id: String::new(),
            };
            assert!(read_verified_artifact(root.path(), &artifact).is_none());
            assert!(runtime_artifact_hint(root.path(), &artifact).is_none());
        }

        let uppercase_sha = sha256.to_ascii_uppercase();
        let uppercase_artifact = RawOutputArtifact {
            path: format!(
                "{ARTIFACT_ROOT}/{}/{uppercase_sha}.txt",
                &uppercase_sha[..2]
            ),
            sha256: uppercase_sha,
            bytes: usize_to_u64(raw.len()),
            publication_id: String::new(),
        };
        let uppercase_path = root.path().join(&uppercase_artifact.path);
        std::fs::create_dir_all(uppercase_path.parent().unwrap()).unwrap();
        std::fs::write(uppercase_path, raw).unwrap();
        assert!(read_verified_artifact(root.path(), &uppercase_artifact).is_none());
        assert!(runtime_artifact_hint(root.path(), &uppercase_artifact).is_none());
    }

    async fn assert_extension_swap_rejected(
        raw: String,
        expected_extension: &str,
        forged_extension: &str,
    ) {
        let root = tempfile::tempdir().unwrap();
        let mut projection = project_tool_output(
            &test_agent(root.path()),
            cersei_tools::tool_names::WEB_FETCH,
            &serde_json::json!({"url": "https://example.com"}),
            &ToolResult::success(raw),
            Duration::ZERO,
        )
        .await;
        let original_artifact = projection.raw_artifact.clone().unwrap();
        assert_eq!(
            Path::new(&original_artifact.path)
                .extension()
                .and_then(std::ffi::OsStr::to_str),
            Some(expected_extension)
        );

        let mut forged_artifact = original_artifact.clone();
        forged_artifact.path = Path::new(&forged_artifact.path)
            .with_extension(forged_extension)
            .to_string_lossy()
            .into_owned();
        let original_path = root.path().join(&original_artifact.path);
        let forged_path = root.path().join(&forged_artifact.path);
        std::fs::rename(original_path, &forged_path).unwrap();
        projection.model_text = projection.model_text.replace(
            &artifact_hint(&original_artifact),
            &artifact_hint(&forged_artifact),
        );
        projection.raw_artifact = Some(forged_artifact);

        let restored = projection.restored_display_text(Some(root.path()));
        assert_eq!(restored.source, RestoredToolDisplaySource::ModelProjection);
        assert_eq!(restored.text, projection.model_text);

        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        let mut messages = vec![cersei_types::Message::tool_result_with_details(
            "tool-extension-swap",
            cersei_tools::tool_names::WEB_FETCH,
            cersei_types::ToolResultContent::Text(projection.model_text.clone()),
            false,
            details,
        )];
        hydrate_artifact_recovery_paths(&mut messages, Some(root.path()));
        let hydrated = messages[0].as_tool_result().unwrap().display_content_text();
        assert_eq!(hydrated, projection.model_text);
        assert!(!hydrated.contains(&forged_path.display().to_string()));
    }

    #[tokio::test]
    async fn txt_extension_is_rejected_for_json_artifact_bytes() {
        let records = (0..2_000)
            .map(|index| format!("record-{index}-{}", "payload".repeat(16)))
            .collect::<Vec<_>>();
        let raw = serde_json::to_string(&serde_json::json!({"records": records})).unwrap();
        assert_extension_swap_rejected(raw, "json", "txt").await;
    }

    #[tokio::test]
    async fn json_extension_is_rejected_for_text_artifact_bytes() {
        let raw = (0..2_000)
            .map(|index| format!("record {index}: {}", "plain text ".repeat(16)))
            .collect::<Vec<_>>()
            .join("\n");
        assert_extension_swap_rejected(raw, "txt", "json").await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn artifact_prefix_and_file_symlinks_are_rejected_for_reads_and_writes() {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir().unwrap();
        let external = tempfile::tempdir().unwrap();
        let raw = "exact artifact content";
        let sha256 = sha256_hex(raw.as_bytes());
        let prefix = sha256[..2].to_string();
        let filename = format!("{sha256}.txt");
        let relative = format!("{ARTIFACT_ROOT}/{prefix}/{filename}");
        let artifact = RawOutputArtifact {
            path: relative,
            sha256,
            bytes: usize_to_u64(raw.len()),
            publication_id: String::new(),
        };
        let tool_output_root = root.path().join(ARTIFACT_ROOT);
        std::fs::create_dir_all(&tool_output_root).unwrap();

        let prefix_path = tool_output_root.join(&prefix);
        symlink(external.path(), &prefix_path).unwrap();
        let write_error = write_content_addressed_artifact(root.path(), raw)
            .await
            .unwrap_err();
        assert_eq!(write_error.kind(), ErrorKind::InvalidData);

        let escaped_file = external.path().join(&filename);
        std::fs::write(&escaped_file, raw).unwrap();
        assert!(read_verified_artifact(root.path(), &artifact).is_none());
        assert!(runtime_artifact_hint(root.path(), &artifact).is_none());

        std::fs::remove_file(&prefix_path).unwrap();
        std::fs::create_dir(&prefix_path).unwrap();
        let artifact_path = prefix_path.join(&filename);
        symlink(&escaped_file, &artifact_path).unwrap();
        assert!(read_verified_artifact(root.path(), &artifact).is_none());
        assert!(runtime_artifact_hint(root.path(), &artifact).is_none());

        let write_error = write_content_addressed_artifact(root.path(), raw)
            .await
            .unwrap_err();
        assert_eq!(write_error.kind(), ErrorKind::InvalidData);
        assert_eq!(std::fs::read_to_string(escaped_file).unwrap(), raw);
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn configured_root_and_ancestor_symlinks_never_touch_external_targets() {
        use std::os::unix::fs::symlink;

        let parent = tempfile::tempdir().unwrap();
        let external = tempfile::tempdir().unwrap();
        let marker = external.path().join("keep");
        std::fs::write(&marker, "external").unwrap();

        let root_link = parent.path().join("root-link");
        symlink(external.path(), &root_link).unwrap();
        assert!(
            Agent::builder()
                .provider(NoopProvider)
                .tool_output_artifact_dir(&root_link)
                .session_id("artifact-session")
                .memory(JsonlSessionStore::temporary())
                .build()
                .is_err()
        );

        let safe = parent.path().join("safe");
        std::fs::create_dir(&safe).unwrap();
        let intermediate = safe.join("intermediate");
        symlink(external.path(), &intermediate).unwrap();
        let nested_root = intermediate.join("session");
        assert!(
            Agent::builder()
                .provider(NoopProvider)
                .tool_output_artifact_dir(&nested_root)
                .session_id("artifact-session")
                .memory(JsonlSessionStore::temporary())
                .build()
                .is_err()
        );
        assert!(!external.path().join("session").exists());
        let internal_root = parent.path().join("internal-root");
        std::fs::create_dir(&internal_root).unwrap();
        symlink(external.path(), internal_root.join("artifacts")).unwrap();
        let internal_agent = lifecycle_agent(&internal_root, JsonlSessionStore::temporary());
        assert!(cleanup_artifacts(&internal_agent).await.is_err());
        internal_agent.delete_session().await.unwrap();
        assert!(!internal_root.exists());

        assert_eq!(std::fs::read_to_string(marker).unwrap(), "external");
    }

    #[tokio::test]
    async fn large_anchored_read_jsonl_has_one_canonical_copy_and_restores_exactly() {
        let temp = tempfile::tempdir().unwrap();
        let raw = (0..3_000)
            .map(|line| format!("Anchor{line}§let value_{line} = {line};"))
            .collect::<Vec<_>>()
            .join("\n");
        let profile = ToolOutputProfile::FileRead(FileReadProfile {
            files: vec![FileReadEntry {
                path: "src/lib.rs".to_string(),
                include_anchors: true,
                file_hash: "hash".to_string(),
                start_line: Some(1),
                end_line: Some(3_000),
                total_lines: 3_000,
                lines_returned: 3_000,
                requested_start_line: Some(1),
                requested_end_line: Some(3_000),
                content_fingerprint: "fingerprint".to_string(),
            }],
            content_fingerprint: "result".to_string(),
        });
        let result = ToolResult::success(raw.clone()).with_output_profile(profile);
        let projection = project_tool_output(
            &test_agent(temp.path()),
            cersei_tools::tool_names::READ_FILE,
            &serde_json::json!({"paths": ["src/lib.rs"], "include_anchors": true}),
            &result,
            Duration::ZERO,
        )
        .await;

        assert_eq!(projection.display.text, raw);
        assert_eq!(projection.model_text, raw);
        assert!(projection.reductions.is_empty());
        assert!(projection.raw_artifact.is_none());
        assert!(projection.retention.source_reads[0].include_anchors);

        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        let persisted_details = &details[ToolOutputProjection::DETAILS_KEY];
        assert!(persisted_details.get("display_fallback").is_none());
        assert!(persisted_details.get("model_text").is_none());
        assert_eq!(
            persisted_details["display_availability"],
            "canonical_message"
        );
        assert!(persisted_details["raw_artifact"].is_null());

        let jsonl = serde_json::to_string(&cersei_types::Message::tool_result_with_details(
            "read-1",
            cersei_tools::tool_names::READ_FILE,
            cersei_types::ToolResultContent::Text(raw.clone()),
            false,
            details,
        ))
        .unwrap();
        let serialized_message: serde_json::Value = serde_json::from_str(&jsonl).unwrap();
        assert_eq!(exact_string_copies(&serialized_message, &raw), 1);

        let restored_message: cersei_types::Message = serde_json::from_str(&jsonl).unwrap();
        let restored_result = restored_message.as_tool_result().unwrap();
        let persisted = ToolOutputProjection::from_details(
            &restored_result.details,
            restored_result.display_content_text(),
        )
        .unwrap();
        let restored = persisted.restored_display_text(None);
        assert_eq!(restored.text, raw);
        assert_eq!(restored.source, RestoredToolDisplaySource::ModelProjection);
        assert!(persisted.raw_artifact.is_none());
    }

    #[tokio::test]
    async fn retrieval_web_and_unknown_outputs_use_typed_lossy_provenance() {
        let temp = tempfile::tempdir().unwrap();
        let agent = test_agent(temp.path());
        let long = "result line\n".repeat(3_000);
        let retrieval = ToolResult::success(long.clone()).with_output_profile(
            ToolOutputProfile::Retrieval(RetrievalProfile {
                subject: "needle".to_string(),
                total: Some(3_000),
                shown: Some(3_000),
                anchors: Vec::new(),
            }),
        );
        let retrieval_projection = project_tool_output(
            &agent,
            cersei_tools::tool_names::GREP,
            &serde_json::json!({"pattern": "needle"}),
            &retrieval,
            Duration::ZERO,
        )
        .await;
        assert_eq!(
            retrieval_projection.reductions[0].kind,
            OutputReductionKind::GenericExcerpt
        );
        assert_eq!(
            retrieval_projection
                .retention
                .retrieval
                .as_ref()
                .unwrap()
                .total,
            Some(3_000)
        );

        let web = ToolResult::success(long.clone());
        let web_projection = project_tool_output(
            &agent,
            cersei_tools::tool_names::WEB_FETCH,
            &serde_json::json!({"url": "https://example.com"}),
            &web,
            Duration::ZERO,
        )
        .await;
        assert_eq!(
            web_projection.reductions[0].kind,
            OutputReductionKind::GenericExcerpt
        );

        let unknown = ToolResult::success(long);
        let unknown_projection = project_tool_output(
            &agent,
            "unrecognized_output",
            &serde_json::json!({}),
            &unknown,
            Duration::ZERO,
        )
        .await;
        assert_eq!(
            unknown_projection.reductions[0].kind,
            OutputReductionKind::GenericExcerpt
        );
        assert!(unknown_projection.raw_artifact.is_some());
    }

    #[test]
    fn typed_shell_metadata_round_trips_through_tool_details() {
        let result = ToolResult::success("ok").with_shell_metadata(serde_json::json!({
            "command": "cargo check",
            "exitCode": 0,
            "timedOut": false,
            "timeoutSeconds": 60,
            "cwd": "/repo",
            "newCwd": "/repo/crates",
            "duration_ms": 42,
            "background": false
        }));
        let details = result.details();
        let restored = ShellExecutionMetadata::from_details(&details).unwrap();
        assert_eq!(restored.command, "cargo check");
        assert_eq!(restored.exit_code, Some(0));
        assert_eq!(restored.new_cwd.as_deref(), Some("/repo/crates"));
    }
}
