use std::path::Path;

use cersei_tools::{ToolOutputProfile, ToolResult, tool_names};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{
    Agent,
    events::{ToolResultCompaction, ToolResultCompactionStage},
};

use super::CompactedToolText;

const RAW_OUTPUT_ARTIFACT_DETAILS_KEY: &str = "raw_output_artifact";
const ARTIFACT_ROOT: &str = "artifacts/tool-output";
const ARTIFACT_TRIGGER_FALLBACK_CHARS: usize = 16_000;
const ARTIFACT_TRIGGER_MIN_CHARS: usize = 8_000;
const ARTIFACT_TRIGGER_MAX_CHARS: usize = 24_000;

#[derive(Debug)]
pub(in crate::runner) struct FinalizedToolText {
    pub(in crate::runner) content: String,
    pub(in crate::runner) compactions: Vec<ToolResultCompaction>,
    pub(in crate::runner) raw_output_artifact: Option<RawOutputArtifact>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(in crate::runner) struct RawOutputArtifact {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub strategy: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WrittenRawOutputArtifact {
    metadata: RawOutputArtifact,
    absolute_path: String,
}

impl RawOutputArtifact {
    pub(in crate::runner) fn write_to_details(&self, details: &mut serde_json::Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(value) = serde_json::to_value(self)
        {
            map.insert(RAW_OUTPUT_ARTIFACT_DETAILS_KEY.to_string(), value);
        }
    }
}

pub(in crate::runner) async fn finalize_model_visible_tool_result(
    agent: &Agent,
    tool_call_id: &str,
    tool_name: &str,
    result: &ToolResult,
    capped: CompactedToolText,
) -> FinalizedToolText {
    let mut output = FinalizedToolText {
        content: capped.content,
        compactions: capped.compactions,
        raw_output_artifact: None,
    };

    let context_window = agent.provider.context_window(model_name(agent));
    let trigger_chars = artifact_trigger_chars(context_window);
    let should_write_artifact = should_write_large_artifact(tool_name, &result.output_profile);
    let needs_large_fallback = should_write_artifact && output.content.len() > trigger_chars;

    let compression_artifact =
        attach_compression_artifact(agent, &mut output, &result.content, !needs_large_fallback)
            .await;

    let has_output_cap =
        has_compaction_stage(&output.compactions, ToolResultCompactionStage::OutputCap);
    if !should_write_artifact || (!needs_large_fallback && !has_output_cap) {
        return output;
    }

    let artifact = if needs_large_fallback {
        let Some(artifact) = write_fallback_artifact(agent, tool_name, &result.content).await
        else {
            return output;
        };
        artifact
    } else if let Some(artifact) = compression_artifact {
        artifact
    } else {
        let Some(artifact) = write_fallback_artifact(agent, tool_name, &result.content).await
        else {
            return output;
        };
        artifact
    };

    if needs_large_fallback {
        let finalized_content = deterministic_fallback(&output.content, trigger_chars, &artifact);
        let compaction = ToolResultCompaction::new(
            ToolResultCompactionStage::OutputCap,
            tool_name,
            output.content.len(),
            finalized_content.len(),
            "deterministic-fallback",
            result.output_profile.diagnostic_kind(),
        )
        .with_tool_call_id(tool_call_id);
        output.compactions.push(compaction);
        output.content = finalized_content;
        attach_artifact_to_stage(
            &mut output.compactions,
            ToolResultCompactionStage::OutputCap,
            &artifact.metadata,
            output.content.len(),
        );
        output.raw_output_artifact = Some(artifact.metadata);
        return output;
    }

    if ensure_artifact_hint_or_raw(&mut output, &result.content, &artifact) {
        attach_artifact_to_stage(
            &mut output.compactions,
            ToolResultCompactionStage::OutputCap,
            &artifact.metadata,
            output.content.len(),
        );
        output.raw_output_artifact = Some(artifact.metadata);
    } else {
        remove_compaction_stage(
            &mut output.compactions,
            ToolResultCompactionStage::OutputCap,
        );
    }

    output
}
async fn attach_compression_artifact(
    agent: &Agent,
    output: &mut FinalizedToolText,
    raw_output: &str,
    add_model_hint: bool,
) -> Option<WrittenRawOutputArtifact> {
    if !has_compaction_stage(
        &output.compactions,
        ToolResultCompactionStage::DeterministicCompression,
    ) {
        return None;
    }
    let artifact_dir = agent.runtime.tool_output_artifact_dir.as_deref()?;
    let artifact = match write_raw_output_artifact(
        artifact_dir,
        raw_output,
        "deterministic-compression",
    )
    .await
    {
        Ok(artifact) => artifact,
        Err(error) => {
            tracing::warn!(
                target: "cersei_agent",
                error = %error,
                "failed to write raw deterministic-compression artifact"
            );
            return None;
        }
    };

    if add_model_hint && !ensure_artifact_hint_or_raw(output, raw_output, &artifact) {
        remove_compaction_stage(
            &mut output.compactions,
            ToolResultCompactionStage::DeterministicCompression,
        );
        return None;
    }

    attach_artifact_to_stage(
        &mut output.compactions,
        ToolResultCompactionStage::DeterministicCompression,
        &artifact.metadata,
        output.content.len(),
    );
    output.raw_output_artifact = Some(artifact.metadata.clone());
    Some(artifact)
}

fn has_compaction_stage(
    compactions: &[ToolResultCompaction],
    stage: ToolResultCompactionStage,
) -> bool {
    compactions
        .iter()
        .any(|compaction| compaction.stage == stage)
}

fn remove_compaction_stage(
    compactions: &mut Vec<ToolResultCompaction>,
    stage: ToolResultCompactionStage,
) {
    compactions.retain(|compaction| compaction.stage != stage);
}

fn attach_artifact_to_stage(
    compactions: &mut [ToolResultCompaction],
    stage: ToolResultCompactionStage,
    artifact: &RawOutputArtifact,
    compacted_len: usize,
) {
    for compaction in compactions {
        if compaction.stage == stage {
            compaction.compacted_bytes = usize_to_u64(compacted_len);
            compaction.artifact_path = Some(artifact.path.clone());
            compaction.artifact_strategy = Some(artifact.strategy.clone());
        }
    }
}

fn ensure_artifact_hint_or_raw(
    output: &mut FinalizedToolText,
    raw_output: &str,
    artifact: &WrittenRawOutputArtifact,
) -> bool {
    if output.content.contains(&artifact.metadata.path) {
        return true;
    }
    let hinted_content = with_artifact_hint(&output.content, artifact);
    if hinted_content.len() < raw_output.len() {
        output.content = hinted_content;
        return true;
    }
    output.content = raw_output.to_string();
    false
}

async fn write_fallback_artifact(
    agent: &Agent,
    tool_name: &str,
    raw_output: &str,
) -> Option<WrittenRawOutputArtifact> {
    let artifact_dir = agent.runtime.tool_output_artifact_dir.as_deref()?;
    match write_raw_output_artifact(artifact_dir, raw_output, "deterministic-fallback").await {
        Ok(artifact) => Some(artifact),
        Err(error) => {
            tracing::warn!(
                target: "cersei_agent",
                tool = tool_name,
                error = %error,
                "failed to write raw tool output artifact; leaving capped tool result unchanged"
            );
            None
        }
    }
}

fn model_name(agent: &Agent) -> &str {
    agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6")
}

pub(in crate::runner) fn artifact_trigger_chars(context_window_tokens: u64) -> usize {
    if context_window_tokens == 0 {
        return ARTIFACT_TRIGGER_FALLBACK_CHARS;
    }
    let scaled = context_window_tokens.saturating_div(32).saturating_mul(4);
    usize::try_from(scaled)
        .unwrap_or(usize::MAX)
        .clamp(ARTIFACT_TRIGGER_MIN_CHARS, ARTIFACT_TRIGGER_MAX_CHARS)
}

fn should_write_large_artifact(tool_name: &str, profile: &ToolOutputProfile) -> bool {
    if !profile.is_generic() {
        return false;
    }

    matches!(tool_name, tool_names::WEB_SEARCH | tool_names::SYNTHETIC_OUTPUT) || !matches!(
        tool_name.trim().to_ascii_lowercase().as_str(),
        "ask_user"
            | "create"
            | "edit_file"
            | "edit_notebook"
            | "intermediate_answer"
            | "memory_read"
            | "memory_write"
            | "read_file"
            | "read_skill"
            | "search_code"
            | "search_contents_by_grep"
            | "search_paths_by_glob"
            | "submit"
            | "update_status"
            | "web_search"
    )
}

async fn write_raw_output_artifact(
    artifact_dir: &Path,
    raw_output: &str,
    strategy: &str,
) -> std::io::Result<WrittenRawOutputArtifact> {
    let sha256 = sha256_hex(raw_output.as_bytes());
    let prefix = sha256.get(..2).unwrap_or("00");
    let extension = artifact_extension(raw_output);
    let relative_path = format!("{ARTIFACT_ROOT}/{prefix}/{sha256}.{extension}");
    let full_path = artifact_dir.join(&relative_path);
    if tokio::fs::try_exists(&full_path).await? {
        return Ok(WrittenRawOutputArtifact {
            metadata: RawOutputArtifact {
                path: relative_path,
                sha256,
                bytes: usize_to_u64(raw_output.len()),
                strategy: strategy.to_string(),
            },
            absolute_path: full_path.display().to_string(),
        });
    }

    if let Some(parent) = full_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    tokio::fs::write(&full_path, raw_output).await?;
    Ok(WrittenRawOutputArtifact {
        metadata: RawOutputArtifact {
            path: relative_path,
            sha256,
            bytes: usize_to_u64(raw_output.len()),
            strategy: strategy.to_string(),
        },
        absolute_path: full_path.display().to_string(),
    })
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

fn artifact_extension(raw_output: &str) -> &'static str {
    if serde_json::from_str::<serde_json::Value>(raw_output).is_ok() {
        "json"
    } else {
        "txt"
    }
}

fn deterministic_fallback(
    content: &str,
    trigger_chars: usize,
    artifact: &WrittenRawOutputArtifact,
) -> String {
    let target = trigger_chars.min(content.len());
    let head_chars = target.saturating_mul(3) / 5;
    let tail_chars = target.saturating_sub(head_chars);
    let head_end = char_boundary_at_or_before(content, head_chars);
    let tail_start = char_boundary_at_or_after(content, content.len().saturating_sub(tail_chars));
    let omitted = tail_start.saturating_sub(head_end);
    format!(
        "{}\n\n[... {omitted} chars omitted; exact raw output saved at `{}` ...]\n\n{}\n\n{}",
        &content[..head_end],
        artifact.metadata.path,
        &content[tail_start..],
        artifact_hint(artifact)
    )
}
fn with_artifact_hint(content: &str, artifact: &WrittenRawOutputArtifact) -> String {
    format!("{}\n\n{}", content.trim_end(), artifact_hint(artifact))
}
fn artifact_hint(artifact: &WrittenRawOutputArtifact) -> String {
    format!(
        "Full raw tool output artifact: `{}` (sha256 `{}`, {} bytes). Recovery: use `rg` or `grep` on absolute path `{}` for exact details instead of loading the whole file.",
        artifact.metadata.path,
        artifact.metadata.sha256,
        artifact.metadata.bytes,
        artifact.absolute_path
    )
}
fn char_boundary_at_or_before(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index > 0 && !content.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn char_boundary_at_or_after(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index < content.len() && !content.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{FileReadEntry, FileReadProfile};

    use super::*;

    struct NoopProvider {
        context_window: u64,
    }

    impl NoopProvider {
        fn new(context_window: u64) -> Self {
            Self { context_window }
        }
    }

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _model: &str) -> u64 {
            self.context_window
        }

        fn capabilities(&self, _model: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(
            &self,
            _request: CompletionRequest,
        ) -> cersei_types::Result<CompletionStream> {
            unreachable!("finalize tests never call the provider")
        }
    }

    fn agent_with_artifact_dir(dir: impl Into<PathBuf>) -> Agent {
        Agent::builder()
            .provider(NoopProvider::new(128_000))
            .model("test-model")
            .tool_output_artifact_dir(dir)
            .build_sync()
            .expect("agent should build")
    }

    #[test]
    fn artifact_trigger_chars_scales_with_context_window() {
        assert_eq!(artifact_trigger_chars(0), 16_000);
        assert_eq!(artifact_trigger_chars(32_000), 8_000);
        assert_eq!(artifact_trigger_chars(128_000), 16_000);
        assert_eq!(artifact_trigger_chars(1_000_000), 24_000);
    }

    #[tokio::test]
    async fn large_shell_output_writes_artifact_and_deterministic_fallback() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let agent = agent_with_artifact_dir(temp.path());
        let raw = "full raw line\n".repeat(3_000);
        let capped = CompactedToolText::unchanged(&raw[..20_000]);
        let result = ToolResult::success(raw.clone());

        let finalized = finalize_model_visible_tool_result(
            &agent,
            "tool-1",
            tool_names::SHELL,
            &result,
            capped,
        )
        .await;

        let artifact = finalized
            .raw_output_artifact
            .expect("artifact metadata should be present");
        assert!(finalized.content.contains("exact raw output saved"));
        assert!(finalized.content.contains("Full raw tool output artifact"));
        assert!(finalized.content.contains(&artifact.sha256));

        assert!(
            finalized
                .content
                .contains(&temp.path().join(&artifact.path).display().to_string())
        );
        assert_eq!(artifact.bytes, u64::try_from(raw.len()).unwrap());
        assert_eq!(artifact.strategy, "deterministic-fallback");
        assert!(temp.path().join(&artifact.path).exists());
        assert_eq!(
            finalized
                .compactions
                .last()
                .and_then(|compaction| compaction.artifact_path.as_deref()),
            Some(artifact.path.as_str())
        );
    }

    #[tokio::test]
    async fn deterministic_compression_compaction_gets_recovery_artifact() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let agent = agent_with_artifact_dir(temp.path());
        let raw = "full raw line\n".repeat(1_000);
        let capped = CompactedToolText::compacted(
            ToolResultCompactionStage::DeterministicCompression,
            "tool-1",
            tool_names::SHELL,
            &raw,
            "compact summary".to_string(),
            "shell-line-cap",
            ToolOutputProfile::Generic.diagnostic_kind(),
        );
        let result = ToolResult::success(raw.clone());

        let finalized = finalize_model_visible_tool_result(
            &agent,
            "tool-1",
            tool_names::SHELL,
            &result,
            capped,
        )
        .await;

        let artifact = finalized
            .raw_output_artifact
            .expect("compression artifact should be present");
        assert_eq!(artifact.strategy, "deterministic-compression");
        assert!(finalized.content.contains("Full raw tool output artifact"));

        assert!(
            finalized
                .content
                .contains(&temp.path().join(&artifact.path).display().to_string())
        );
        assert_eq!(
            finalized
                .compactions
                .first()
                .and_then(|event| event.artifact_path.as_deref()),
            Some(artifact.path.as_str())
        );
    }

    #[tokio::test]
    async fn existing_output_cap_gets_raw_artifact_even_when_visible_text_is_under_trigger() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let agent = agent_with_artifact_dir(temp.path());
        let raw = "full raw line\n".repeat(5_000);
        let capped = CompactedToolText::compacted(
            ToolResultCompactionStage::OutputCap,
            "tool-1",
            tool_names::SHELL,
            &raw,
            "capped visible output".to_string(),
            "generic-char-cap",
            ToolOutputProfile::Generic.diagnostic_kind(),
        );
        let result = ToolResult::success(raw.clone());

        let finalized = finalize_model_visible_tool_result(
            &agent,
            "tool-1",
            tool_names::SHELL,
            &result,
            capped,
        )
        .await;

        let artifact = finalized
            .raw_output_artifact
            .expect("output cap artifact should be present");
        assert!(finalized.content.contains("capped visible output"));
        assert!(finalized.content.contains("Full raw tool output artifact"));
        assert!(
            finalized
                .content
                .contains(&temp.path().join(&artifact.path).display().to_string())
        );
        assert_eq!(
            finalized
                .compactions
                .first()
                .and_then(|event| event.artifact_path.as_deref()),
            Some(artifact.path.as_str())
        );
    }

    #[tokio::test]
    async fn small_lossy_compression_falls_back_to_raw_when_hint_would_be_larger() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let agent = agent_with_artifact_dir(temp.path());
        let raw = "raw details\n".to_string();
        let capped = CompactedToolText::compacted(
            ToolResultCompactionStage::DeterministicCompression,
            "tool-1",
            tool_names::SHELL,
            &raw,
            "short".to_string(),
            "shell-line-cap",
            ToolOutputProfile::Generic.diagnostic_kind(),
        );
        let result = ToolResult::success(raw.clone());

        let finalized = finalize_model_visible_tool_result(
            &agent,
            "tool-1",
            tool_names::SHELL,
            &result,
            capped,
        )
        .await;

        assert_eq!(finalized.content, raw);
        assert!(finalized.compactions.is_empty());
        assert!(finalized.raw_output_artifact.is_none());
    }

    #[tokio::test]
    async fn missing_artifact_dir_leaves_large_output_unchanged() {
        let agent = Agent::builder()
            .provider(NoopProvider::new(128_000))
            .model("test-model")
            .build_sync()
            .expect("agent should build");
        let content = "visible line\n".repeat(3_000);
        let capped = CompactedToolText::unchanged(&content);
        let result = ToolResult::success(content.clone());

        let finalized = finalize_model_visible_tool_result(
            &agent,
            "tool-1",
            tool_names::SHELL,
            &result,
            capped,
        )
        .await;

        assert_eq!(finalized.content, content);
        assert!(finalized.raw_output_artifact.is_none());
    }

    #[tokio::test]
    async fn source_file_outputs_are_not_artifact_capped() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let agent = agent_with_artifact_dir(temp.path());
        let content = "source line\n".repeat(3_000);
        let capped = CompactedToolText::unchanged(&content);
        let result = ToolResult::success(content.clone()).with_output_profile(
            ToolOutputProfile::FileRead(FileReadProfile {
                files: vec![FileReadEntry {
                    path: "src/lib.rs".to_string(),
                    include_anchors: false,
                    file_hash: "file-hash".to_string(),
                    start_line: Some(1),
                    end_line: Some(3_000),
                    total_lines: 3_000,
                    lines_returned: 3_000,
                    requested_start_line: None,
                    requested_end_line: None,
                    content_fingerprint: "file-fingerprint".to_string(),
                }],
                content_fingerprint: "result-fingerprint".to_string(),
            }),
        );

        let finalized = finalize_model_visible_tool_result(
            &agent,
            "tool-1",
            tool_names::READ_FILE,
            &result,
            capped,
        )
        .await;

        assert_eq!(finalized.content, content);
        assert!(finalized.raw_output_artifact.is_none());
    }

    #[test]
    fn raw_output_artifact_serializes_into_details() {
        let mut details = serde_json::Value::Null;
        let artifact = RawOutputArtifact {
            path: "artifacts/tool-output/ab/hash.txt".to_string(),
            sha256: "hash".to_string(),
            bytes: 123,
            strategy: "deterministic-fallback".to_string(),
        };

        artifact.write_to_details(&mut details);

        assert_eq!(
            details[RAW_OUTPUT_ARTIFACT_DETAILS_KEY]["path"],
            "artifacts/tool-output/ab/hash.txt"
        );
        assert_eq!(details[RAW_OUTPUT_ARTIFACT_DETAILS_KEY]["bytes"], 123);
    }
}
