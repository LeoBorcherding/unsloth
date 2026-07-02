use std::path::Path;

use cersei_provider::{CompletionRequest, ProviderOptions, StreamAccumulator};
use cersei_tools::{ToolOutputProfile, ToolResult, tool_names};
use cersei_types::Message;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Agent, events::ToolResultCompactionStage};

use super::CompactedToolText;

const RAW_OUTPUT_ARTIFACT_DETAILS_KEY: &str = "raw_output_artifact";
const ARTIFACT_ROOT: &str = "artifacts/tool-output";
const SUMMARY_TRIGGER_FALLBACK_CHARS: usize = 16_000;
const SUMMARY_TRIGGER_MIN_CHARS: usize = 8_000;
const SUMMARY_TRIGGER_MAX_CHARS: usize = 24_000;
const SUMMARY_INPUT_SPLIT_CHARS: usize = 50_000;
const SUMMARY_INPUT_MAX_CHARS: usize = 100_000;
const SUMMARY_OUTPUT_MAX_LINES: usize = 40;
const SUMMARY_OUTPUT_MAX_CHARS: usize = 4_800;
const SUMMARY_MAX_TOKENS: u32 = 1_200;

#[derive(Debug)]
pub(in crate::runner) struct FinalizedToolText {
    pub(in crate::runner) content: String,
    pub(in crate::runner) compactions: Vec<crate::events::ToolResultCompaction>,
    pub(in crate::runner) raw_output_artifact: Option<RawOutputArtifact>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::runner) struct RawOutputArtifact {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub strategy: String,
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

/// Finalizes the model-visible text for unusually large textual tool output.
pub(in crate::runner) async fn finalize_model_visible_tool_result(
    agent: &Agent,
    tool_call_id: &str,
    tool_name: &str,
    result: &ToolResult,
    capped: CompactedToolText,
) -> FinalizedToolText {
    let mut output = FinalizedToolText {
        content: capped.content,
        compactions: capped.compaction.into_iter().collect(),
        raw_output_artifact: None,
    };
    let context_window = agent.provider.context_window(model_name(agent));
    let trigger_chars = summary_trigger_chars(context_window);

    if output.content.len() <= trigger_chars || !should_summarize(tool_name, &result.output_profile)
    {
        return output;
    }

    let Some(artifact_dir) = agent.runtime.tool_output_artifact_dir.as_deref() else {
        return output;
    };
    let mut artifact =
        match write_raw_output_artifact(artifact_dir, &result.content, "llm-summary").await {
            Ok(artifact) => artifact,
            Err(error) => {
                tracing::warn!(
                    target: "cersei_agent",
                    tool = tool_name,
                    error = %error,
                    "failed to write raw tool output artifact; leaving capped tool result unchanged"
                );
                return output;
            }
        };

    let (finalized_content, compaction_strategy) =
        match summarize_large_output(agent, tool_name, &result.content, &artifact).await {
            Ok(summary) if !summary.trim().is_empty() => {
                let summary = limit_summary_output(&summary);
                (model_visible_summary(&summary, &artifact), "llm-summary")
            }
            Ok(_) => {
                artifact.strategy = "deterministic-fallback".to_string();
                (
                    deterministic_fallback(&output.content, trigger_chars, &artifact),
                    "deterministic-fallback",
                )
            }
            Err(error) => {
                tracing::warn!(
                    target: "cersei_agent",
                    tool = tool_name,
                    error = %error,
                    "large tool output summary failed; using deterministic artifact fallback"
                );
                artifact.strategy = "deterministic-fallback".to_string();
                (
                    deterministic_fallback(&output.content, trigger_chars, &artifact),
                    "deterministic-fallback",
                )
            }
        };

    let compaction = crate::events::ToolResultCompaction::new(
        ToolResultCompactionStage::OutputCap,
        tool_name,
        output.content.len(),
        finalized_content.len(),
        compaction_strategy,
        result.output_profile.diagnostic_kind(),
    )
    .with_tool_call_id(tool_call_id)
    .with_artifact(artifact.path.clone(), artifact.strategy.clone());
    output.compactions.push(compaction);
    output.raw_output_artifact = Some(artifact);
    output.content = finalized_content;
    output
}

fn model_name(agent: &Agent) -> &str {
    agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6")
}

pub(in crate::runner) fn summary_trigger_chars(context_window_tokens: u64) -> usize {
    if context_window_tokens == 0 {
        return SUMMARY_TRIGGER_FALLBACK_CHARS;
    }
    let scaled = context_window_tokens.saturating_div(32).saturating_mul(4);
    usize::try_from(scaled)
        .unwrap_or(usize::MAX)
        .clamp(SUMMARY_TRIGGER_MIN_CHARS, SUMMARY_TRIGGER_MAX_CHARS)
}

fn should_summarize(tool_name: &str, profile: &ToolOutputProfile) -> bool {
    if !profile.is_generic() {
        return false;
    }

    matches!(tool_name, tool_names::WEB_SEARCH | tool_names::SYNTHETIC_OUTPUT) || !matches!(
        tool_name.trim().to_ascii_lowercase().as_str(),
        "ask_user"
            | "edit_file"
            | "edit_notebook"
            | "intermediate_answer"
            | "read_file"
            | "read_skill"
            | "replace_symbol"
            | "search_code"
            | "search_contents_by_grep"
            | "search_memory"
            | "search_paths_by_glob"
            | "submit"
            | "update_status"
            | "web_search"
            | "write_to_file"
    )
}

async fn write_raw_output_artifact(
    artifact_dir: &Path,
    raw_output: &str,
    strategy: &str,
) -> std::io::Result<RawOutputArtifact> {
    let sha256 = sha256_hex(raw_output.as_bytes());
    let prefix = sha256.get(..2).unwrap_or("00");
    let extension = artifact_extension(raw_output);
    let relative_path = format!("{ARTIFACT_ROOT}/{prefix}/{sha256}.{extension}");
    let full_path = artifact_dir.join(&relative_path);
    if tokio::fs::try_exists(&full_path).await? {
        return Ok(RawOutputArtifact {
            path: relative_path,
            sha256,
            bytes: usize_to_u64(raw_output.len()),
            strategy: strategy.to_string(),
        });
    }

    if let Some(parent) = full_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    tokio::fs::write(&full_path, raw_output).await?;
    Ok(RawOutputArtifact {
        path: relative_path,
        sha256,
        bytes: usize_to_u64(raw_output.len()),
        strategy: strategy.to_string(),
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

async fn summarize_large_output(
    agent: &Agent,
    tool_name: &str,
    raw_output: &str,
    artifact: &RawOutputArtifact,
) -> cersei_types::Result<String> {
    let request = CompletionRequest {
        model: model_name(agent).to_string(),
        messages: vec![Message::user(summary_request_text(
            tool_name,
            raw_output,
            artifact,
        ))],
        system: Some(
            "You compress large tool outputs for a coding agent. Preserve exact facts, command failures, counts, paths, and next-step evidence. Do not invent details."
                .to_string(),
        ),
        tools: Vec::new(),
        max_tokens: SUMMARY_MAX_TOKENS.min(agent.model.max_tokens),
        temperature: Some(0.0),
        stop_sequences: Vec::new(),
        options: ProviderOptions::default(),
    };
    let stream = agent.provider.complete(request).await?;
    let mut rx = stream.into_receiver();
    let mut accumulator = StreamAccumulator::new();
    while let Some(event) = rx.recv().await {
        accumulator.process_event(event);
    }
    Ok(accumulator.into_response()?.message.display_text())
}

fn summary_request_text(tool_name: &str, raw_output: &str, artifact: &RawOutputArtifact) -> String {
    let bounded = bounded_summary_input(raw_output);
    format!(
        "Summarize this large `{tool_name}` tool output for model context.\n\n\
         Requirements:\n\
         - Maximum {SUMMARY_OUTPUT_MAX_LINES} lines.\n\
         - Prefer concrete findings over narration.\n\
         - Preserve errors, failing commands, paths, counts, IDs, and final status.\n\
         - Say when the middle was omitted from the summarization input.\n\
         - Mention that exact raw output is available in artifact `{}` with sha256 `{}`.\n\n\
         Tool output:\n\n{bounded}",
        artifact.path, artifact.sha256
    )
}

fn bounded_summary_input(raw_output: &str) -> String {
    if raw_output.len() <= SUMMARY_INPUT_MAX_CHARS {
        return raw_output.to_string();
    }

    let head_end = char_boundary_at_or_before(raw_output, SUMMARY_INPUT_SPLIT_CHARS);
    let tail_start = char_boundary_at_or_after(
        raw_output,
        raw_output.len().saturating_sub(SUMMARY_INPUT_SPLIT_CHARS),
    );
    let omitted = tail_start.saturating_sub(head_end);
    format!(
        "{}\n\n[... {omitted} chars omitted from summarizer input; inspect raw artifact for exact middle ...]\n\n{}",
        &raw_output[..head_end],
        &raw_output[tail_start..]
    )
}

fn limit_summary_output(summary: &str) -> String {
    let mut output = String::new();
    let mut used_chars = 0usize;
    let mut used_lines = 0usize;

    for line in summary.lines() {
        if used_lines >= SUMMARY_OUTPUT_MAX_LINES || used_chars >= SUMMARY_OUTPUT_MAX_CHARS {
            break;
        }
        if used_lines > 0 {
            output.push('\n');
        }
        for ch in line.chars() {
            if used_chars >= SUMMARY_OUTPUT_MAX_CHARS {
                break;
            }
            output.push(ch);
            used_chars = used_chars.saturating_add(1);
        }
        used_lines = used_lines.saturating_add(1);
    }

    output.trim().to_string()
}

fn model_visible_summary(summary: &str, artifact: &RawOutputArtifact) -> String {
    format!(
        "{summary}\n\nFull raw tool output artifact: `{}` (sha256 `{}`, {} bytes). Recovery: use `rg` or `grep` on the artifact for exact details instead of loading the whole file.",
        artifact.path, artifact.sha256, artifact.bytes
    )
}

fn deterministic_fallback(
    content: &str,
    trigger_chars: usize,
    artifact: &RawOutputArtifact,
) -> String {
    let target = trigger_chars.min(content.len());
    let head_chars = target.saturating_mul(3) / 5;
    let tail_chars = target.saturating_sub(head_chars);
    let head_end = char_boundary_at_or_before(content, head_chars);
    let tail_start = char_boundary_at_or_after(content, content.len().saturating_sub(tail_chars));
    let omitted = tail_start.saturating_sub(head_end);
    format!(
        "{}\n\n[... {omitted} chars omitted after summary failed; exact raw output saved at `{}` ...]\n\n{}\n\nFull raw tool output artifact: `{}` (sha256 `{}`, {} bytes). Recovery: use `rg` or `grep` on the artifact for exact details instead of loading the whole file.",
        &content[..head_end],
        artifact.path,
        &content[tail_start..],
        artifact.path,
        artifact.sha256,
        artifact.bytes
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
    use std::{
        path::PathBuf,
        sync::{Arc, Mutex},
    };

    use async_trait::async_trait;
    use cersei_provider::{CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{FileReadEntry, FileReadProfile};
    use cersei_types::{CerseiError, StopReason, StreamEvent, Usage};

    use super::*;

    #[derive(Clone)]
    struct SummaryProvider {
        summary: Result<&'static str, &'static str>,
        requests: Arc<Mutex<Vec<CompletionRequest>>>,
        context_window: u64,
    }

    impl SummaryProvider {
        fn summary(summary: &'static str) -> Self {
            Self {
                summary: Ok(summary),
                requests: Arc::new(Mutex::new(Vec::new())),
                context_window: 128_000,
            }
        }

        fn failing() -> Self {
            Self {
                summary: Err("summary unavailable"),
                requests: Arc::new(Mutex::new(Vec::new())),
                context_window: 128_000,
            }
        }

        fn requests(&self) -> Vec<CompletionRequest> {
            self.requests
                .lock()
                .expect("request capture mutex should not be poisoned")
                .clone()
        }
    }

    #[async_trait]
    impl Provider for SummaryProvider {
        fn name(&self) -> &'static str {
            "summary"
        }

        fn context_window(&self, _model: &str) -> u64 {
            self.context_window
        }

        fn capabilities(&self, _model: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(
            &self,
            request: CompletionRequest,
        ) -> cersei_types::Result<CompletionStream> {
            self.requests
                .lock()
                .expect("request capture mutex should not be poisoned")
                .push(request);
            match self.summary {
                Ok(summary) => Ok(summary_stream(summary)),
                Err(message) => Err(CerseiError::Provider(message.to_string())),
            }
        }
    }

    fn summary_stream(summary: &'static str) -> CompletionStream {
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        tokio::spawn(async move {
            let _ = tx
                .send(StreamEvent::MessageStart {
                    id: "summary-message".to_string(),
                    model: "summary".to_string(),
                })
                .await;
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                })
                .await;
            let _ = tx
                .send(StreamEvent::TextDelta {
                    index: 0,
                    text: summary.to_string(),
                })
                .await;
            let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
            let _ = tx
                .send(StreamEvent::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: Some(Usage::default()),
                })
                .await;
            let _ = tx.send(StreamEvent::MessageStop).await;
        });
        CompletionStream::new(rx)
    }

    fn agent_with_artifact_dir(provider: SummaryProvider, dir: impl Into<PathBuf>) -> Agent {
        Agent::builder()
            .provider(provider)
            .model("test-model")
            .tool_output_artifact_dir(dir)
            .build_sync()
            .expect("agent should build")
    }

    #[test]
    fn summary_trigger_chars_scales_with_context_window() {
        assert_eq!(summary_trigger_chars(0), 16_000);
        assert_eq!(summary_trigger_chars(32_000), 8_000);
        assert_eq!(summary_trigger_chars(128_000), 16_000);
        assert_eq!(summary_trigger_chars(1_000_000), 24_000);
    }

    #[tokio::test]
    async fn large_shell_output_writes_artifact_and_model_summary() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let provider = SummaryProvider::summary("Summary line\nSecond line");
        let captured = provider.clone();
        let agent = agent_with_artifact_dir(provider, temp.path());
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
        assert!(finalized.content.contains("Summary line"));
        assert!(finalized.content.contains("Full raw tool output artifact"));
        assert!(finalized.content.contains(&artifact.sha256));
        assert_eq!(artifact.bytes, u64::try_from(raw.len()).unwrap());
        assert_eq!(artifact.strategy, "llm-summary");
        assert!(temp.path().join(&artifact.path).exists());
        assert_eq!(captured.requests().len(), 1);
        assert_eq!(
            finalized
                .compactions
                .last()
                .and_then(|compaction| compaction.artifact_path.as_deref()),
            Some(artifact.path.as_str())
        );
    }

    #[tokio::test]
    async fn summarizer_input_is_bounded_to_head_and_tail() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let provider = SummaryProvider::summary("bounded summary");
        let captured = provider.clone();
        let agent = agent_with_artifact_dir(provider, temp.path());
        let raw = format!(
            "{}{}{}",
            "head-marker\n".repeat(5_000),
            "middle-marker\n".repeat(20_000),
            "tail-marker\n".repeat(5_000)
        );
        let capped = CompactedToolText::unchanged(&raw[..20_000]);
        let result = ToolResult::success(raw);

        let _ = finalize_model_visible_tool_result(
            &agent,
            "tool-1",
            tool_names::SHELL,
            &result,
            capped,
        )
        .await;

        let request_text = captured.requests()[0].messages[0].display_text();
        assert!(request_text.contains("head-marker"));
        assert!(request_text.contains("tail-marker"));
        assert!(request_text.contains("omitted from summarizer input"));
        assert!(!request_text.contains("middle-marker\nmiddle-marker\nmiddle-marker"));
    }

    #[tokio::test]
    async fn summarizer_failure_falls_back_and_keeps_artifact() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let agent = agent_with_artifact_dir(SummaryProvider::failing(), temp.path());
        let raw = "full raw line\n".repeat(3_000);
        let capped = CompactedToolText::unchanged(&raw[..20_000]);
        let result = ToolResult::success(raw);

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
            .expect("artifact metadata should still be present");
        assert!(finalized.content.contains("summary failed"));
        assert!(temp.path().join(&artifact.path).exists());
    }

    #[tokio::test]
    async fn missing_artifact_dir_leaves_large_output_unchanged() {
        let provider = SummaryProvider::summary("must not be called");
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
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
        assert!(captured.requests().is_empty());
    }

    #[tokio::test]
    async fn source_file_outputs_are_not_llm_summarized() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let provider = SummaryProvider::summary("must not be called");
        let captured = provider.clone();
        let agent = agent_with_artifact_dir(provider, temp.path());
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
        assert!(captured.requests().is_empty());
    }

    #[test]
    fn raw_output_artifact_serializes_into_details() {
        let mut details = serde_json::Value::Null;
        let artifact = RawOutputArtifact {
            path: "artifacts/tool-output/ab/hash.txt".to_string(),
            sha256: "hash".to_string(),
            bytes: 123,
            strategy: "llm-summary".to_string(),
        };

        artifact.write_to_details(&mut details);

        assert_eq!(
            details[RAW_OUTPUT_ARTIFACT_DETAILS_KEY]["path"],
            "artifacts/tool-output/ab/hash.txt"
        );
        assert_eq!(details[RAW_OUTPUT_ARTIFACT_DETAILS_KEY]["bytes"], 123);
    }
}
