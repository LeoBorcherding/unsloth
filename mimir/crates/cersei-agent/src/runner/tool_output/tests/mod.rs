use std::{collections::HashSet, io::ErrorKind, path::Path, time::Duration};

use super::artifacts::{
    ARTIFACT_FAULT_PUBLICATION_LOCK, ARTIFACT_FAULT_PUBLICATION_OPEN, ARTIFACT_FAULT_REMOVE,
    ARTIFACT_ROOT, ARTIFACT_SESSION_MARKER, artifact_hint, read_verified_artifact,
    runtime_artifact_hint, sha256_hex, write_content_addressed_artifact, write_raw_output_artifact,
};
use super::projection::MAX_MODEL_TEXT_CHARS;
use crate::Agent;
use async_trait::async_trait;
use cersei_tools::ToolResult;

use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei_tools::{
    FileReadEntry, FileReadProfile, RetrievalProfile, ShellExecutionMetadata, ToolOutputProfile,
    ToolRetryPolicy,
};

use cersei_memory::{
    JsonlSessionStore, SessionAppendItem, SessionAppendParent, SessionCompaction, SessionLeafTarget,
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
        "requestedTimeoutSeconds": 120,
        "cwd": "/repo",
        "newCwd": "/repo",
        "exitCode": exit_code,
        "timedOut": false,
        "status": "completed",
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

mod artifacts;
mod cleanup;
mod projection;
mod retention;
