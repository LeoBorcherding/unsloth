use std::{collections::HashSet, io::ErrorKind, path::Path, time::Duration};

use super::artifacts::{
    ARTIFACT_FAULT_PUBLICATION_LOCK, ARTIFACT_FAULT_PUBLICATION_OPEN, ARTIFACT_FAULT_REMOVE,
    ARTIFACT_ROOT, ARTIFACT_SESSION_MARKER, artifact_hint, read_verified_artifact,
    runtime_artifact_hint, sha256_hex, write_content_addressed_artifact, write_raw_output_artifact,
};
use super::projection::{CLEARED_OUTPUT_NOTE, MAX_MODEL_TEXT_CHARS};
use crate::Agent;
use mimir_tools::ToolResult;

use mimir_tools::{
    FileReadEntry, FileReadProfile, RetrievalProfile, ShellExecutionMetadata, ToolOutputProfile,
    ToolRetryPolicy,
};

use mimir_memory::{
    JsonlSessionStore, SessionAppendItem, SessionAppendParent, SessionCompaction, SessionLeafTarget,
};

use super::*;

/// No-op provider matching the former local test double.
fn noop_provider() -> mimir_test_support::NoopProvider {
    mimir_test_support::NoopProvider::unreachable("projection tests never call the provider")
        .with_context_window(128_000)
}

fn test_agent(root: &Path) -> Agent {
    Agent::builder()
        .provider(noop_provider())
        .tool_output_artifact_dir(root)
        .build()
        .expect("agent should build")
}

fn test_agent_without_artifacts() -> Agent {
    Agent::builder()
        .provider(noop_provider())
        .build()
        .expect("agent should build")
}

async fn project_tool_output(
    agent: &Agent,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) -> ToolOutputProjection {
    project_tool_output_with_runtime(
        &agent.runtime.tools,
        tool_name,
        tool_input,
        result,
        duration,
    )
    .await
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
        .provider(noop_provider())
        .tool_output_artifact_dir(root)
        .session_id("artifact-session")
        .memory(memory)
        .build()
        .expect("agent should build")
}

async fn artifact_message(agent: &Agent, label: &str) -> (mimir_types::Message, RawOutputArtifact) {
    let raw = format!("{label}\n{}", "large exact output\n".repeat(2_000));
    let projection = project_tool_output(
        agent,
        mimir_tools::tool_names::WEB_FETCH,
        &serde_json::json!({"url": "https://example.com"}),
        &ToolResult::success(raw),
        Duration::ZERO,
    )
    .await;
    let artifact = projection.raw_artifact.clone().expect("artifact expected");
    let mut details = serde_json::Value::Null;
    projection.write_to_details(&mut details);
    (
        mimir_types::Message::tool_result_with_details(
            format!("tool-{label}"),
            mimir_tools::tool_names::WEB_FETCH,
            mimir_types::ToolResultContent::Text(projection.model_text),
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
