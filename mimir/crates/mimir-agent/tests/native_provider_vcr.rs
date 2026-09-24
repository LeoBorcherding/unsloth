//! Real native-provider recordings around a small, deterministic agent workload.
//! Normal tests replay offline. Capture is explicit and writes candidates only.

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use mimir_agent::{Agent, AgentOutput, RunInput};
use mimir_provider::registry::ReasoningEffort;
use mimir_test_support::native_vcr::{self, DEEPSEEK, GLM, LUNA, ScenarioModel, provider};
use mimir_tools::{Tool, ToolCatalog, ToolContext, ToolOwner, ToolResult};
use mimir_types::StopReason;
use serde_json::{Value, json};

const SENTINEL: &str = "violet-orbit-731";

struct FixtureLookup(Arc<AtomicUsize>);

#[async_trait]
impl Tool for FixtureLookup {
    fn name(&self) -> &'static str {
        "fixture_lookup"
    }

    fn input_schema(&self) -> Value {
        json!({"type":"object", "properties":{"key":{"type":"string", "enum":["release"]}}, "required":["key"], "additionalProperties":false})
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        assert_eq!(input, json!({"key":"release"}));
        self.0.fetch_add(1, Ordering::SeqCst);
        ToolResult::success(SENTINEL)
    }
}

async fn exercise(
    endpoint: &str,
    record: bool,
    scenario: ScenarioModel,
    tool_followup: bool,
) -> mimir_types::Result<(AgentOutput, usize)> {
    let directory = tempfile::Builder::new()
        .prefix("mimir-replay-")
        .tempdir()
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let catalog = ToolCatalog::new();
    let _contribution = tool_followup.then(|| {
        catalog
            .add(
                ToolOwner::new("native-provider-vcr"),
                Arc::new(FixtureLookup(Arc::clone(&calls))),
            )
            .unwrap()
    });
    let agent = Agent::builder()
        .shared_provider(provider(endpoint, record, scenario))
        .execution_provider_id(scenario.provider)
        .model(scenario.model)
        .reasoning_effort(ReasoningEffort::Medium)
        .max_tokens(2048)
        .tool_catalog(catalog.view())
        .session_id("native-provider-vcr")
        .working_dir(directory.path())
        .role_prompt("You are exercising a deterministic integration fixture. Follow the user's short output instructions exactly.")
        .build()?;
    let prompt = if tool_followup {
        "Call fixture_lookup exactly once with key release, then reply with only the exact value it returns. Do not guess the value or call any other tool."
    } else {
        "Reply with exactly VCR_READY and nothing else. Do not use tools."
    };
    let output = agent.run(RunInput::code_task(prompt)).await?;
    Ok((output, calls.load(Ordering::SeqCst)))
}

fn verify_output(output: &AgentOutput, calls: usize, tool_followup: bool) {
    assert_eq!(output.stop_reason, StopReason::EndTurn);
    assert!(output.usage.input_tokens > 0);
    assert!(output.usage.output_tokens > 0);
    if tool_followup {
        assert_eq!(calls, 1, "the actual tool must execute once");
        assert_eq!(output.turns, 2, "one tool turn and one answer turn");
        assert_eq!(output.text().trim(), SENTINEL);
        assert_eq!(output.tool_calls.len(), 1);
        let tool = &output.tool_calls[0];
        assert_eq!(tool.name, "fixture_lookup");
        assert_eq!(tool.input, json!({"key":"release"}));
        assert_eq!(tool.result, SENTINEL);
        assert_eq!(tool.model_result, SENTINEL);
        assert!(!tool.is_error);
        assert!(!tool.id.is_empty());
        assert!(!tool.invocation_id.is_empty());
    } else {
        assert_eq!(calls, 0);
        assert_eq!(output.turns, 1);
        assert!(output.tool_calls.is_empty());
        assert_eq!(output.text().trim(), "VCR_READY");
    }
}

async fn scenario(model: ScenarioModel, name: &str, tool_followup: bool) {
    let (output, calls) = native_vcr::run(
        model,
        name,
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/recordings"),
        mimir_test_support::TransportOptions::default(),
        |endpoint, record| async move { exercise(&endpoint, record, model, tool_followup).await },
    )
    .await
    .expect("native agent run");
    verify_output(&output, calls, tool_followup);
}

#[tokio::test]
async fn luna_streaming_completion() {
    scenario(LUNA, "completion", false).await;
}

#[tokio::test]
async fn luna_tool_followup() {
    scenario(LUNA, "tool-followup", true).await;
}

#[tokio::test]
async fn glm_streaming_completion() {
    scenario(GLM, "completion", false).await;
}

#[tokio::test]
async fn glm_tool_followup() {
    scenario(GLM, "tool-followup", true).await;
}

#[tokio::test]
async fn deepseek_streaming_completion() {
    scenario(DEEPSEEK, "completion", false).await;
}

#[tokio::test]
async fn deepseek_tool_followup() {
    scenario(DEEPSEEK, "tool-followup", true).await;
}
