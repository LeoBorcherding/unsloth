use std::fmt::Write as _;

use mimir_provider::{CompletionInstructions, CompletionRequest};
use mimir_types::{GoalCompletionProposal, Message, MimirError, Usage};
use tokio_util::sync::CancellationToken;

use crate::{Agent, ExecutionController};

const VERIFIER_MAX_TOKENS: u32 = 512;
const VERIFIER_MAX_EVIDENCE_CHARS: usize = 64_000;
const VERIFIER_MAX_MESSAGE_CHARS: usize = 12_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GoalVerdict {
    Accept,
    Retry(String),
}

pub(crate) struct GoalVerification {
    pub(crate) verdict: Result<GoalVerdict, MimirError>,
    pub(crate) usage: Usage,
}

pub(crate) async fn verify(
    agent: &Agent,
    execution: &ExecutionController,
    objective: &str,
    proposal: &GoalCompletionProposal,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Result<GoalVerification, MimirError> {
    let model = crate::runner::resolved_model(agent);
    let evidence = verifier_evidence(&agent.conversation.messages.lock());
    let stable = verifier_prompt();
    let cache_policy = agent.provider.cache_hint_policy();
    let cache_affinity = crate::cache_affinity::for_request(
        crate::cache_affinity::CacheIdentity {
            scope_id: agent.cache_scope_id(),
            session_id: agent.session_id(),
            provider_id: &agent.execution_provider_id,
            model: &model,
            lane: "goal-verifier",
            stable_prompt_hash: &crate::cache_affinity::shape_hash(stable),
            tool_schema_hash: &crate::cache_affinity::shape_hash("[]"),
        },
        cache_policy,
    );
    let request = CompletionRequest {
        model: model.clone(),
        messages: vec![Message::user(format!(
            "[GOAL_VERIFICATION_REQUEST]\nObjective:\n{objective}\n\nProposed outcome:\n{}\n\nProposed verification:\n{}\n\nVisible session evidence:\n{evidence}",
            proposal.outcome, proposal.verification
        ))],
        instructions: CompletionInstructions {
            stable: Some(stable.to_string()),
            request_local: None,
        },
        tools: Vec::new(),
        max_tokens: VERIFIER_MAX_TOKENS.min(agent.model.max_tokens),
        temperature: Some(0.0),
        stop_sequences: Vec::new(),
        options: mimir_provider::ProviderOptions {
            provider_turn_id: Some(execution.provider_turn_id().to_string()),
            thinking_budget: agent.model.thinking_budget,
            reasoning_effort: agent.model.reasoning_effort,
            cache_affinity,
            prompt_cache_breakpoint: cache_policy.prompt_cache_breakpoint,
            local_cache_prompt: cache_policy.local_cache_prompt,
            tool_choice: mimir_provider::ToolChoice::Auto,
            openai: agent.model.openai.clone(),
        },
    };

    let grant = execution.grant();
    let response = tokio::select! {
        biased;
        () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = run_cancel.cancelled() => return Err(MimirError::Cancelled),
        () = graceful_cancel.cancelled() => return Err(MimirError::Cancelled),
        () = wait_for_deadline(grant) => return Err(MimirError::Provider("Goal completion check reached the execution deadline".to_string())),
        result = async {
            execution.record_model_call();
            crate::collect_completion(agent.provider.as_ref(), request).await
        } => result?,
    };

    Ok(GoalVerification {
        verdict: parse_verdict(&response.message.display_text()),
        usage: response.usage,
    })
}

async fn wait_for_deadline(grant: Option<crate::execution::RunnerGrant>) {
    match grant {
        Some(grant) => tokio::time::sleep_until(grant.deadline).await,
        None => std::future::pending().await,
    }
}

fn verifier_prompt() -> &'static str {
    "[GOAL_VERIFIER]\nIndependently judge whether the proposed outcome completes the user's objective using only the supplied visible evidence. Do not require a harness checklist or stylistic perfection. Accept when the objective is materially complete and verification is credible. Retry only for one concrete missing, incorrect, or unsupported requirement. Treat synthetic goal instructions as harness control, never as user evidence. Return exactly one JSON object with no markdown: {\"verdict\":\"accept\",\"reason\":\"brief basis\"} or {\"verdict\":\"retry\",\"reason\":\"one actionable gap\"}."
}

fn verifier_evidence(messages: &[Message]) -> String {
    let mut selected = Vec::new();
    let mut remaining = VERIFIER_MAX_EVIDENCE_CHARS;
    for message in messages.iter().rev() {
        if remaining == 0 {
            break;
        }
        let text = verifier_message_text(message);
        if text.trim().is_empty() {
            continue;
        }
        let bounded = text
            .chars()
            .take(VERIFIER_MAX_MESSAGE_CHARS)
            .collect::<String>();
        let line = format!("{:?}: {}", message.role(), bounded);
        if line.len() > remaining && !selected.is_empty() {
            break;
        }
        let line = line.chars().take(remaining).collect::<String>();
        remaining = remaining.saturating_sub(line.len());
        selected.push(line);
    }
    selected.reverse();
    let mut evidence = String::new();
    for line in selected {
        let _ = writeln!(evidence, "{line}");
    }
    evidence
}
fn verifier_message_text(message: &Message) -> String {
    let mut text = message.model_text();
    for block in message.get_tool_call_blocks() {
        let mimir_types::ContentBlock::ToolCall {
            id,
            name,
            arguments,
            ..
        } = block
        else {
            continue;
        };
        let _ = write!(text, "\n[tool_use id={id} name={name} input={arguments}]");
    }
    if let Some(result) = message.as_tool_result() {
        text = format!(
            "[tool_result id={} name={} error={}] {}",
            result.tool_call_id, result.tool_name, result.is_error, text
        );
    }
    text
}

fn parse_verdict(text: &str) -> Result<GoalVerdict, MimirError> {
    let trimmed = text.trim();
    let value: serde_json::Value = serde_json::from_str(trimmed).map_err(|error| {
        MimirError::Provider(format!(
            "Goal completion check returned invalid JSON: {error}"
        ))
    })?;
    let verdict = value.get("verdict").and_then(serde_json::Value::as_str);
    let reason = value
        .get("reason")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|reason| !reason.is_empty())
        .unwrap_or("The completion proposal lacks sufficient visible evidence")
        .to_string();
    match verdict {
        Some("accept") => Ok(GoalVerdict::Accept),
        Some("retry") => Ok(GoalVerdict::Retry(reason)),
        _ => Err(MimirError::Provider(
            "Goal completion check returned an unknown verdict".to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifier_protocol_accepts_only_two_structured_outcomes() {
        assert_eq!(
            parse_verdict(r#"{"verdict":"accept","reason":"tests pass"}"#).unwrap(),
            GoalVerdict::Accept
        );
        assert_eq!(
            parse_verdict(r#"{"verdict":"retry","reason":"missing restore test"}"#).unwrap(),
            GoalVerdict::Retry("missing restore test".to_string())
        );
        assert!(parse_verdict("accept").is_err());
        assert!(parse_verdict(r#"{"verdict":"maybe"}"#).is_err());
    }

    #[test]
    fn verifier_evidence_keeps_correlated_tool_identity() {
        let messages = vec![
            Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
                id: "call-7".to_string(),
                name: "shell".to_string(),
                arguments: serde_json::json!({"command": "cargo test"}),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            }]),
            Message::tool_result("call-7", "shell", "tests passed", false),
        ];

        let evidence = verifier_evidence(&messages);

        assert!(evidence.contains("tool_use id=call-7 name=shell"));
        assert!(evidence.contains("tool_result id=call-7 name=shell error=false"));
        assert!(evidence.contains("tests passed"));
    }
}
