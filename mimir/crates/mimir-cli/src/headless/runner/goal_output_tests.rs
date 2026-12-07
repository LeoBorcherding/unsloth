//! Goal text output follows durable message identities, not final-text comparisons.

use super::*;
use mimir_memory::{JsonlSessionStore, SessionAppendItem, SessionAppendParent, SessionLeafTarget};
use mimir_types::{Message, StopReason, Usage};

fn connection() -> Connection {
    use mimir_provider::registry::{
        ApiFormat, AuthRequirement, AuthStore, CredentialKind, ModelSpec, ProviderSpec,
    };

    crate::llm::connection::ConnectionDraft::new(
        ProviderSpec {
            id: "test".into(),
            name: "test".into(),
            base_url: "http://localhost/v1".into(),
            api_format: ApiFormat::OpenAiChatCompletions,
            credential_kind: CredentialKind::ApiKey,
            auth: AuthRequirement::None,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: "model".into(),
            models: vec![ModelSpec::new("model")].into(),
        },
        AuthStore::no_credentials(),
    )
    .with_model("model")
    .unwrap()
}

#[tokio::test]
async fn goal_report_is_printed_once_at_finish() {
    let temp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(temp.path(), "goal-output");
    let memory = JsonlSessionStore::new(temp.path().join("sessions"));
    memory
        .checkpoint(&session.id, &[Message::user("answer")], &[])
        .await
        .unwrap();
    let connection = connection();
    let mut output = RunOutput::new(
        OutputFormat::Text,
        SessionMode::Build,
        &session,
        &connection,
    );
    let mut state = RunState::new();
    let mut stdout = Vec::new();
    for text in ["Progress", "ABC", "Verification notes"] {
        state.observe_event(
            &SessionEvent::Stream(mimir_agent::StreamEvent::TextDelta {
                index: 0,
                text: text.into(),
            }),
            SessionMode::Build,
            None,
        );
        let committed = memory
            .append_entries(
                &session.id,
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::assistant(text))],
            )
            .await
            .unwrap();
        let entry_id = &committed.entry_ids[0];
        let projection = memory
            .project_session(&session.id, SessionLeafTarget::entry(entry_id))
            .await
            .unwrap();
        output
            .write_committed_message(entry_id, &projection, &mut stdout)
            .unwrap();
        output
            .write_committed_message(entry_id, &projection, &mut stdout)
            .unwrap();
    }
    state.observe_event(
        &SessionEvent::Run(mimir_agent::RunEvent::Complete(Box::new(
            mimir_agent::AgentOutput {
                message: Message::assistant("ABC"),
                usage: Usage::default(),
                stop_reason: StopReason::EndTurn,
                turns: 2,
                tool_calls: Vec::new(),
                execution: mimir_agent::ExecutionController::new(None)
                    .finish(mimir_agent::ExecutionTerminalCause::Completed),
                goal_completion: Some(mimir_types::GoalCompletion {
                    checklist: vec![mimir_types::GoalRequirement {
                        requirement: "answer".into(),
                        evidence: "checked".into(),
                    }],
                    limitations: None,
                    completed_at: "2026-09-28T10:05:00Z".into(),
                }),
            },
        ))),
        SessionMode::Build,
        None,
    );
    output.write_text_finish(&state, &mut stdout).unwrap();
    let text = String::from_utf8(stdout).unwrap();
    assert_eq!(text.matches("ABC").count(), 1, "{text}");
    assert_eq!(text.matches("Progress").count(), 1, "{text}");
    assert!(text.starts_with("Progress\nABC\nVerification notes\n"));
    assert!(!text.contains("Goal complete"));
}
