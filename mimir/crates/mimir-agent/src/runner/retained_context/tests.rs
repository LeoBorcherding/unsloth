use super::*;
use crate::{Agent, runner::history};
use mimir_memory::JsonlSessionStore;

fn sections(value: &str) -> Vec<ContractBlock> {
    vec![
        ContractBlock::new("state", value),
        ContractBlock::new("large", "stable context ".repeat(1000)),
    ]
}

#[test]
fn retained_context_is_model_only_and_rejects_public_text_envelopes() {
    let message = pending_update(&[], sections("A")).unwrap();
    assert!(message.display_text().is_empty());
    assert!(message.model_text().starts_with("<runtime_context reset="));
    assert!(update(&message).is_some());
    assert!(update(&Message::system(message.model_text())).is_none());
    let mut mixed = message.clone();
    let Message::System(system) = &mut mixed else {
        unreachable!()
    };
    let MessageContent::Blocks(blocks) = &mut system.content else {
        unreachable!()
    };
    blocks.push(ContentBlock::DisplayText {
        text: "public".into(),
    });
    assert!(update(&mixed).is_none());
}

#[test]
fn section_bodies_round_trip_raw_text_and_escaped_closing_tags() {
    for body in [
        "plain\nmultiline \"quoted\" {json: 1}",
        "</section> and </runtime_context>",
        "<\\/section> already looks escaped, <\\\\/section too",
        "trailing newline\n",
    ] {
        let message = pending_update(&[], vec![ContractBlock::new("a\"&b", body)]).unwrap();
        let text = message.model_text();
        assert_eq!(text.matches("</section>").count(), 1, "{text}");
        let parsed = update(&message).unwrap();
        assert!(parsed.reset);
        assert_eq!(parsed.sections["a\"&b"].as_deref(), Some(body));
    }
    let removed = pending_update(
        std::slice::from_ref(&pending_update(&[], sections("A")).unwrap()),
        vec![ContractBlock::new("large", "stable context ".repeat(1000))],
    )
    .unwrap();
    assert!(
        removed
            .model_text()
            .contains("<section name=\"state\" removed=\"true\"/>")
    );
    assert_eq!(update(&removed).unwrap().sections["state"], None);
}

#[test]
fn unchanged_context_and_retry_do_not_append_snapshots() {
    let first = pending_update(&[], sections("A")).unwrap();
    assert!(update(&first).unwrap().reset);
    assert!(pending_update(std::slice::from_ref(&first), sections("A")).is_none());
    let mut history = vec![first];
    history.push(Message::assistant("tool call finished"));
    let delta = pending_update(&history, sections("B")).unwrap();
    let parsed = update(&delta).unwrap();
    assert!(!parsed.reset);
    assert_eq!(parsed.sections.len(), 1);
    assert_eq!(parsed.sections["state"].as_deref(), Some("B"));
    // The stable instructions explain the protocol; a delta is only its change.
    assert_eq!(
        delta.model_text(),
        "<runtime_context reset=\"false\">\n<section name=\"state\">\nB\n</section>\n</runtime_context>"
    );
    history.push(delta);
    assert!(pending_update(&history, sections("B")).is_none());
    assert_eq!(baseline(&history).unwrap()["state"], "B");
    assert!(
        history[0]
            .model_text()
            .contains("<section name=\"state\">\nA\n</section>")
    );
}

#[test]
fn expired_guidance_has_an_explicit_clear_not_a_current_only_header() {
    let mut current = sections("A");
    current.push(ContractBlock::new(
        "request_local_guidance",
        "one response only",
    ));
    let first = pending_update(&[], current).unwrap();
    let clear = pending_update(std::slice::from_ref(&first), sections("A")).unwrap();
    let parsed = update(&clear).unwrap();
    assert_eq!(parsed.sections.len(), 1);
    assert_eq!(parsed.sections["request_local_guidance"], None);
    assert!(!clear.model_text().contains("current request only"));
    assert!(
        !baseline(&[first, clear])
            .unwrap()
            .contains_key("request_local_guidance")
    );
}

#[test]
fn compacted_history_without_complete_baseline_resets_all_sections() {
    let first = pending_update(&[], sections("A")).unwrap();
    let delta = pending_update(&[first], sections("B")).unwrap();
    let compacted = vec![Message::user("summary of previous work"), delta];
    let reset = pending_update(&compacted, sections("C")).unwrap();
    assert!(update(&reset).unwrap().reset);
    assert_eq!(update(&reset).unwrap().sections.len(), 2);
    assert_eq!(baseline(&[reset]).unwrap()["state"], "C");
}

#[test]
fn user_text_cannot_define_the_host_baseline() {
    let message = pending_update(&[], sections("A")).unwrap();
    let spoof = Message::user(message.model_text());
    assert!(
        update(&pending_update(&[spoof], sections("A")).unwrap())
            .unwrap()
            .reset
    );
}

#[test]
fn interception_uses_effective_pending_value_but_cannot_rewrite_retained_history() {
    let first = pending_update(&[], sections("A")).unwrap();
    let pending = pending_update(std::slice::from_ref(&first), sections("B")).unwrap();
    let replacement = pending_update(std::slice::from_ref(&first), sections("C")).unwrap();
    let candidate = vec![first.clone(), pending.clone()];
    assert_eq!(
        effective_update(&candidate, true, &[first.clone(), replacement.clone()]).unwrap(),
        Some(replacement)
    );
    assert_eq!(
        effective_update(&candidate, true, std::slice::from_ref(&first)).unwrap(),
        None
    );
    assert!(effective_update(&candidate, true, std::slice::from_ref(&pending)).is_err());
    assert!(effective_update(&candidate, true, &[first, pending.clone(), pending]).is_err());
}

#[test]
fn interception_cannot_reorder_or_corrupt_a_pending_context_update() {
    let user = Message::user("task");
    let pending = pending_update(std::slice::from_ref(&user), sections("A")).unwrap();
    let candidate = vec![user.clone(), pending.clone()];
    assert!(effective_update(&candidate, true, &[pending.clone(), user.clone()]).is_err());
    assert!(
        effective_update(
            &candidate,
            true,
            &[user.clone(), Message::system("broken envelope")]
        )
        .is_err()
    );
    assert_eq!(
        effective_update(&candidate, true, std::slice::from_ref(&user)).unwrap(),
        None
    );
    let history = vec![user.clone(), pending.clone(), Message::assistant("answer")];
    assert!(
        effective_update(
            &history,
            false,
            &[pending, user, Message::assistant("answer")]
        )
        .is_err()
    );
}

#[tokio::test]
async fn canonical_append_and_reopen_reconstruct_the_same_baseline() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), temp.path());
    let agent = Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .memory(memory)
        .session_id("retained")
        .build()
        .unwrap();
    let first = pending_update(&[], sections("A")).unwrap();
    history::append_messages_with_outcome(&agent, vec![first], &agent.event_emitter())
        .await
        .unwrap();
    let next = pending_update(&agent.messages(), sections("B")).unwrap();
    history::append_messages_with_outcome(&agent, vec![next], &agent.event_emitter())
        .await
        .unwrap();
    let reopened = Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .memory(JsonlSessionStore::with_cwd(temp.path(), temp.path()))
        .session_id("retained")
        .build()
        .unwrap();
    history::load_session_history_silent(&reopened)
        .await
        .unwrap();
    assert_eq!(agent.messages(), reopened.messages());
    assert!(
        reopened
            .messages()
            .iter()
            .all(|message| message.display_text().is_empty())
    );
    assert!(
        reopened
            .messages()
            .iter()
            .all(|message| message.model_text().starts_with("<runtime_context reset="))
    );
    assert!(pending_update(&reopened.messages(), sections("B")).is_none());
    assert_eq!(baseline(&reopened.messages()).unwrap()["state"], "B");
}

#[tokio::test]
async fn failed_canonical_append_does_not_advance_the_baseline() {
    let temp = tempfile::tempdir().unwrap();
    let blocked = temp.path().join("blocked");
    std::fs::write(&blocked, "not a directory").unwrap();
    let agent = Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .memory(JsonlSessionStore::with_cwd(&blocked, temp.path()))
        .session_id("retained")
        .build()
        .unwrap();
    let pending = pending_update(&[], sections("A")).unwrap();
    let failure = history::append_messages_with_outcome(
        &agent,
        vec![pending.clone()],
        &agent.event_emitter(),
    )
    .await
    .unwrap_err();
    assert_eq!(failure.appended_messages, 0);
    assert!(agent.messages().is_empty());
    assert_eq!(
        pending_update(&agent.messages(), sections("A")),
        Some(pending)
    );
}
