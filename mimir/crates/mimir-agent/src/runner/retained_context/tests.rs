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
