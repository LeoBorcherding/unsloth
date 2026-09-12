//! Goal acceptance and publication share the goal-flush critical section.

use super::super::*;
use mimir_types::{
    GoalCause, GoalCompletionProposal, GoalContext, GoalController, GoalDeliverable, GoalId,
    GoalPhase, GoalRecord,
};
use std::{future::Future, pin::Pin, task::Poll, time::Duration};

const SESSION: &str = "goal-race";

async fn checking_goal(memory: &JsonlSessionStore) -> GoalContext {
    let record = GoalRecord {
        id: GoalId::new("goal"),
        revision: 1,
        objective: "Answer ABC".into(),
        phase: GoalPhase::Active,
        cause: GoalCause::Started,
        reason: None,
        check_feedback: None,
        work_rounds_started: 1,
        proposal: None,
        completion: None,
        requested_duration: None,
    };
    let context =
        GoalContext::with_controller(record.id.clone(), None, GoalController::new(record));
    context
        .controller
        .propose(
            1,
            GoalCompletionProposal {
                outcome: "answered".into(),
                verification: "checked".into(),
                deliverable: Some(GoalDeliverable::FinalAnswer { text: "ABC".into() }),
            },
        )
        .unwrap();
    memory.append_goal_changes(SESSION, &context).await.unwrap();
    context
}

async fn assert_pending<F: Future>(mut future: Pin<&mut F>) {
    std::future::poll_fn(|cx| {
        assert!(
            future.as_mut().poll(cx).is_pending(),
            "operation bypassed the held lock"
        );
        Poll::Ready(())
    })
    .await;
}

async fn cold_entries(memory: &JsonlSessionStore, phase: GoalPhase) -> Vec<SessionEntry> {
    let path = memory.session_path(SESSION);
    let reopened = JsonlSessionStore::new(path.parent().unwrap());
    let projection = reopened
        .project_session(SESSION, SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(projection.goal.as_ref().unwrap().phase, phase);
    reopened.load_transcript(SESSION).await.unwrap().entries
}

#[tokio::test]
async fn goal_acceptance_waiting_for_flush_lock_does_not_queue_completion() {
    let memory = JsonlSessionStore::temporary();
    let context = checking_goal(&memory).await;
    let checking = context.controller.snapshot().unwrap();
    let answer = Message::assistant("ABC");
    let lock = memory.session_lock(SESSION);
    let guard = lock.lock().await;
    let mut acceptance = Box::pin(memory.accept_goal_completion(
        SESSION,
        &context,
        checking.revision,
        Some(&answer),
    ));
    assert_pending(acceptance.as_mut()).await;
    assert_eq!(context.controller.snapshot().unwrap(), checking);
    assert!(context.controller.pending_changes().is_empty());
    context.controller.clear(checking.revision).unwrap();
    let mut flush = Box::pin(memory.append_goal_changes(SESSION, &context));
    assert_pending(flush.as_mut()).await;
    drop(guard);
    let (accepted, flushed) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(acceptance, flush)
    })
    .await
    .unwrap();
    assert!(accepted.unwrap().is_none());
    flushed.unwrap();
    let entries = cold_entries(&memory, GoalPhase::Cleared).await;
    assert!(!entries.iter().any(|entry| entry.message().is_some()));
    assert!(!entries.iter().any(|entry| {
        entry
            .goal_change()
            .is_some_and(|change| change.goal.phase == GoalPhase::Complete)
    }));
    assert!(context.controller.pending_changes().is_empty());
}

#[tokio::test]
async fn goal_acceptance_serializes_concurrent_clear_flush_even_when_write_fails() {
    for fault in [
        None,
        Some(TestMutationFault::Write),
        Some(TestMutationFault::Finalize),
    ] {
        let memory = JsonlSessionStore::temporary();
        let context = checking_goal(&memory).await;
        let checking = context.controller.snapshot().unwrap();
        let answer = Message::assistant("ABC");
        let original = tokio::fs::read(memory.session_path(SESSION)).await.unwrap();
        // Gate the actual disk append after acceptance has acquired the session
        // lock, without injecting any replacement persistence implementation.
        let disk_guard = memory.lock_session_write(SESSION).await.unwrap();
        let mut acceptance = Box::pin(memory.accept_goal_completion(
            SESSION,
            &context,
            checking.revision,
            Some(&answer),
        ));
        assert_pending(acceptance.as_mut()).await;
        let complete = context.controller.snapshot().unwrap();
        assert_eq!(complete.phase, GoalPhase::Complete);
        context.controller.clear(complete.revision).unwrap();
        let mut flush = Box::pin(memory.append_goal_changes(SESSION, &context));
        assert_pending(flush.as_mut()).await;
        assert_eq!(
            tokio::fs::read(memory.session_path(SESSION)).await.unwrap(),
            original
        );
        if let Some(fault) = fault {
            memory.inject_mutation_fault(fault);
        }
        drop(disk_guard);
        let (accepted, flushed) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(acceptance, flush)
        })
        .await
        .unwrap();
        flushed.unwrap();
        let entries = cold_entries(&memory, GoalPhase::Cleared).await;
        let completions = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry
                    .goal_change()
                    .is_some_and(|change| change.goal.phase == GoalPhase::Complete)
            })
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let answers = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.message() == Some(&answer))
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let clear_index = entries
            .iter()
            .position(|entry| {
                entry
                    .goal_change()
                    .is_some_and(|change| change.goal.phase == GoalPhase::Cleared)
            })
            .unwrap();
        if fault.is_some() {
            assert!(accepted.is_err());
            assert!(completions.is_empty());
            assert!(answers.is_empty());
        } else {
            let outcome = accepted.unwrap().unwrap();
            assert_eq!(completions.len(), 1);
            assert_eq!(answers.len(), 1);
            assert_eq!(outcome.entry_ids.last().unwrap(), entries[answers[0]].id());
            assert!(completions[0] < answers[0] && answers[0] < clear_index);
        }
        assert_eq!(
            context.controller.snapshot().unwrap().phase,
            GoalPhase::Cleared
        );
        assert!(context.controller.pending_changes().is_empty());
    }
}

#[tokio::test]
async fn cancelled_goal_acceptance_releases_no_completion_for_a_later_flush() {
    for clear in [false, true] {
        let memory = JsonlSessionStore::temporary();
        let context = checking_goal(&memory).await;
        let checking = context.controller.snapshot().unwrap();
        let answer = Message::assistant("ABC");
        let disk_guard = memory.lock_session_write(SESSION).await.unwrap();
        let mut acceptance = Box::pin(memory.accept_goal_completion(
            SESSION,
            &context,
            checking.revision,
            Some(&answer),
        ));
        assert_pending(acceptance.as_mut()).await;
        if clear {
            context
                .controller
                .clear(context.controller.snapshot().unwrap().revision)
                .unwrap();
        }
        drop(acceptance);
        let expected = if clear {
            GoalPhase::Cleared
        } else {
            GoalPhase::Checking
        };
        assert_eq!(context.controller.snapshot().unwrap().phase, expected);
        assert!(
            !context
                .controller
                .pending_changes()
                .iter()
                .any(|change| change.goal.phase == GoalPhase::Complete)
        );
        drop(disk_guard);
        tokio::time::timeout(
            Duration::from_secs(5),
            memory.append_goal_changes(SESSION, &context),
        )
        .await
        .unwrap()
        .unwrap();
        let entries = cold_entries(&memory, expected).await;
        assert!(!entries.iter().any(|entry| entry.message().is_some()));
        assert!(!entries.iter().any(|entry| {
            entry
                .goal_change()
                .is_some_and(|change| change.goal.phase == GoalPhase::Complete)
        }));
    }
}
