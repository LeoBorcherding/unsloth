//! Persisted follow-ups shared by a session's input adapters and executor.

use mimir_agent::RunInput;
use std::{collections::VecDeque, sync::Arc};

#[derive(Debug, Clone)]
pub(crate) struct QueuedFollowUp {
    command_id: String,
    input: RunInput,
    persisted: bool,
    applied: bool,
}

impl QueuedFollowUp {
    pub(crate) fn new(command_id: String, input: RunInput) -> Self {
        debug_assert_eq!(input.prompt_command_id(), Some(command_id.as_str()));
        Self {
            command_id,
            input,
            persisted: false,
            applied: false,
        }
    }

    pub(crate) fn command_id(&self) -> &str {
        &self.command_id
    }

    pub(crate) fn input(&self) -> &RunInput {
        &self.input
    }

    pub(crate) fn into_input(self) -> RunInput {
        self.input
    }

    pub(crate) const fn persisted(&self) -> bool {
        self.persisted
    }

    pub(crate) const fn applied(&self) -> bool {
        self.applied
    }
}
#[derive(Debug, Clone)]
pub(crate) enum QueuedFollowUpPersistence {
    Queued,
    CancelAfterPersist,
}

#[derive(Clone, Default)]
pub(crate) struct FollowUpQueue {
    state: Arc<parking_lot::Mutex<QueueState>>,
    ready: Arc<tokio::sync::Notify>,
}

#[derive(Default)]
struct QueueState {
    pending: VecDeque<QueuedFollowUp>,
    delivering: VecDeque<QueuedFollowUp>,
    late_cancelled: VecDeque<QueuedFollowUp>,
}

impl FollowUpQueue {
    #[cfg(test)]
    pub(crate) fn pending_count(&self) -> usize {
        self.state.lock().pending.len()
    }

    pub(crate) fn ids(&self) -> Vec<String> {
        self.state
            .lock()
            .pending
            .iter()
            .map(|item| item.command_id.clone())
            .collect()
    }

    pub(crate) fn pending_guidance(&self) -> Vec<RunInput> {
        let state = self.state.lock();
        state
            .pending
            .iter()
            .chain(&state.delivering)
            .filter(|item| {
                !item.applied
                    && item.input.prompt_intent() == mimir_types::PromptIntent::RealtimeFollowUp
            })
            .map(|item| item.input.clone())
            .collect()
    }

    pub(crate) fn contains(&self, command_id: &str) -> bool {
        let state = self.state.lock();
        state
            .pending
            .iter()
            .chain(&state.delivering)
            .chain(&state.late_cancelled)
            .any(|item| item.command_id == command_id)
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self.state.lock().pending.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn front(&self) -> Option<QueuedFollowUp> {
        self.state.lock().pending.front().cloned()
    }

    #[cfg(test)]
    pub(crate) fn late_cancelled_count(&self) -> usize {
        self.state.lock().late_cancelled.len()
    }

    pub(crate) fn push(&self, follow_up: QueuedFollowUp) {
        self.state.lock().pending.push_back(follow_up);
    }

    pub(crate) fn mark_persisted(&self, command_id: &str) -> Option<QueuedFollowUpPersistence> {
        let mut state = self.state.lock();
        if let Some(index) = follow_up_index(&state.pending, command_id) {
            state.pending[index].persisted = true;
            self.ready.notify_waiters();
            return Some(QueuedFollowUpPersistence::Queued);
        }
        let index = follow_up_index(&state.late_cancelled, command_id)?;
        state.late_cancelled[index].persisted = true;
        Some(QueuedFollowUpPersistence::CancelAfterPersist)
    }

    /// Move only this request to cancellation, retaining its persistence state.
    pub(crate) fn cancel_request(&self, command_id: &str) -> bool {
        let mut state = self.state.lock();
        let Some(follow_up) = remove_follow_up(&mut state.pending, command_id) else {
            return false;
        };
        state.late_cancelled.push_back(follow_up);
        self.ready.notify_waiters();
        true
    }

    pub(crate) fn cancel_goal_guidance(&self, goal_id: &mimir_types::GoalId) {
        let mut state = self.state.lock();
        let mut index = 0;
        while index < state.pending.len() {
            let input = state.pending[index].input();
            if input.prompt_intent() == mimir_types::PromptIntent::RealtimeFollowUp
                && matches!(input.task_intent(), mimir_types::TaskIntent::Goal { goal } if &goal.id == goal_id)
            {
                let item = state.pending.remove(index).expect("known queue index");
                state.late_cancelled.push_back(item);
            } else {
                index += 1;
            }
        }
        self.ready.notify_waiters();
    }

    pub(crate) fn remove(&self, command_id: &str) -> Option<QueuedFollowUp> {
        let mut state = self.state.lock();
        let removed = remove_follow_up(&mut state.pending, command_id)
            .or_else(|| remove_follow_up(&mut state.late_cancelled, command_id));
        if removed.is_some() {
            self.ready.notify_waiters();
        }
        removed
    }

    pub(crate) fn drain(&self) -> Vec<QueuedFollowUp> {
        self.state.lock().pending.drain(..).collect()
    }

    pub(crate) fn retain_late_cancelled(&self, follow_up: QueuedFollowUp) {
        self.state.lock().late_cancelled.push_back(follow_up);
    }

    pub(crate) fn cancelled_ready(&self) -> Vec<QueuedFollowUp> {
        self.state
            .lock()
            .late_cancelled
            .iter()
            .filter(|follow_up| follow_up.persisted())
            .cloned()
            .collect()
    }

    /// Ordinary follow-ups wait for the run to finish. Realtime inputs may pass
    /// them, but never pass a realtime input whose persistence is unfinished.
    pub(crate) fn claim_realtime(&self) -> Vec<RunInput> {
        let mut state = self.state.lock();
        let mut inputs = Vec::new();
        let mut index = 0;
        while index < state.pending.len() && inputs.len() < 64 {
            let item = &state.pending[index];
            if item.input.prompt_intent() != mimir_types::PromptIntent::RealtimeFollowUp {
                index += 1;
                continue;
            }
            if !item.persisted {
                break;
            }
            let item = state.pending.remove(index).expect("known queue index");
            inputs.push(item.input.clone());
            state.delivering.push_back(item);
        }
        inputs
    }

    pub(crate) fn delivering(&self) -> Vec<QueuedFollowUp> {
        self.state.lock().delivering.iter().cloned().collect()
    }

    pub(crate) fn mark_applied(&self, command_id: &str) -> Option<QueuedFollowUp> {
        let mut state = self.state.lock();
        let index = follow_up_index(&state.delivering, command_id)?;
        state.delivering[index].applied = true;
        Some(state.delivering[index].clone())
    }

    pub(crate) fn finish_delivery(&self, command_id: &str) -> Option<QueuedFollowUp> {
        remove_follow_up(&mut self.state.lock().delivering, command_id)
    }

    pub(crate) async fn realtime_ready(&self) {
        loop {
            let ready = self.ready.notified();
            tokio::pin!(ready);
            ready.as_mut().enable();
            if self
                .state
                .lock()
                .pending
                .iter()
                .find(|item| {
                    item.input.prompt_intent() == mimir_types::PromptIntent::RealtimeFollowUp
                })
                .is_some_and(|item| item.persisted)
            {
                return;
            }
            ready.await;
        }
    }

    pub(crate) fn pop_ready(&self) -> Option<QueuedFollowUp> {
        let mut state = self.state.lock();
        if !state.pending.front()?.persisted {
            return None;
        }
        state.pending.pop_front()
    }
}

fn remove_follow_up(
    follow_ups: &mut VecDeque<QueuedFollowUp>,
    command_id: &str,
) -> Option<QueuedFollowUp> {
    let index = follow_up_index(follow_ups, command_id)?;
    follow_ups.remove(index)
}

fn follow_up_index(follow_ups: &VecDeque<QueuedFollowUp>, command_id: &str) -> Option<usize> {
    follow_ups
        .iter()
        .position(|follow_up| follow_up.command_id == command_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn removing_an_unpersisted_head_wakes_ready_guidance() {
        for cancel in [false, true] {
            let queue = FollowUpQueue::default();
            for id in ["saving", "saved"] {
                queue.push(QueuedFollowUp::new(
                    id.into(),
                    RunInput::new(id)
                        .with_prompt_command_id(id)
                        .realtime_follow_up(),
                ));
            }
            queue.mark_persisted("saved");
            let ready = queue.realtime_ready();
            tokio::pin!(ready);
            assert!(
                tokio::time::timeout(std::time::Duration::from_millis(10), &mut ready)
                    .await
                    .is_err()
            );
            if cancel {
                assert!(queue.cancel_request("saving"));
            } else {
                assert!(queue.remove("saving").is_some());
            }
            tokio::time::timeout(std::time::Duration::from_secs(1), ready)
                .await
                .unwrap();
            let inputs = queue.claim_realtime();
            assert_eq!(inputs.len(), 1);
            assert_eq!(inputs[0].prompt_command_id(), Some("saved"));
        }
    }
}
