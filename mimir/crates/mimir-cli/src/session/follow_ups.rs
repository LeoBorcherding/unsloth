//! Persisted follow-ups shared by a session's input adapters and executor.

use mimir_agent::RunInput;
use std::{collections::VecDeque, sync::Arc};

#[derive(Debug, Clone)]
pub(crate) struct QueuedFollowUp {
    command_id: String,
    input: RunInput,
    persisted: bool,
}

impl QueuedFollowUp {
    pub(crate) fn new(command_id: String, input: RunInput) -> Self {
        debug_assert_eq!(input.prompt_command_id(), Some(command_id.as_str()));
        Self {
            command_id,
            input,
            persisted: false,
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
}
#[derive(Debug, Clone)]
pub(crate) enum QueuedFollowUpPersistence {
    Queued,
    CancelAfterPersist,
}

#[derive(Clone, Default)]
pub(crate) struct FollowUpQueue(Arc<parking_lot::Mutex<QueueState>>);

#[derive(Default)]
struct QueueState {
    pending: VecDeque<QueuedFollowUp>,
    late_cancelled: VecDeque<QueuedFollowUp>,
}

impl FollowUpQueue {
    #[cfg(test)]
    pub(crate) fn pending_count(&self) -> usize {
        self.0.lock().pending.len()
    }

    pub(crate) fn ids(&self) -> Vec<String> {
        self.0
            .lock()
            .pending
            .iter()
            .map(|item| item.command_id.clone())
            .collect()
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self.0.lock().pending.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn front(&self) -> Option<QueuedFollowUp> {
        self.0.lock().pending.front().cloned()
    }

    #[cfg(test)]
    pub(crate) fn late_cancelled_count(&self) -> usize {
        self.0.lock().late_cancelled.len()
    }

    pub(crate) fn push(&self, follow_up: QueuedFollowUp) {
        self.0.lock().pending.push_back(follow_up);
    }

    pub(crate) fn mark_persisted(&self, command_id: &str) -> Option<QueuedFollowUpPersistence> {
        let mut state = self.0.lock();
        if let Some(index) = follow_up_index(&state.pending, command_id) {
            state.pending[index].persisted = true;
            return Some(QueuedFollowUpPersistence::Queued);
        }
        let index = follow_up_index(&state.late_cancelled, command_id)?;
        state.late_cancelled[index].persisted = true;
        Some(QueuedFollowUpPersistence::CancelAfterPersist)
    }

    /// Move only this request to cancellation, retaining its persistence state.
    pub(crate) fn cancel_request(&self, command_id: &str) -> bool {
        let mut state = self.0.lock();
        let Some(follow_up) = remove_follow_up(&mut state.pending, command_id) else {
            return false;
        };
        state.late_cancelled.push_back(follow_up);
        true
    }

    pub(crate) fn remove(&self, command_id: &str) -> Option<QueuedFollowUp> {
        let mut state = self.0.lock();
        remove_follow_up(&mut state.pending, command_id)
            .or_else(|| remove_follow_up(&mut state.late_cancelled, command_id))
    }

    pub(crate) fn drain(&self) -> Vec<QueuedFollowUp> {
        self.0.lock().pending.drain(..).collect()
    }

    pub(crate) fn retain_late_cancelled(&self, follow_up: QueuedFollowUp) {
        self.0.lock().late_cancelled.push_back(follow_up);
    }

    pub(crate) fn cancelled_ready(&self) -> Vec<QueuedFollowUp> {
        self.0
            .lock()
            .late_cancelled
            .iter()
            .filter(|follow_up| follow_up.persisted())
            .cloned()
            .collect()
    }

    pub(crate) fn pop_ready(&self) -> Option<QueuedFollowUp> {
        let mut state = self.0.lock();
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
