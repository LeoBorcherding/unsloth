//! Session-scoped wakeups for input that the next model boundary delivers.

use std::sync::Arc;

/// One producer of input that a root agent receives at its next model boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryUpdate {
    /// User guidance accepted by the active run.
    Steering,
    /// A background subagent attempt reached a terminal state.
    SubagentCompletion,
    /// A plugin posted a notice that asks to wake the session.
    PluginNotice,
}

/// Producers signalled since the last consumed boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoundaryUpdates {
    pub steering: bool,
    pub subagent_completions: bool,
    pub plugin_notices: bool,
}

impl BoundaryUpdates {
    /// Returns whether no producer has signalled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        !(self.steering || self.subagent_completions || self.plugin_notices)
    }

    const fn insert(&mut self, update: BoundaryUpdate) {
        match update {
            BoundaryUpdate::Steering => self.steering = true,
            BoundaryUpdate::SubagentCompletion => self.subagent_completions = true,
            BoundaryUpdate::PluginNotice => self.plugin_notices = true,
        }
    }
}

/// Wakeup shared by one session's root agent, its host, and waiting tools.
///
/// Producers signal after their input becomes claimable. The run loop reads
/// [`generation`](Self::generation) before draining boundary input and then
/// marks that generation consumed, so a signal racing with the drain remains
/// pending instead of being lost. Waiters observe a generation before checking
/// their sources and then wait for a newer one.
#[derive(Debug, Clone, Default)]
pub struct BoundarySignal(Arc<Inner>);

#[derive(Debug, Default)]
struct Inner {
    state: parking_lot::Mutex<State>,
    changed: tokio::sync::Notify,
}

#[derive(Debug, Default)]
struct State {
    generation: u64,
    consumed: u64,
    pending: BoundaryUpdates,
}

impl BoundarySignal {
    /// Announces claimable boundary input and wakes every waiter.
    pub fn signal(&self, update: BoundaryUpdate) {
        {
            let mut state = self.0.state.lock();
            state.generation = state.generation.wrapping_add(1);
            state.pending.insert(update);
        }
        self.0.changed.notify_waiters();
    }

    /// Returns the latest signal generation.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.0.state.lock().generation
    }

    /// Marks every signal up to `generation` delivered. Newer signals stay pending.
    pub fn mark_consumed(&self, generation: u64) {
        let mut state = self.0.state.lock();
        if generation == state.generation {
            state.pending = BoundaryUpdates::default();
        }
        state.consumed = generation;
    }

    /// Returns producers signalled after the last consumed boundary.
    #[must_use]
    pub fn pending(&self) -> BoundaryUpdates {
        let state = self.0.state.lock();
        if state.generation == state.consumed {
            BoundaryUpdates::default()
        } else {
            state.pending
        }
    }

    /// Waits until a signal newer than `generation` arrives.
    pub async fn changed_after(&self, generation: u64) {
        loop {
            let changed = self.0.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.generation() != generation {
                return;
            }
            changed.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signal_during_drain_remains_pending() {
        let signal = BoundarySignal::default();
        signal.signal(BoundaryUpdate::Steering);
        let drained = signal.generation();
        signal.signal(BoundaryUpdate::SubagentCompletion);
        signal.mark_consumed(drained);
        let pending = signal.pending();
        assert!(!pending.is_empty(), "a racing signal must not be lost");
        assert!(pending.subagent_completions);

        signal.mark_consumed(signal.generation());
        assert!(signal.pending().is_empty());
    }

    #[tokio::test]
    async fn waiter_observing_a_generation_never_misses_the_next_signal() {
        let signal = BoundarySignal::default();
        let observed = signal.generation();
        let waiter = tokio::spawn({
            let signal = signal.clone();
            async move { signal.changed_after(observed).await }
        });
        tokio::task::yield_now().await;
        signal.signal(BoundaryUpdate::PluginNotice);
        tokio::time::timeout(std::time::Duration::from_secs(1), waiter)
            .await
            .expect("signal wakes the waiter")
            .unwrap();
        // A signal that precedes the wait is observed without blocking.
        signal.changed_after(observed).await;
    }
}
