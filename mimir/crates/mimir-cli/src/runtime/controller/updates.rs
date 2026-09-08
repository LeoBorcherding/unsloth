//! Ordered frontend delivery with bounded retention and explicit reconciliation.
//!
//! Raw streaming remains available to the TUI. Semantic observers use a cursor:
//! discarded deltas cannot crowd committed transitions out of their queue, and
//! falling behind asks for journal reconciliation rather than cancelling work.

use super::SessionUpdate;
use mimir_agent::{SessionEvent, ToolEvent};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};
use tokio::sync::{broadcast, watch};

type Update = (Option<String>, SessionUpdate);
const RETAINED_UPDATES: usize = 256;

#[derive(Clone)]
pub(crate) struct SessionUpdates {
    inner: Arc<Mutex<History>>,
    live: broadcast::Sender<Update>,
    changed: watch::Sender<u64>,
}

#[derive(Default)]
struct History {
    sequence: u64,
    entries: VecDeque<(u64, Update)>,
}

pub(crate) struct UpdateBatch {
    pub(crate) sequence: u64,
    pub(crate) reconcile: bool,
    pub(crate) entries: Vec<Update>,
}

impl SessionUpdates {
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(History::default())),
            live: broadcast::channel(RETAINED_UPDATES).0,
            changed: watch::channel(0).0,
        }
    }

    pub(crate) fn subscribe(&self) -> broadcast::Receiver<Update> {
        self.live.subscribe()
    }

    pub(crate) fn observe(&self) -> watch::Receiver<u64> {
        self.changed.subscribe()
    }

    pub(crate) fn send(&self, update: Update) {
        let mut history = self
            .inner
            .lock()
            .expect("session update history mutex poisoned");
        let _ = self.live.send(update.clone());
        if !semantic(&update.1) {
            return;
        }
        history.sequence = history
            .sequence
            .checked_add(1)
            .expect("session update sequence exhausted");
        let sequence = history.sequence;
        history.entries.push_back((sequence, update));
        if history.entries.len() > RETAINED_UPDATES {
            history.entries.pop_front();
        }
        self.changed.send_replace(sequence);
    }

    /// Receipt settlement can follow the last semantic publication. Wake
    /// observers without inventing another transcript transition.
    pub(crate) fn wake(&self) {
        self.changed.send_modify(|_| {});
    }

    #[cfg(test)]
    pub(crate) fn since(&self, cursor: u64) -> UpdateBatch {
        self.through(cursor, u64::MAX)
    }

    /// Read only the retained semantic interval (cursor, end]. A successor's
    /// progress must not replace progress belonging to this interval.
    pub(crate) fn through(&self, cursor: u64, end: u64) -> UpdateBatch {
        let history = self
            .inner
            .lock()
            .expect("session update history mutex poisoned");
        let mut progress = std::collections::HashSet::new();
        let mut entries = history
            .entries
            .iter()
            .rev()
            .filter(|(sequence, _)| *sequence > cursor && *sequence <= end)
            .filter(|(_, (request, update))| match update {
                SessionUpdate::Event { event, .. } => match event.as_ref() {
                    SessionEvent::Tool(ToolEvent::Progress { id, .. }) => {
                        progress.insert((request.as_deref(), id.as_str()))
                    }
                    _ => true,
                },
                _ => true,
            })
            .map(|(_, update)| update.clone())
            .collect::<Vec<_>>();
        entries.reverse();
        UpdateBatch {
            sequence: history.sequence.min(end).max(cursor),
            reconcile: cursor < history.sequence.min(end)
                && history
                    .entries
                    .front()
                    .is_some_and(|(first, _)| cursor.saturating_add(1) < *first),
            entries,
        }
    }
}

fn semantic(update: &SessionUpdate) -> bool {
    !matches!(update, SessionUpdate::Event { event, .. } if matches!(event.as_ref(),
        SessionEvent::Stream(_)
        | SessionEvent::Tool(ToolEvent::OutputDelta(_))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lag_is_explicit_and_retention_is_bounded() {
        let updates = SessionUpdates::new();
        for _ in 0..RETAINED_UPDATES + 20 {
            updates.send((Some("prompt-a".into()), SessionUpdate::State));
        }
        let batch = updates.since(0);
        assert!(batch.reconcile);
        assert_eq!(batch.entries.len(), RETAINED_UPDATES);
        assert_eq!(batch.sequence, (RETAINED_UPDATES + 20) as u64);
        assert!(updates.since(batch.sequence).entries.is_empty());
        assert!(!updates.since(batch.sequence).reconcile);
    }

    #[test]
    fn a_cursor_observes_each_transition_once() {
        let updates = SessionUpdates::new();
        updates.send((Some("a".into()), SessionUpdate::Display("first".into())));
        let first = updates.since(0);
        updates.send((Some("b".into()), SessionUpdate::Display("second".into())));
        let second = updates.since(first.sequence);
        assert_eq!(first.entries.len(), 1);
        assert_eq!(second.entries.len(), 1);
        assert_eq!(second.entries[0].0.as_deref(), Some("b"));
        assert!(!second.reconcile);
    }
    #[test]
    fn deltas_do_not_evict_committed_transitions() {
        let updates = SessionUpdates::new();
        updates.send((Some("a".into()), SessionUpdate::State));
        for _ in 0..10_000 {
            updates.send((
                Some("a".into()),
                SessionUpdate::Event {
                    event: Arc::new(SessionEvent::Stream(
                        mimir_agent::events::StreamEvent::TextDelta {
                            index: 0,
                            text: "uncommitted".into(),
                        },
                    )),
                    kind: crate::session::ActiveStreamKind::AgentTurn,
                    plan: None,
                },
            ));
        }
        let batch = updates.since(0);
        assert_eq!(batch.sequence, 1);
        assert_eq!(batch.entries.len(), 1);
        assert!(!batch.reconcile);
    }

    #[test]
    fn progress_is_coalesced_without_reordering_transitions() {
        let updates = SessionUpdates::new();
        updates.send((Some("a".into()), SessionUpdate::State));
        for tick in 0..20 {
            updates.send((
                Some("a".into()),
                SessionUpdate::Event {
                    event: Arc::new(SessionEvent::Tool(ToolEvent::Progress {
                        id: "tool".into(),
                        text: format!("step {tick}"),
                    })),
                    kind: crate::session::ActiveStreamKind::AgentTurn,
                    plan: None,
                },
            ));
        }
        updates.send((Some("a".into()), SessionUpdate::Display("finished".into())));
        let batch = updates.since(0);
        assert_eq!(batch.sequence, 22);
        assert_eq!(batch.entries.len(), 3);
        assert!(matches!(batch.entries[0].1, SessionUpdate::State));
        assert!(
            matches!(&batch.entries[1].1, SessionUpdate::Event { event, .. } if matches!(event.as_ref(), SessionEvent::Tool(ToolEvent::Progress { text, .. }) if text == "step 19"))
        );
        assert!(matches!(&batch.entries[2].1, SessionUpdate::Display(text) if text == "finished"));
    }
}
