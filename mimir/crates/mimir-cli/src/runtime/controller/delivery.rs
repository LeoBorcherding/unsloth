//! One bounded frontend delivery suffix, anchored to a producer-confirmed journal cut.
use std::{
    collections::{BTreeSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use mimir_memory::SessionLeafTarget;
use tokio::sync::{
    Notify,
    broadcast::error::{RecvError, TryRecvError},
};

use super::SessionUpdate;

type Update = (Option<String>, SessionUpdate);
pub(super) const CAPACITY: usize = 256;

#[derive(Debug)]
pub(crate) struct DeliveryCheckpoint {
    pub(crate) target: SessionLeafTarget,
    pub(crate) live_invocations: Vec<String>,
    pub(crate) sequence: u64,
    pub(crate) terminal_error: Option<String>,
}

#[derive(Debug)]
struct State {
    request_active: bool,
    next: u64,
    entries: VecDeque<Update>,
    checkpoint: Arc<DeliveryCheckpoint>,
    live_invocations: BTreeSet<String>,
}

#[derive(Debug)]
struct Inner {
    state: Mutex<State>,
    changed: Notify,
    senders: AtomicUsize,
}

#[derive(Debug)]
pub(crate) struct SessionDelivery(Arc<Inner>);

/// The cursor is part of the snapshot. Retain it while preparing history; making
/// a fresh subscription when the prepared history is installed loses updates.
#[derive(Debug)]
pub(crate) struct DeliveryReceiver {
    inner: Arc<Inner>,
    next: u64,
    recovering: bool,
    checkpoint: Arc<DeliveryCheckpoint>,
}

impl Default for SessionDelivery {
    fn default() -> Self {
        Self(Arc::new(Inner {
            state: Mutex::new(State {
                request_active: false,
                next: 1,
                entries: VecDeque::new(),
                checkpoint: Arc::new(DeliveryCheckpoint {
                    target: SessionLeafTarget::Root,
                    live_invocations: Vec::new(),
                    sequence: 0,
                    terminal_error: None,
                }),
                live_invocations: BTreeSet::new(),
            }),
            changed: Notify::new(),
            senders: AtomicUsize::new(1),
        }))
    }
}

impl Clone for SessionDelivery {
    fn clone(&self) -> Self {
        self.0.senders.fetch_add(1, Ordering::Relaxed);
        Self(self.0.clone())
    }
}

impl Drop for SessionDelivery {
    fn drop(&mut self) {
        if self.0.senders.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.changed.notify_waiters();
        }
    }
}

impl SessionDelivery {
    pub(crate) fn begin_request(&self) {
        self.0
            .state
            .lock()
            .expect("session delivery mutex poisoned")
            .request_active = true;
    }

    pub(crate) fn end_request(&self) {
        self.0
            .state
            .lock()
            .expect("session delivery mutex poisoned")
            .request_active = false;
    }

    pub(crate) fn attach_native(
        &self,
        broker: &mimir_agent::SessionObservationBroker,
        session_id: &str,
    ) -> mimir_agent::NativeDeliveryRegistration {
        let delivery = self.clone();
        let session_id = session_id.to_owned();
        broker.attach_native_delivery(move |update| match update {
            mimir_agent::NativeSessionDelivery::Checkpoint {
                source,
                journal_session_id,
                target,
            } if source.parent_agent_id.is_none() && journal_session_id == session_id => {
                delivery.checkpoint(target);
            }
            mimir_agent::NativeSessionDelivery::Observation(observation)
                if observation.source.session_id == session_id
                    && observation.source.parent_agent_id.is_none()
                    && observation.source.agent_id != observation.source.session_id
                    && matches!(
                        observation.event,
                        mimir_agent::events::SessionEvent::Tool(_)
                    ) =>
            {
                let _ = delivery.send((
                    observation
                        .source
                        .command_invocation
                        .as_deref()
                        .map(str::to_owned),
                    SessionUpdate::Event {
                        event: Arc::new(observation.event.clone()),
                        kind: crate::session::ActiveStreamKind::AgentTurn,
                        plan: None,
                    },
                ));
            }
            _ => {}
        })
    }

    pub(crate) fn send(&self, update: Update) -> u64 {
        let mut state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        let sequence = state.next;
        state.push(update);
        drop(state);
        self.0.changed.notify_waiters();
        sequence
    }

    pub(crate) fn subscribe(&self) -> DeliveryReceiver {
        let state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        DeliveryReceiver {
            inner: self.0.clone(),
            next: state.next,
            recovering: false,
            checkpoint: state.checkpoint.clone(),
        }
    }

    pub(crate) fn settle(&self, update: Update, target: Option<SessionLeafTarget>) -> u64 {
        let mut state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        state.request_active = false;
        let sequence = state.next;
        let terminal_error = update.1.terminal_error();
        state.push(update);
        if let Some(target) = target {
            assert!(!matches!(target, SessionLeafTarget::Default));
            state.set_checkpoint(target, terminal_error);
        }
        drop(state);
        self.0.changed.notify_waiters();
        sequence
    }

    /// Only the producer settling an exact durable operation may advance this
    /// cut. A later read of Default/active history is not a publication receipt.
    pub(crate) fn checkpoint(&self, target: SessionLeafTarget) {
        assert!(!matches!(target, SessionLeafTarget::Default));
        let mut state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        if state.request_active {
            return;
        }
        let terminal_error = state.checkpoint.terminal_error.clone();
        state.set_checkpoint(target, terminal_error);
        drop(state);
        self.0.changed.notify_waiters();
    }

    /// Capture history and its exact live suffix atomically. If the suffix is
    /// incomplete, the receiver suppresses transcript mutations until a durable
    /// cut, rather than presenting a tail as a complete response.
    pub(crate) fn snapshot(&self) -> (Arc<DeliveryCheckpoint>, DeliveryReceiver) {
        let state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        let next = state.checkpoint.sequence + 1;
        let recovering = next < state.first_sequence();
        (
            state.checkpoint.clone(),
            DeliveryReceiver {
                inner: self.0.clone(),
                next: if recovering { state.next } else { next },
                recovering,
                checkpoint: state.checkpoint.clone(),
            },
        )
    }
}

impl State {
    fn set_checkpoint(&mut self, target: SessionLeafTarget, terminal_error: Option<String>) {
        let sequence = self.next;
        let checkpoint = Arc::new(DeliveryCheckpoint {
            target,
            live_invocations: self.live_invocations.iter().cloned().collect(),
            sequence,
            terminal_error,
        });
        self.push((None, SessionUpdate::Checkpoint(checkpoint.clone())));
        self.checkpoint = checkpoint;
    }

    fn first_sequence(&self) -> u64 {
        self.next - self.entries.len() as u64
    }

    fn push(&mut self, update: Update) {
        if let SessionUpdate::Event { event, .. } = &update.1 {
            match event.as_ref() {
                mimir_agent::events::SessionEvent::Tool(
                    mimir_agent::events::ToolEvent::Started { invocation_id, .. },
                ) => {
                    self.live_invocations.insert(invocation_id.clone());
                }
                mimir_agent::events::SessionEvent::Tool(
                    mimir_agent::events::ToolEvent::Finished(tool),
                ) => {
                    self.live_invocations.remove(&tool.invocation_id);
                }
                _ => {}
            }
        }
        if self.entries.len() == CAPACITY {
            self.entries.pop_front();
        }
        self.entries.push_back(update);
        self.next += 1;
    }
}

impl DeliveryReceiver {
    pub(crate) fn checkpoint(&self) -> Arc<DeliveryCheckpoint> {
        self.checkpoint.clone()
    }

    pub(crate) fn live_invocations(&self) -> &[String] {
        &self.checkpoint.live_invocations
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn len(&self) -> usize {
        let state = self
            .inner
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        usize::try_from(state.next - self.next).unwrap_or(usize::MAX)
    }

    pub(crate) fn try_recv(&mut self) -> Result<Update, TryRecvError> {
        loop {
            let state = self
                .inner
                .state
                .lock()
                .expect("session delivery mutex poisoned");
            let first = state.first_sequence();
            if self.next < first {
                let missed = first - self.next;
                self.next = first;
                return Err(TryRecvError::Lagged(missed));
            }
            let index = usize::try_from(self.next - first)
                .expect("delivery cursor stays within the bounded suffix");
            let Some(update) = state.entries.get(index).cloned() else {
                return Err(if self.inner.senders.load(Ordering::Acquire) == 0 {
                    TryRecvError::Closed
                } else {
                    TryRecvError::Empty
                });
            };
            self.next += 1;
            drop(state);
            if self.recovering
                && matches!(&update.1, SessionUpdate::Event { event, .. }
                if matches!(event.as_ref(), mimir_agent::events::SessionEvent::Tool(mimir_agent::events::ToolEvent::UserRequestReady { .. })))
            {
                return Ok((update.0, SessionUpdate::State));
            }
            if matches!(update.1, SessionUpdate::Checkpoint(_)) {
                if !self.recovering {
                    continue;
                }
                self.recovering = false;
            } else if self.recovering && !update.1.is_recovery_control() {
                continue;
            }
            return Ok(update);
        }
    }

    pub(crate) async fn recv(&mut self) -> Result<Update, RecvError> {
        let inner = self.inner.clone();
        loop {
            let notified = inner.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            match self.try_recv() {
                Ok(update) => return Ok(update),
                Err(TryRecvError::Closed) => return Err(RecvError::Closed),
                Err(TryRecvError::Lagged(count)) => return Err(RecvError::Lagged(count)),
                Err(TryRecvError::Empty) => notified.await,
            }
        }
    }
}

impl SessionUpdate {
    fn terminal_error(&self) -> Option<String> {
        match self {
            Self::Finished(Err(error)) => Some(format!("Error: {error}")),
            Self::ShellFinished(result) => result
                .as_ref()
                .as_ref()
                .err()
                .map(|error| format!("Error running shell: {error}")),
            Self::CompressionFinished(Err(error)) => {
                Some(format!("Error compressing context: {error}"))
            }
            _ => None,
        }
    }

    fn is_recovery_control(&self) -> bool {
        matches!(
            self,
            Self::State
                | Self::ContextWindow(_)
                | Self::WorkersChanged
                | Self::WorkerCompleted(_)
                | Self::Finished(_)
        ) || matches!(self, Self::Event { event, .. } if matches!(event.as_ref(),
            mimir_agent::events::SessionEvent::Tool(mimir_agent::events::ToolEvent::ApprovalRequested { .. } | mimir_agent::events::ToolEvent::ApprovalSettled { .. })
            | mimir_agent::events::SessionEvent::Run(mimir_agent::RunEvent::Error { .. })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_retains_exact_cut_while_installation_is_delayed() {
        let delivery = SessionDelivery::default();
        delivery.checkpoint(SessionLeafTarget::entry("before"));
        delivery.send((None, SessionUpdate::Display("first".into())));
        let (target, mut cursor) = delivery.snapshot();
        delivery.send((None, SessionUpdate::Display("second".into())));
        delivery.checkpoint(SessionLeafTarget::entry("after"));
        assert_eq!(target.target, SessionLeafTarget::entry("before"));
        for expected in ["first", "second"] {
            assert!(
                matches!(cursor.try_recv().unwrap().1, SessionUpdate::Display(text) if text == expected)
            );
        }
        assert!(matches!(cursor.try_recv(), Err(TryRecvError::Empty)));
    }

    #[test]
    fn incomplete_suffix_waits_for_a_checkpoint_but_keeps_controls() {
        let delivery = SessionDelivery::default();
        for _ in 0..=CAPACITY {
            delivery.send((None, SessionUpdate::Display("lost".into())));
        }
        let (_, mut cursor) = delivery.snapshot();
        delivery.send((None, SessionUpdate::Display("tail".into())));
        delivery.send((None, SessionUpdate::ContextWindow(123)));
        assert!(matches!(
            cursor.try_recv().unwrap().1,
            SessionUpdate::ContextWindow(123)
        ));
        assert!(matches!(cursor.try_recv(), Err(TryRecvError::Empty)));
        delivery.checkpoint(SessionLeafTarget::entry("durable"));
        assert!(
            matches!(cursor.try_recv().unwrap().1, SessionUpdate::Checkpoint(cut) if cut.target == SessionLeafTarget::entry("durable"))
        );
        delivery.send((None, SessionUpdate::Display("successor".into())));
        assert!(
            matches!(cursor.try_recv().unwrap().1, SessionUpdate::Display(text) if text == "successor")
        );
    }

    #[tokio::test]
    async fn lag_and_close_remain_explicit() {
        let delivery = SessionDelivery::default();
        let mut cursor = delivery.subscribe();
        for _ in 0..=CAPACITY {
            delivery.send((None, SessionUpdate::State));
        }
        assert!(matches!(cursor.recv().await, Err(RecvError::Lagged(1))));
        for _ in 0..CAPACITY {
            cursor.recv().await.unwrap();
        }
        drop(delivery);
        assert!(matches!(cursor.recv().await, Err(RecvError::Closed)));
    }
}
