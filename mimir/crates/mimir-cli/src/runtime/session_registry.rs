use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, Weak};

use super::controller::SessionController;

type CleanupReceiver = tokio::sync::watch::Receiver<Option<Result<(), String>>>;

#[derive(Default)]
pub(crate) struct LiveSessions {
    state: Mutex<RegistryState<SessionEntry>>,
    changed: tokio::sync::Notify,
}

impl std::fmt::Debug for LiveSessions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LiveSessions")
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
struct SessionEntry {
    controller: Arc<SessionController>,
    attachment: Weak<SessionAttachment>,
    completed: tokio::sync::watch::Sender<Option<Result<(), String>>>,
}

/// Owning frontend or plugin attachment. Internal tasks retain the controller,
/// so finishing a task cannot accidentally extend this attachment's lifetime.
pub(crate) struct SessionAttachment {
    pub(crate) controller: Arc<SessionController>,
    id: String,
    registry: Arc<LiveSessions>,
    retire_on_drop: bool,
}

impl std::fmt::Debug for SessionAttachment {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionAttachment")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl SessionAttachment {
    /// Retire this incarnation even when another frontend or plugin owns it.
    /// The registry owns the cleanup task, including cancellation and retries.
    pub(crate) async fn close(&self) -> Result<(), String> {
        LiveSessions::wait_cleanup(
            self.registry
                .retire(&self.id, Some(&self.controller))
                .map(|(completed, _)| completed),
        )
        .await
    }

    pub(crate) async fn release_plugin(self: Arc<Self>) -> Result<(), String> {
        let Some(mut attachment) = Arc::into_inner(self) else {
            return Ok(());
        };
        attachment.retire_on_drop = false;
        // An existing retirement owns its own drain. Waiting on it from a
        // retiring plugin could create a cycle through the same session.
        if let Some((completed, true)) = attachment
            .registry
            .retire(&attachment.id, Some(&attachment.controller))
        {
            LiveSessions::wait_cleanup(Some(completed)).await?;
        }
        Ok(())
    }

    pub(crate) async fn release(self: Arc<Self>) -> Result<(), String> {
        let registry = self.registry.clone();
        let id = self.id.clone();
        let controller = self.controller.clone();
        drop(self);
        registry.retry_cleanup(&id, &controller).await
    }
}

impl Drop for SessionAttachment {
    fn drop(&mut self) {
        if self.retire_on_drop {
            self.registry.retire(&self.id, Some(&self.controller));
        }
    }
}

/// A failed or cancelled open releases its reservation automatically.
pub(crate) struct SessionOpening {
    id: String,
    registry: Arc<LiveSessions>,
}

impl SessionOpening {
    pub(crate) fn attach(self, controller: Arc<SessionController>) -> Arc<SessionAttachment> {
        let (completed, _) = tokio::sync::watch::channel(None);
        let attachment = Arc::new(SessionAttachment {
            controller: controller.clone(),
            id: self.id.clone(),
            registry: self.registry.clone(),
            retire_on_drop: true,
        });
        let entry = SessionEntry {
            controller,
            attachment: Arc::downgrade(&attachment),
            completed,
        };
        assert!(
            self.registry
                .state
                .lock()
                .expect("session registry mutex poisoned")
                .activate(self.id.clone(), entry)
                .is_ok(),
            "opening retains its exclusive reservation"
        );
        attachment
    }
}

impl Drop for SessionOpening {
    fn drop(&mut self) {
        self.registry
            .state
            .lock()
            .expect("session registry mutex poisoned")
            .rollback_reservation(&self.id);
        self.registry.changed.notify_waiters();
    }
}

/// Holds the shared identity through runtime cleanup and persisted deletion.
pub(crate) struct SessionDeletion {
    id: String,
    registry: Arc<LiveSessions>,
    entry: Option<SessionEntry>,
    committed: bool,
}

impl SessionDeletion {
    pub(crate) async fn shutdown(&self) -> Result<(), String> {
        if let Some(entry) = &self.entry {
            entry.controller.retire();
            entry.controller.shutdown().await?;
        }
        Ok(())
    }

    pub(crate) fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for SessionDeletion {
    fn drop(&mut self) {
        self.registry
            .state
            .lock()
            .expect("session registry mutex poisoned")
            .finish_retirement_attempt(&self.id, self.committed);
        if let Some(entry) = &self.entry {
            entry.completed.send_replace(Some(if self.committed {
                Ok(())
            } else {
                Err("session deletion did not complete; retry deletion to finish cleanup".into())
            }));
        }
        self.registry.changed.notify_waiters();
    }
}

impl LiveSessions {
    pub(crate) fn begin_delete(self: &Arc<Self>, id: &str) -> Result<SessionDeletion, String> {
        let entry = self
            .state
            .lock()
            .expect("session registry mutex poisoned")
            .begin_delete(id)
            .map_err(|_| "session is opening or already retiring".to_string())?;
        if let Some(entry) = &entry {
            entry.completed.send_replace(None);
        }
        Ok(SessionDeletion {
            id: id.into(),
            registry: self.clone(),
            entry,
            committed: false,
        })
    }

    /// Borrow the published incarnation without acquiring attachment ownership.
    pub(crate) fn current(&self, id: &str) -> Result<Weak<SessionController>, String> {
        let state = self.state.lock().expect("session registry mutex poisoned");
        if state.closed {
            return Err("session runtime is closing".into());
        }
        if state.opening.contains(id) {
            return Err("current session is not ready during activation".into());
        }
        let entry = state.actor(id).ok_or("current session is no longer live")?;
        if entry.attachment.strong_count() == 0 {
            return Err("current session is retiring".into());
        }
        Ok(Arc::downgrade(&entry.controller))
    }

    /// Every published incarnation that is not retiring, without acquiring
    /// attachment ownership.
    pub(crate) fn live(&self) -> Vec<Arc<SessionController>> {
        let state = self.state.lock().expect("session registry mutex poisoned");
        if state.closed {
            return Vec::new();
        }
        state
            .active
            .values()
            .filter(|entry| entry.attachment.strong_count() > 0)
            .map(|entry| Arc::clone(&entry.controller))
            .collect()
    }

    pub(crate) fn get(&self, id: &str) -> Option<Arc<SessionAttachment>> {
        let state = self.state.lock().expect("session registry mutex poisoned");
        if state.closed {
            return None;
        }
        state.actor(id).and_then(|entry| entry.attachment.upgrade())
    }

    pub(crate) fn reserve(self: &Arc<Self>, id: &str) -> Result<SessionOpening, String> {
        if !self
            .state
            .lock()
            .expect("session registry mutex poisoned")
            .reserve(id)
        {
            return Err(
                "session is already open, opening, retiring, or the runtime is closing".into(),
            );
        }
        Ok(SessionOpening {
            id: id.to_string(),
            registry: self.clone(),
        })
    }

    pub(crate) async fn retry_cleanup(
        self: &Arc<Self>,
        id: &str,
        expected: &Arc<SessionController>,
    ) -> Result<(), String> {
        let retiring = self
            .state
            .lock()
            .expect("session registry mutex poisoned")
            .retiring
            .get(id)
            .is_some_and(|retirement| retirement.kind == RetirementKind::Close);
        if !retiring {
            return Ok(());
        }
        Self::wait_cleanup(
            self.retire(id, Some(expected))
                .map(|(completed, _)| completed),
        )
        .await
    }

    pub(crate) async fn shutdown(self: &Arc<Self>) -> Result<(), String> {
        // Close admission before waiting for existing opens. Their reservation
        // guards notify us after activation or rollback, so no controller can
        // appear after the final cleanup snapshot.
        let ids = loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            {
                let mut state = self.state.lock().expect("session registry mutex poisoned");
                state.closed = true;
                if state.opening.is_empty() {
                    break state
                        .active
                        .keys()
                        .chain(state.retiring.keys())
                        .cloned()
                        .collect::<Vec<_>>();
                }
            }
            changed.await;
        };
        let mut pending = Vec::new();
        for id in ids {
            pending.push(self.retire(&id, None).map(|(completed, _)| completed));
        }
        let mut failures = Vec::new();
        for completed in pending {
            if let Err(error) = Self::wait_cleanup(completed).await {
                failures.push(error);
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures.join("; "))
        }
    }

    async fn wait_cleanup(completed: Option<CleanupReceiver>) -> Result<(), String> {
        let Some(mut completed) = completed else {
            return Ok(());
        };
        completed
            .wait_for(Option::is_some)
            .await
            .map_err(|_| "session cleanup completion was lost".to_string())?
            .as_ref()
            .expect("completed session cleanup")
            .clone()
    }

    fn retire(
        self: &Arc<Self>,
        id: &str,
        expected: Option<&Arc<SessionController>>,
    ) -> Option<(CleanupReceiver, bool)> {
        let (entry, completed) = {
            let mut state = self.state.lock().expect("session registry mutex poisoned");
            let entry = state.active.get(id).or_else(|| {
                state
                    .retiring
                    .get(id)
                    .and_then(|retirement| retirement.actor.as_ref())
            })?;
            if expected.is_some_and(|expected| !Arc::ptr_eq(expected, &entry.controller)) {
                return None;
            }
            let completed = entry.completed.subscribe();
            let Ok(entry) = state.begin_close(id) else {
                return Some((completed, false));
            };
            entry.completed.send_replace(None);
            (entry, completed)
        };
        entry.controller.retire();
        let registry = self.clone();
        let id = id.to_string();
        tokio::spawn(async move {
            let result = entry.controller.shutdown().await;
            registry
                .state
                .lock()
                .expect("session registry mutex poisoned")
                .finish_retirement_attempt(&id, result.is_ok());
            entry.completed.send_replace(Some(result));
        });
        Some((completed, true))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TransitionError {
    Busy,
    Inactive,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RetirementKind {
    Close,
    Delete,
}

struct Retirement<T> {
    kind: RetirementKind,
    actor: Option<T>,
    in_flight: bool,
}

/// Pure session lifecycle state shared by runtime owners and protocol adapters.
///
/// Opening reservations and retiring actors are deliberately distinct. Once an
/// actor enters `retiring`, it can only be acquired for another cleanup attempt
/// or removed after cleanup succeeds; it can never become active again.
pub(crate) struct RegistryState<T> {
    closed: bool,
    opening: HashSet<String>,
    active: HashMap<String, T>,
    retiring: HashMap<String, Retirement<T>>,
}

impl<T> Default for RegistryState<T> {
    fn default() -> Self {
        Self {
            closed: false,
            opening: HashSet::new(),
            active: HashMap::new(),
            retiring: HashMap::new(),
        }
    }
}

impl<T> RegistryState<T> {
    pub(crate) fn reserve(&mut self, id: &str) -> bool {
        if self.closed
            || self.opening.contains(id)
            || self.active.contains_key(id)
            || self.retiring.contains_key(id)
        {
            return false;
        }
        self.opening.insert(id.to_string());
        true
    }

    pub(crate) fn rollback_reservation(&mut self, id: &str) {
        self.opening.remove(id);
    }

    pub(crate) fn activate(&mut self, id: String, actor: T) -> Result<(), T> {
        if !self.opening.remove(&id)
            || self.active.contains_key(&id)
            || self.retiring.contains_key(&id)
        {
            return Err(actor);
        }
        self.active.insert(id, actor);
        Ok(())
    }

    pub(crate) fn actor(&self, id: &str) -> Option<&T> {
        self.active.get(id)
    }

    pub(crate) fn begin_close(&mut self, id: &str) -> Result<T, TransitionError>
    where
        T: Clone,
    {
        if self.opening.contains(id) {
            return Err(TransitionError::Busy);
        }
        if let Some(retirement) = self.retiring.get_mut(id) {
            if retirement.kind != RetirementKind::Close || retirement.in_flight {
                return Err(TransitionError::Busy);
            }
            retirement.in_flight = true;
            return retirement.actor.clone().ok_or(TransitionError::Busy);
        }
        let actor = self.active.remove(id).ok_or(TransitionError::Inactive)?;
        self.retiring.insert(
            id.to_string(),
            Retirement {
                kind: RetirementKind::Close,
                actor: Some(actor.clone()),
                in_flight: true,
            },
        );
        Ok(actor)
    }

    pub(crate) fn begin_delete(&mut self, id: &str) -> Result<Option<T>, TransitionError>
    where
        T: Clone,
    {
        if self.opening.contains(id) {
            return Err(TransitionError::Busy);
        }
        if let Some(retirement) = self.retiring.get_mut(id) {
            if retirement.kind != RetirementKind::Delete || retirement.in_flight {
                return Err(TransitionError::Busy);
            }
            retirement.in_flight = true;
            return Ok(retirement.actor.clone());
        }
        let actor = self.active.remove(id);
        self.retiring.insert(
            id.to_string(),
            Retirement {
                kind: RetirementKind::Delete,
                actor: actor.clone(),
                in_flight: true,
            },
        );
        Ok(actor)
    }

    pub(crate) fn finish_retirement_attempt(&mut self, id: &str, completed: bool) {
        if completed {
            let removed = self.retiring.remove(id);
            debug_assert!(removed.is_some(), "completed actor must still be retiring");
        } else if let Some(retirement) = self.retiring.get_mut(id) {
            retirement.in_flight = false;
        }
    }

    pub(crate) fn drain(&mut self) -> Vec<T> {
        self.opening.clear();
        let mut actors = self
            .active
            .drain()
            .map(|(_, actor)| actor)
            .collect::<Vec<_>>();
        actors.extend(
            self.retiring
                .drain()
                .filter_map(|(_, retirement)| retirement.actor),
        );
        actors
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn process_shutdown_waits_for_opening_and_closes_admission() {
        let registry = Arc::new(LiveSessions::default());
        let opening = registry.reserve("opening").unwrap();
        let mut shutdown = Box::pin(registry.shutdown());
        assert!(futures::poll!(&mut shutdown).is_pending());
        assert!(registry.reserve("new-session").is_err());
        drop(opening);
        shutdown.await.unwrap();
        assert!(registry.reserve("after-shutdown").is_err());
    }

    #[test]
    fn deletion_retains_shared_admission_until_storage_commits() {
        let registry = Arc::new(LiveSessions::default());
        let deletion = registry.begin_delete("persisted").unwrap();
        assert!(registry.reserve("persisted").is_err());
        drop(deletion);
        assert!(registry.reserve("persisted").is_err());
        registry.begin_delete("persisted").unwrap().commit();
        assert!(registry.reserve("persisted").is_ok());
    }

    #[test]
    fn reservations_are_exclusive_and_rollback_releases_them() {
        let mut state = RegistryState::<&str>::default();
        assert!(state.reserve("session-a"));
        assert!(!state.reserve("session-a"));
        state.rollback_reservation("session-a");
        assert!(state.reserve("session-a"));
    }

    #[test]
    fn retirement_is_retry_only_until_cleanup_completes() {
        let mut state = RegistryState::default();
        assert!(state.reserve("session-a"));
        state
            .activate("session-a".into(), "actor-a")
            .expect("activate");

        assert_eq!(state.begin_close("session-a"), Ok("actor-a"));
        assert_eq!(state.actor("session-a"), None);
        assert_eq!(state.begin_close("session-a"), Err(TransitionError::Busy));
        state.finish_retirement_attempt("session-a", false);
        assert_eq!(state.begin_close("session-a"), Ok("actor-a"));
        assert_eq!(state.begin_delete("session-a"), Err(TransitionError::Busy));
        assert!(!state.reserve("session-a"));

        state.finish_retirement_attempt("session-a", true);
        assert!(state.reserve("session-a"));
    }

    #[test]
    fn deletion_without_an_actor_remains_reserved_for_retry() {
        let mut state = RegistryState::<&str>::default();
        assert_eq!(state.begin_delete("persisted"), Ok(None));
        assert_eq!(state.begin_delete("persisted"), Err(TransitionError::Busy));
        state.finish_retirement_attempt("persisted", false);
        assert_eq!(state.begin_delete("persisted"), Ok(None));
        assert!(!state.reserve("persisted"));
        assert_eq!(state.begin_close("persisted"), Err(TransitionError::Busy));
        state.finish_retirement_attempt("persisted", true);
        assert!(state.reserve("persisted"));
    }

    #[test]
    fn opening_reservation_cannot_be_retired() {
        let mut state = RegistryState::<&str>::default();
        assert!(state.reserve("opening"));
        assert_eq!(state.begin_close("opening"), Err(TransitionError::Busy));
        assert_eq!(state.begin_delete("opening"), Err(TransitionError::Busy));
    }

    #[test]
    fn drain_returns_active_and_retiring_actors_and_releases_every_id() {
        let mut state = RegistryState::default();
        for (id, actor) in [("active", 1), ("closing", 2), ("deleting", 3)] {
            assert!(state.reserve(id));
            state.activate(id.into(), actor).expect("activate");
        }
        assert!(state.reserve("opening"));
        assert_eq!(state.begin_close("closing"), Ok(2));
        assert_eq!(state.begin_delete("deleting"), Ok(Some(3)));

        let mut actors = state.drain();
        actors.sort_unstable();
        assert_eq!(actors, vec![1, 2, 3]);
        for id in ["active", "closing", "deleting", "opening"] {
            assert!(state.reserve(id), "{id} should be released by drain");
        }
    }
}
