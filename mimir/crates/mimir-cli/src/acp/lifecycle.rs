use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TransitionError {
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

/// Pure connection-scoped session lifecycle state.
///
/// Opening reservations and retiring actors are deliberately distinct. Once an
/// actor enters `retiring`, it can only be acquired for another cleanup attempt
/// or removed after cleanup succeeds; it can never become active again.
pub(super) struct RegistryState<T> {
    opening: HashSet<String>,
    active: HashMap<String, T>,
    retiring: HashMap<String, Retirement<T>>,
}

impl<T> Default for RegistryState<T> {
    fn default() -> Self {
        Self {
            opening: HashSet::new(),
            active: HashMap::new(),
            retiring: HashMap::new(),
        }
    }
}

impl<T> RegistryState<T> {
    pub(super) fn reserve(&mut self, id: &str) -> bool {
        if self.opening.contains(id)
            || self.active.contains_key(id)
            || self.retiring.contains_key(id)
        {
            return false;
        }
        self.opening.insert(id.to_string());
        true
    }

    pub(super) fn rollback_reservation(&mut self, id: &str) {
        self.opening.remove(id);
    }

    pub(super) fn activate(&mut self, id: String, actor: T) -> Result<(), T> {
        if !self.opening.remove(&id)
            || self.active.contains_key(&id)
            || self.retiring.contains_key(&id)
        {
            return Err(actor);
        }
        self.active.insert(id, actor);
        Ok(())
    }

    pub(super) fn actor(&self, id: &str) -> Option<&T> {
        self.active.get(id)
    }

    pub(super) fn begin_close(&mut self, id: &str) -> Result<T, TransitionError>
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

    pub(super) fn begin_delete(&mut self, id: &str) -> Result<Option<T>, TransitionError>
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

    pub(super) fn finish_retirement_attempt(&mut self, id: &str, completed: bool) {
        if completed {
            let removed = self.retiring.remove(id);
            debug_assert!(removed.is_some(), "completed actor must still be retiring");
        } else if let Some(retirement) = self.retiring.get_mut(id) {
            retirement.in_flight = false;
        }
    }

    pub(super) fn drain(&mut self) -> Vec<T> {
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
