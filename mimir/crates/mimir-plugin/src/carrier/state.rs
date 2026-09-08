//! State host interface.

use super::{
    GuestStore, Resource, StateError, StateMutation, StateMutationResult, StateScope, bindings,
};
use bindings::mimir::state::plugin_state as wit;

fn wit_state_scope(scope: wit::StateScope) -> StateScope {
    match scope {
        wit::StateScope::Memory => StateScope::Memory,
        wit::StateScope::TrustedProject => StateScope::TrustedProject,
        wit::StateScope::Global => StateScope::Global,
    }
}

fn wit_state_entry(entry: crate::StateEntry) -> wit::Entry {
    wit::Entry {
        key: entry.key,
        revision: entry.revision,
        value: entry.value,
    }
}

fn wit_state_error(error: StateError) -> wit::StateError {
    match error {
        StateError::InvalidKey => wit::StateError::InvalidKey,
        StateError::InvalidPrefix => wit::StateError::InvalidPrefix,
        StateError::ValueTooLarge => wit::StateError::ValueTooLarge,
        StateError::QuotaExceeded => wit::StateError::QuotaExceeded,
        StateError::RevisionConflict { operation, current } => {
            wit::StateError::RevisionConflict(wit::RevisionConflict { operation, current })
        }
        StateError::StaleCursor { current } => wit::StateError::StaleCursor(current),
        StateError::Unavailable(message) => wit::StateError::Unavailable(message),
    }
}

fn host_state_mutation(mutation: wit::Mutation) -> StateMutation {
    match mutation {
        wit::Mutation::Put(put) => StateMutation::Put {
            key: put.key,
            expected_revision: put.expected_revision,
            value: put.value,
        },
        wit::Mutation::Delete(delete) => StateMutation::Delete {
            key: delete.key,
            expected_revision: delete.expected_revision,
        },
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
)]
fn wit_state_mutation_result(result: StateMutationResult) -> wit::MutationResult {
    match result {
        StateMutationResult::Put(revision) => wit::MutationResult::Put(revision),
        StateMutationResult::Deleted => wit::MutationResult::Deleted,
    }
}

impl wit::HostCursor for GuestStore {
    fn next(
        &mut self,
        cursor: Resource<wit::Cursor>,
        limit: u32,
    ) -> Result<Vec<wit::Entry>, wit::StateError> {
        self.state_cursors
            .get_mut(&cursor.rep())
            .ok_or_else(|| wit::StateError::Unavailable("unknown Plugin State cursor".to_string()))?
            .next(limit)
            .map(|entries| entries.into_iter().map(wit_state_entry).collect())
            .map_err(wit_state_error)
    }

    fn drop(&mut self, cursor: Resource<wit::Cursor>) -> wasmtime::Result<()> {
        self.state_cursors
            .remove(&cursor.rep())
            .map(|_| ())
            .ok_or_else(|| wasmtime::Error::msg("unknown Plugin State cursor"))
    }
}

impl wit::Host for GuestStore {
    fn get(
        &mut self,
        scope: wit::StateScope,
        key: Vec<u8>,
    ) -> Result<Option<wit::Entry>, wit::StateError> {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .get(&self.plugin_id, wit_state_scope(scope), &key)
            .map(|entry| entry.map(wit_state_entry))
            .map_err(wit_state_error)
    }

    fn put(
        &mut self,
        scope: wit::StateScope,
        key: Vec<u8>,
        expected_revision: Option<u64>,
        value: Vec<u8>,
    ) -> Result<u64, wit::StateError> {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .put(
                &self.plugin_id,
                wit_state_scope(scope),
                key,
                expected_revision,
                value,
            )
            .map_err(wit_state_error)
    }

    fn delete(
        &mut self,
        scope: wit::StateScope,
        key: Vec<u8>,
        expected_revision: u64,
    ) -> Result<(), wit::StateError> {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .delete(
                &self.plugin_id,
                wit_state_scope(scope),
                key,
                expected_revision,
            )
            .map_err(wit_state_error)
    }

    fn batch(
        &mut self,
        scope: wit::StateScope,
        mutations: Vec<wit::Mutation>,
    ) -> Result<Vec<wit::MutationResult>, wit::StateError> {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .batch(
                &self.plugin_id,
                wit_state_scope(scope),
                mutations.into_iter().map(host_state_mutation).collect(),
            )
            .map(|results| results.into_iter().map(wit_state_mutation_result).collect())
            .map_err(wit_state_error)
    }

    fn scan(
        &mut self,
        scope: wit::StateScope,
        prefix: Vec<u8>,
    ) -> Result<Resource<wit::Cursor>, wit::StateError> {
        let cursor = self
            .activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .cursor(&self.plugin_id, wit_state_scope(scope), prefix)
            .map_err(wit_state_error)?;
        let rep = self.next_state_cursor_rep;
        self.next_state_cursor_rep =
            self.next_state_cursor_rep.checked_add(1).ok_or_else(|| {
                wit::StateError::Unavailable("Plugin State cursor identity exhausted".to_string())
            })?;
        self.state_cursors.insert(rep, cursor);
        Ok(Resource::new_own(rep))
    }
}
