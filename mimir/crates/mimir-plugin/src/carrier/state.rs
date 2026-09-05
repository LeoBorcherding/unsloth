//! State host interface.

use super::{
    GuestStore, Resource, StateError, StateMutation, StateMutationResult, StateScope, bindings,
};

fn wit_state_scope(scope: bindings::mimir::plugin_runtime::plugin_state::StateScope) -> StateScope {
    match scope {
        bindings::mimir::plugin_runtime::plugin_state::StateScope::Session => StateScope::Session,
        bindings::mimir::plugin_runtime::plugin_state::StateScope::TrustedProject => {
            StateScope::TrustedProject
        }
        bindings::mimir::plugin_runtime::plugin_state::StateScope::Global => StateScope::Global,
    }
}

fn wit_state_entry(
    entry: crate::StateEntry,
) -> bindings::mimir::plugin_runtime::plugin_state::Entry {
    bindings::mimir::plugin_runtime::plugin_state::Entry {
        key: entry.key,
        revision: entry.revision,
        value: entry.value,
    }
}

fn wit_state_error(error: StateError) -> bindings::mimir::plugin_runtime::plugin_state::StateError {
    use bindings::mimir::plugin_runtime::plugin_state as wit;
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

fn host_state_mutation(
    mutation: bindings::mimir::plugin_runtime::plugin_state::Mutation,
) -> StateMutation {
    use bindings::mimir::plugin_runtime::plugin_state::Mutation;
    match mutation {
        Mutation::Put(put) => StateMutation::Put {
            key: put.key,
            expected_revision: put.expected_revision,
            value: put.value,
        },
        Mutation::Delete(delete) => StateMutation::Delete {
            key: delete.key,
            expected_revision: delete.expected_revision,
        },
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
)]
fn wit_state_mutation_result(
    result: StateMutationResult,
) -> bindings::mimir::plugin_runtime::plugin_state::MutationResult {
    match result {
        StateMutationResult::Put(revision) => {
            bindings::mimir::plugin_runtime::plugin_state::MutationResult::Put(revision)
        }
        StateMutationResult::Deleted => {
            bindings::mimir::plugin_runtime::plugin_state::MutationResult::Deleted
        }
    }
}

impl bindings::mimir::plugin_runtime::plugin_state::HostCursor for GuestStore {
    fn next(
        &mut self,
        cursor: Resource<bindings::mimir::plugin_runtime::plugin_state::Cursor>,
        limit: u32,
    ) -> Result<
        Vec<bindings::mimir::plugin_runtime::plugin_state::Entry>,
        bindings::mimir::plugin_runtime::plugin_state::StateError,
    > {
        self.state_cursors
            .get_mut(&cursor.rep())
            .ok_or_else(|| {
                bindings::mimir::plugin_runtime::plugin_state::StateError::Unavailable(
                    "unknown Plugin State cursor".to_string(),
                )
            })?
            .next(limit)
            .map(|entries| entries.into_iter().map(wit_state_entry).collect())
            .map_err(wit_state_error)
    }

    fn drop(
        &mut self,
        cursor: Resource<bindings::mimir::plugin_runtime::plugin_state::Cursor>,
    ) -> wasmtime::Result<()> {
        self.state_cursors
            .remove(&cursor.rep())
            .map(|_| ())
            .ok_or_else(|| wasmtime::Error::msg("unknown Plugin State cursor"))
    }
}

impl bindings::mimir::plugin_runtime::plugin_state::Host for GuestStore {
    fn get(
        &mut self,
        scope: bindings::mimir::plugin_runtime::plugin_state::StateScope,
        key: Vec<u8>,
    ) -> Result<
        Option<bindings::mimir::plugin_runtime::plugin_state::Entry>,
        bindings::mimir::plugin_runtime::plugin_state::StateError,
    > {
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
        scope: bindings::mimir::plugin_runtime::plugin_state::StateScope,
        key: Vec<u8>,
        expected_revision: Option<u64>,
        value: Vec<u8>,
    ) -> Result<u64, bindings::mimir::plugin_runtime::plugin_state::StateError> {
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
        scope: bindings::mimir::plugin_runtime::plugin_state::StateScope,
        key: Vec<u8>,
        expected_revision: u64,
    ) -> Result<(), bindings::mimir::plugin_runtime::plugin_state::StateError> {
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
        scope: bindings::mimir::plugin_runtime::plugin_state::StateScope,
        mutations: Vec<bindings::mimir::plugin_runtime::plugin_state::Mutation>,
    ) -> Result<
        Vec<bindings::mimir::plugin_runtime::plugin_state::MutationResult>,
        bindings::mimir::plugin_runtime::plugin_state::StateError,
    > {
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
        scope: bindings::mimir::plugin_runtime::plugin_state::StateScope,
        prefix: Vec<u8>,
    ) -> Result<
        Resource<bindings::mimir::plugin_runtime::plugin_state::Cursor>,
        bindings::mimir::plugin_runtime::plugin_state::StateError,
    > {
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
                bindings::mimir::plugin_runtime::plugin_state::StateError::Unavailable(
                    "Plugin State cursor identity exhausted".to_string(),
                )
            })?;
        self.state_cursors.insert(rep, cursor);
        Ok(Resource::new_own(rep))
    }
}
