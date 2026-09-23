use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use crate::{foundation::opaque_path_id, valid_plugin_id};

mod durable;

pub const PLUGIN_STATE_NAMESPACE_BYTES: u64 = 1024 * 1024;
pub const PLUGIN_STATE_VALUE_BYTES: usize = 256 * 1024;
pub const PLUGIN_STATE_KEY_BYTES: usize = 128;

/// Host-selected ceiling for one plugin's state namespace; keys and values retain
/// their independent fixed limits. This policy is never guest-controlled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(try_from = "u32")]
pub struct PluginStateLimit(u64);

impl Default for PluginStateLimit {
    fn default() -> Self {
        Self(PLUGIN_STATE_NAMESPACE_BYTES)
    }
}
impl TryFrom<u32> for PluginStateLimit {
    type Error = String;
    fn try_from(mib: u32) -> Result<Self, Self::Error> {
        if !(1..=256).contains(&mib) {
            return Err("stateLimitMiB must be an integer between 1 and 256".into());
        }
        Ok(Self(u64::from(mib) * 1024 * 1024))
    }
}

pub use crate::carrier::bindings::mimir::state::plugin_state::{
    Entry as StateEntry, MutationResult as StateMutationResult, StateScope,
};

impl PartialEq for StateEntry {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key && self.revision == other.revision && self.value == other.value
    }
}
impl Eq for StateEntry {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StateMutation {
    Put {
        key: Vec<u8>,
        expected_revision: Option<u64>,
        value: Vec<u8>,
    },
    Delete {
        key: Vec<u8>,
        expected_revision: u64,
    },
}

impl PartialEq for StateMutationResult {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Put(left), Self::Put(right)) => left == right,
            (Self::Deleted, Self::Deleted) => true,
            (Self::Put(_), Self::Deleted) | (Self::Deleted, Self::Put(_)) => false,
        }
    }
}
impl Eq for StateMutationResult {}

impl std::hash::Hash for StateScope {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            Self::Memory => 0_u8,
            Self::TrustedProject => 1,
            Self::Global => 2,
        }
        .hash(state);
    }
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum StateError {
    #[error("plugin state key must contain between 1 and 128 bytes")]
    InvalidKey,
    #[error("plugin state prefix exceeds 128 bytes")]
    InvalidPrefix,
    #[error("plugin state value exceeds 256 KiB")]
    ValueTooLarge,
    #[error("plugin state namespace exceeds its host-selected quota")]
    QuotaExceeded,
    #[error(
        "plugin state revision conflict at batch operation {operation}; current revision is {current:?}"
    )]
    RevisionConflict {
        operation: u32,
        current: Option<u64>,
    },
    #[error("plugin state cursor is stale; namespace revision is {current}")]
    StaleCursor { current: u64 },
    #[error("plugin state is unavailable: {0}")]
    Unavailable(String),
}

#[derive(Clone)]
pub struct PluginStateService {
    durable_root: Arc<PathBuf>,
    project_id: Arc<str>,
    memory: Arc<Mutex<HashMap<String, StoredNamespace>>>,
    namespace_bytes: u64,
    value_bytes: usize,
}

impl std::fmt::Debug for PluginStateService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PluginStateService")
            .field("namespace_bytes", &self.namespace_bytes)
            .field("value_bytes", &self.value_bytes)
            .finish_non_exhaustive()
    }
}

impl PluginStateService {
    pub fn new(durable_root: PathBuf, project_identity: impl AsRef<Path>) -> Self {
        Self {
            durable_root: Arc::new(durable_root),
            project_id: opaque_path_id("project", project_identity.as_ref()).into(),
            memory: Arc::new(Mutex::new(HashMap::new())),
            namespace_bytes: PLUGIN_STATE_NAMESPACE_BYTES,
            value_bytes: PLUGIN_STATE_VALUE_BYTES,
        }
    }

    /// Apply an already authorized host policy to this activation's service view.
    /// Storage identity, locking, key limits, and value limits remain unchanged.
    #[must_use]
    pub fn with_namespace_limit(mut self, limit: PluginStateLimit) -> Self {
        self.namespace_bytes = limit.0;
        self
    }

    #[cfg(test)]
    fn with_limits(mut self, namespace_bytes: u64, value_bytes: usize) -> Self {
        self.namespace_bytes = namespace_bytes;
        self.value_bytes = value_bytes;
        self
    }

    ///
    /// # Errors
    ///
    /// Returns an error for an invalid namespace/key, an unavailable scope, or a storage failure.
    pub fn get(
        &self,
        plugin_id: &str,
        scope: StateScope,
        key: &[u8],
    ) -> Result<Option<StateEntry>, StateError> {
        validate_key(key)?;
        self.with_namespace(plugin_id, scope, |namespace| {
            Ok(namespace.entries.get(key).map(|entry| StateEntry {
                key: key.to_vec(),
                revision: entry.revision,
                value: entry.value.clone(),
            }))
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error for invalid input, quota exhaustion, a revision conflict, or unavailable storage.
    pub fn put(
        &self,
        plugin_id: &str,
        scope: StateScope,
        key: Vec<u8>,
        expected_revision: Option<u64>,
        value: Vec<u8>,
    ) -> Result<u64, StateError> {
        let result = self.batch(
            plugin_id,
            scope,
            vec![StateMutation::Put {
                key,
                expected_revision,
                value,
            }],
        )?;
        let StateMutationResult::Put(revision) = result[0] else {
            unreachable!("put produces a put result")
        };
        Ok(revision)
    }

    ///
    /// # Errors
    ///
    /// Returns an error for invalid input, a revision conflict, or unavailable storage.
    pub fn delete(
        &self,
        plugin_id: &str,
        scope: StateScope,
        key: Vec<u8>,
        expected_revision: u64,
    ) -> Result<(), StateError> {
        self.batch(
            plugin_id,
            scope,
            vec![StateMutation::Delete {
                key,
                expected_revision,
            }],
        )?;
        Ok(())
    }

    ///
    /// # Errors
    ///
    /// Returns an error if any mutation is invalid, conflicts with a revision, exceeds quota, or cannot be persisted. The batch is atomic.
    pub fn batch(
        &self,
        plugin_id: &str,
        scope: StateScope,
        mutations: Vec<StateMutation>,
    ) -> Result<Vec<StateMutationResult>, StateError> {
        for mutation in &mutations {
            match mutation {
                StateMutation::Put { key, value, .. } => {
                    validate_key(key)?;
                    if value.len() > self.value_bytes {
                        return Err(StateError::ValueTooLarge);
                    }
                }
                StateMutation::Delete { key, .. } => validate_key(key)?,
            }
        }
        if mutations.is_empty() {
            return Ok(Vec::new());
        }

        self.with_namespace_mut(plugin_id, scope, |namespace| {
            let revision = namespace.revision.checked_add(1).ok_or_else(|| {
                StateError::Unavailable("namespace revision exhausted".to_string())
            })?;
            let mut candidate = namespace.clone();
            let mut results = Vec::with_capacity(mutations.len());

            for (index, mutation) in mutations.into_iter().enumerate() {
                let operation = u32::try_from(index).unwrap_or(u32::MAX);
                match mutation {
                    StateMutation::Put {
                        key,
                        expected_revision,
                        value,
                    } => {
                        let current = candidate.entries.get(&key).map(|entry| entry.revision);
                        if current != expected_revision {
                            return Err(StateError::RevisionConflict { operation, current });
                        }
                        candidate
                            .entries
                            .insert(key, StoredEntry { revision, value });
                        results.push(StateMutationResult::Put(revision));
                    }
                    StateMutation::Delete {
                        key,
                        expected_revision,
                    } => {
                        let current = candidate.entries.get(&key).map(|entry| entry.revision);
                        if current != Some(expected_revision) {
                            return Err(StateError::RevisionConflict { operation, current });
                        }
                        candidate.entries.remove(&key);
                        results.push(StateMutationResult::Deleted);
                    }
                }
            }

            let candidate_size = namespace_size(&candidate);
            if candidate_size > self.namespace_bytes && candidate_size >= namespace_size(namespace)
            {
                return Err(StateError::QuotaExceeded);
            }
            candidate.revision = revision;
            Ok((candidate, results))
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error for an invalid namespace/prefix or unavailable storage.
    pub fn cursor(
        &self,
        plugin_id: &str,
        scope: StateScope,
        prefix: Vec<u8>,
    ) -> Result<StateCursor, StateError> {
        if prefix.len() > PLUGIN_STATE_KEY_BYTES {
            return Err(StateError::InvalidPrefix);
        }
        let revision = self.with_namespace(plugin_id, scope, |namespace| Ok(namespace.revision))?;
        Ok(StateCursor {
            service: self.clone(),
            plugin_id: plugin_id.to_string(),
            scope,
            prefix,
            revision,
            after: None,
        })
    }

    /// Explicitly purges one plugin namespace. Package removal never calls this.
    ///
    /// # Errors
    ///
    /// Returns an error if the namespace is invalid or its storage cannot be accessed.
    pub fn purge(&self, plugin_id: &str, scope: StateScope) -> Result<(), StateError> {
        self.with_namespace_mut(plugin_id, scope, |namespace| {
            let revision = namespace.revision.checked_add(1).ok_or_else(|| {
                StateError::Unavailable("namespace revision exhausted".to_string())
            })?;
            Ok((
                StoredNamespace {
                    revision,
                    entries: BTreeMap::new(),
                },
                (),
            ))
        })
    }

    fn page(
        &self,
        plugin_id: &str,
        scope: StateScope,
        prefix: &[u8],
        revision: u64,
        after: Option<&[u8]>,
        limit: u32,
    ) -> Result<Vec<StateEntry>, StateError> {
        self.with_namespace(plugin_id, scope, |namespace| {
            if namespace.revision != revision {
                return Err(StateError::StaleCursor {
                    current: namespace.revision,
                });
            }
            let entries = namespace
                .entries
                .range::<[u8], _>((
                    after.map_or(std::ops::Bound::Included(prefix), std::ops::Bound::Excluded),
                    std::ops::Bound::Unbounded,
                ))
                .take_while(|(key, _)| key.starts_with(prefix))
                .take(limit as usize)
                .map(|(key, entry)| StateEntry {
                    key: key.clone(),
                    revision: entry.revision,
                    value: entry.value.clone(),
                })
                .collect();
            Ok(entries)
        })
    }

    fn with_namespace<T>(
        &self,
        plugin_id: &str,
        scope: StateScope,
        operation: impl FnOnce(&StoredNamespace) -> Result<T, StateError>,
    ) -> Result<T, StateError> {
        validate_plugin_id(plugin_id)?;
        match scope {
            StateScope::Memory => {
                let session = self.memory.lock().expect("plugin memory state lock");
                operation(session.get(plugin_id).unwrap_or(&StoredNamespace::EMPTY))
            }
            StateScope::TrustedProject | StateScope::Global => {
                durable::read(&self.durable_namespace_path(plugin_id, scope), operation)
            }
        }
    }

    fn with_namespace_mut<T>(
        &self,
        plugin_id: &str,
        scope: StateScope,
        operation: impl FnOnce(&StoredNamespace) -> Result<(StoredNamespace, T), StateError>,
    ) -> Result<T, StateError> {
        validate_plugin_id(plugin_id)?;
        match scope {
            StateScope::Memory => {
                let mut session = self.memory.lock().expect("plugin memory state lock");
                let namespace = session.entry(plugin_id.to_string()).or_default();
                let (candidate, result) = operation(namespace)?;
                *namespace = candidate;
                Ok(result)
            }
            StateScope::TrustedProject | StateScope::Global => {
                durable::mutate(&self.durable_namespace_path(plugin_id, scope), operation)
            }
        }
    }

    fn durable_namespace_path(&self, plugin_id: &str, scope: StateScope) -> PathBuf {
        match scope {
            StateScope::Global => self.durable_root.join("global").join(plugin_id),
            StateScope::TrustedProject => self
                .durable_root
                .join("trusted-projects")
                .join(self.project_id.as_ref())
                .join(plugin_id),
            StateScope::Memory => unreachable!("memory state is never durable"),
        }
    }
}

pub struct StateCursor {
    service: PluginStateService,
    plugin_id: String,
    scope: StateScope,
    prefix: Vec<u8>,
    revision: u64,
    after: Option<Vec<u8>>,
}

impl StateCursor {
    ///
    /// # Errors
    ///
    /// Returns an error if the cursor is stale or its backing storage cannot be read.
    pub fn next(&mut self, limit: u32) -> Result<Vec<StateEntry>, StateError> {
        let entries = self.service.page(
            &self.plugin_id,
            self.scope,
            &self.prefix,
            self.revision,
            self.after.as_deref(),
            limit,
        )?;
        if let Some(last) = entries.last() {
            self.after = Some(last.key.clone());
        }
        Ok(entries)
    }
}

fn validate_plugin_id(plugin_id: &str) -> Result<(), StateError> {
    if valid_plugin_id(plugin_id) {
        Ok(())
    } else {
        Err(StateError::Unavailable(
            "host supplied an invalid plugin identity".to_string(),
        ))
    }
}

fn validate_key(key: &[u8]) -> Result<(), StateError> {
    if key.is_empty() || key.len() > PLUGIN_STATE_KEY_BYTES {
        Err(StateError::InvalidKey)
    } else {
        Ok(())
    }
}

fn namespace_size(namespace: &StoredNamespace) -> u64 {
    namespace.entries.iter().fold(0, |size, (key, entry)| {
        size.saturating_add(u64::try_from(key.len()).unwrap_or(u64::MAX))
            .saturating_add(u64::try_from(entry.value.len()).unwrap_or(u64::MAX))
    })
}

#[derive(Clone, Debug, Default)]
struct StoredNamespace {
    revision: u64,
    entries: BTreeMap<Vec<u8>, StoredEntry>,
}

impl StoredNamespace {
    const EMPTY: Self = Self {
        revision: 0,
        entries: BTreeMap::new(),
    };
}

#[derive(Clone, Debug)]
struct StoredEntry {
    revision: u64,
    value: Vec<u8>,
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error adapter consumes the failed operation outcome and is used at owned error conversion boundaries"
)]
fn state_io(error: std::io::Error) -> StateError {
    StateError::Unavailable(error.to_string())
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        sync::{Arc, Barrier},
    };

    use super::*;

    fn service(root: &Path, project: &str) -> PluginStateService {
        PluginStateService::new(root.to_path_buf(), project)
    }

    #[test]
    fn host_quota_supports_retained_histories_without_widening_siblings_or_values() {
        let temp = tempfile::tempdir().unwrap();
        let default = service(temp.path(), "project");
        let selected = default
            .clone()
            .with_namespace_limit(PluginStateLimit::try_from(32).unwrap());
        let plugin = "com.example.history";
        let history: Vec<_> = (0..160)
            .map(|index| StateMutation::Put {
                key: format!("task-{}/review-{index}", index / 20).into_bytes(),
                expected_revision: None,
                value: vec![b'x'; 16 * 1024],
            })
            .collect();
        assert_eq!(
            default.batch("com.example.default", StateScope::Memory, history.clone()),
            Err(StateError::QuotaExceeded)
        );
        assert_eq!(
            default.get(
                "com.example.default",
                StateScope::Memory,
                b"task-0/review-0"
            ),
            Ok(None)
        );
        assert_eq!(
            selected
                .batch(plugin, StateScope::Global, history)
                .unwrap()
                .len(),
            160
        );
        let reopened = service(temp.path(), "project");
        let key = b"task-0/review-0";
        let first = reopened
            .get(plugin, StateScope::Global, key)
            .unwrap()
            .unwrap();
        assert_eq!(first.value.len(), 16 * 1024);
        // Lowering policy retains readable records and permits gradual cleanup,
        // but does not allow a new write to grow an already over-quota namespace.
        assert_eq!(
            reopened.put(plugin, StateScope::Global, b"new".to_vec(), None, vec![0]),
            Err(StateError::QuotaExceeded)
        );
        reopened
            .delete(plugin, StateScope::Global, key.to_vec(), first.revision)
            .unwrap();
        assert_eq!(reopened.get(plugin, StateScope::Global, key), Ok(None));
        assert_eq!(
            selected.put(
                plugin,
                StateScope::Memory,
                b"large".to_vec(),
                None,
                vec![0; PLUGIN_STATE_VALUE_BYTES + 1]
            ),
            Err(StateError::ValueTooLarge)
        );
        assert_eq!(
            selected.put(
                plugin,
                StateScope::Memory,
                vec![b'k'; PLUGIN_STATE_KEY_BYTES + 1],
                None,
                vec![]
            ),
            Err(StateError::InvalidKey)
        );
        let bounded = default
            .clone()
            .with_namespace_limit(PluginStateLimit::try_from(2).unwrap());
        let oversize = (0..9)
            .map(|index| StateMutation::Put {
                key: vec![index],
                expected_revision: None,
                value: vec![0; PLUGIN_STATE_VALUE_BYTES],
            })
            .collect();
        assert_eq!(
            bounded.batch(plugin, StateScope::Memory, oversize),
            Err(StateError::QuotaExceeded)
        );
        assert_eq!(bounded.get(plugin, StateScope::Memory, &[0]), Ok(None));
    }

    #[test]
    fn namespaces_are_isolated_across_plugins_and_all_scopes() {
        let temp = tempfile::tempdir().unwrap();
        let state = service(temp.path(), "project-a");
        let first = "com.example.first";
        let second = "com.example.second";

        for (scope, value) in [
            (StateScope::Memory, b"session".as_slice()),
            (StateScope::TrustedProject, b"project".as_slice()),
            (StateScope::Global, b"global".as_slice()),
        ] {
            assert_eq!(
                state.put(first, scope, b"key".to_vec(), None, value.to_vec()),
                Ok(1)
            );
            assert_eq!(state.get(second, scope, b"key"), Ok(None));
            assert_eq!(
                state.get(first, scope, b"key").unwrap().unwrap().value,
                value
            );
        }

        let other_project = service(temp.path(), "project-b");
        assert_eq!(
            other_project.get(first, StateScope::TrustedProject, b"key"),
            Ok(None)
        );
        assert_eq!(
            other_project
                .get(first, StateScope::Global, b"key")
                .unwrap()
                .unwrap()
                .value,
            b"global"
        );
    }

    #[test]
    fn exact_key_value_and_namespace_limits_have_distinct_errors() {
        let temp = tempfile::tempdir().unwrap();
        let state = service(temp.path(), "project").with_limits(8, 5);
        let plugin = "com.example.plugin";

        assert_eq!(
            state.put(plugin, StateScope::Memory, Vec::new(), None, Vec::new()),
            Err(StateError::InvalidKey)
        );
        assert_eq!(
            state.put(
                plugin,
                StateScope::Memory,
                vec![b'k'; PLUGIN_STATE_KEY_BYTES + 1],
                None,
                Vec::new(),
            ),
            Err(StateError::InvalidKey)
        );
        assert_eq!(
            state.put(
                plugin,
                StateScope::Memory,
                b"key".to_vec(),
                None,
                vec![0; 6],
            ),
            Err(StateError::ValueTooLarge)
        );
        assert_eq!(
            state.put(
                plugin,
                StateScope::Memory,
                b"key".to_vec(),
                None,
                vec![0; 5],
            ),
            Ok(1)
        );
        assert_eq!(
            state.put(plugin, StateScope::Memory, b"x".to_vec(), None, Vec::new(),),
            Err(StateError::QuotaExceeded)
        );
    }

    #[test]
    fn production_key_and_value_boundaries_are_inclusive() {
        let temp = tempfile::tempdir().unwrap();
        let state = service(temp.path(), "project");
        let plugin = "com.example.plugin";
        let key = vec![b'k'; PLUGIN_STATE_KEY_BYTES];

        assert_eq!(
            state.put(
                plugin,
                StateScope::Memory,
                key.clone(),
                None,
                vec![0; PLUGIN_STATE_VALUE_BYTES],
            ),
            Ok(1)
        );
        assert_eq!(
            state.put(
                plugin,
                StateScope::Memory,
                b"too-large".to_vec(),
                None,
                vec![0; PLUGIN_STATE_VALUE_BYTES + 1],
            ),
            Err(StateError::ValueTooLarge)
        );
        assert_eq!(
            state
                .get(plugin, StateScope::Memory, &key)
                .unwrap()
                .unwrap()
                .key,
            key
        );
    }

    #[test]
    #[expect(
        clippy::similar_names,
        reason = "these names distinguish established domain concepts whose spelling is naturally similar"
    )]
    fn prefix_cursor_is_ordered_paginated_and_revision_bound() {
        let temp = tempfile::tempdir().unwrap();
        let state = service(temp.path(), "project");
        let plugin = "com.example.plugin";
        state
            .batch(
                plugin,
                StateScope::Memory,
                [b"a/2".to_vec(), b"b/1".to_vec(), b"a/1".to_vec()]
                    .into_iter()
                    .map(|key| StateMutation::Put {
                        key,
                        expected_revision: None,
                        value: Vec::new(),
                    })
                    .collect(),
            )
            .unwrap();

        let mut cursor = state
            .cursor(plugin, StateScope::Memory, b"a/".to_vec())
            .unwrap();
        assert_eq!(cursor.next(1).unwrap()[0].key, b"a/1");
        assert_eq!(cursor.next(8).unwrap()[0].key, b"a/2");
        assert!(cursor.next(8).unwrap().is_empty());

        let mut stale = state
            .cursor(plugin, StateScope::Memory, Vec::new())
            .unwrap();
        state
            .put(
                plugin,
                StateScope::Memory,
                b"new".to_vec(),
                None,
                Vec::new(),
            )
            .unwrap();
        assert_eq!(stale.next(1), Err(StateError::StaleCursor { current: 2 }));
    }

    #[test]
    fn compare_and_swap_has_one_winner_across_service_instances() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_path_buf();
        let first = service(&root, "project");
        let second = service(&root, "project");
        let barrier = Arc::new(Barrier::new(2));

        let run = |state: PluginStateService, barrier: Arc<Barrier>, value: u8| {
            std::thread::spawn(move || {
                barrier.wait();
                state.put(
                    "com.example.plugin",
                    StateScope::Global,
                    b"race".to_vec(),
                    None,
                    vec![value],
                )
            })
        };
        let left = run(first, Arc::clone(&barrier), 1);
        let right = run(second, barrier, 2);
        let results = [left.join().unwrap(), right.join().unwrap()];
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        assert_eq!(
            results
                .iter()
                .filter(|result| matches!(result, Err(StateError::RevisionConflict { .. })))
                .count(),
            1
        );
    }

    #[test]
    fn failed_batch_exposes_no_partial_write() {
        let temp = tempfile::tempdir().unwrap();
        let state = service(temp.path(), "project");
        let plugin = "com.example.plugin";
        let revision = state
            .put(
                plugin,
                StateScope::Global,
                b"existing".to_vec(),
                None,
                b"before".to_vec(),
            )
            .unwrap();

        let error = state
            .batch(
                plugin,
                StateScope::Global,
                vec![
                    StateMutation::Put {
                        key: b"new".to_vec(),
                        expected_revision: None,
                        value: b"written".to_vec(),
                    },
                    StateMutation::Delete {
                        key: b"existing".to_vec(),
                        expected_revision: revision + 1,
                    },
                ],
            )
            .unwrap_err();
        assert_eq!(
            error,
            StateError::RevisionConflict {
                operation: 1,
                current: Some(revision),
            }
        );
        assert_eq!(state.get(plugin, StateScope::Global, b"new"), Ok(None));
        assert_eq!(
            state
                .get(plugin, StateScope::Global, b"existing")
                .unwrap()
                .unwrap()
                .value,
            b"before"
        );
    }
    #[test]
    fn purge_keeps_old_cursors_and_cas_revisions_stale() {
        let temp = tempfile::tempdir().unwrap();
        let state = service(temp.path(), "project");
        let plugin = "com.example.plugin";

        for scope in [
            StateScope::Memory,
            StateScope::TrustedProject,
            StateScope::Global,
        ] {
            let old_revision = state
                .put(plugin, scope, b"key".to_vec(), None, b"old".to_vec())
                .unwrap();
            let mut old_cursor = state.cursor(plugin, scope, Vec::new()).unwrap();

            state.purge(plugin, scope).unwrap();
            let new_revision = state
                .put(plugin, scope, b"key".to_vec(), None, b"new".to_vec())
                .unwrap();

            assert_ne!(new_revision, old_revision);
            assert!(matches!(
                old_cursor.next(1),
                Err(StateError::StaleCursor { .. })
            ));
            assert!(matches!(
                state.put(
                    plugin,
                    scope,
                    b"key".to_vec(),
                    Some(old_revision),
                    b"stale".to_vec(),
                ),
                Err(StateError::RevisionConflict { .. })
            ));
            assert_eq!(
                state.get(plugin, scope, b"key").unwrap().unwrap().value,
                b"new"
            );
        }
    }

    #[test]
    fn durable_state_survives_recovery_update_and_uninstall_until_purge() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("plugin-state");
        let package = temp.path().join("plugins/com.example.plugin");
        fs::create_dir_all(&package).unwrap();
        let plugin = "com.example.plugin";
        let first = service(&root, "project");
        first
            .put(
                plugin,
                StateScope::TrustedProject,
                b"durable".to_vec(),
                None,
                b"value".to_vec(),
            )
            .unwrap();
        drop(first); // Activation/host recovery closes handles, not committed state.
        fs::write(package.join("updated.wasm"), b"update").unwrap();
        fs::remove_dir_all(&package).unwrap(); // Uninstall removes package bytes only.

        let second = service(&root, "project");
        assert_eq!(
            second
                .get(plugin, StateScope::TrustedProject, b"durable")
                .unwrap()
                .unwrap()
                .value,
            b"value"
        );
        second.purge(plugin, StateScope::TrustedProject).unwrap();
        assert_eq!(
            second.get(plugin, StateScope::TrustedProject, b"durable"),
            Ok(None)
        );
    }

    #[test]
    fn durable_binary_entries_round_trip_as_base64_and_reject_corrupt_files() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_path_buf();
        let plugin = "com.example.plugin";
        let state = service(&root, "project");
        let (key, value) = (vec![0, 0xff, b'k'], vec![0, 1, 2, 0xfe]);
        state
            .put(plugin, StateScope::Global, key.clone(), None, value.clone())
            .unwrap();

        let file = state
            .durable_namespace_path(plugin, StateScope::Global)
            .join("state.json");
        let document: serde_json::Value =
            serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
        assert_eq!(document["entries"][0]["key"], "AP9r");
        assert_eq!(document["entries"][0]["value"], "AAEC/g==");
        let reopened = service(&root, "project");
        assert_eq!(
            reopened
                .get(plugin, StateScope::Global, &key)
                .unwrap()
                .unwrap()
                .value,
            value
        );

        fs::write(&file, b"{not json").unwrap();
        assert!(matches!(
            reopened.get(plugin, StateScope::Global, &key),
            Err(StateError::Unavailable(_))
        ));
    }

    #[test]
    fn session_state_ends_when_session_service_shuts_down() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_path_buf();
        let plugin = "com.example.plugin";
        let first = service(&root, "project");
        first
            .put(
                plugin,
                StateScope::Memory,
                b"temporary".to_vec(),
                None,
                b"value".to_vec(),
            )
            .unwrap();
        drop(first);

        let next_session = service(&root, "project");
        assert_eq!(
            next_session.get(plugin, StateScope::Memory, b"temporary"),
            Ok(None)
        );
    }
}
