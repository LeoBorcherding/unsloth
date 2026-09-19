use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use fs2::FileExt;
use serde::{Deserialize, Serialize};

use crate::{foundation::opaque_path_id, valid_plugin_id};

pub const PLUGIN_STATE_NAMESPACE_BYTES: u64 = 1024 * 1024;
pub const PLUGIN_STATE_VALUE_BYTES: usize = 256 * 1024;
pub const PLUGIN_STATE_KEY_BYTES: usize = 128;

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
    #[error("plugin state namespace exceeds 1 MiB")]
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

            if namespace_size(&candidate) > self.namespace_bytes {
                return Err(StateError::QuotaExceeded);
            }
            candidate.revision = revision;
            *namespace = candidate;
            Ok(results)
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
            namespace.revision = namespace.revision.checked_add(1).ok_or_else(|| {
                StateError::Unavailable("namespace revision exhausted".to_string())
            })?;
            namespace.entries.clear();
            Ok(())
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
                .iter()
                .filter(|(key, _)| key.starts_with(prefix))
                .filter(|(key, _)| after.is_none_or(|after| key.as_slice() > after))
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
                self.with_durable_namespace(plugin_id, scope, operation)
            }
        }
    }

    fn with_namespace_mut<T>(
        &self,
        plugin_id: &str,
        scope: StateScope,
        operation: impl FnOnce(&mut StoredNamespace) -> Result<T, StateError>,
    ) -> Result<T, StateError> {
        validate_plugin_id(plugin_id)?;
        match scope {
            StateScope::Memory => {
                let mut session = self.memory.lock().expect("plugin memory state lock");
                operation(session.entry(plugin_id.to_string()).or_default())
            }
            StateScope::TrustedProject | StateScope::Global => {
                self.with_durable_namespace_mut(plugin_id, scope, operation)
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

    fn with_durable_namespace<T>(
        &self,
        plugin_id: &str,
        scope: StateScope,
        operation: impl FnOnce(&StoredNamespace) -> Result<T, StateError>,
    ) -> Result<T, StateError> {
        let directory = self.durable_namespace_path(plugin_id, scope);
        fs::create_dir_all(&directory).map_err(state_io)?;
        let lock = lock_namespace(&directory)?;
        let namespace = read_namespace(&directory)?;
        let result = operation(&namespace);
        drop(lock);
        result
    }

    fn with_durable_namespace_mut<T>(
        &self,
        plugin_id: &str,
        scope: StateScope,
        operation: impl FnOnce(&mut StoredNamespace) -> Result<T, StateError>,
    ) -> Result<T, StateError> {
        let directory = self.durable_namespace_path(plugin_id, scope);
        fs::create_dir_all(&directory).map_err(state_io)?;
        let lock = lock_namespace(&directory)?;
        let mut namespace = read_namespace(&directory)?;
        let result = operation(&mut namespace)?;
        write_namespace(&directory, &namespace)?;
        drop(lock);
        Ok(result)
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

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PersistedNamespace {
    revision: u64,
    entries: Vec<PersistedEntry>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PersistedEntry {
    key: Vec<u8>,
    revision: u64,
    value: Vec<u8>,
}

fn lock_namespace(directory: &Path) -> Result<File, StateError> {
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(directory.join("state.lock"))
        .map_err(state_io)?;
    lock.lock_exclusive().map_err(state_io)?;
    Ok(lock)
}

fn read_namespace(directory: &Path) -> Result<StoredNamespace, StateError> {
    let path = directory.join("state.json");
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(StoredNamespace::default());
        }
        Err(error) => return Err(state_io(error)),
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(state_io)?;
    let persisted: PersistedNamespace = serde_json::from_slice(&bytes)
        .map_err(|error| StateError::Unavailable(error.to_string()))?;
    let mut entries = BTreeMap::new();
    for entry in persisted.entries {
        validate_key(&entry.key)?;
        if entries
            .insert(
                entry.key,
                StoredEntry {
                    revision: entry.revision,
                    value: entry.value,
                },
            )
            .is_some()
        {
            return Err(StateError::Unavailable(
                "durable namespace contains duplicate keys".to_string(),
            ));
        }
    }
    Ok(StoredNamespace {
        revision: persisted.revision,
        entries,
    })
}

fn write_namespace(directory: &Path, namespace: &StoredNamespace) -> Result<(), StateError> {
    let persisted = PersistedNamespace {
        revision: namespace.revision,
        entries: namespace
            .entries
            .iter()
            .map(|(key, entry)| PersistedEntry {
                key: key.clone(),
                revision: entry.revision,
                value: entry.value.clone(),
            })
            .collect(),
    };
    let bytes = serde_json::to_vec(&persisted)
        .map_err(|error| StateError::Unavailable(error.to_string()))?;
    let mut temporary = tempfile::NamedTempFile::new_in(directory).map_err(state_io)?;
    temporary.write_all(&bytes).map_err(state_io)?;
    temporary.as_file().sync_all().map_err(state_io)?;
    temporary
        .persist(directory.join("state.json"))
        .map_err(|error| state_io(error.error))?;
    #[cfg(unix)]
    File::open(directory)
        .and_then(|directory| directory.sync_all())
        .map_err(state_io)?;
    Ok(())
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
    use std::sync::{Arc, Barrier};

    use super::*;

    fn service(root: &Path, project: &str) -> PluginStateService {
        PluginStateService::new(root.to_path_buf(), project)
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
