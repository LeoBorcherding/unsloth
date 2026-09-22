//! Durable file locking and bounded, validated read snapshots. The file remains
//! authoritative; retaining an open identity prevents inode reuse after rename.
use std::{
    collections::VecDeque,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};

use fs2::FileExt;
use same_file::Handle;
use serde::{Deserialize, Serialize};

use super::{StateError, StoredEntry, StoredNamespace, state_io, validate_key};

const RETAINED_NAMESPACES: usize = 8;
const RETAINED_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Default)]
pub(super) struct DurableState {
    snapshots: Arc<Mutex<VecDeque<Snapshot>>>,
    #[cfg(test)]
    decodes: Arc<std::sync::atomic::AtomicUsize>,
}
struct Snapshot {
    directory: PathBuf,
    identity: Handle,
    stamp: FileStamp,
    namespace: Arc<StoredNamespace>,
    retained_bytes: usize,
}
#[derive(Clone, PartialEq, Eq)]
struct FileStamp {
    bytes: u64,
    modified: SystemTime,
    changed: (i64, i64),
}
impl FileStamp {
    #[cfg(any(unix, windows))]
    fn read(file: &File) -> Option<Self> {
        let metadata = file.metadata().ok()?;
        #[cfg(unix)]
        let changed = {
            use std::os::unix::fs::MetadataExt;
            (metadata.ctime(), metadata.ctime_nsec())
        };
        #[cfg(windows)]
        let changed = windows_change_time(file)?;
        Some(Self {
            bytes: metadata.len(),
            modified: metadata.modified().ok()?,
            changed,
        })
    }
    #[cfg(not(any(unix, windows)))]
    fn read(_file: &File) -> Option<Self> {
        None // No reliable change stamp: retain no snapshots on this platform.
    }
}
#[cfg(windows)]
fn windows_change_time(file: &File) -> Option<(i64, i64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_BASIC_INFO, FileBasicInfo, GetFileInformationByHandleEx,
    };
    let mut info = FILE_BASIC_INFO {
        CreationTime: 0,
        LastAccessTime: 0,
        LastWriteTime: 0,
        ChangeTime: 0,
        FileAttributes: 0,
    };
    // SAFETY: the live File owns the handle, and the writable buffer is exactly
    // the FILE_BASIC_INFO type and size requested from this synchronous call.
    let success = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileBasicInfo,
            std::ptr::from_mut(&mut info).cast(),
            u32::try_from(size_of::<FILE_BASIC_INFO>()).expect("FILE_BASIC_INFO fits u32"),
        )
    };
    (success != 0).then_some((info.ChangeTime, 0))
}
impl DurableState {
    pub(super) fn read<T>(
        &self,
        directory: &Path,
        operation: impl FnOnce(&StoredNamespace) -> Result<T, StateError>,
    ) -> Result<T, StateError> {
        fs::create_dir_all(directory).map_err(state_io)?;
        let _lock = lock_namespace(directory)?;
        let namespace = self.load(directory)?;
        operation(&namespace)
    }

    pub(super) fn mutate<T>(
        &self,
        directory: &Path,
        operation: impl FnOnce(&StoredNamespace) -> Result<(StoredNamespace, T), StateError>,
    ) -> Result<T, StateError> {
        fs::create_dir_all(directory).map_err(state_io)?;
        let _lock = lock_namespace(directory)?;
        let namespace = self.load(directory)?;
        let (candidate, result) = operation(&namespace)?;
        let committed = write_namespace(directory, &candidate)?;
        self.retain(directory, committed, Arc::new(candidate));
        Ok(result)
    }

    fn load(&self, directory: &Path) -> Result<Arc<StoredNamespace>, StateError> {
        let mut file = match File::open(directory.join("state.json")) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                self.invalidate(directory);
                return Ok(Arc::new(StoredNamespace::default()));
            }
            Err(error) => {
                self.invalidate(directory);
                return Err(state_io(error));
            }
        };
        let identity = file
            .try_clone()
            .ok()
            .and_then(|file| Handle::from_file(file).ok());
        let stamp = FileStamp::read(&file);
        if let (Some(identity), Some(stamp)) = (&identity, &stamp) {
            let mut snapshots = self.snapshots.lock().expect("durable state snapshots lock");
            if let Some(index) = snapshots.iter().position(|entry| {
                entry.directory == directory && &entry.identity == identity && &entry.stamp == stamp
            }) {
                let snapshot = snapshots.remove(index).expect("snapshot index exists");
                let namespace = Arc::clone(&snapshot.namespace);
                snapshots.push_front(snapshot);
                return Ok(namespace);
            }
        }
        self.invalidate(directory);
        #[cfg(test)]
        self.decodes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let namespace = Arc::new(read_namespace(&mut file)?);
        if stamp != FileStamp::read(&file) {
            return Err(StateError::Unavailable(
                "namespace changed while being read; retry under the state lock".into(),
            ));
        }
        if let (Some(identity), Some(stamp)) = (identity, stamp) {
            self.insert(directory, identity, stamp, Arc::clone(&namespace));
        }
        Ok(namespace)
    }

    fn retain(&self, directory: &Path, file: File, namespace: Arc<StoredNamespace>) {
        self.invalidate(directory);
        // Retention is optional. Metadata failure after a committed write must
        // not turn a successful commit into an ambiguous mutation error.
        if let Some(stamp) = FileStamp::read(&file)
            && let Ok(identity) = Handle::from_file(file)
        {
            self.insert(directory, identity, stamp, namespace);
        }
    }

    fn invalidate(&self, directory: &Path) {
        self.snapshots
            .lock()
            .expect("durable state snapshots lock")
            .retain(|entry| entry.directory != directory);
    }

    fn insert(
        &self,
        directory: &Path,
        identity: Handle,
        stamp: FileStamp,
        namespace: Arc<StoredNamespace>,
    ) {
        let retained_bytes = namespace
            .entries
            .iter()
            .fold(256usize, |bytes, (key, entry)| {
                // Vec capacities and a conservative per-entry allowance bound tree
                // nodes/headers; this is retained allocation, not the wire size.
                bytes
                    .saturating_add(key.capacity())
                    .saturating_add(entry.value.capacity())
                    .saturating_add(128)
            })
            .saturating_add(directory.as_os_str().len());
        if retained_bytes > RETAINED_BYTES {
            return;
        }
        let mut snapshots = self.snapshots.lock().expect("durable state snapshots lock");
        while snapshots.len() >= RETAINED_NAMESPACES
            || snapshots
                .iter()
                .map(|entry| entry.retained_bytes)
                .sum::<usize>()
                + retained_bytes
                > RETAINED_BYTES
        {
            snapshots.pop_back();
        }
        snapshots.push_front(Snapshot {
            directory: directory.to_path_buf(),
            identity,
            stamp,
            namespace,
            retained_bytes,
        });
    }

    #[cfg(test)]
    pub(super) fn decode_count(&self) -> usize {
        self.decodes.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(test)]
    pub(super) fn retained(&self) -> (usize, usize) {
        let snapshots = self.snapshots.lock().unwrap();
        (
            snapshots.len(),
            snapshots.iter().map(|entry| entry.retained_bytes).sum(),
        )
    }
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
fn read_namespace(file: &mut File) -> Result<StoredNamespace, StateError> {
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(state_io)?;
    let persisted: PersistedNamespace = serde_json::from_slice(&bytes)
        .map_err(|error| StateError::Unavailable(error.to_string()))?;
    let mut entries = std::collections::BTreeMap::new();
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
                "durable namespace contains duplicate keys".into(),
            ));
        }
    }
    Ok(StoredNamespace {
        revision: persisted.revision,
        entries,
    })
}
fn write_namespace(directory: &Path, namespace: &StoredNamespace) -> Result<File, StateError> {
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
    let committed = temporary
        .persist(directory.join("state.json"))
        .map_err(|error| state_io(error.error))?;
    #[cfg(unix)]
    File::open(directory)
        .and_then(|directory| directory.sync_all())
        .map_err(state_io)?;
    Ok(committed)
}
