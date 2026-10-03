//! Exclusive execution ownership of one saved conversation across processes.

use std::{
    fs::{File, OpenOptions, TryLockError},
    path::{Path, PathBuf},
};

use mimir_types::Result;

/// An OS-held lock on a conversation's owner file, beside its journal. Only
/// the holder may execute the conversation or its native children; reading
/// history needs no lease. Dropping the lease or exiting the process releases
/// it, so a crash never leaves a stale owner. Saved data is never touched.
/// A process spawned while the lease is open shares the lock only until it
/// executes its program, because the descriptor closes on exec.
#[derive(Debug)]
pub struct SessionLease {
    _file: File,
    path: PathBuf,
}

impl SessionLease {
    /// Takes the lease for `session_id` in `dir` without waiting. `Ok(None)`
    /// means another owner holds it, including another lease in this process.
    ///
    /// # Errors
    /// Returns an error for an invalid session ID or when the owner file
    /// cannot be created or locked.
    pub fn try_acquire(dir: &Path, session_id: &str) -> Result<Option<Self>> {
        crate::validate_session_id(session_id)?;
        std::fs::create_dir_all(dir)?;
        let path = dir.join(format!("{session_id}.jsonl.owner"));
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { _file: file, path })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(error)) => Err(error.into()),
        }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_holder_at_a_time_and_release_reopens_without_touching_history() {
        let temp = tempfile::tempdir().unwrap();
        let journal = temp.path().join("session-a.jsonl");
        std::fs::write(&journal, "saved\n").unwrap();

        let held = SessionLease::try_acquire(temp.path(), "session-a")
            .unwrap()
            .expect("free lease");
        assert!(
            SessionLease::try_acquire(temp.path(), "session-a")
                .unwrap()
                .is_none(),
            "a second opener is refused while the lease is held"
        );
        assert!(
            SessionLease::try_acquire(temp.path(), "session-b")
                .unwrap()
                .is_some(),
            "other conversations are independent"
        );
        drop(held);
        assert!(
            SessionLease::try_acquire(temp.path(), "session-a")
                .unwrap()
                .is_some(),
            "release lets the next owner in"
        );
        assert_eq!(std::fs::read_to_string(&journal).unwrap(), "saved\n");
    }
}
