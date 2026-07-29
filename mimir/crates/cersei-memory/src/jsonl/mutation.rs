//! JSONL session store.

#[cfg(test)]
use super::{
    INJECTED_FINALIZE_ERROR, INJECTED_ROLLBACK_SYNC_ERROR, INJECTED_WRITE_ERROR, TestMutationFault,
};
use super::{
    JsonlSessionStore, active_summary_target, timestamp, validate_summary_header_session_id,
};
use crate::{SessionEntry, SessionRevision, SessionRevisionLeaf, contained_fs::ContainedDir};
use cersei_types::{CerseiError, Result};
use serde::Serialize;
use tokio::io::AsyncWriteExt;

fn rollback_task_error(error: tokio::task::JoinError) -> CerseiError {
    CerseiError::Config(format!("Session rollback task failed: {error}"))
}

impl JsonlSessionStore {
    pub(super) async fn session_revision_locked(
        &self,
        session_id: &str,
    ) -> Result<SessionRevision> {
        if let Some(session) = self.cached.lock().get(session_id) {
            return Ok(SessionRevision::new(
                session.generation,
                SessionRevisionLeaf::from_normalized_target(session.active_leaf.clone()),
            ));
        }

        if self.session_metadata(session_id).await?.is_none() {
            return Ok(SessionRevision::new(0, SessionRevisionLeaf::Root));
        }
        let summary = self.read_session_summary(session_id).await?;
        validate_summary_header_session_id(&summary.header, session_id)?;
        let active_leaf = active_summary_target(&summary.entries, summary.active_leaf.as_ref())?;
        Ok(SessionRevision::new(
            summary.generation,
            SessionRevisionLeaf::from_normalized_target(active_leaf),
        ))
    }

    pub(super) async fn append_rollback_point(&self, session_id: &str) -> Result<(bool, u64)> {
        let metadata = self.session_metadata(session_id).await?;
        Ok((
            metadata.is_some(),
            metadata.map_or(0, |metadata| metadata.len()),
        ))
    }

    pub(super) async fn rollback_append(
        &self,
        session_id: &str,
        path_existed: bool,
        original_len: u64,
    ) -> Result<()> {
        let root = self
            .root(true)?
            .ok_or_else(|| CerseiError::Config("Session root could not be created".to_string()))?;
        let name = Self::session_file_name(session_id)?;
        if path_existed {
            self.truncate_rollback_file(&root, name, original_len)
                .await?;
        } else {
            Self::remove_rollback_file(&root, name).await?;
        }
        root.ensure_still_named()?;
        Ok(())
    }

    async fn truncate_rollback_file(
        &self,
        root: &ContainedDir,
        name: String,
        original_len: u64,
    ) -> Result<()> {
        let open_root = root.clone();
        let file = tokio::task::spawn_blocking(move || open_root.open_write(name))
            .await
            .map_err(rollback_task_error)??;
        let file = tokio::fs::File::from_std(file);
        file.set_len(original_len).await?;
        #[cfg(test)]
        self.fail_injected_mutation(TestMutationFault::RollbackSync)?;
        file.sync_data().await?;
        let file = file.into_std().await;
        root.validate_mutable_file(&file)?;
        Ok(())
    }

    async fn remove_rollback_file(root: &ContainedDir, name: String) -> Result<()> {
        let removal_root = root.clone();
        let removal = tokio::task::spawn_blocking(move || removal_root.remove_file(name))
            .await
            .map_err(rollback_task_error)?;
        match removal {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    pub(super) async fn open_append_file(&self, session_id: &str) -> Result<tokio::fs::File> {
        let root = self
            .root(true)?
            .ok_or_else(|| CerseiError::Config("Session root could not be created".to_string()))?;
        let name = Self::session_file_name(session_id)?;
        let file = tokio::task::spawn_blocking(move || root.open_append(name))
            .await
            .map_err(|error| {
                CerseiError::Config(format!("Session append task failed: {error}"))
            })??;
        #[cfg(test)]
        self.fail_injected_mutation(TestMutationFault::Write)?;

        Ok(tokio::fs::File::from_std(file))
    }

    pub(super) async fn write_json_line<T>(file: &mut tokio::fs::File, entry: &T) -> Result<()>
    where
        T: Serialize + Sync,
    {
        let mut line = serde_json::to_string(entry)?;
        line.push('\n');
        file.write_all(line.as_bytes()).await?;
        Ok(())
    }

    pub(super) async fn finalize_mutation(
        &self,
        root: &ContainedDir,
        mut file: tokio::fs::File,
    ) -> Result<()> {
        file.flush().await?;
        file.sync_data().await?;
        let file = file.into_std().await;
        root.validate_mutable_file(&file)?;
        #[cfg(test)]
        self.fail_injected_mutation(TestMutationFault::Finalize)?;
        Ok(())
    }

    #[cfg(test)]
    fn fail_injected_mutation(&self, expected: TestMutationFault) -> Result<()> {
        let mut faults = self.mutation_faults.lock();
        if faults.first() != Some(&expected) {
            return Ok(());
        }
        faults.remove(0);
        let message = match expected {
            TestMutationFault::Write => INJECTED_WRITE_ERROR,
            TestMutationFault::Finalize => INJECTED_FINALIZE_ERROR,
            TestMutationFault::RollbackSync => INJECTED_ROLLBACK_SYNC_ERROR,
        };
        Err(CerseiError::Config(message.to_string()))
    }

    #[cfg(test)]
    pub(super) fn inject_mutation_fault(&self, fault: TestMutationFault) {
        self.mutation_faults.lock().push(fault);
    }

    pub(super) async fn append_entry<T>(&self, session_id: &str, entry: &T) -> Result<()>
    where
        T: Serialize + Sync,
    {
        let (path_existed, original_len) = self.append_rollback_point(session_id).await?;
        let result = async {
            let root = self.root(true)?.ok_or_else(|| {
                CerseiError::Config("Session root could not be created".to_string())
            })?;
            let mut file = self.open_append_file(session_id).await?;
            Self::write_json_line(&mut file, entry).await?;
            self.finalize_mutation(&root, file).await
        }
        .await;
        if let Err(source) = result {
            if let Err(rollback) = self
                .rollback_append(session_id, path_existed, original_len)
                .await
            {
                return Err(CerseiError::Config(format!(
                    "Session append failed: {source}; rollback failed: {rollback}"
                )));
            }
            return Err(source);
        }
        Ok(())
    }

    pub(super) async fn append_stored_active_leaf(
        &self,
        session_id: &str,
        target_leaf_id: Option<String>,
    ) -> Result<SessionEntry> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_active_leaf(id.clone(), timestamp(), target_leaf_id);
        self.append_entry(session_id, &entry).await?;
        Ok(entry)
    }
}
