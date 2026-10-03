use super::{
    ContainedDir, DurableFileStamp, JsonlSessionStore, MimirError, Path, Result, SessionInfo,
    SessionSummary, SessionSummaryEntryKind, TREE_SESSION_VERSION, read_session_summary_file,
    session_info_from_summary, system_time_to_utc,
};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

const INDEX_VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
struct SummaryRecord {
    version: u32,
    session_version: u8,
    stamp: DurableFileStamp,
    facts: std::result::Result<ListingFacts, String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct ListingFacts {
    pub info: SessionInfo,
    pub has_history: bool,
}

pub(super) fn index_name(id: &str) -> String {
    format!("{id}.summary.json")
}

fn facts(
    id: &str,
    path: &Path,
    summary: &SessionSummary,
    metadata: &std::fs::Metadata,
) -> Result<ListingFacts> {
    Ok(ListingFacts {
        info: session_info_from_summary(
            id,
            path,
            summary,
            metadata.created().ok().and_then(system_time_to_utc),
            metadata.modified().ok().and_then(system_time_to_utc),
        )?,
        has_history: summary.entries.iter().any(|entry| {
            !matches!(
                entry.kind,
                SessionSummaryEntryKind::BranchState | SessionSummaryEntryKind::SelectedMode
            )
        }),
    })
}

fn publish(root: &ContainedDir, id: &str, mut record: SummaryRecord) -> std::io::Result<()> {
    if let Ok(facts) = &mut record.facts {
        facts.info.path = None;
    }
    root.write_cache(index_name(id), &serde_json::to_vec(&record)?)
}

struct IndexSnapshot {
    file: std::fs::File,
    metadata: std::fs::Metadata,
    stamp: DurableFileStamp,
    cached: Option<SummaryRecord>,
}

fn read_snapshot(root: &ContainedDir, id: &str) -> Result<Option<IndexSnapshot>> {
    let file = match root.open_read(JsonlSessionStore::session_file_name(id)?) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let metadata = file.metadata()?;
    let stamp = DurableFileStamp::from_metadata(&metadata);
    let cached = root
        .open_read(index_name(id))
        .ok()
        .filter(|file| {
            file.metadata()
                .is_ok_and(|metadata| metadata.len() <= 65_536)
        })
        .and_then(|file| {
            serde_json::from_reader::<_, SummaryRecord>(std::io::BufReader::new(file)).ok()
        })
        .filter(|record| {
            record.version == INDEX_VERSION
                && record.session_version == TREE_SESSION_VERSION
                && record.stamp == stamp
                && match &record.facts {
                    Ok(facts) => facts.info.id == id,
                    Err(_) => true,
                }
        });
    Ok(Some(IndexSnapshot {
        file,
        metadata,
        stamp,
        cached,
    }))
}
impl JsonlSessionStore {
    pub(super) async fn indexed_session(
        &self,
        id: &str,
        cancellation: &CancellationToken,
    ) -> Result<Option<ListingFacts>> {
        crate::validate_session_id(id)?;
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        let Some(root) = self.root(false)? else {
            return Ok(None);
        };
        let session_lock = self.session_lock(id);
        let _guard = tokio::select! {
            () = cancellation.cancelled() => return Err(MimirError::Cancelled),
            guard = session_lock.lock() => guard,
        };
        let _read_guard = self.lock_session_query(id, cancellation).await?;
        let read_root = root.clone();
        let expected_id = id.to_string();
        let snapshot = tokio::task::spawn_blocking(move || read_snapshot(&read_root, &expected_id))
            .await
            .map_err(|error| {
                MimirError::Config(format!("Session index read task failed: {error}"))
            })??;
        let Some(IndexSnapshot {
            file,
            metadata,
            stamp,
            cached,
        }) = snapshot
        else {
            return Ok(None);
        };
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        let outcome = if let Some(record) = cached {
            record.facts.map_err(MimirError::Config)
        } else {
            let summary = read_session_summary_file(
                tokio::fs::File::from_std(file.try_clone()?),
                Some(cancellation.clone()),
            )
            .await;
            let outcome =
                summary.and_then(|summary| facts(id, &self.session_path(id), &summary, &metadata));
            let stored = match &outcome {
                Ok(facts) => Some(Ok(ListingFacts {
                    info: facts.info.clone(),
                    has_history: facts.has_history,
                })),
                Err(MimirError::Config(message)) => Some(Err(message.clone())),
                Err(_) => None,
            };
            if let Some(stored) = stored {
                let write_root = root.clone();
                let id = id.to_string();
                let stamp = stamp.clone();
                tokio::task::spawn_blocking(move || {
                    if let Err(error) = publish(
                        &write_root,
                        &id,
                        SummaryRecord {
                            version: INDEX_VERSION,
                            session_version: TREE_SESSION_VERSION,
                            stamp,
                            facts: stored,
                        },
                    ) {
                        tracing::debug!(%error, "Could not publish session summary index");
                    }
                })
                .await
                .map_err(|error| {
                    MimirError::Config(format!("Session index write task failed: {error}"))
                })?;
            }
            outcome
        };
        let name = Self::session_file_name(id)?;
        let stable = tokio::task::spawn_blocking(move || -> Result<bool> {
            Ok(DurableFileStamp::from_metadata(&file.metadata()?) == stamp
                && DurableFileStamp::from_metadata(&root.open_read(name)?.metadata()?) == stamp)
        })
        .await
        .map_err(|error| {
            MimirError::Config(format!("Session index validation task failed: {error}"))
        })??;
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        if !stable {
            return Err(MimirError::Config(format!(
                "Session '{id}' changed during listing"
            )));
        }
        let mut facts = outcome?;
        facts.info.path = Some(self.session_path(id));
        Ok(Some(facts))
    }

    // Publication stays in the mutation's poll, under its writer lock. Cancellation cannot leave a stale publisher running.
    pub(super) fn publish_summary_index(&self, id: &str, summary: Option<SessionSummary>) {
        let summary = summary.or_else(|| {
            let cached = self.cached.lock();
            let session = cached.get(id)?;
            Some(SessionSummary::from_entries(
                session.header.clone()?,
                &session.entries,
            ))
        });
        let Some(summary) = summary else { return };
        let result = (|| -> Result<()> {
            let Some(root) = self.root(false)? else {
                return Ok(());
            };
            let file = root.open_read(Self::session_file_name(id)?)?;
            let metadata = file.metadata()?;
            let stamp = DurableFileStamp::from_metadata(&metadata);
            let facts = facts(id, &self.session_path(id), &summary, &metadata)?;
            publish(
                &root,
                id,
                SummaryRecord {
                    version: INDEX_VERSION,
                    session_version: TREE_SESSION_VERSION,
                    stamp,
                    facts: Ok(facts),
                },
            )?;
            Ok(())
        })();
        if let Err(error) = result {
            tracing::debug!(%error, "Could not publish committed session summary index");
        }
    }
}
