//! Durable global model-request usage journal and pure statistics aggregation.

use std::{
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use fs2::FileExt;
use mimir_types::{MimirError, Result, Usage, metrics};
use serde::{Deserialize, Serialize};

use tokio_util::sync::CancellationToken;

mod aggregation;
mod projection;

pub use aggregation::aggregate_usage;
use aggregation::{QueryAccumulator, SnapshotAccumulator};

/// The global append-only usage journal.
#[derive(Debug, Clone)]
pub struct UsageJournal {
    path: PathBuf,
    #[cfg(test)]
    query_lock_contended: std::sync::Arc<tokio::sync::Notify>,
}

/// One immutable completed model request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UsageRecord {
    pub id: String,
    pub completed_at: DateTime<Utc>,
    pub root_session_id: String,
    pub session_id: String,
    pub provider: String,
    pub model: String,
    pub source: UsageSource,
    pub usage: Usage,
}

impl UsageRecord {
    /// Creates a completed request record with a new immutable id.
    #[must_use]
    pub fn new(
        completed_at: DateTime<Utc>,
        root_session_id: impl Into<String>,
        session_id: impl Into<String>,
        provider: impl Into<String>,
        model: impl Into<String>,
        source: UsageSource,
        usage: Usage,
    ) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            completed_at,
            root_session_id: root_session_id.into(),
            session_id: session_id.into(),
            provider: provider.into(),
            model: model.into(),
            source,
            usage,
        }
    }
}

/// Runtime source of a completed model request.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum UsageSource {
    Main,
    Retry,
    Classifier,
    /// The goal completion review. The journal outlives sessions, so rows
    /// written under the review's former name still read.
    #[serde(alias = "verifier")]
    GoalReview,
    Compaction,
    BranchSummary,
}

impl UsageSource {
    /// Whether the request is one of the conversation's own model turns
    /// rather than an auxiliary call made on its behalf.
    #[must_use]
    pub const fn is_conversation(self) -> bool {
        matches!(self, Self::Main | Self::Retry)
    }
}

/// Aggregated global usage for the current local calendar periods.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageSnapshot {
    pub overview: UsagePeriods,
    pub models: Vec<ModelUsage>,

    /// Global trailing 365-day activity.
    pub activity: Vec<DailyUsage>,
    /// Invoking root session's trailing 365-day activity.
    pub session_activity: Vec<DailyUsage>,
}

/// Usage totals for all time, the invoking root session, and current week/month.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsagePeriods {
    pub overall: UsageTotals,
    pub session: UsageTotals,
    pub week: UsageTotals,
    pub month: UsageTotals,
}

/// Aggregated token, request, and root-session counts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageTotals {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cache_read_tokens: u64,
    /// Requests with an explicit cache-read count, including zero.
    pub cache_read_reported_requests: u64,
    /// Total input of requests with explicit cache-read telemetry; ratio denominator.
    pub cache_reported_input_tokens: u64,
    pub cache_write_tokens: u64,
    pub requests: u64,
    pub sessions: u64,
    pub active_days: u64,
    /// The conversation's own model turns (first attempts and retries). The
    /// remaining requests are auxiliary calls (compaction, summaries, mode
    /// classification, goal review), whose one-off prompts rarely hit the
    /// cache and would otherwise dilute the conversation's cache ratio.
    pub conversation: CacheTotals,
}

impl UsageTotals {
    /// Cache figures of every request in these totals.
    #[must_use]
    pub const fn cache(&self) -> CacheTotals {
        CacheTotals {
            requests: self.requests,
            cache_read_tokens: self.cache_read_tokens,
            cache_read_reported_requests: self.cache_read_reported_requests,
            cache_reported_input_tokens: self.cache_reported_input_tokens,
        }
    }

    /// Cache figures of the auxiliary requests: all but the conversation's.
    #[must_use]
    pub const fn auxiliary(&self) -> CacheTotals {
        CacheTotals {
            requests: self.requests.saturating_sub(self.conversation.requests),
            cache_read_tokens: self
                .cache_read_tokens
                .saturating_sub(self.conversation.cache_read_tokens),
            cache_read_reported_requests: self
                .cache_read_reported_requests
                .saturating_sub(self.conversation.cache_read_reported_requests),
            cache_reported_input_tokens: self
                .cache_reported_input_tokens
                .saturating_sub(self.conversation.cache_reported_input_tokens),
        }
    }
}

/// Cache-read figures of one group of requests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheTotals {
    pub requests: u64,
    pub cache_read_tokens: u64,
    /// Requests with an explicit cache-read count, including zero.
    pub cache_read_reported_requests: u64,
    /// Total input of requests with explicit cache-read telemetry.
    pub cache_reported_input_tokens: u64,
}

impl CacheTotals {
    fn add(&mut self, other: Self) {
        self.requests = self.requests.saturating_add(other.requests);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.cache_read_reported_requests = self
            .cache_read_reported_requests
            .saturating_add(other.cache_read_reported_requests);
        self.cache_reported_input_tokens = self
            .cache_reported_input_tokens
            .saturating_add(other.cache_reported_input_tokens);
    }
}

/// One local calendar day in the trailing activity window.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DailyUsage {
    pub date: NaiveDate,
    pub tokens: u64,
    pub requests: u64,
}

/// Usage periods for one concrete provider/model pair.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelUsage {
    pub provider: String,
    pub model: String,
    pub periods: UsagePeriods,
}

/// Host-authorized scope for a bounded aggregate query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageQueryScope {
    CurrentRoot,
    Global,
}

/// One aggregate query. `start_date = None` requests all-time totals and no daily buckets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageQuery {
    pub scope: UsageQueryScope,
    pub root_session_id: String,
    pub start_date: Option<NaiveDate>,
    pub end_date: NaiveDate,
    pub as_of: DateTime<Utc>,
    pub timezone_offset_minutes: i16,
}

/// Provider/model totals for exactly the requested scope and date range.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageQueryModel {
    pub provider: String,
    pub model: String,
    pub totals: UsageTotals,
}

/// Bounded aggregate response. It never includes request IDs, paths, prompts, or session IDs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageQueryResult {
    pub totals: UsageTotals,
    pub models: Vec<UsageQueryModel>,
    pub daily: Vec<DailyUsage>,
}

impl UsageJournal {
    /// Opens a journal at an explicit path.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            #[cfg(test)]
            query_lock_contended: std::sync::Arc::default(),
        }
    }

    /// Opens the process-global journal below `~/.mimir/agent`.
    #[must_use]
    pub fn global() -> Self {
        Self::new(global_usage_journal_path())
    }

    /// Returns the journal path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Durably appends one completed request.
    ///
    /// # Errors
    /// Returns an error when the journal cannot be locked, validated, or written.
    pub async fn append(&self, record: &UsageRecord) -> Result<()> {
        self.append_all(std::slice::from_ref(record)).await
    }

    /// Durably appends a group of completed requests in one locked write.
    ///
    /// # Errors
    /// Returns an error when the journal cannot be locked, validated, or written.
    pub async fn append_all(&self, records: &[UsageRecord]) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        let journal = self.clone();
        let records = records.to_vec();
        tokio::task::spawn_blocking(move || journal.append_blocking(&records))
            .await
            .map_err(|error| MimirError::Config(format!("Usage journal task failed: {error}")))?
    }

    /// Loads every complete request in append order.
    ///
    /// A serde-classified EOF in the unterminated final row is treated as an
    /// interrupted append. Every malformed complete row is an error.
    ///
    /// # Errors
    /// Returns an error when the journal cannot be locked, read, or parsed.
    pub async fn load(&self) -> Result<Vec<UsageRecord>> {
        let journal = self.clone();
        let cancellation = CancellationToken::new();
        let guard = cancellation.clone().drop_guard();
        let result = tokio::task::spawn_blocking(move || journal.load_blocking(&cancellation))
            .await
            .map_err(|error| MimirError::Config(format!("Usage journal task failed: {error}")));
        guard.disarm();
        result?
    }

    fn append_blocking(&self, records: &[UsageRecord]) -> Result<()> {
        let mut lines = Vec::new();
        for record in records {
            serde_json::to_writer(&mut lines, record)?;
            lines.push(b'\n');
        }

        let _lock = JournalLock::exclusive(&self.path)?;
        let existed = self.path.exists();
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&self.path)?;
        let (append_offset, needs_separator) = inspect_journal_tail(&mut file, &self.path)?;

        if append_offset < file.metadata()?.len() {
            recover_interrupted_tail(
                &mut file,
                &self.path,
                append_offset,
                publish_interrupted_archive,
            )?;
        }
        file.seek(SeekFrom::Start(append_offset))?;
        if needs_separator {
            file.write_all(b"\n")?;
        }
        file.write_all(&lines)?;
        file.flush()?;
        let fsync_started = std::time::Instant::now();
        file.sync_all()?;
        metrics::USAGE_JOURNAL_FSYNCS.increment();
        metrics::USAGE_JOURNAL_FSYNC_MICROS.add_duration(fsync_started.elapsed());
        metrics::USAGE_JOURNAL_APPENDED_BYTES.add(lines.len());
        if !existed
            && let Some(parent) = self
                .path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
        {
            crate::atomic_file::sync_parent(parent)?;
        }
        Ok(())
    }

    fn load_blocking(&self, cancellation: &CancellationToken) -> Result<Vec<UsageRecord>> {
        let mut records = Vec::new();
        self.scan_blocking(cancellation, |row| {
            records.push(row.into_record()?);
            Ok(())
        })?;
        Ok(records)
    }

    fn scan_blocking(
        &self,
        cancellation: &CancellationToken,
        visit: impl FnMut(projection::Row<'_>) -> Result<()>,
    ) -> Result<()> {
        let _lock = JournalLock::shared(
            &self.path,
            cancellation,
            #[cfg(test)]
            &self.query_lock_contended,
        )?;
        projection::scan(&self.path, cancellation, visit)
    }
}
fn inspect_journal_tail(file: &mut File, path: &Path) -> Result<(u64, bool)> {
    const CHUNK_SIZE: u64 = 8 * 1024;

    let len = file.metadata()?.len();
    if len == 0 {
        return Ok((0, false));
    }

    file.seek(SeekFrom::Start(len - 1))?;
    let mut last = [0_u8; 1];
    file.read_exact(&mut last)?;
    if last[0] == b'\n' {
        return Ok((len, false));
    }

    let mut cursor = len;
    let tail_start = loop {
        let start = cursor.saturating_sub(CHUNK_SIZE);
        let size = usize::try_from(cursor - start).unwrap_or(usize::MAX);
        let mut chunk = vec![0_u8; size];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut chunk)?;
        if let Some(index) = chunk.iter().rposition(|byte| *byte == b'\n') {
            break start + index as u64 + 1;
        }
        if start == 0 {
            break 0;
        }
        cursor = start;
    };

    file.seek(SeekFrom::Start(tail_start))?;
    let mut tail = Vec::new();
    file.read_to_end(&mut tail)?;
    match serde_json::from_slice::<UsageRecord>(&tail) {
        Ok(_) => Ok((len, true)),
        Err(error) if error.is_eof() => Ok((tail_start, false)),
        Err(error) => Err(MimirError::Config(format!(
            "Usage journal '{}' final row is invalid: {error}",
            path.display()
        ))),
    }
}

/// The publication callback must make the archive name durable before returning.
/// Keep truncation here so every publication/sync error leaves the source intact.
fn recover_interrupted_tail(
    file: &mut File,
    path: &Path,
    offset: u64,
    publish: impl FnOnce(tempfile::NamedTempFile, &Path) -> std::io::Result<()>,
) -> Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut archive_path = path.as_os_str().to_os_string();
    archive_path.push(format!(".interrupted-{}", uuid::Uuid::new_v4()));
    let archive_path = PathBuf::from(archive_path);
    let mut archive = tempfile::NamedTempFile::new_in(parent)?;
    file.seek(SeekFrom::Start(offset))?;
    let bytes = std::io::copy(file, &mut archive)?;
    archive.as_file().sync_all()?;
    publish(archive, &archive_path)?;
    file.set_len(offset)?;
    tracing::warn!(bytes, archive = %archive_path.display(),
        "Preserved interrupted usage append before recovery");
    Ok(())
}

#[cfg(unix)]
fn publish_interrupted_archive(
    archive: tempfile::NamedTempFile,
    destination: &Path,
) -> std::io::Result<()> {
    archive
        .persist_noclobber(destination)
        .map_err(|error| error.error)?;
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    crate::atomic_file::sync_parent(parent)
}

#[cfg(windows)]
fn publish_interrupted_archive(
    archive: tempfile::NamedTempFile,
    destination: &Path,
) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_NORMAL, MOVEFILE_WRITE_THROUGH, MoveFileExW, SetFileAttributesW,
    };

    // Close the already-synced file but retain cleanup of its temporary name on
    // error. tempfile's persist_noclobber uses MoveFileExW without WRITE_THROUGH.
    let source = archive.into_temp_path();
    let source_wide: Vec<_> = source.as_os_str().encode_wide().chain(Some(0)).collect();
    let destination_wide: Vec<_> = destination
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect();
    // SAFETY: paths are NUL-terminated UTF-16. No REPLACE_EXISTING flag: a name
    // collision must fail, never overwrite another recovery archive.
    let published = unsafe {
        SetFileAttributesW(source_wide.as_ptr(), FILE_ATTRIBUTE_NORMAL) != 0
            && MoveFileExW(
                source_wide.as_ptr(),
                destination_wide.as_ptr(),
                MOVEFILE_WRITE_THROUGH,
            ) != 0
    };
    if published {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(any(unix, windows)))]
fn publish_interrupted_archive(
    _archive: tempfile::NamedTempFile,
    _destination: &Path,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "Durable interrupted usage archive publication is unsupported on this platform",
    ))
}

/// Returns the global journal path below `~/.mimir/agent`.
#[must_use]
pub fn global_usage_journal_path() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".mimir")
        .join("agent")
        .join("usage.jsonl")
}

/// Read-only aggregate usage backend. Callers receive bounded summaries, never raw records.
#[derive(Debug, Clone)]
pub struct UsageService {
    journal: UsageJournal,
}

impl UsageService {
    /// Maximum number of daily buckets returned by any query.
    pub const MAX_DAILY_BUCKETS: usize = 365;

    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            journal: UsageJournal::new(path),
        }
    }

    /// Streams and aggregates completed requests off the async executor.
    ///
    /// Cancellation is cooperative, including while waiting for the journal lock.
    /// Owners must cancel and await this operation before reporting settled recovery.
    ///
    /// # Errors
    /// Returns cancellation, journal validation or I/O errors.
    pub async fn snapshot<Tz>(
        &self,
        root_session_id: &str,
        now: DateTime<Utc>,
        timezone: &Tz,
        cancellation: CancellationToken,
    ) -> Result<UsageSnapshot>
    where
        Tz: TimeZone + Clone + Send + 'static,
    {
        let journal = self.journal.clone();
        let root = root_session_id.to_owned();
        let timezone = timezone.clone();
        let guard = cancellation.clone().drop_guard();
        let result = tokio::task::spawn_blocking(move || {
            let mut aggregate = SnapshotAccumulator::new(&root, now, &timezone);
            journal.scan_blocking(&cancellation, |row| {
                aggregate.record(&row.fact());
                Ok(())
            })?;
            projection::check_cancelled(&cancellation)?;
            Ok(aggregate.finish())
        })
        .await
        .map_err(|error| MimirError::Config(format!("Usage snapshot task failed: {error}")));
        guard.disarm();
        result?
    }

    /// Queries an authorized root/global aggregate without retaining provider payloads.
    ///
    /// # Errors
    /// Returns cancellation, invalid bounds/offset/root, or journal I/O errors.
    pub async fn query(
        &self,
        query: &UsageQuery,
        cancellation: CancellationToken,
    ) -> Result<UsageQueryResult> {
        let journal = self.journal.clone();
        let mut aggregate = QueryAccumulator::new(query.clone())?;
        let guard = cancellation.clone().drop_guard();
        let result = tokio::task::spawn_blocking(move || {
            journal.scan_blocking(&cancellation, |row| {
                aggregate.record(&row.fact());
                Ok(())
            })?;
            projection::check_cancelled(&cancellation)?;
            Ok(aggregate.finish())
        })
        .await
        .map_err(|error| MimirError::Config(format!("Usage query task failed: {error}")));
        guard.disarm();
        result?
    }
}

struct JournalLock {
    file: File,
}

impl JournalLock {
    fn exclusive(path: &Path) -> Result<Self> {
        let file = Self::open(path)?;
        FileExt::lock_exclusive(&file)?;
        Ok(Self { file })
    }

    fn shared(
        path: &Path,
        cancellation: &CancellationToken,
        #[cfg(test)] contended: &tokio::sync::Notify,
    ) -> Result<Self> {
        projection::check_cancelled(cancellation)?;
        let file = Self::open(path)?;
        loop {
            projection::check_cancelled(cancellation)?;
            match FileExt::try_lock_shared(&file) {
                Ok(()) => return Ok(Self { file }),
                // Windows reports ERROR_LOCK_VIOLATION, not ErrorKind::WouldBlock.
                Err(error)
                    if error.raw_os_error() == fs2::lock_contended_error().raw_os_error() =>
                {
                    #[cfg(test)]
                    contended.notify_one();
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    fn open(path: &Path) -> Result<File> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }
        Ok(OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path(path))?)
    }
}

impl Drop for JournalLock {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.file);
    }
}

fn lock_path(path: &Path) -> PathBuf {
    let mut value = path.as_os_str().to_os_string();
    value.push(".lock");
    value.into()
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error adapter consumes the failed operation outcome and is used at owned error conversion boundaries"
)]
fn invalid_line(path: &Path, line_number: usize, error: serde_json::Error) -> MimirError {
    MimirError::Config(format!(
        "Usage journal '{}' line {line_number} is invalid: {error}",
        path.display()
    ))
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, sync::Arc};

    use chrono::{Datelike, FixedOffset, TimeZone};
    use serde_json::json;

    use super::*;

    #[test]
    fn goal_review_rows_written_as_verifier_still_read() {
        assert_eq!(
            serde_json::from_str::<UsageSource>("\"verifier\"").unwrap(),
            UsageSource::GoalReview
        );
        assert_eq!(
            serde_json::to_string(&UsageSource::GoalReview).unwrap(),
            "\"goal_review\""
        );
    }

    fn utc(value: &str) -> DateTime<Utc> {
        DateTime::parse_from_rfc3339(value)
            .expect("valid test timestamp")
            .with_timezone(&Utc)
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        id: &str,
        completed_at: &str,
        root_session_id: &str,
        session_id: &str,
        provider: &str,
        model: &str,
        source: UsageSource,
        usage: Usage,
    ) -> UsageRecord {
        UsageRecord {
            id: id.to_string(),
            completed_at: utc(completed_at),
            root_session_id: root_session_id.to_string(),
            session_id: session_id.to_string(),
            provider: provider.to_string(),
            model: model.to_string(),
            source,
            usage,
        }
    }

    #[tokio::test]
    async fn append_load_round_trips_and_recovers_only_truncated_final_row() {
        let temp = tempfile::tempdir().unwrap();
        let journal = UsageJournal::new(temp.path().join("usage.jsonl"));
        let first = record(
            "request-1",
            "2026-04-08T10:00:00Z",
            "root-1",
            "root-1",
            "chatgpt",
            "gpt-5.6-sol",
            UsageSource::Main,
            Usage {
                input_tokens: 10,
                output_tokens: 3,
                reasoning_tokens: 7,
                cache_read_tokens: 4,
                cache_write_tokens: 2,
                total_tokens: 20,
                provider_usage: json!({"input_tokens": 10, "vendor": "kept"}),
            },
        );
        journal.append(&first).await.unwrap();
        assert_eq!(journal.load().await.unwrap(), vec![first.clone()]);

        let serialized = std::fs::read_to_string(journal.path()).unwrap();
        assert!(serialized.contains("\"completedAt\":\"2026-04-08T10:00:00Z\""));
        assert!(serialized.contains("\"source\":\"main\""));
        assert!(serialized.contains("\"provider_usage\""));

        let mut file = OpenOptions::new()
            .append(true)
            .open(journal.path())
            .unwrap();
        file.write_all(b"{\"id\":\"interrupted").unwrap();
        file.flush().unwrap();
        assert_eq!(journal.load().await.unwrap(), vec![first.clone()]);

        let second = record(
            "request-2",
            "2026-04-08T10:01:00Z",
            "root-1",
            "agent-2",
            "chatgpt",
            "gpt-5.6-sol",
            UsageSource::GoalReview,
            Usage::default(),
        );
        journal.append(&second).await.unwrap();
        assert_eq!(journal.load().await.unwrap(), vec![first, second]);

        std::fs::write(
            journal.path(),
            format!(
                "{}\n{{not json}}\n",
                serde_json::to_string(&journal.load().await.unwrap()[0]).unwrap()
            ),
        )
        .unwrap();
        let error = journal
            .load()
            .await
            .expect_err("complete corrupt rows must be reported");
        assert!(error.to_string().contains("line 2"));
        assert!(error.to_string().contains("is invalid"));
    }

    #[tokio::test]
    async fn duplicate_ids_are_idempotent_and_conflicts_are_rejected() {
        let temp = tempfile::tempdir().unwrap();
        let journal = UsageJournal::new(temp.path().join("usage.jsonl"));
        let first = record(
            "request-1",
            "2026-04-08T10:00:00Z",
            "root-1",
            "root-1",
            "chatgpt",
            "gpt-5.6-sol",
            UsageSource::Main,
            Usage {
                input_tokens: 10,
                ..Usage::default()
            },
        );
        journal.append(&first).await.unwrap();
        journal.append(&first).await.unwrap();
        assert_eq!(journal.load().await.unwrap(), vec![first.clone()]);

        let mut conflicting = first;
        conflicting.usage.input_tokens = 11;
        journal.append(&conflicting).await.unwrap();
        let error = journal.load().await.expect_err("conflicting ids must fail");
        assert!(
            error
                .to_string()
                .contains("conflicts with an earlier record id")
        );
    }

    #[test]
    fn concurrent_appenders_preserve_every_record() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Arc::new(UsageJournal::new(temp.path().join("usage.jsonl")));
        std::thread::scope(|scope| {
            for worker in 0..8 {
                let journal = Arc::clone(&journal);
                scope.spawn(move || {
                    for request in 0..16 {
                        journal
                            .append_blocking(&[record(
                                &format!("{worker}-{request}"),
                                "2026-04-08T10:00:00Z",
                                &format!("root-{worker}"),
                                &format!("agent-{worker}"),
                                "chatgpt",
                                "gpt-5.6-sol",
                                UsageSource::Main,
                                Usage::default(),
                            )])
                            .unwrap();
                    }
                });
            }
        });

        let records = journal.load_blocking(&CancellationToken::new()).unwrap();
        assert_eq!(records.len(), 128);
        assert_eq!(
            records
                .iter()
                .map(|record| record.id.as_str())
                .collect::<HashSet<_>>()
                .len(),
            128
        );
    }

    #[test]
    fn aggregation_tracks_cache_reporting_coverage_per_model_and_period() {
        let records: Vec<_> = [
            ("known", serde_json::json!({"openai": {"cached_tokens": 0}})),
            ("unknown", serde_json::Value::Null),
        ]
        .into_iter()
        .map(|(model, metadata)| {
            record(
                model,
                "2026-04-08T10:00:00Z",
                "root",
                "root",
                "ollama",
                model,
                UsageSource::Main,
                Usage {
                    input_tokens: 100,
                    provider_usage: metadata,
                    ..Usage::default()
                },
            )
        })
        .collect();
        let snapshot = aggregate_usage(
            &records,
            utc("2026-04-08T12:00:00Z"),
            &FixedOffset::east_opt(0).unwrap(),
            "root",
        );
        for totals in [
            &snapshot.overview.overall,
            &snapshot.overview.session,
            &snapshot.overview.week,
            &snapshot.overview.month,
        ] {
            assert_eq!(totals.requests, 2);
            assert_eq!(totals.cache_read_reported_requests, 1);
            assert_eq!(totals.cache_reported_input_tokens, 100);
            assert_eq!(totals.cache_read_tokens, 0);
        }
        assert_eq!(
            snapshot.models[0]
                .periods
                .overall
                .cache_read_reported_requests,
            1
        );
        assert_eq!(
            snapshot.models[1]
                .periods
                .overall
                .cache_read_reported_requests,
            0
        );
    }

    #[test]
    fn aggregation_counts_token_categories_root_sessions_and_models() {
        let records = vec![
            record(
                "a",
                "2026-04-08T10:00:00Z",
                "root-1",
                "root-1",
                "anthropic",
                "claude-sonnet",
                UsageSource::Main,
                Usage {
                    input_tokens: 100,
                    output_tokens: 10,
                    reasoning_tokens: 3,
                    cache_read_tokens: 40,
                    cache_write_tokens: 5,
                    ..Usage::default()
                },
            ),
            record(
                "b",
                "2026-04-08T10:01:00Z",
                "root-1",
                "agent-1",
                "chatgpt",
                "gpt-5.6-sol",
                UsageSource::Classifier,
                Usage {
                    input_tokens: 20,
                    output_tokens: 2,
                    reasoning_tokens: 1,
                    cache_read_tokens: 4,
                    cache_write_tokens: 1,
                    ..Usage::default()
                },
            ),
            record(
                "c",
                "2026-04-08T10:02:00Z",
                "root-2",
                "root-2",
                "anthropic",
                "claude-sonnet",
                UsageSource::Retry,
                Usage {
                    input_tokens: 50,
                    output_tokens: 5,
                    reasoning_tokens: 2,
                    cache_read_tokens: 10,
                    cache_write_tokens: 2,
                    ..Usage::default()
                },
            ),
        ];
        let snapshot = aggregate_usage(
            &records,
            utc("2026-04-08T12:00:00Z"),
            &FixedOffset::east_opt(0).unwrap(),
            "root-1",
        );

        assert_eq!(
            snapshot.overview.overall,
            UsageTotals {
                input_tokens: 170,
                output_tokens: 17,
                reasoning_tokens: 6,
                cache_read_tokens: 54,
                cache_read_reported_requests: 3,
                cache_reported_input_tokens: 170,
                cache_write_tokens: 8,
                requests: 3,
                sessions: 2,

                active_days: 1,
                conversation: snapshot.overview.overall.conversation,
            }
        );
        assert_eq!(snapshot.overview.session.requests, 2);
        assert_eq!(snapshot.models.len(), 2);
        assert_eq!(snapshot.models[0].provider, "anthropic");
        assert_eq!(snapshot.models[0].model, "claude-sonnet");
        assert_eq!(snapshot.models[0].periods.overall.requests, 2);
        assert_eq!(snapshot.models[0].periods.overall.sessions, 2);
        assert_eq!(snapshot.models[1].provider, "chatgpt");
        assert_eq!(snapshot.models[1].periods.overall.requests, 1);
        assert_eq!(snapshot.models[1].periods.overall.sessions, 1);

        assert_eq!(snapshot.activity.len(), 365);
        assert_eq!(
            snapshot.activity.last().unwrap().date,
            NaiveDate::from_ymd_opt(2026, 4, 8).unwrap()
        );
        assert_eq!(snapshot.activity.last().unwrap().tokens, 193);
        assert_eq!(snapshot.activity.last().unwrap().requests, 3);
        assert_eq!(
            snapshot
                .activity
                .iter()
                .filter(|day| day.requests > 0)
                .count(),
            1
        );
    }

    #[test]
    fn conversation_cache_totals_exclude_auxiliary_requests() {
        let usage = |input_tokens, cache_read_tokens| Usage {
            input_tokens,
            cache_read_tokens,
            ..Usage::default()
        };
        let records = [
            (UsageSource::Main, usage(1_000, 990)),
            (UsageSource::Retry, usage(1_000, 980)),
            (UsageSource::Compaction, usage(2_000, 20)),
            (UsageSource::Classifier, usage(100, 0)),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, (source, usage))| {
            let id = index.to_string();
            record(
                &id,
                "2026-04-08T10:00:00Z",
                "r",
                "s",
                "p",
                "m",
                source,
                usage,
            )
        })
        .collect::<Vec<_>>();

        let totals = aggregate_usage(
            &records,
            utc("2026-04-08T12:00:00Z"),
            &FixedOffset::east_opt(0).unwrap(),
            "r",
        )
        .overview
        .overall;

        assert_eq!(totals.requests, 4);
        assert_eq!(
            totals.conversation,
            CacheTotals {
                requests: 2,
                cache_read_tokens: 1_970,
                cache_read_reported_requests: 2,
                cache_reported_input_tokens: 2_000,
            }
        );
        assert_eq!(
            totals.auxiliary(),
            CacheTotals {
                requests: 2,
                cache_read_tokens: 20,
                cache_read_reported_requests: 1,
                cache_reported_input_tokens: 2_000,
            }
        );
    }

    #[test]
    fn local_day_week_and_month_boundaries_are_exact() {
        let offset = FixedOffset::east_opt(5 * 60 * 60 + 30 * 60).unwrap();
        let records = [
            ("day", "2026-04-07T18:30:00Z"),
            ("before-day", "2026-04-07T18:29:59Z"),
            ("week", "2026-04-05T18:30:00Z"),
            ("before-week", "2026-04-05T18:29:59Z"),
            ("month", "2026-03-31T18:30:00Z"),
            ("before-month", "2026-03-31T18:29:59Z"),
            ("future", "2026-04-08T06:30:01Z"),
        ]
        .into_iter()
        .map(|(id, timestamp)| {
            record(
                id,
                timestamp,
                id,
                id,
                "chatgpt",
                "gpt-5.6-sol",
                UsageSource::Main,
                Usage {
                    input_tokens: 1,
                    ..Usage::default()
                },
            )
        })
        .collect::<Vec<_>>();

        // Wednesday 2026-04-08 12:00:00 at UTC+05:30.
        let snapshot = aggregate_usage(&records, utc("2026-04-08T06:30:00Z"), &offset, "day");
        assert_eq!(snapshot.overview.session.requests, 1);
        assert_eq!(snapshot.overview.week.requests, 3);
        assert_eq!(snapshot.overview.month.requests, 5);
        assert_eq!(snapshot.overview.overall.requests, 6);
        assert_eq!(snapshot.overview.session.input_tokens, 1);
        assert_eq!(snapshot.overview.week.input_tokens, 3);
        assert_eq!(snapshot.overview.month.input_tokens, 5);
        assert_eq!(snapshot.overview.overall.input_tokens, 6);

        assert_eq!(snapshot.overview.session.active_days, 1);
        assert_eq!(snapshot.overview.week.active_days, 3);
        assert_eq!(snapshot.overview.month.active_days, 5);
        assert_eq!(snapshot.overview.overall.active_days, 6);

        let monday = offset
            .with_ymd_and_hms(2026, 4, 6, 0, 0, 0)
            .single()
            .unwrap();
        assert_eq!(monday.weekday().num_days_from_monday(), 0);
    }

    #[tokio::test]
    async fn bounded_query_scopes_models_days_and_rejects_oversized_ranges() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("usage.jsonl");
        let journal = UsageJournal::new(&path);
        journal
            .append_all(&[
                record(
                    "root",
                    "2026-04-08T10:00:00Z",
                    "root-1",
                    "root-1",
                    "chatgpt",
                    "gpt-5.6-sol",
                    UsageSource::Main,
                    Usage {
                        input_tokens: 10,
                        output_tokens: 2,
                        ..Usage::default()
                    },
                ),
                record(
                    "child",
                    "2026-04-09T10:00:00Z",
                    "root-1",
                    "child-1",
                    "anthropic",
                    "claude-sonnet",
                    UsageSource::Classifier,
                    Usage {
                        input_tokens: 5,
                        reasoning_tokens: 3,
                        ..Usage::default()
                    },
                ),
                record(
                    "other",
                    "2026-04-09T12:00:00Z",
                    "root-2",
                    "root-2",
                    "chatgpt",
                    "gpt-5.6-sol",
                    UsageSource::Main,
                    Usage {
                        input_tokens: 99,
                        ..Usage::default()
                    },
                ),
            ])
            .await
            .unwrap();
        let service = UsageService::new(path);
        let query = UsageQuery {
            scope: UsageQueryScope::CurrentRoot,
            root_session_id: "root-1".to_string(),
            start_date: Some(NaiveDate::from_ymd_opt(2026, 4, 8).unwrap()),
            end_date: NaiveDate::from_ymd_opt(2026, 4, 10).unwrap(),
            as_of: utc("2026-04-10T23:59:59Z"),
            timezone_offset_minutes: 0,
        };
        let result = service
            .query(&query, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(result.totals.requests, 2);
        assert_eq!(result.totals.input_tokens, 15);
        assert_eq!(result.totals.sessions, 1);
        assert_eq!(result.models.len(), 2);
        assert_eq!(result.daily.len(), 3);
        assert_eq!(result.daily[2].requests, 0);

        let global = service
            .query(
                &UsageQuery {
                    scope: UsageQueryScope::Global,
                    ..query.clone()
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(global.totals.requests, 3);
        assert_eq!(global.totals.input_tokens, 114);

        let error = service
            .query(
                &UsageQuery {
                    start_date: Some(NaiveDate::from_ymd_opt(2025, 1, 1).unwrap()),
                    ..query
                },
                CancellationToken::new(),
            )
            .await
            .expect_err("ranges over the contract cap must be rejected");
        assert!(error.to_string().contains("1 to 365 days"));
    }
    #[tokio::test]
    async fn streaming_snapshot_matches_owned_facts_without_losing_diagnostics() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("usage.jsonl");
        let journal = UsageJournal::new(&path);
        let root = "root\nwith escaped identity";
        let records = [
            record(
                "a",
                "2026-04-08T10:00:00.000000001Z",
                root,
                "child",
                "provider",
                "model",
                UsageSource::Main,
                Usage {
                    input_tokens: 9,
                    output_tokens: 3,
                    provider_usage: json!({
                        "unrelated": "x".repeat(64 * 1024),
                        "last_provider_usage": {"gemini": {"cachedContentTokenCount": 0}}
                    }),
                    ..Usage::default()
                },
            ),
            record(
                "b",
                "2026-04-08T11:00:00Z",
                "other",
                "other",
                "provider",
                "model",
                UsageSource::Retry,
                Usage {
                    input_tokens: 7,
                    output_tokens: 2,
                    cache_read_tokens: 3,
                    ..Usage::default()
                },
            ),
            record(
                "future",
                "2026-04-08T12:00:00.000000001Z",
                root,
                root,
                "provider",
                "model",
                UsageSource::Main,
                Usage::default(),
            ),
        ];
        journal.append_all(&records).await.unwrap();
        journal.append(&records[0]).await.unwrap();
        OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"{\"id\":\"unfinished")
            .unwrap();
        assert_eq!(journal.load().await.unwrap(), records);
        let now = utc("2026-04-08T12:00:00Z");
        let offset = FixedOffset::east_opt(5 * 3600 + 1800).unwrap();
        let snapshot = UsageService::new(path)
            .snapshot(root, now, &offset, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(snapshot, aggregate_usage(&records, now, &offset, root));
        assert_eq!(snapshot.overview.overall.requests, 2);
        assert_eq!(snapshot.overview.overall.cache_read_reported_requests, 2);
        assert_eq!(snapshot.overview.session.requests, 1);
    }

    #[tokio::test]
    async fn scoped_query_validates_conflicting_metadata_and_malformed_excluded_rows() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("usage.jsonl");
        let journal = UsageJournal::new(&path);
        let mut fact = record(
            "duplicate",
            "2026-04-08T10:00:00Z",
            "excluded",
            "child",
            "provider",
            "model",
            UsageSource::Main,
            Usage {
                provider_usage: json!({"diagnostic": 1}),
                ..Usage::default()
            },
        );
        journal.append(&fact).await.unwrap();
        fact.usage.provider_usage = json!({"diagnostic": 2});
        journal.append(&fact).await.unwrap();
        let query = UsageQuery {
            scope: UsageQueryScope::CurrentRoot,
            root_session_id: "included".into(),
            start_date: None,
            end_date: utc("2026-04-08T12:00:00Z").date_naive(),
            as_of: utc("2026-04-08T12:00:00Z"),
            timezone_offset_minutes: 0,
        };
        let service = UsageService::new(&path);
        let error = service
            .query(&query, CancellationToken::new())
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("conflicts with an earlier record id")
        );
        let malformed = b"{not json}\n";
        std::fs::write(&path, malformed).unwrap();
        assert!(
            service
                .query(&query, CancellationToken::new())
                .await
                .unwrap_err()
                .to_string()
                .contains("line 1")
        );
        assert_eq!(std::fs::read(path).unwrap(), malformed);
    }

    #[tokio::test]
    async fn shared_query_waits_for_writer_release_or_cancellation() {
        for cancel in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("usage.jsonl");
            let mut writer = Some(JournalLock::exclusive(&path).unwrap());
            let service = UsageService::new(&path);
            let contended = service.journal.query_lock_contended.clone();
            let cancellation = CancellationToken::new();
            let token = cancellation.clone();
            let task =
                tokio::spawn(
                    async move { service.snapshot("root", Utc::now(), &Utc, token).await },
                );
            tokio::time::timeout(std::time::Duration::from_secs(2), contended.notified())
                .await
                .expect("query must encounter the held writer lock");
            assert!(!task.is_finished(), "contention is not an I/O failure");
            if cancel {
                cancellation.cancel();
            } else {
                drop(writer.take());
            }
            let result = tokio::time::timeout(std::time::Duration::from_secs(2), task)
                .await
                .expect("query must settle after unlock or cancellation")
                .unwrap();
            if cancel {
                assert!(matches!(result, Err(MimirError::Cancelled)));
                assert!(
                    writer.is_some(),
                    "cancellation must not await writer release"
                );
            } else {
                assert_eq!(result.unwrap().overview.overall.requests, 0);
            }
            drop(writer);
            JournalLock::exclusive(&path).unwrap();
        }
    }

    #[test]
    fn streaming_cancellation_between_rows_releases_its_read_lock() {
        let temp = tempfile::tempdir().unwrap();
        let journal = UsageJournal::new(temp.path().join("usage.jsonl"));
        journal
            .append_blocking(&[
                record(
                    "a",
                    "2026-04-08T10:00:00Z",
                    "root",
                    "root",
                    "provider",
                    "model",
                    UsageSource::Main,
                    Usage::default(),
                ),
                record(
                    "b",
                    "2026-04-08T10:00:00Z",
                    "root",
                    "root",
                    "provider",
                    "model",
                    UsageSource::Main,
                    Usage::default(),
                ),
            ])
            .unwrap();
        let cancellation = CancellationToken::new();
        let mut visited = 0;
        let result = journal.scan_blocking(&cancellation, |_| {
            visited += 1;
            cancellation.cancel();
            Ok(())
        });
        assert!(matches!(result, Err(MimirError::Cancelled)));
        assert_eq!(visited, 1);
        let lock = JournalLock::open(journal.path()).unwrap();
        FileExt::try_lock_exclusive(&lock).unwrap();
        FileExt::unlock(&lock).unwrap();
    }

    #[test]
    fn archive_publication_never_clobbers_an_existing_name() {
        let temp = tempfile::tempdir().unwrap();
        let destination = temp.path().join("archive");
        std::fs::write(&destination, b"earlier recovery").unwrap();
        let mut archive = tempfile::NamedTempFile::new_in(temp.path()).unwrap();
        archive.write_all(b"new interrupted tail").unwrap();
        archive.as_file().sync_all().unwrap();
        assert!(publish_interrupted_archive(archive, &destination).is_err());
        assert_eq!(std::fs::read(destination).unwrap(), b"earlier recovery");
    }

    #[test]
    fn archive_publication_and_sync_errors_preserve_source_before_retry() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("usage.jsonl");
        let prefix = b"complete prefix\n";
        let tail = b"{\"id\":\"interrupted";
        let original = [prefix.as_slice(), tail.as_slice()].concat();
        for fail_after_publication in [false, true] {
            std::fs::write(&path, &original).unwrap();
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            let mut published = None;
            let error = recover_interrupted_tail(
                &mut file,
                &path,
                prefix.len() as u64,
                |archive, destination| {
                    assert_eq!(std::fs::read(&path).unwrap(), original);
                    assert_eq!(std::fs::read(archive.path()).unwrap(), tail);
                    if fail_after_publication {
                        archive
                            .persist_noclobber(destination)
                            .map_err(|error| error.error)?;
                        published = Some(destination.to_path_buf());
                        return Err(std::io::Error::other(
                            "injected archive directory sync failure",
                        ));
                    }
                    std::fs::write(destination, b"earlier recovery")?;
                    let result = publish_interrupted_archive(archive, destination);
                    assert_eq!(std::fs::read(destination).unwrap(), b"earlier recovery");
                    result
                },
            )
            .unwrap_err();
            if fail_after_publication {
                assert!(
                    error
                        .to_string()
                        .contains("injected archive directory sync failure")
                );
            }
            assert_eq!(std::fs::read(&path).unwrap(), original);
            if let Some(published) = published {
                assert_eq!(std::fs::read(published).unwrap(), tail);
            }
            recover_interrupted_tail(
                &mut file,
                &path,
                prefix.len() as u64,
                publish_interrupted_archive,
            )
            .unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), prefix);
        }
    }

    #[tokio::test]
    async fn interrupted_tail_is_archived_before_append_recovery() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("usage.jsonl");
        let tail = b"{\"id\":\"interrupted";
        std::fs::write(&path, tail).unwrap();
        let journal = UsageJournal::new(&path);
        let fact = record(
            "kept",
            "2026-04-08T10:00:00Z",
            "root",
            "root",
            "provider",
            "model",
            UsageSource::Main,
            Usage::default(),
        );
        journal.append(&fact).await.unwrap();
        let archives: Vec<_> = std::fs::read_dir(temp.path())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("usage.jsonl.interrupted-")
            })
            .collect();
        assert_eq!(archives.len(), 1);
        assert_eq!(std::fs::read(&archives[0]).unwrap(), tail);
        assert_eq!(journal.load().await.unwrap(), [fact]);
        std::fs::write(&path, b"{not json}").unwrap();
        assert!(
            journal
                .append(&record(
                    "next",
                    "2026-04-08T10:00:00Z",
                    "root",
                    "root",
                    "provider",
                    "model",
                    UsageSource::Main,
                    Usage::default()
                ))
                .await
                .is_err()
        );
        assert_eq!(std::fs::read(path).unwrap(), b"{not json}");
    }

    #[tokio::test]
    async fn streaming_rows_preserve_semantic_duplicates_crlf_and_valid_unterminated_tail() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("usage.jsonl");
        let fact = record(
            "kept",
            "2026-04-08T10:00:00Z",
            "root",
            "child",
            "provider",
            "model",
            UsageSource::Main,
            Usage {
                input_tokens: u64::MAX,
                output_tokens: 3,
                provider_usage: json!({"openai": {"cached_tokens": 0}, "diagnostic": [1, 2, 3]}),
                ..Usage::default()
            },
        );
        let typed = serde_json::to_string(&fact).unwrap();
        let value = serde_json::to_value(&fact).unwrap();
        let fields = value
            .as_object()
            .unwrap()
            .iter()
            .rev()
            .map(|(key, value)| format!("{}:{value}", serde_json::to_string(key).unwrap()))
            .collect::<Vec<_>>()
            .join(",");
        let reordered = format!("{{{fields}}}");
        assert_ne!(typed, reordered);
        let bytes = format!("{typed}\r\n{reordered}");
        std::fs::write(&path, &bytes).unwrap();
        let journal = UsageJournal::new(&path);
        assert_eq!(journal.load().await.unwrap(), std::slice::from_ref(&fact));
        let snapshot = UsageService::new(&path)
            .snapshot(
                "root",
                utc("2026-04-08T12:00:00Z"),
                &Utc,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(snapshot.overview.overall.requests, 1);
        assert_eq!(snapshot.overview.overall.input_tokens, u64::MAX);
        assert_eq!(snapshot.overview.overall.cache_read_reported_requests, 1);
        assert_eq!(snapshot.activity.last().unwrap().tokens, u64::MAX);
        assert_eq!(std::fs::read(&path).unwrap(), bytes.as_bytes());

        let mut second = fact.clone();
        second.id = "second".into();
        journal.append(&second).await.unwrap();
        assert_eq!(journal.load().await.unwrap(), [fact, second]);
    }

    fn provider_row(metadata: &str, cache_read_tokens: u64) -> String {
        format!(
            r#"{{"id":"row","completedAt":"2026-04-08T10:00:00Z",
                "rootSessionId":"excluded","sessionId":"child","provider":"provider",
                "model":"model","source":"main","usage":{{"input_tokens":1,
                "output_tokens":0,"cache_read_tokens":{cache_read_tokens},"provider_usage":{metadata}}}}}"#,
        ).replace('\n', "")
    }

    fn excluded_root_query() -> UsageQuery {
        UsageQuery {
            scope: UsageQueryScope::CurrentRoot,
            root_session_id: "included".into(),
            start_date: None,
            end_date: utc("2026-04-08T12:00:00Z").date_naive(),
            as_of: utc("2026-04-08T12:00:00Z"),
            timezone_offset_minutes: 0,
        }
    }

    #[tokio::test]
    async fn provider_metadata_rejects_invalid_scalars_before_filtering_or_deduplication() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("usage.jsonl");
        let journal = UsageJournal::new(&path);
        let service = UsageService::new(&path);
        let query = excluded_root_query();
        for metadata in [
            r#"{"diagnostic":"\ud800"}"#,
            r#"{"diagnostic":"\udc00"}"#,
            r#"{"\ud800":0}"#,
            r#"{"diagnostic":1e999}"#,
            r#"{"diagnostic":-1e999}"#,
            r#"{"diagnostic":[{"nested":"\ud800"}]}"#,
            r#"{"diagnostic":1e999,"diagnostic":0}"#,
            r#"{"diagnostic":0,"diagnostic":1e999}"#,
            r#"{"diagnostic":"\ud800","diagnostic":"valid"}"#,
            r#"{"openai":{"cached_tokens":0},"diagnostic":1e999}"#,
        ] {
            for cache_read_tokens in [0, 1] {
                let invalid = provider_row(metadata, cache_read_tokens);
                let owned_error = serde_json::from_str::<UsageRecord>(&invalid).unwrap_err();
                assert!(!owned_error.is_eof(), "{metadata}");
                let valid = provider_row("null", cache_read_tokens);
                for (rows, line) in [
                    (invalid.clone(), 1),
                    (format!("{valid}\n{invalid}"), 2),
                    (format!("{invalid}\n{valid}"), 1),
                    (format!("{invalid}\n{invalid}"), 1),
                ] {
                    for ending in ["", "\n"] {
                        let bytes = format!("{rows}{ending}");
                        std::fs::write(&path, &bytes).unwrap();
                        let errors = [
                            journal.load().await.unwrap_err(),
                            service
                                .snapshot("included", query.as_of, &Utc, CancellationToken::new())
                                .await
                                .unwrap_err(),
                            service
                                .query(&query, CancellationToken::new())
                                .await
                                .unwrap_err(),
                        ];
                        for error in errors {
                            assert!(
                                error
                                    .to_string()
                                    .contains(&format!("line {line} is invalid")),
                                "{metadata}: {error}"
                            );
                        }
                        assert_eq!(std::fs::read(&path).unwrap(), bytes.as_bytes());
                    }
                }
                // Invalid metadata must not be hidden by a later EOF in a torn row.
                let incomplete = &invalid[..invalid.len() - 1];
                assert!(
                    !serde_json::from_str::<UsageRecord>(incomplete)
                        .unwrap_err()
                        .is_eof()
                );
                std::fs::write(&path, incomplete).unwrap();
                assert!(journal.load().await.is_err());
                assert!(
                    service
                        .snapshot("included", query.as_of, &Utc, CancellationToken::new())
                        .await
                        .is_err()
                );
                assert!(
                    service
                        .query(&query, CancellationToken::new())
                        .await
                        .is_err()
                );
                assert_eq!(std::fs::read(&path).unwrap(), incomplete.as_bytes());
            }
        }
    }

    #[tokio::test]
    async fn provider_metadata_preserves_valid_scalars_and_ignored_usage_extensions() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("usage.jsonl");
        let journal = UsageJournal::new(&path);
        let service = UsageService::new(&path);
        let query = excluded_root_query();
        for metadata in [
            "null",
            "true",
            "[]",
            "18446744073709551616",
            "-1e308",
            "0e999",
            r#"{"diagnostic":"\ud83d\ude00","\ud83d\ude00":"key"}"#,
            r#"{"openai":{"cached_tokens":0},"openai":null}"#,
            r#"{"openai":null,"openai":{"cached_tokens":0},"diagnostic":[false,1.5,-7,"text"]}"#,
        ] {
            let row = provider_row(metadata, 0).replace(
                "\"provider_usage\":",
                r#""future_usage_field":{"diagnostic":"\ud800","number":1e999},"provider_usage":"#,
            );
            let owned: UsageRecord = serde_json::from_str(&row).unwrap();
            let bytes = format!("{row}\n{row}\n");
            std::fs::write(&path, &bytes).unwrap();
            assert_eq!(journal.load().await.unwrap(), std::slice::from_ref(&owned));
            let snapshot = service
                .snapshot("included", query.as_of, &Utc, CancellationToken::new())
                .await
                .unwrap();
            assert_eq!(
                snapshot,
                aggregate_usage(&[owned], query.as_of, &Utc, "included")
            );
            assert_eq!(
                service
                    .query(&query, CancellationToken::new())
                    .await
                    .unwrap()
                    .totals
                    .requests,
                0
            );
            assert_eq!(std::fs::read(&path).unwrap(), bytes.as_bytes());
        }
    }

    #[tokio::test]
    async fn provider_metadata_nesting_limit_matches_owned_records() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("usage.jsonl");
        let journal = UsageJournal::new(&path);
        let service = UsageService::new(&path);
        let query = excluded_root_query();
        for depth in 123..=129 {
            let metadata = format!("{}null{}", "[".repeat(depth), "]".repeat(depth));
            let bytes = format!("{}\n", provider_row(&metadata, 0));
            let accepted = serde_json::from_str::<UsageRecord>(&bytes).is_ok();
            std::fs::write(&path, &bytes).unwrap();
            assert_eq!(journal.load().await.is_ok(), accepted, "depth {depth}");
            assert_eq!(
                service
                    .snapshot("included", query.as_of, &Utc, CancellationToken::new())
                    .await
                    .is_ok(),
                accepted,
                "depth {depth}"
            );
            assert_eq!(
                service
                    .query(&query, CancellationToken::new())
                    .await
                    .is_ok(),
                accepted,
                "depth {depth}"
            );
            assert_eq!(std::fs::read(&path).unwrap(), bytes.as_bytes());
        }
    }

    #[tokio::test]
    async fn streaming_rows_reject_complete_schema_errors_without_rewriting_them() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("usage.jsonl");
        let fact = record(
            "kept",
            "2026-04-08T10:00:00Z",
            "root",
            "child",
            "provider",
            "model",
            UsageSource::Main,
            Usage::default(),
        );
        let mut unknown = serde_json::to_value(&fact).unwrap();
        unknown["unknownFact"] = true.into();
        let mut missing = serde_json::to_value(&fact).unwrap();
        missing["usage"]
            .as_object_mut()
            .unwrap()
            .remove("input_tokens");
        let mut invalid_source = serde_json::to_value(&fact).unwrap();
        invalid_source["source"] = "unrecognized".into();
        for bytes in [
            "\n".to_string(),
            "{\"id\":\"interrupted\n".into(),
            format!("{unknown}\n"),
            format!("{missing}\n"),
            format!("{invalid_source}\n"),
        ] {
            std::fs::write(&path, &bytes).unwrap();
            let error = UsageService::new(&path)
                .snapshot("root", Utc::now(), &Utc, CancellationToken::new())
                .await
                .unwrap_err();
            assert!(error.to_string().contains("line 1"));
            assert_eq!(std::fs::read(&path).unwrap(), bytes.as_bytes());
        }
    }
}
