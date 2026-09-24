//! Durable global model-request usage journal and pure statistics aggregation.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use chrono::{DateTime, Datelike, Duration, FixedOffset, NaiveDate, TimeZone, Utc};
use fs2::FileExt;
use mimir_types::{MimirError, Result, Usage, metrics};
use serde::{Deserialize, Serialize};

/// The global append-only usage journal.
#[derive(Debug, Clone)]
pub struct UsageJournal {
    path: PathBuf,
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
    Verifier,
    Compaction,
    BranchSummary,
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
        Self { path: path.into() }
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
        tokio::task::spawn_blocking(move || journal.load_blocking())
            .await
            .map_err(|error| MimirError::Config(format!("Usage journal task failed: {error}")))?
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

        file.set_len(append_offset)?;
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

    fn load_blocking(&self) -> Result<Vec<UsageRecord>> {
        let _lock = JournalLock::shared(&self.path)?;
        let mut file = match File::open(&self.path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        parse_journal(&self.path, &bytes)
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

    /// Loads and aggregates completed requests for one invoking root session.
    ///
    /// # Errors
    /// Returns journal validation or I/O errors.
    pub async fn snapshot<Tz>(
        &self,
        root_session_id: &str,
        now: DateTime<Utc>,
        timezone: &Tz,
    ) -> Result<UsageSnapshot>
    where
        Tz: TimeZone,
    {
        let records = self.journal.load().await?;
        Ok(aggregate_usage(
            records.as_slice(),
            now,
            timezone,
            root_session_id,
        ))
    }

    /// Queries an authorized root or global aggregate over an optional bounded daily range.
    ///
    /// # Errors
    /// Returns an error for invalid bounds, offsets, root identity, or journal I/O.
    pub async fn query(&self, query: &UsageQuery) -> Result<UsageQueryResult> {
        let timezone = FixedOffset::east_opt(i32::from(query.timezone_offset_minutes) * 60)
            .ok_or_else(|| MimirError::Config("Usage timezone offset is invalid".to_string()))?;
        if query.scope == UsageQueryScope::CurrentRoot && query.root_session_id.trim().is_empty() {
            return Err(MimirError::Config(
                "Current-root usage requires an invoking root session".to_string(),
            ));
        }
        let as_of_date = query.as_of.with_timezone(&timezone).date_naive();
        if query.end_date > as_of_date {
            return Err(MimirError::Config(
                "Usage query cannot include dates after as-of".to_string(),
            ));
        }
        let max_daily_buckets = i64::try_from(Self::MAX_DAILY_BUCKETS).unwrap_or(i64::MAX);
        let daily_len = if let Some(start) = query.start_date {
            let days = query.end_date.signed_duration_since(start).num_days() + 1;
            if !(1..=max_daily_buckets).contains(&days) {
                return Err(MimirError::Config(format!(
                    "Usage date range must contain 1 to {} days",
                    Self::MAX_DAILY_BUCKETS
                )));
            }
            usize::try_from(days).unwrap_or(Self::MAX_DAILY_BUCKETS)
        } else {
            0
        };

        let records = self.journal.load().await?;
        let mut seen = HashSet::new();
        let mut totals = TotalsAccumulator::default();
        let mut models = BTreeMap::<(String, String), TotalsAccumulator>::new();
        let mut daily = BTreeMap::<NaiveDate, DailyUsage>::new();
        for record in records
            .iter()
            .filter(|record| record.completed_at <= query.as_of)
        {
            if !seen.insert(record.id.as_str())
                || query.scope == UsageQueryScope::CurrentRoot
                    && record.root_session_id != query.root_session_id
            {
                continue;
            }
            let date = record.completed_at.with_timezone(&timezone).date_naive();
            if date > query.end_date || query.start_date.is_some_and(|start| date < start) {
                continue;
            }
            totals.record(record, date);
            models
                .entry((record.provider.clone(), record.model.clone()))
                .or_default()
                .record(record, date);
            if query.start_date.is_some() {
                record_activity(&mut daily, record, date);
            }
        }
        let daily = query.start_date.map_or_else(Vec::new, |start| {
            (0..daily_len)
                .map(|offset| {
                    let date = start + Duration::days(i64::try_from(offset).unwrap_or(i64::MAX));
                    daily.remove(&date).unwrap_or(DailyUsage {
                        date,
                        ..DailyUsage::default()
                    })
                })
                .collect()
        });
        Ok(UsageQueryResult {
            totals: totals.finish(),
            models: models
                .into_iter()
                .map(|((provider, model), totals)| UsageQueryModel {
                    provider,
                    model,
                    totals: totals.finish(),
                })
                .collect(),
            daily,
        })
    }
}

/// Produces deterministic overview and model snapshots as of `now`.
///
/// Calendar membership is evaluated in `timezone`; weeks start on Monday.
/// `root_session_id` binds Session totals and activity to the invoking root,
/// including completed child requests attributed to that root.
#[must_use]
pub fn aggregate_usage<Tz>(
    records: &[UsageRecord],
    now: DateTime<Utc>,
    timezone: &Tz,
    root_session_id: &str,
) -> UsageSnapshot
where
    Tz: TimeZone,
{
    let local_now = now.with_timezone(timezone);
    let now_date = local_now.date_naive();
    let now_week = now_date.iso_week();

    let activity_start = now_date - Duration::days(364);
    let mut overview = PeriodAccumulator::default();
    let mut models = BTreeMap::<(String, String), PeriodAccumulator>::new();

    let mut activity = BTreeMap::<NaiveDate, DailyUsage>::new();

    let mut session_activity = BTreeMap::<NaiveDate, DailyUsage>::new();

    let mut seen_ids = HashSet::new();
    for record in records.iter().filter(|record| record.completed_at <= now) {
        if !seen_ids.insert(record.id.as_str()) {
            continue;
        }
        let local_completed = record.completed_at.with_timezone(timezone);
        let completed_date = local_completed.date_naive();
        let periods = PeriodMembership {
            session: record.root_session_id == root_session_id,
            week: completed_date.iso_week() == now_week,
            month: completed_date.year() == now_date.year()
                && completed_date.month() == now_date.month(),
        };
        overview.record(record, periods, completed_date);
        models
            .entry((record.provider.clone(), record.model.clone()))
            .or_default()
            .record(record, periods, completed_date);
        if completed_date >= activity_start {
            record_activity(&mut activity, record, completed_date);
            if record.root_session_id == root_session_id {
                record_activity(&mut session_activity, record, completed_date);
            }
        }
    }

    UsageSnapshot {
        overview: overview.finish(),
        models: models
            .into_iter()
            .map(|((provider, model), periods)| ModelUsage {
                provider,
                model,
                periods: periods.finish(),
            })
            .collect(),

        activity: activity_series(&mut activity, activity_start),
        session_activity: activity_series(&mut session_activity, activity_start),
    }
}

fn record_activity(
    activity: &mut BTreeMap<NaiveDate, DailyUsage>,
    record: &UsageRecord,
    completed_date: NaiveDate,
) {
    let day = activity
        .entry(completed_date)
        .or_insert_with(|| DailyUsage {
            date: completed_date,
            ..DailyUsage::default()
        });
    day.tokens = day
        .tokens
        .saturating_add(record.usage.input_tokens)
        .saturating_add(record.usage.output_tokens)
        .saturating_add(record.usage.reasoning_tokens);
    day.requests = day.requests.saturating_add(1);
}

fn activity_series(
    activity: &mut BTreeMap<NaiveDate, DailyUsage>,
    start: NaiveDate,
) -> Vec<DailyUsage> {
    let count = i64::try_from(UsageService::MAX_DAILY_BUCKETS).unwrap_or(i64::MAX);
    (0_i64..count)
        .map(|offset| {
            let date = start + Duration::days(offset);
            activity.remove(&date).unwrap_or(DailyUsage {
                date,
                ..DailyUsage::default()
            })
        })
        .collect()
}

struct JournalLock {
    file: File,
}

impl JournalLock {
    fn exclusive(path: &Path) -> Result<Self> {
        Self::acquire(path, true)
    }

    fn shared(path: &Path) -> Result<Self> {
        Self::acquire(path, false)
    }

    fn acquire(path: &Path, exclusive: bool) -> Result<Self> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path(path))?;
        if exclusive {
            FileExt::lock_exclusive(&file)?;
        } else {
            FileExt::lock_shared(&file)?;
        }
        Ok(Self { file })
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

fn parse_journal(path: &Path, bytes: &[u8]) -> Result<Vec<UsageRecord>> {
    let mut records = Vec::new();
    let mut record_indexes = HashMap::new();
    let mut line_start = 0;
    let mut line_number = 1;

    for (index, byte) in bytes.iter().enumerate() {
        if *byte != b'\n' {
            continue;
        }
        let record = parse_complete_line(path, line_number, &bytes[line_start..index])?;
        push_unique_record(path, line_number, record, &mut records, &mut record_indexes)?;
        line_start = index + 1;
        line_number += 1;
    }

    if line_start == bytes.len() {
        return Ok(records);
    }

    match serde_json::from_slice::<UsageRecord>(&bytes[line_start..]) {
        Ok(record) => {
            push_unique_record(path, line_number, record, &mut records, &mut record_indexes)?;
            Ok(records)
        }
        Err(error) if error.is_eof() => Ok(records),
        Err(error) => Err(invalid_line(path, line_number, error)),
    }
}

fn push_unique_record(
    path: &Path,
    line_number: usize,
    record: UsageRecord,
    records: &mut Vec<UsageRecord>,
    record_indexes: &mut HashMap<String, usize>,
) -> Result<()> {
    if let Some(index) = record_indexes.get(&record.id).copied() {
        if records[index] == record {
            return Ok(());
        }
        return Err(MimirError::Config(format!(
            "Usage journal '{}' line {line_number} conflicts with an earlier record id '{}'",
            path.display(),
            record.id
        )));
    }
    record_indexes.insert(record.id.clone(), records.len());
    records.push(record);
    Ok(())
}

fn parse_complete_line(path: &Path, line_number: usize, line: &[u8]) -> Result<UsageRecord> {
    serde_json::from_slice(line).map_err(|error| invalid_line(path, line_number, error))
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

#[derive(Debug, Clone, Copy)]
struct PeriodMembership {
    session: bool,
    week: bool,
    month: bool,
}

#[derive(Default)]
struct PeriodAccumulator {
    overall: TotalsAccumulator,
    session: TotalsAccumulator,
    week: TotalsAccumulator,
    month: TotalsAccumulator,
}

impl PeriodAccumulator {
    fn record(
        &mut self,
        record: &UsageRecord,
        periods: PeriodMembership,
        completed_date: NaiveDate,
    ) {
        self.overall.record(record, completed_date);
        if periods.session {
            self.session.record(record, completed_date);
        }
        if periods.week {
            self.week.record(record, completed_date);
        }
        if periods.month {
            self.month.record(record, completed_date);
        }
    }

    fn finish(self) -> UsagePeriods {
        UsagePeriods {
            overall: self.overall.finish(),
            session: self.session.finish(),
            week: self.week.finish(),
            month: self.month.finish(),
        }
    }
}

#[derive(Default)]
struct TotalsAccumulator {
    totals: UsageTotals,
    root_sessions: HashSet<String>,

    active_dates: HashSet<NaiveDate>,
}

impl TotalsAccumulator {
    fn record(&mut self, record: &UsageRecord, completed_date: NaiveDate) {
        let usage = &record.usage;
        self.totals.input_tokens = self.totals.input_tokens.saturating_add(usage.input_tokens);
        self.totals.output_tokens = self
            .totals
            .output_tokens
            .saturating_add(usage.output_tokens);
        self.totals.reasoning_tokens = self
            .totals
            .reasoning_tokens
            .saturating_add(usage.reasoning_tokens);
        self.totals.cache_read_tokens = self
            .totals
            .cache_read_tokens
            .saturating_add(usage.cache_read_tokens);
        self.totals.cache_write_tokens = self
            .totals
            .cache_write_tokens
            .saturating_add(usage.cache_write_tokens);
        self.totals.cache_read_reported_requests = self
            .totals
            .cache_read_reported_requests
            .saturating_add(u64::from(usage.cache_read_reported()));
        if usage.cache_read_reported() {
            self.totals.cache_reported_input_tokens = self
                .totals
                .cache_reported_input_tokens
                .saturating_add(usage.input_tokens);
        }
        self.totals.requests = self.totals.requests.saturating_add(1);
        self.root_sessions.insert(record.root_session_id.clone());

        self.active_dates.insert(completed_date);
    }

    fn finish(mut self) -> UsageTotals {
        self.totals.sessions = self.root_sessions.len() as u64;

        self.totals.active_days = self.active_dates.len() as u64;
        self.totals
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use chrono::{FixedOffset, TimeZone};
    use serde_json::json;

    use super::*;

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
            UsageSource::Verifier,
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

        let records = journal.load_blocking().unwrap();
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
        let result = service.query(&query).await.unwrap();
        assert_eq!(result.totals.requests, 2);
        assert_eq!(result.totals.input_tokens, 15);
        assert_eq!(result.totals.sessions, 1);
        assert_eq!(result.models.len(), 2);
        assert_eq!(result.daily.len(), 3);
        assert_eq!(result.daily[2].requests, 0);

        let global = service
            .query(&UsageQuery {
                scope: UsageQueryScope::Global,
                ..query.clone()
            })
            .await
            .unwrap();
        assert_eq!(global.totals.requests, 3);
        assert_eq!(global.totals.input_tokens, 114);

        let error = service
            .query(&UsageQuery {
                start_date: Some(NaiveDate::from_ymd_opt(2025, 1, 1).unwrap()),
                ..query
            })
            .await
            .expect_err("ranges over the contract cap must be rejected");
        assert!(error.to_string().contains("1 to 365 days"));
    }
}
