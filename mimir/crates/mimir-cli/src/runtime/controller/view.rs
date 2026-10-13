//! The public session view: one bounded, ordered suffix of host-confirmed
//! activity anchored to saved journal cuts. Records are stored natively and
//! converted only for a reader.
//!
//! A start's state, root cut, children and cursor are captured together when
//! the start is delivered, never while the active branch moves; a branch reset
//! carries the state captured when the branch changed. Children are immutable
//! versions, and the children as of a retained position are recovered from the
//! records after it, so a reader never sees a child's attempt or cut move
//! backward.
use std::{
    collections::{BTreeSet, HashMap, HashSet, VecDeque},
    sync::{Arc, Weak},
};

use async_trait::async_trait;
use mimir_agent::{
    SessionObservation,
    events::{RunEvent, SessionEvent, ToolEvent, TurnEvent},
};
use mimir_memory::SessionLeafTarget;
use mimir_plugin::session_control::{self as api, SessionError, SessionView};

use super::SessionController;
use crate::subagents::runs::ChildView;

const MAX_RECORDS: usize = 4096;
/// Retention target, including records, reset states and shared child versions.
/// Current child anchors and headers cannot be evicted, so a sufficiently large
/// child inventory can exceed this target after every record is evicted.
const MAX_BYTES: usize = 8 * 1024 * 1024;
/// Budget for current child details. Beyond it the view retains headers;
/// the canonical child keeps the full details.
const MAX_CHILD_BYTES: usize = MAX_BYTES / 2;
const RECORD_BYTES: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Journal {
    Root,
    Child(String),
}

/// A saved cut of one journal and the tool invocations still running at it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Checkpoint {
    pub(crate) journal: Journal,
    pub(crate) leaf: Option<String>,
    pub(crate) live: Vec<String>,
}

/// Where a child's journal stands for the view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChildCut {
    Saved(Option<String>),
    /// A restored child whose journal could not be read.
    Unreadable,
}

impl ChildCut {
    fn to_wit(&self, handle: &str) -> Option<api::JournalCut> {
        match self {
            Self::Saved(leaf) => Some(api::JournalCut {
                journal: api::JournalRef::Child(handle.to_owned()),
                leaf: leaf.clone(),
            }),
            Self::Unreadable => None,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Saved(leaf) => leaf.as_ref().map_or(0, String::len),
            Self::Unreadable => 0,
        }
    }
}

/// One published version of a child, without its cut. Records and the
/// current children share it; the log counts it once while any of them does.
#[derive(Debug)]
pub(crate) struct ChildVersion {
    id: u64,
    details: api::ViewChild,
    bytes: usize,
}

impl ChildVersion {
    fn handle(&self) -> &str {
        match &self.details {
            api::ViewChild::Child(info) => &info.handle,
            api::ViewChild::Oversized(header) => &header.handle,
        }
    }

    pub(crate) const fn attempt(&self) -> u32 {
        match &self.details {
            api::ViewChild::Child(info) => info.attempt,
            api::ViewChild::Oversized(header) => header.attempt,
        }
    }

    pub(crate) fn to_wit(&self, cut: &ChildCut) -> api::ViewChild {
        let cut = cut.to_wit(self.handle());
        match &self.details {
            api::ViewChild::Child(info) => api::ViewChild::Child(api::ChildInfo {
                cut,
                ..info.clone()
            }),
            api::ViewChild::Oversized(header) => api::ViewChild::Oversized(api::ChildHeader {
                cut,
                ..header.clone()
            }),
        }
    }
}

/// A child as of one position: its last published version and the last cut
/// of its journal.
#[derive(Clone, Debug)]
struct ChildAnchor {
    order: usize,
    version: Option<Arc<ChildVersion>>,
    cut: ChildCut,
}

impl ChildAnchor {
    /// What the anchor retains besides its version.
    fn bytes(&self, handle: &str) -> usize {
        RECORD_BYTES + handle.len() + self.cut.bytes()
    }
}

#[derive(Clone)]
pub(crate) enum Record {
    Observation {
        observation: Arc<SessionObservation>,
        request: Option<String>,
        attempt: Option<u32>,
    },
    Checkpoint(Arc<Checkpoint>),
    State,
    Child {
        version: Arc<ChildVersion>,
        cut: ChildCut,
    },
    Display(String),
    Completed(api::Completion),
    /// The active branch moved to this root cut; `state` was captured with it.
    Reset {
        root: Arc<Checkpoint>,
        state: Arc<api::ViewState>,
    },
}

/// A retained record, what it retains besides child versions, and the anchor
/// it replaced, from which earlier children are recovered.
struct Entry {
    record: Record,
    bytes: usize,
    replaced: Option<(String, Option<ChildAnchor>)>,
}

/// Where a reader begins: the root cut it reads history from, every child as
/// of that position, and the first position after it that it reads live.
#[derive(Clone, Debug)]
pub(crate) struct Start {
    pub(crate) root: Arc<Checkpoint>,
    pub(crate) children: Vec<(Arc<ChildVersion>, ChildCut)>,
    pub(crate) next: u64,
    pub(crate) recovering: bool,
}

pub(crate) enum Read {
    Record(u64, Record),
    /// A branch reset: rebuild from this start and the state captured with it.
    Reset(u64, Start, Arc<api::ViewState>),
    /// The reader's next record was evicted; it captures a new start.
    Lagged,
    Empty,
    Closed,
}

/// Whether current state may be delivered for a state record.
pub(crate) enum StateRead {
    /// The active branch is moving; no state belongs to a published cut.
    Changing,
    /// The source was evicted, or a later state or reset is retained.
    Superseded,
    /// Read now, valid if this branch is unchanged once read.
    Current(u64),
}

/// Positions are contiguous: the oldest retained record is at
/// `next - records.len()`.
pub(crate) struct ViewLog {
    next: u64,
    records: VecDeque<Entry>,
    /// Records' own sizes, the current children's anchors, and every child
    /// version they refer to, once.
    bytes: usize,
    /// Retained references to each child version.
    versions: HashMap<u64, usize>,
    version_ids: u64,
    root: Arc<Checkpoint>,
    root_position: u64,
    /// Children as of `next`, and what they retain including their versions.
    children: HashMap<String, ChildAnchor>,
    child_bytes: usize,
    /// Odd while the active branch moves.
    branch: u64,
    request: Option<String>,
    live: HashMap<Journal, BTreeSet<String>>,
    responding: HashSet<Journal>,
    /// Tool calls whose question may still be pending.
    asking: HashSet<String>,
    closed: bool,
}

impl std::fmt::Debug for ViewLog {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ViewLog")
            .field("next", &self.next)
            .field("records", &self.records.len())
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl Default for ViewLog {
    fn default() -> Self {
        Self {
            next: 1,
            records: VecDeque::new(),
            bytes: 0,
            versions: HashMap::new(),
            version_ids: 0,
            root: Arc::new(Checkpoint {
                journal: Journal::Root,
                leaf: None,
                live: Vec::new(),
            }),
            root_position: 0,
            children: HashMap::new(),
            child_bytes: 0,
            branch: 0,
            request: None,
            live: HashMap::new(),
            responding: HashSet::new(),
            asking: HashSet::new(),
            closed: false,
        }
    }
}

impl ViewLog {
    fn first(&self) -> u64 {
        self.next - self.records.len() as u64
    }

    fn push(
        &mut self,
        record: Record,
        bytes: usize,
        replaced: Option<(String, Option<ChildAnchor>)>,
    ) {
        self.next += 1;
        if let Record::Child { version, .. } = &record {
            self.retain(version);
        }
        let bytes = bytes
            + replaced.as_ref().map_or(0, |(handle, anchor)| {
                anchor
                    .as_ref()
                    .map_or(handle.len(), |anchor| anchor.bytes(handle))
            });
        self.bytes += bytes;
        self.records.push_back(Entry {
            record,
            bytes,
            replaced,
        });
        // Positions stay contiguous, so a record too large to retain evicts
        // everything before it, and itself: its readers restart explicitly.
        while self.records.len() > MAX_RECORDS || self.bytes > MAX_BYTES {
            let Some(entry) = self.records.pop_front() else {
                break;
            };
            self.bytes -= entry.bytes;
            if let Record::Child { version, .. } = &entry.record {
                self.release(version);
            }
            if let Some((_, Some(anchor))) = &entry.replaced
                && let Some(version) = &anchor.version
            {
                self.release(version);
            }
        }
    }

    fn retain(&mut self, version: &ChildVersion) {
        let references = self.versions.entry(version.id).or_insert(0);
        if *references == 0 {
            self.bytes += version.bytes;
        }
        *references += 1;
    }

    fn release(&mut self, version: &ChildVersion) {
        let references = self
            .versions
            .get_mut(&version.id)
            .expect("a released child version is retained");
        *references -= 1;
        if *references == 0 {
            self.versions.remove(&version.id);
            self.bytes -= version.bytes;
        }
    }

    /// Make `anchor` the child's current one. The replaced anchor is returned
    /// with its reference to its version, which its replacing record keeps.
    fn install(&mut self, handle: &str, anchor: ChildAnchor) -> Option<ChildAnchor> {
        if let Some(version) = &anchor.version {
            self.retain(version);
        }
        let size = anchor.bytes(handle);
        self.bytes += size;
        self.child_bytes += size + anchor.version.as_ref().map_or(0, |version| version.bytes);
        let previous = self.children.insert(handle.to_owned(), anchor)?;
        let size = previous.bytes(handle);
        self.bytes -= size;
        self.child_bytes -= size + previous.version.as_ref().map_or(0, |version| version.bytes);
        Some(previous)
    }

    /// A child's details as one version: whole if the current children still
    /// fit their share of the bound with it, otherwise a header naming its
    /// encoded size.
    fn version(&mut self, view: &ChildView, cut: &ChildCut) -> Arc<ChildVersion> {
        let handle = &view.snapshot.id;
        let mut info = child_info(view);
        info.cut = cut.to_wit(handle);
        let encoded = encoded_len(&info);
        let replaced = self.children.get(handle).map_or(0, |anchor| {
            anchor.bytes(handle) + anchor.version.as_ref().map_or(0, |version| version.bytes)
        });
        let anchor = RECORD_BYTES + handle.len() + cut.bytes();
        info.cut = None;
        let details =
            if self.child_bytes - replaced + anchor + RECORD_BYTES + encoded <= MAX_CHILD_BYTES {
                api::ViewChild::Child(info)
            } else {
                api::ViewChild::Oversized(api::ChildHeader {
                    handle: info.handle,
                    attempt: info.attempt,
                    status: info.status,
                    completion_pending: info.completion_pending,
                    cut: None,
                    bytes: encoded as u64,
                })
            };
        self.version_ids += 1;
        Arc::new(ChildVersion {
            id: self.version_ids,
            bytes: RECORD_BYTES + encoded_len(&details),
            details,
        })
    }

    #[cfg(test)]
    pub(super) const fn head(&self) -> u64 {
        self.next
    }

    #[cfg(test)]
    pub(super) const fn accounted(&self) -> usize {
        self.bytes
    }

    /// Serialized size of everything the log retains, records and children
    /// alike, measured independently of its own accounting. A shared child
    /// version counts once.
    #[cfg(test)]
    pub(super) fn retained_payload(&self) -> usize {
        fn count(
            versions: &mut HashMap<*const ChildVersion, usize>,
            version: &Arc<ChildVersion>,
            cut: &ChildCut,
        ) {
            versions
                .entry(Arc::as_ptr(version))
                .or_insert_with(|| encoded_len(&version.to_wit(cut)));
        }
        let mut versions = HashMap::new();
        for anchor in self.children.values() {
            if let Some(version) = &anchor.version {
                count(&mut versions, version, &anchor.cut);
            }
        }
        let mut records = 0;
        for entry in &self.records {
            if let Some((_, Some(anchor))) = &entry.replaced
                && let Some(version) = &anchor.version
            {
                count(&mut versions, version, &anchor.cut);
            }
            records += match &entry.record {
                Record::Observation { observation, .. } => encoded_len(&observation.event),
                Record::Display(text) => text.len(),
                Record::Completed(completion) => {
                    completion.request_id.len()
                        + completion.stop_reason.len()
                        + completion.error.as_ref().map_or(0, String::len)
                }
                Record::Child { version, cut } => {
                    count(&mut versions, version, cut);
                    0
                }
                Record::Reset { state, .. } => encoded_len(state.as_ref()),
                Record::Checkpoint(_) | Record::State => 0,
            };
        }
        records + versions.values().sum::<usize>()
    }

    pub(super) fn begin_request(&mut self, id: &str) {
        self.request = Some(id.to_owned());
    }

    pub(super) fn end_request(&mut self) {
        self.request = None;
    }

    pub(super) fn close(&mut self) {
        self.closed = true;
    }

    pub(super) const fn is_closed(&self) -> bool {
        self.closed
    }

    /// Every broker observation for this session, in broker order. A message
    /// commit is the journal's own cut: an agent finishes and commits a
    /// response before it runs that response's tools.
    pub(super) fn observe(&mut self, observation: &SessionObservation, session_id: &str) {
        let source = &observation.source;
        let journal = if source.parent_agent_id.as_deref() == Some(session_id) {
            Journal::Child(source.agent_id.clone())
        } else if source.session_id == session_id {
            Journal::Root
        } else {
            return;
        };
        let own_agent = match &journal {
            Journal::Root => source.agent_id == session_id,
            Journal::Child(_) => true,
        };
        match &observation.event {
            SessionEvent::Run(RunEvent::MessageCommitted { entry_id }) => {
                if own_agent {
                    self.responding.remove(&journal);
                    self.push_checkpoint(journal, Some(entry_id.clone()));
                }
                return;
            }
            SessionEvent::Turn(TurnEvent::ModelResponseStarted { .. }) if own_agent => {
                self.responding.insert(journal.clone());
            }
            SessionEvent::Run(
                RunEvent::ExecutionFinished(_) | RunEvent::Error { .. } | RunEvent::Complete(_),
            ) if own_agent => {
                self.responding.remove(&journal);
            }
            SessionEvent::Tool(ToolEvent::Started { invocation_id, .. }) => {
                self.live
                    .entry(journal.clone())
                    .or_default()
                    .insert(invocation_id.clone());
            }
            SessionEvent::Tool(ToolEvent::Finished(tool)) => {
                if let Some(live) = self.live.get_mut(&journal) {
                    live.remove(&tool.invocation_id);
                }
            }
            _ => {}
        }
        let (request, attempt) = match &journal {
            Journal::Root => (
                source
                    .command_invocation
                    .as_deref()
                    .map(str::to_owned)
                    .or_else(|| self.request.clone()),
                None,
            ),
            Journal::Child(handle) => (
                None,
                self.children
                    .get(handle)
                    .and_then(|child| child.version.as_ref())
                    .map(|version| version.attempt()),
            ),
        };
        // Pending questions and approvals are state, not transcript: readers
        // that are recovering, or that skip this observation, still learn them.
        let pending_changed = match &observation.event {
            SessionEvent::Tool(ToolEvent::UserRequestReady { tool_call_id, .. }) => {
                self.asking.insert(tool_call_id.clone());
                true
            }
            SessionEvent::Tool(ToolEvent::Finished(tool)) => self.asking.remove(&tool.id),
            SessionEvent::Tool(
                ToolEvent::ApprovalRequested { .. } | ToolEvent::ApprovalSettled { .. },
            ) => true,
            _ => false,
        };
        let bytes = observation_bytes(observation);
        self.push(
            Record::Observation {
                observation: Arc::new(observation.clone()),
                request,
                attempt,
            },
            bytes,
            None,
        );
        // InputAccepted/host Started may precede initial goal persistence. The
        // runner flushes goal changes before ExecutionStarted, Turn::Started,
        // and goal-tool completion. ModelResponseStarted waits for provider
        // output, so new rounds must wake state readers at Turn::Started too.
        let goal_boundary = matches!(journal, Journal::Root)
            && own_agent
            && match &observation.event {
                SessionEvent::Run(RunEvent::ExecutionStarted(_))
                | SessionEvent::Turn(
                    TurnEvent::Started { .. } | TurnEvent::ModelResponseStarted { .. },
                ) => true,
                SessionEvent::Tool(ToolEvent::Finished(tool)) => matches!(
                    tool.name.as_str(),
                    mimir_tools::tool_names::UPDATE_GOAL | mimir_tools::tool_names::FINISH_GOAL
                ),
                _ => false,
            };
        if pending_changed || goal_boundary {
            self.state();
        }
    }

    /// A producer-confirmed durable cut. A cut taken while the journal's agent
    /// is streaming would drop its unsaved response from readers, so it is
    /// left to that response's own commit, which contains it.
    pub(super) fn committed(&mut self, journal: Journal, target: &SessionLeafTarget) {
        if !self.responding.contains(&journal) {
            self.push_checkpoint(journal, leaf(target));
        }
    }

    /// A settled request's final root cut. Nothing of the request is unsaved.
    pub(super) fn settled(&mut self, target: &SessionLeafTarget) {
        self.responding.remove(&Journal::Root);
        self.push_checkpoint(Journal::Root, leaf(target));
    }

    fn push_checkpoint(&mut self, journal: Journal, leaf: Option<String>) {
        let checkpoint = Arc::new(Checkpoint {
            live: self
                .live
                .get(&journal)
                .map(|live| live.iter().cloned().collect())
                .unwrap_or_default(),
            journal,
            leaf,
        });
        let replaced = match &checkpoint.journal {
            Journal::Root => {
                if *checkpoint == *self.root {
                    return;
                }
                self.root = checkpoint.clone();
                self.root_position = self.next;
                None
            }
            Journal::Child(handle) => {
                let anchor = self.children.get(handle).map_or_else(
                    || ChildAnchor {
                        order: self.children.len(),
                        version: None,
                        cut: ChildCut::Saved(None),
                    },
                    Clone::clone,
                );
                let replaced = self.install(
                    handle,
                    ChildAnchor {
                        cut: ChildCut::Saved(checkpoint.leaf.clone()),
                        ..anchor
                    },
                );
                Some((handle.clone(), replaced))
            }
        };
        let bytes = checkpoint_bytes(&checkpoint);
        self.push(Record::Checkpoint(checkpoint), bytes, replaced);
    }

    /// Readers read no state until the branch change ends.
    pub(super) fn change_branch(&mut self) {
        assert!(!self.changing(), "one branch change at a time");
        self.branch += 1;
    }

    /// The branch change ended without moving the active branch.
    pub(super) fn keep_branch(&mut self) {
        assert!(self.changing(), "only a branch change ends");
        self.branch += 1;
        self.state();
    }

    /// The branch change ended on `target`: readers rebuild from it with the
    /// state captured when it changed.
    pub(super) fn reset(&mut self, target: &SessionLeafTarget, state: api::ViewState) {
        assert!(self.changing(), "a reset ends a branch change");
        self.branch += 1;
        self.responding.remove(&Journal::Root);
        let root = Arc::new(Checkpoint {
            journal: Journal::Root,
            leaf: leaf(target),
            live: Vec::new(),
        });
        self.root = root.clone();
        self.root_position = self.next;
        let bytes = checkpoint_bytes(&root) + encoded_len(&state);
        self.push(
            Record::Reset {
                root,
                state: Arc::new(state),
            },
            bytes,
            None,
        );
    }

    const fn changing(&self) -> bool {
        self.branch % 2 == 1
    }

    pub(super) fn state(&mut self) {
        self.push(Record::State, RECORD_BYTES, None);
    }

    /// A child's lifecycle as read after its change; later child activity
    /// carries its attempt.
    pub(super) fn child(&mut self, view: &ChildView) {
        let handle = view.snapshot.id.clone();
        let (order, cut) = self.children.get(&handle).map_or_else(
            || (self.children.len(), ChildCut::Saved(None)),
            |anchor| (anchor.order, anchor.cut.clone()),
        );
        let version = self.version(view, &cut);
        let replaced = self.install(
            &handle,
            ChildAnchor {
                order,
                version: Some(version.clone()),
                cut: cut.clone(),
            },
        );
        let bytes = RECORD_BYTES + cut.bytes();
        self.push(
            Record::Child { version, cut },
            bytes,
            Some((handle, replaced)),
        );
    }

    /// A child that predates this log, at its saved cut, as of every position.
    /// A change already reported for it is newer and wins.
    pub(super) fn seed_child(&mut self, view: &ChildView, cut: ChildCut) {
        let handle = &view.snapshot.id;
        if self.children.contains_key(handle) {
            return;
        }
        let version = self.version(view, &cut);
        let order = self.children.len();
        let replaced = self.install(
            handle,
            ChildAnchor {
                order,
                version: Some(version),
                cut,
            },
        );
        debug_assert!(replaced.is_none(), "a seeded child is new");
    }

    pub(super) fn display(&mut self, text: String) {
        let bytes = RECORD_BYTES + text.len();
        self.push(Record::Display(text), bytes, None);
    }

    pub(super) fn completed(&mut self, completion: api::Completion) {
        let bytes = RECORD_BYTES
            + completion.request_id.len()
            + completion.stop_reason.len()
            + completion.error.as_ref().map_or(0, String::len);
        self.push(Record::Completed(completion), bytes, None);
    }

    /// A start captured outside a branch change, with the branch it belongs
    /// to; a reader restarting after lag passes the last position it read.
    pub(super) fn capture(&self, delivered: Option<u64>) -> Option<(Start, u64)> {
        if self.changing() {
            return None;
        }
        let start = match delivered {
            None => self.start(),
            Some(delivered) => self.restart(delivered),
        };
        Some((start, self.branch))
    }

    /// Whether no branch change began since `branch` was captured.
    pub(super) const fn unchanged(&self, branch: u64) -> bool {
        self.branch == branch
    }

    /// The suffix after the root cut is complete only if nothing after the cut
    /// has been evicted.
    fn start(&self) -> Start {
        if self.root_position + 1 < self.first() {
            self.recovering_start()
        } else {
            Start {
                root: self.root.clone(),
                children: self.children_at(self.root_position),
                next: self.root_position + 1,
                recovering: false,
            }
        }
    }

    /// Live from the head; transcript deltas wait for the next root cut.
    fn recovering_start(&self) -> Start {
        Start {
            root: self.root.clone(),
            children: listed(self.children.clone()),
            next: self.next,
            recovering: true,
        }
    }

    /// Restart a reader whose next record was evicted. It keeps strictly
    /// increasing positions: a root cut it already read past cannot anchor it.
    fn restart(&self, delivered: u64) -> Start {
        if self.root_position <= delivered {
            self.recovering_start()
        } else {
            self.start()
        }
    }

    /// Children as of `position`: the current ones with every later change
    /// undone. Every record after `position` is retained.
    fn children_at(&self, position: u64) -> Vec<(Arc<ChildVersion>, ChildCut)> {
        let after = usize::try_from(position + 1 - self.first())
            .expect("records after a start position are retained");
        let mut children = self.children.clone();
        for entry in self.records.iter().skip(after).rev() {
            if let Some((handle, replaced)) = &entry.replaced {
                match replaced {
                    Some(anchor) => {
                        children.insert(handle.clone(), anchor.clone());
                    }
                    None => {
                        children.remove(handle);
                    }
                }
            }
        }
        listed(children)
    }

    pub(super) fn read(&self, next: u64) -> Read {
        let first = self.first();
        if next < first {
            return Read::Lagged;
        }
        let index = usize::try_from(next - first).expect("a cursor stays within the suffix");
        match self.records.get(index).map(|entry| &entry.record) {
            Some(Record::Reset { root, state }) => Read::Reset(
                next,
                Start {
                    root: root.clone(),
                    children: self.children_at(next),
                    next: next + 1,
                    recovering: false,
                },
                state.clone(),
            ),
            Some(record) => Read::Record(next, record.clone()),
            None if self.closed => Read::Closed,
            None => Read::Empty,
        }
    }

    /// Whether to deliver current state for the state record at `position`.
    pub(super) fn state_read(&self, position: u64) -> StateRead {
        if position < self.first() {
            return StateRead::Superseded;
        }
        if self.changing() {
            return StateRead::Changing;
        }
        let after =
            usize::try_from((position + 1).saturating_sub(self.first())).unwrap_or(usize::MAX);
        if self
            .records
            .iter()
            .skip(after)
            .any(|entry| matches!(entry.record, Record::State | Record::Reset { .. }))
        {
            StateRead::Superseded
        } else {
            StateRead::Current(self.branch)
        }
    }
}

fn listed(children: HashMap<String, ChildAnchor>) -> Vec<(Arc<ChildVersion>, ChildCut)> {
    let mut children = children
        .into_values()
        .filter_map(|anchor| Some((anchor.order, anchor.version?, anchor.cut)))
        .collect::<Vec<_>>();
    children.sort_by_key(|(order, ..)| *order);
    children
        .into_iter()
        .map(|(_, version, cut)| (version, cut))
        .collect()
}

fn leaf(target: &SessionLeafTarget) -> Option<String> {
    match target {
        SessionLeafTarget::Entry(id) => Some(id.clone()),
        SessionLeafTarget::Root => None,
        SessionLeafTarget::Default => unreachable!("delivery cuts are exact"),
    }
}

/// The SDK's JSON-encoded size of `value`, counted without building it. A
/// value that cannot be encoded is too large to retain.
fn encoded_len(value: &impl serde::Serialize) -> usize {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
            self.0 += buffer.len();
            Ok(buffer.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    serde_json::to_writer(&mut count, value).map_or(MAX_BYTES + 1, |()| count.0)
}

/// Retained size: the event's encoded size plus its lineage.
fn observation_bytes(observation: &SessionObservation) -> usize {
    let source = &observation.source;
    RECORD_BYTES
        + encoded_len(&observation.event)
        + source.session_id.len()
        + source.run_id.len()
        + source.agent_id.len()
        + source.parent_agent_id.as_ref().map_or(0, String::len)
        + source.command_invocation.as_ref().map_or(0, |id| id.len())
        + source.tool_call_id.as_ref().map_or(0, String::len)
}

fn checkpoint_bytes(checkpoint: &Checkpoint) -> usize {
    RECORD_BYTES
        + checkpoint.leaf.as_ref().map_or(0, String::len)
        + checkpoint.live.iter().map(String::len).sum::<usize>()
}

impl Checkpoint {
    pub(crate) fn to_wit(&self) -> api::ViewCheckpoint {
        api::ViewCheckpoint {
            cut: api::JournalCut {
                journal: match &self.journal {
                    Journal::Root => api::JournalRef::Root,
                    Journal::Child(handle) => api::JournalRef::Child(handle.clone()),
                },
                leaf: self.leaf.clone(),
            },
            live_invocations: self.live.clone(),
        }
    }
}

fn view_start(start: &Start, state: api::ViewState) -> api::ViewStart {
    api::ViewStart {
        state,
        children: start
            .children
            .iter()
            .map(|(version, cut)| version.to_wit(cut))
            .collect(),
        root: start.root.to_wit(),
        recovering: start.recovering,
    }
}

/// One plugin reader. Holding it does not keep the session alive, and it
/// holds nothing of the log between reads.
pub(crate) struct PublicView {
    reader: super::delivery::ViewReader,
    controller: Weak<SessionController>,
    lifecycle_only: bool,
    recovering: bool,
    /// The last position delivered, once a start has been.
    delivered: Option<u64>,
    /// A start is owed: the first one, or a restart after lag.
    restart: bool,
}

impl PublicView {
    pub(super) fn new(
        reader: super::delivery::ViewReader,
        controller: Weak<SessionController>,
        detail: api::ViewDetail,
    ) -> Self {
        Self {
            reader,
            controller,
            lifecycle_only: detail == api::ViewDetail::Lifecycle,
            recovering: false,
            delivered: None,
            restart: true,
        }
    }

    /// Capture state, root cut, children and cursor together; `None` once the
    /// view has closed or its state cannot be read.
    async fn start(&mut self, controller: &SessionController) -> Option<api::ViewEvent> {
        loop {
            let (start, branch) = self.reader.capture(self.delivered).await?;
            let state = match controller.view_state().await {
                Ok(state) => state,
                Err(error) => {
                    tracing::warn!(error = %error.message(), "session view state is unreadable");
                    return None;
                }
            };
            if !self.reader.unchanged(branch) {
                continue;
            }
            let position = start.next - 1;
            let restarted = self.delivered.replace(position).is_some();
            self.restart = false;
            self.recovering = start.recovering;
            let start = view_start(&start, state);
            return Some(api::ViewEvent {
                position,
                item: if restarted {
                    api::ViewItem::Reset(start)
                } else {
                    api::ViewItem::Start(start)
                },
            });
        }
    }

    /// Current state for the state record at `position`, unless a later
    /// record supersedes it. It is never read while the branch moves, and a
    /// read the branch moved under is read again.
    async fn state(
        &self,
        controller: &SessionController,
        position: u64,
    ) -> Result<Option<api::ViewState>, SessionError> {
        loop {
            let Some(branch) = self.reader.state_branch(position).await else {
                return Ok(None);
            };
            let state = controller.view_state().await?;
            if self.reader.unchanged(branch) {
                return Ok(Some(state));
            }
        }
    }

    async fn item(
        &mut self,
        controller: &SessionController,
        position: u64,
        record: Record,
    ) -> Result<Option<api::ViewItem>, SessionError> {
        Ok(Some(match record {
            Record::Observation {
                observation,
                request,
                attempt,
            } => {
                if self.recovering && !recovery_control(&observation.event) {
                    return Ok(None);
                }
                let Some(guest) =
                    crate::runtime::host::observation::guest_observation(&observation)
                        .map_err(SessionError::Failed)?
                else {
                    return Ok(None);
                };
                if self.lifecycle_only && !lifecycle_observation(&guest.event) {
                    return Ok(None);
                }
                let answer = match &observation.event {
                    mimir_agent::SessionEvent::Tool(mimir_agent::ToolEvent::Finished(tool)) => {
                        super::plugin::accepted_answer(&tool.name, &tool.details)
                    }
                    _ => None,
                };
                api::ViewItem::Observation(api::ViewObservation {
                    request_id: request,
                    child_attempt: attempt,
                    observation: guest,
                    answer,
                })
            }
            Record::Display(text) => {
                if self.recovering {
                    return Ok(None);
                }
                api::ViewItem::Display(text)
            }
            Record::Checkpoint(checkpoint) => {
                if checkpoint.journal == Journal::Root {
                    self.recovering = false;
                }
                api::ViewItem::Checkpoint(checkpoint.to_wit())
            }
            Record::State => match self.state(controller, position).await? {
                Some(state) => api::ViewItem::State(state),
                None => return Ok(None),
            },
            Record::Child { version, cut } => api::ViewItem::Child(version.to_wit(&cut)),
            Record::Completed(completion) => api::ViewItem::Completed(completion),
            Record::Reset { .. } => unreachable!("resets are read as starts"),
        }))
    }
}

#[async_trait]
impl SessionView for PublicView {
    async fn next(&mut self) -> Option<api::ViewEvent> {
        loop {
            let controller = self.controller.upgrade()?;
            if controller.is_retiring() {
                return None;
            }
            if self.restart {
                return self.start(&controller).await;
            }
            drop(controller);
            let (position, record) = match self.reader.read().await {
                Read::Record(position, record) => (position, record),
                Read::Reset(position, start, state) => {
                    self.recovering = false;
                    self.delivered = Some(position);
                    return Some(api::ViewEvent {
                        position,
                        item: api::ViewItem::Reset(view_start(&start, state.as_ref().clone())),
                    });
                }
                Read::Lagged => {
                    self.restart = true;
                    continue;
                }
                Read::Closed => return None,
                Read::Empty => unreachable!("the reader waits for records"),
            };
            let controller = self.controller.upgrade()?;
            match self.item(&controller, position, record).await {
                Ok(Some(item)) => {
                    self.delivered = Some(position);
                    return Some(api::ViewEvent { position, item });
                }
                Ok(None) => {}
                Err(error) => {
                    tracing::warn!(error = %error.message(), "session view state is unreadable");
                    return None;
                }
            }
        }
    }
}

/// What a recovering reader still needs: input the session awaits, and errors.
/// Transcript activity waits for the next root cut.
fn recovery_control(event: &SessionEvent) -> bool {
    matches!(
        event,
        SessionEvent::Tool(
            ToolEvent::UserRequestReady { .. }
                | ToolEvent::ApprovalRequested { .. }
                | ToolEvent::ApprovalSettled { .. }
        ) | SessionEvent::Run(RunEvent::Error { .. })
    )
}

/// Lifecycle readers observe request and tool progress, not streamed content.
fn lifecycle_observation(event: &mimir_plugin::session_observation::Event) -> bool {
    use mimir_plugin::session_observation::Event as Observed;
    matches!(
        event,
        Observed::InputAccepted(_)
            | Observed::TurnStarted(_)
            | Observed::TurnCompleted(_)
            | Observed::ToolStarted(_)
            | Observed::ToolCompletionStatus(_)
            | Observed::UserRequestReady(_)
            | Observed::ToolApprovalRequested(_)
            | Observed::ToolApprovalSettled(_)
            | Observed::Status(_)
            | Observed::ModelRequestStarted(_)
            | Observed::TokenWarning(_)
            | Observed::ModelRetryScheduled(_)
            | Observed::RunError(_)
    )
}

impl SessionController {
    pub(crate) fn open_view(
        self: &Arc<Self>,
        detail: api::ViewDetail,
    ) -> Result<Box<dyn SessionView>, SessionError> {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()
            .map_err(|_| SessionError::Closed)?;
        Ok(Box::new(PublicView::new(
            self.updates.open_view(),
            Arc::downgrade(self),
            detail,
        )))
    }

    /// Current host-confirmed state. Reads saved requests without flushing or
    /// otherwise writing the journal.
    pub(crate) async fn view_state(&self) -> Result<api::ViewState, SessionError> {
        let projection = self
            .memory
            .resume_session(&self.session_id)
            .await
            .map_err(|error| {
                SessionError::Failed(format!("failed to read session state: {error}"))
            })?;
        Ok(super::plugin::view_state(self, &projection))
    }

    /// Every native child, current attempt and saved journal cut, without
    /// claiming completions.
    pub(crate) async fn view_children(&self) -> Result<Vec<api::ChildInfo>, SessionError> {
        let mut children = Vec::new();
        for child in self.subagents().children() {
            let leaf = self.child_leaf(&child.snapshot.id).await?;
            let mut info = child_info(&child);
            info.cut = ChildCut::Saved(leaf).to_wit(&child.snapshot.id);
            children.push(info);
        }
        Ok(children)
    }

    /// Restored children predate the view log: they enter it at their saved
    /// cuts before the first root cut is published, while nothing can run. A
    /// child whose journal cannot be read enters without a cut rather than
    /// failing the conversation.
    pub(crate) async fn seed_view_children(&self) {
        let seeds = self.subagents().children().into_iter().map(|child| async {
            let leaf = self.child_leaf(&child.snapshot.id).await;
            (child, leaf)
        });
        for (child, leaf) in futures::future::join_all(seeds).await {
            let cut = leaf.map_or_else(
                |error| {
                    tracing::warn!(
                        child = %child.snapshot.id,
                        error = %error.message(),
                        "child journal is unreadable"
                    );
                    ChildCut::Unreadable
                },
                ChildCut::Saved,
            );
            self.updates.seed_child(&child, cut);
        }
    }

    async fn child_leaf(&self, handle: &str) -> Result<Option<String>, SessionError> {
        match self
            .child_journals()
            .active_leaf_target(handle)
            .await
            .map_err(|error| {
                SessionError::Failed(format!("failed to read child journal: {error}"))
            })? {
            SessionLeafTarget::Entry(id) => Ok(Some(id)),
            SessionLeafTarget::Root | SessionLeafTarget::Default => Ok(None),
        }
    }

    /// Child journals live under their parent and are read with a separate
    /// store so a read never shares the child writer's cache.
    pub(crate) fn child_journals(&self) -> mimir_memory::JsonlSessionStore {
        mimir_memory::JsonlSessionStore::with_cwd(&self.child_journal_dir, &self.cwd)
    }
}

/// A child's public details, without a cut.
fn child_info(child: &ChildView) -> api::ChildInfo {
    use crate::agent::guest_presentation_codec::{status_to_wit, subagent_to_wit};
    let snapshot = &child.snapshot;
    api::ChildInfo {
        cut: None,
        presentation: subagent_to_wit(&snapshot.presentation()),
        handle: snapshot.id.clone(),
        attempt: snapshot.attempt,
        profile: snapshot.agent.clone(),
        description: snapshot.description.clone(),
        model: snapshot.model.clone(),
        status: status_to_wit(snapshot.status),
        background: snapshot.background,
        spawned_by: snapshot.parent_invocation_id.clone(),
        completion_pending: child.completion_pending,
    }
}

#[cfg(test)]
#[path = "view_tests.rs"]
mod tests;
