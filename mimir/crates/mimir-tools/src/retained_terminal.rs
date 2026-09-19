//! Retained shell-session lifecycle and server-owned unread-output state.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::runtime_observation::{RuntimeObservation, RuntimeObservationKind};

use crate::runtime_state::{ToolRuntimeState, unix_time_millis};
use crate::tool_primitives::process_control;

const MAX_RETAINED_TERMINALS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetainedTerminalStatus {
    Running,
    Completed,
    Failed,
    Terminated,
}

impl RetainedTerminalStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Terminated => "terminated",
        }
    }

    #[must_use]
    #[expect(
        clippy::should_implement_trait,
        reason = "this existing parsing API returns Option for unrecognized wire values; preserve its public contract"
    )]
    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "running" => Some(Self::Running),
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            "terminated" => Some(Self::Terminated),
            _ => None,
        }
    }
}

/// Shell-state changes observed when a retained command completes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RetainedShellState {
    pub new_cwd: Option<String>,
    pub env_changed_keys: Vec<String>,
    pub env_removed: Vec<String>,
}

/// Exclusive owner of a retained shell process.
#[derive(Clone)]
pub(crate) enum RetainedTerminalBackend {
    Native(u32),
    Delegated(crate::ShellProcessHandle),
}

impl RetainedTerminalBackend {
    pub(crate) async fn terminate(&self) -> Result<(), String> {
        match self {
            Self::Native(pid) => {
                process_control::terminate_process_tree(*pid).await;
                Ok(())
            }
            Self::Delegated(process) => process.kill().await,
        }
    }

    fn retire(&self, running: bool) {
        match self {
            Self::Native(pid) if running => process_control::terminate_process_tree_blocking(*pid),
            Self::Delegated(process) => process.retire(),
            Self::Native(_) => {}
        }
    }
}

/// Retained shell process and server-owned unread-output position.
#[derive(Clone)]
pub(crate) struct RetainedTerminal {
    pub session_id: u32,
    pub launch_id: uuid::Uuid,
    pub started_at_ms: u64,
    pub backend: RetainedTerminalBackend,
    /// The existing per-launch drain lock also identifies snapshots across ID reuse.
    pub drain_lock: Arc<tokio::sync::Mutex<()>>,
    pub cwd: String,
    pub command: String,
    pub log_path: PathBuf,
    pub read_offset: u64,
    pub status: RetainedTerminalStatus,
    pub exit_code: Option<i32>,
    pub duration_ms: Option<u64>,
    pub shell_state: RetainedShellState,
    pub termination_reason: Option<String>,
    pub timeout: RetainedTerminalTimeout,
}

impl RetainedTerminal {
    fn same_launch(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.drain_lock, &other.drain_lock)
    }

    pub(crate) fn retire(&self) {
        self.backend
            .retire(self.status == RetainedTerminalStatus::Running);
        let _ = std::fs::remove_file(&self.log_path);
    }
}

/// Lifetime policy retained with one shell process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RetainedTerminalTimeout {
    pub requested_seconds: u64,
    pub granted_ms: u64,
    pub deadline_limited: bool,
}

impl RetainedTerminalTimeout {
    #[must_use]
    pub fn granted_duration(self) -> std::time::Duration {
        std::time::Duration::from_millis(self.granted_ms)
    }
}

/// Prompt-facing retained-terminal state without runtime-private paths or offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetainedTerminalSnapshot {
    pub session_id: u32,
    /// Opaque identity of this launch, independent of recycled numeric IDs.
    pub launch_id: uuid::Uuid,
    pub cwd: String,
    pub command: String,
    pub status: RetainedTerminalStatus,
    pub exit_code: Option<i32>,
    pub duration_ms: u64,
    pub termination_reason: Option<String>,
    pub has_unread_output: bool,
}

struct RetainedTerminalEntry {
    terminal: RetainedTerminal,
    output_changed: Arc<tokio::sync::Notify>,
}

#[derive(Default)]
struct RetainedTerminalRegistry {
    entries: Vec<RetainedTerminalEntry>,
    reserved_ids: HashSet<u32>,
}

#[derive(Default)]
pub(crate) struct RetainedTerminalStore {
    registry: parking_lot::Mutex<RetainedTerminalRegistry>,
}

impl Drop for RetainedTerminalStore {
    fn drop(&mut self) {
        for entry in self.registry.get_mut().entries.drain(..) {
            entry.terminal.retire();
        }
    }
}

impl ToolRuntimeState {
    /// Reserves a short process session ID that is unique among retained entries.
    pub(crate) fn allocate_terminal_session_id(&self) -> Option<u32> {
        use rand::Rng as _;

        let (candidate, removed) = {
            let mut registry = self.retained_terminals.registry.lock();
            let mut removed = Vec::new();
            while registry.entries.len() + registry.reserved_ids.len() >= MAX_RETAINED_TERMINALS {
                let index = registry
                    .entries
                    .iter()
                    .position(|entry| entry.terminal.status != RetainedTerminalStatus::Running)?;
                removed.push(registry.entries.remove(index).terminal);
            }
            let candidate = loop {
                let candidate = rand::rng().random_range(1_000..100_000);
                let in_use = registry
                    .entries
                    .iter()
                    .any(|entry| entry.terminal.session_id == candidate);
                if !in_use && registry.reserved_ids.insert(candidate) {
                    break candidate;
                }
            };
            (candidate, removed)
        };
        for terminal in removed {
            terminal.retire();
        }
        Some(candidate)
    }

    /// Releases an ID reserved for a command that failed before registration.
    pub(crate) fn release_terminal_session_id(&self, session_id: u32) {
        self.retained_terminals
            .registry
            .lock()
            .reserved_ids
            .remove(&session_id);
    }

    /// Tracks a retained shell process using a previously reserved session ID.
    pub(crate) fn track_retained_terminal(&self, terminal: RetainedTerminal) -> bool {
        let mut registry = self.retained_terminals.registry.lock();
        if !registry.reserved_ids.remove(&terminal.session_id)
            || registry
                .entries
                .iter()
                .any(|entry| entry.terminal.session_id == terminal.session_id)
        {
            return false;
        }
        registry.entries.push(RetainedTerminalEntry {
            terminal,
            output_changed: Arc::new(tokio::sync::Notify::new()),
        });
        true
    }

    /// Returns the per-session signal used by output-aware long polls.
    pub(crate) fn terminal_output_signal(
        &self,
        session_id: u32,
    ) -> Option<Arc<tokio::sync::Notify>> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .find(|entry| entry.terminal.session_id == session_id)
            .map(|entry| Arc::clone(&entry.output_changed))
    }

    /// Refreshes only the originally admitted launch, never a reused numeric ID.
    pub(crate) fn retained_terminal_state(
        &self,
        terminal: &RetainedTerminal,
    ) -> Option<RetainedTerminal> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .find(|entry| entry.terminal.same_launch(terminal))
            .map(|entry| entry.terminal.clone())
    }

    /// Wakes an inspection waiting for output or a state transition.
    pub(crate) fn notify_terminal_output(&self, session_id: u32) {
        if let Some(signal) = self.terminal_output_signal(session_id) {
            signal.notify_one();
        }
    }

    /// Records the shell-state changes produced by a completed process.
    pub(crate) fn update_retained_terminal_shell_state(
        &self,
        terminal: &RetainedTerminal,
        shell_state: RetainedShellState,
    ) {
        let mut registry = self.retained_terminals.registry.lock();
        let Some(entry) = registry
            .entries
            .iter_mut()
            .find(|entry| entry.terminal.same_launch(terminal))
        else {
            return;
        };
        entry.terminal.shell_state = shell_state;
    }

    /// Records a retained process terminal state while preserving it for inspection.
    pub(crate) fn finish_retained_terminal(
        &self,
        terminal: &RetainedTerminal,
        status: RetainedTerminalStatus,
        exit_code: Option<i32>,
        duration_ms: u64,
        reason: &str,
    ) {
        let (signal, command) = {
            let mut registry = self.retained_terminals.registry.lock();
            let Some(entry) = registry
                .entries
                .iter_mut()
                .find(|entry| entry.terminal.same_launch(terminal))
            else {
                return;
            };
            entry.terminal.status = status;
            entry.terminal.exit_code = exit_code;
            entry.terminal.duration_ms = Some(duration_ms);
            entry.terminal.termination_reason = Some(reason.to_string());
            (
                Arc::clone(&entry.output_changed),
                entry.terminal.command.clone(),
            )
        };
        signal.notify_one();

        self.record_runtime_observation(
            RuntimeObservation::new(
                RuntimeObservationKind::Shell,
                "shell",
                format!("shell {}: {command}", status.as_str()),
            )
            .with_error(status != RetainedTerminalStatus::Completed || exit_code != Some(0))
            .with_duration_millis(duration_ms)
            .with_shell_session_id(terminal.session_id),
        );
    }

    /// Returns the next unread output range without advancing it.
    pub(crate) fn terminal_output_window(
        &self,
        terminal: &RetainedTerminal,
        log_len: u64,
        max_bytes: u64,
    ) -> Option<(RetainedTerminal, u64, u64)> {
        let registry = self.retained_terminals.registry.lock();
        let terminal = &registry
            .entries
            .iter()
            .find(|entry| entry.terminal.same_launch(terminal))?
            .terminal;
        let start = terminal.read_offset.min(log_len);
        let len = log_len.saturating_sub(start).min(max_bytes);
        Some((terminal.clone(), start, len))
    }

    /// Advances the unread position exactly once after a successful drain.
    pub(crate) fn advance_terminal_output(
        &self,
        terminal: &RetainedTerminal,
        expected_start: u64,
        consumed: u64,
    ) -> bool {
        let mut registry = self.retained_terminals.registry.lock();
        let Some(entry) = registry
            .entries
            .iter_mut()
            .find(|entry| entry.terminal.same_launch(terminal))
        else {
            return false;
        };
        if entry.terminal.read_offset != expected_start {
            return false;
        }
        entry.terminal.read_offset = expected_start.saturating_add(consumed);
        true
    }

    /// Removes one terminal record and its retained log.
    pub(crate) fn remove_retained_terminal(
        &self,
        terminal: &RetainedTerminal,
    ) -> Option<RetainedTerminal> {
        let terminal = {
            let mut registry = self.retained_terminals.registry.lock();
            let index = registry
                .entries
                .iter()
                .position(|entry| entry.terminal.same_launch(terminal))?;
            registry.entries.remove(index).terminal
        };
        terminal.retire();
        Some(terminal)
    }

    /// Terminates retained shell processes during explicit session cleanup.
    pub async fn terminate_shell_processes(&self) {
        let running = self
            .retained_terminals()
            .into_iter()
            .filter(|terminal| terminal.status == RetainedTerminalStatus::Running)
            .collect::<Vec<_>>();
        let mut terminations = tokio::task::JoinSet::new();
        for terminal in &running {
            let backend = terminal.backend.clone();
            terminations.spawn(async move {
                let _ = backend.terminate().await;
            });
        }
        while terminations.join_next().await.is_some() {}
        for terminal in running {
            self.finish_retained_terminal(
                &terminal,
                RetainedTerminalStatus::Terminated,
                None,
                unix_time_millis().saturating_sub(terminal.started_at_ms),
                "session_terminated",
            );
        }
    }

    /// Returns retained shell sessions started by this runtime.
    #[must_use]
    pub(crate) fn retained_terminals(&self) -> Vec<RetainedTerminal> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .map(|entry| entry.terminal.clone())
            .collect()
    }

    /// Returns bounded prompt-facing terminal snapshots, prioritizing live sessions.
    #[must_use]
    pub fn retained_terminal_snapshots(&self, limit: usize) -> Vec<RetainedTerminalSnapshot> {
        let now = unix_time_millis();
        let registry = self.retained_terminals.registry.lock();
        registry
            .entries
            .iter()
            .rev()
            .filter(|entry| entry.terminal.status == RetainedTerminalStatus::Running)
            .chain(
                registry
                    .entries
                    .iter()
                    .rev()
                    .filter(|entry| entry.terminal.status != RetainedTerminalStatus::Running),
            )
            .take(limit)
            .map(|entry| {
                let terminal = &entry.terminal;
                let log_len = std::fs::metadata(&terminal.log_path)
                    .map(|metadata| metadata.len())
                    .unwrap_or(0);
                RetainedTerminalSnapshot {
                    session_id: terminal.session_id,
                    launch_id: terminal.launch_id,
                    cwd: terminal.cwd.clone(),
                    command: terminal.command.clone(),
                    status: terminal.status,
                    exit_code: terminal.exit_code,
                    duration_ms: terminal
                        .duration_ms
                        .unwrap_or_else(|| now.saturating_sub(terminal.started_at_ms)),
                    termination_reason: terminal.termination_reason.clone(),
                    has_unread_output: log_len > terminal.read_offset,
                }
            })
            .collect()
    }

    /// Reads a bounded recent tail without advancing the model's unread cursor.
    /// Opening under the registry lock binds the file to this exact launch, even
    /// if its numeric ID or log path is reused after eviction.
    pub fn retained_terminal_tail(
        &self,
        launch_id: uuid::Uuid,
        max_bytes: usize,
    ) -> std::io::Result<Option<String>> {
        use std::io::{Read, Seek, SeekFrom};
        let file = {
            let registry = self.retained_terminals.registry.lock();
            let Some(entry) = registry
                .entries
                .iter()
                .find(|entry| entry.terminal.launch_id == launch_id)
            else {
                return Ok(None);
            };
            std::fs::File::open(&entry.terminal.log_path)?
        };
        let mut file = file;
        let end = file.metadata()?.len();
        let start = end.saturating_sub(max_bytes.min(4096) as u64);
        file.seek(SeekFrom::Start(start))?;
        let mut bytes = Vec::new();
        file.take(end - start).read_to_end(&mut bytes)?;
        // A byte-boundary cut may start inside a UTF-8 codepoint.
        let first = bytes
            .iter()
            .position(|byte| byte & 0xc0 != 0x80)
            .unwrap_or(bytes.len());
        let text = String::from_utf8_lossy(&bytes[first..]);
        let mut first = text.len().saturating_sub(max_bytes.min(4096));
        while !text.is_char_boundary(first) {
            first += 1;
        }
        Ok(Some(text[first..].to_string()))
    }

    /// Returns one retained shell session by its numeric identifier.
    #[must_use]
    pub(crate) fn retained_terminal(&self, session_id: u32) -> Option<RetainedTerminal> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .find(|entry| entry.terminal.session_id == session_id)
            .map(|entry| entry.terminal.clone())
    }

    pub(crate) fn clear_retained_terminals(&self) {
        let entries = {
            let mut registry = self.retained_terminals.registry.lock();
            registry.reserved_ids.clear();
            std::mem::take(&mut registry.entries)
        };
        for entry in entries {
            entry.terminal.retire();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct RetirementProbe {
        store: std::sync::Weak<RetainedTerminalStore>,
        retired: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl crate::ShellProcess for RetirementProbe {
        async fn wait(&self) -> Result<Option<i32>, String> {
            Ok(Some(0))
        }
        async fn output(&self) -> Result<crate::ShellProcessOutput, String> {
            Ok(crate::ShellProcessOutput::default())
        }
        async fn kill(&self) -> Result<(), String> {
            Ok(())
        }
        fn retire(&self) {
            if let Some(store) = self.store.upgrade() {
                assert!(
                    store.registry.try_lock().is_some(),
                    "retirement must run outside the registry lock"
                );
            }
            self.retired
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    fn completed_terminal(
        session_id: u32,
        process: crate::ShellProcessHandle,
        log_path: PathBuf,
    ) -> RetainedTerminal {
        RetainedTerminal {
            session_id,
            launch_id: uuid::Uuid::new_v4(),
            started_at_ms: 0,
            backend: RetainedTerminalBackend::Delegated(process),
            drain_lock: Arc::default(),
            cwd: "/repo".into(),
            command: "completed".into(),
            log_path,
            read_offset: 0,
            status: RetainedTerminalStatus::Completed,
            exit_code: Some(0),
            duration_ms: Some(1),
            shell_state: RetainedShellState::default(),
            termination_reason: Some("completed".into()),
            timeout: RetainedTerminalTimeout {
                requested_seconds: 120,
                granted_ms: 120_000,
                deadline_limited: false,
            },
        }
    }

    #[tokio::test]
    async fn presentation_tail_is_bounded_launch_scoped_and_does_not_drain() {
        use crate::Tool;
        let state = ToolRuntimeState::new();
        let logs = tempfile::tempdir().unwrap();
        let session_id = state.allocate_terminal_session_id().unwrap();
        let process = Arc::new(RetirementProbe {
            store: Arc::downgrade(&state.retained_terminals),
            retired: std::sync::atomic::AtomicUsize::new(0),
        });
        let log = logs.path().join("tail");
        let output = format!("{}recent 🦀 output\n", "old\n".repeat(2000));
        std::fs::write(&log, &output).unwrap();
        let terminal = completed_terminal(session_id, process.clone(), log.clone());
        let launch = terminal.launch_id;
        assert!(state.track_retained_terminal(terminal.clone()));
        for limit in [0, 1, 2, 3, 4, 13, 4096, usize::MAX] {
            let tail = state
                .retained_terminal_tail(launch, limit)
                .unwrap()
                .unwrap();
            assert!(tail.len() <= limit.min(4096));
            assert!(output.ends_with(&tail));
            assert_eq!(state.retained_terminal(session_id).unwrap().read_offset, 0);
            assert!(state.retained_terminal_snapshots(1)[0].has_unread_output);
        }
        let mut ctx = crate::test_support::tool_context(logs.path());
        ctx.tool_runtime = state.clone();
        let inspected = crate::shell::ShellTool
            .execute(
                serde_json::json!({"action": "inspect", "session_id": session_id}),
                &ctx,
            )
            .await;
        assert!(!inspected.is_error);
        assert!(inspected.content.contains(&output));
        let offset = state.retained_terminal(session_id).unwrap().read_offset;
        assert_eq!(offset, output.len() as u64);
        assert!(
            state
                .retained_terminal_tail(launch, 4096)
                .unwrap()
                .unwrap()
                .ends_with("recent 🦀 output\n")
        );
        assert_eq!(
            state.retained_terminal(session_id).unwrap().read_offset,
            offset
        );
        state.remove_retained_terminal(&terminal).unwrap();
        state
            .retained_terminals
            .registry
            .lock()
            .reserved_ids
            .insert(session_id);
        std::fs::write(&log, "successor").unwrap();
        let successor = completed_terminal(session_id, process, log);
        assert_ne!(successor.launch_id, launch);
        assert!(state.track_retained_terminal(successor.clone()));
        assert_eq!(state.retained_terminal_tail(launch, 4096).unwrap(), None);
        assert_eq!(
            state
                .retained_terminal_tail(successor.launch_id, 4096)
                .unwrap()
                .as_deref(),
            Some("successor")
        );
        std::fs::write(&successor.log_path, [0xff; 8192]).unwrap();
        for limit in [1, 2, 3, 4096] {
            assert!(
                state
                    .retained_terminal_tail(successor.launch_id, limit)
                    .unwrap()
                    .unwrap()
                    .len()
                    <= limit
            );
            assert_eq!(state.retained_terminal(session_id).unwrap().read_offset, 0);
        }
    }

    #[test]
    fn capacity_eviction_removal_and_store_drop_retire_original_launches_outside_locks() {
        use std::sync::atomic::Ordering;
        let state = ToolRuntimeState::new();
        let logs = tempfile::tempdir().unwrap();
        let mut probes = Vec::new();
        let mut ids = Vec::new();
        for index in 0..MAX_RETAINED_TERMINALS {
            let id = state.allocate_terminal_session_id().unwrap();
            let probe = Arc::new(RetirementProbe {
                store: Arc::downgrade(&state.retained_terminals),
                retired: std::sync::atomic::AtomicUsize::new(0),
            });
            let log = logs.path().join(index.to_string());
            std::fs::write(&log, "output").unwrap();
            assert!(state.track_retained_terminal(completed_terminal(id, probe.clone(), log)));
            probes.push(probe);
            ids.push(id);
        }
        // The 33rd admission evicts a completed record, not its successor.
        let reserved = state.allocate_terminal_session_id().unwrap();
        assert_eq!(probes[0].retired.load(Ordering::SeqCst), 1);
        assert!(!logs.path().join("0").exists());
        state.release_terminal_session_id(reserved);
        state
            .retained_terminals
            .registry
            .lock()
            .reserved_ids
            .insert(ids[0]);
        let successor = Arc::new(RetirementProbe {
            store: Arc::downgrade(&state.retained_terminals),
            retired: std::sync::atomic::AtomicUsize::new(0),
        });
        assert!(state.track_retained_terminal(completed_terminal(
            ids[0],
            successor.clone(),
            logs.path().join("successor")
        )));
        assert_eq!(successor.retired.load(Ordering::SeqCst), 0);
        let successor_record = state.retained_terminal(ids[0]).unwrap();
        state.remove_retained_terminal(&successor_record).unwrap();
        assert_eq!(successor.retired.load(Ordering::SeqCst), 1);
        assert!(state.remove_retained_terminal(&successor_record).is_none());
        assert_eq!(probes[0].retired.load(Ordering::SeqCst), 1);
        drop(state);
        assert!(
            probes
                .iter()
                .all(|probe| probe.retired.load(Ordering::SeqCst) == 1)
        );
        assert_eq!(successor.retired.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn held_inspection_cannot_follow_a_reused_numeric_id() {
        use crate::Tool;
        let state = ToolRuntimeState::new();
        let logs = tempfile::tempdir().unwrap();
        let session_id = state.allocate_terminal_session_id().unwrap();
        let process = Arc::new(RetirementProbe {
            store: Arc::downgrade(&state.retained_terminals),
            retired: std::sync::atomic::AtomicUsize::new(0),
        });
        let original_log = logs.path().join("original");
        std::fs::write(&original_log, "original output").unwrap();
        assert!(state.track_retained_terminal(completed_terminal(
            session_id,
            process,
            original_log
        )));
        let original = state.retained_terminal(session_id).unwrap();
        let lock = original.drain_lock.clone();
        let held = lock.lock().await;
        let mut ctx = crate::test_support::tool_context(logs.path());
        ctx.tool_runtime = state.clone();
        let inspection = crate::shell::ShellTool.execute(
            serde_json::json!({"action":"inspect", "session_id":session_id}),
            &ctx,
        );
        tokio::pin!(inspection);
        std::future::poll_fn(|cx| {
            assert!(std::future::Future::poll(inspection.as_mut(), cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
        state.remove_retained_terminal(&original).unwrap();
        state
            .retained_terminals
            .registry
            .lock()
            .reserved_ids
            .insert(session_id);
        let successor = Arc::new(RetirementProbe {
            store: Arc::downgrade(&state.retained_terminals),
            retired: std::sync::atomic::AtomicUsize::new(0),
        });
        let successor_log = logs.path().join("successor");
        std::fs::write(&successor_log, "successor output").unwrap();
        assert!(state.track_retained_terminal(completed_terminal(
            session_id,
            successor,
            successor_log
        )));
        drop(held);
        let result = inspection.await;
        assert!(
            !result.content.contains("successor output"),
            "an admitted inspection must not retarget a successor: {}",
            result.content
        );
        assert!(result.is_error, "the inspected launch has retired");
        state.finish_retained_terminal(
            &original,
            RetainedTerminalStatus::Failed,
            Some(7),
            99,
            "late completion",
        );
        state.update_retained_terminal_shell_state(
            &original,
            RetainedShellState {
                new_cwd: Some("/wrong".into()),
                ..RetainedShellState::default()
            },
        );
        assert!(!state.advance_terminal_output(&original, 0, 1));
        assert!(state.remove_retained_terminal(&original).is_none());
        let successor = state.retained_terminal(session_id).unwrap();
        assert_eq!(successor.status, RetainedTerminalStatus::Completed);
        assert_eq!(successor.exit_code, Some(0));
        assert_eq!(successor.read_offset, 0);
        assert_eq!(successor.shell_state, RetainedShellState::default());
    }

    #[test]
    fn terminal_ids_are_reserved_until_capacity_or_release() {
        let state = ToolRuntimeState::new();
        let ids = (0..MAX_RETAINED_TERMINALS)
            .map(|_| state.allocate_terminal_session_id().expect("reserved ID"))
            .collect::<HashSet<_>>();
        assert_eq!(ids.len(), MAX_RETAINED_TERMINALS);
        assert!(ids.iter().all(|id| (1_000..100_000).contains(id)));
        assert!(state.allocate_terminal_session_id().is_none());

        let released = *ids.iter().next().unwrap();
        state.release_terminal_session_id(released);
        assert!(state.allocate_terminal_session_id().is_some());
    }

    #[test]
    fn terminal_snapshots_prioritize_live_sessions() {
        let state = ToolRuntimeState::new();
        let tempdir = tempfile::tempdir().expect("terminal logs");
        for index in 0..6 {
            let session_id = state.allocate_terminal_session_id().expect("terminal ID");
            let log_path = tempdir.path().join(format!("completed-{index}.log"));
            std::fs::write(&log_path, []).expect("completed log");
            assert!(state.track_retained_terminal(RetainedTerminal {
                session_id,
                launch_id: uuid::Uuid::new_v4(),
                started_at_ms: index,
                backend: RetainedTerminalBackend::Native(u32::MAX),
                drain_lock: Arc::default(),
                cwd: "/repo".to_string(),
                command: format!("completed {index}"),
                log_path,
                read_offset: 0,
                status: RetainedTerminalStatus::Completed,
                exit_code: Some(0),
                duration_ms: Some(1),
                shell_state: RetainedShellState::default(),
                termination_reason: Some("completed".to_string()),
                timeout: RetainedTerminalTimeout {
                    requested_seconds: 120,
                    granted_ms: 120_000,
                    deadline_limited: false,
                },
            }));
        }
        let live_id = state
            .allocate_terminal_session_id()
            .expect("live terminal ID");
        let live_log = tempdir.path().join("live.log");
        std::fs::write(&live_log, b"pending").expect("live log");
        assert!(state.track_retained_terminal(RetainedTerminal {
            session_id: live_id,
            launch_id: uuid::Uuid::new_v4(),
            started_at_ms: 99,
            backend: RetainedTerminalBackend::Native(u32::MAX),
            drain_lock: Arc::default(),
            cwd: "/repo".to_string(),
            command: "cargo test --workspace".to_string(),
            log_path: live_log,
            read_offset: 0,
            status: RetainedTerminalStatus::Running,
            exit_code: None,
            duration_ms: None,
            shell_state: RetainedShellState::default(),
            termination_reason: None,
            timeout: RetainedTerminalTimeout {
                requested_seconds: 120,
                granted_ms: 120_000,
                deadline_limited: false,
            },
        }));

        let snapshots = state.retained_terminal_snapshots(4);
        assert_eq!(snapshots.len(), 4);
        assert_eq!(snapshots[0].session_id, live_id);
        assert_eq!(snapshots[0].status, RetainedTerminalStatus::Running);

        state.finish_retained_terminal(
            &state.retained_terminal(live_id).unwrap(),
            RetainedTerminalStatus::Completed,
            Some(0),
            1,
            "completed",
        );
    }
}
