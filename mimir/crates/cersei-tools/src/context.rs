use crate::runtime_state::ToolRuntimeState;
use cersei_types::SessionMode;
use std::path::PathBuf;
use std::sync::Arc;

use std::time::Duration;
use tokio::time::Instant;

// ─── Tool context ────────────────────────────────────────────────────────────

/// Immutable monotonic deadline granted to one tool invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvocationDeadline {
    deadline: Instant,
}

impl InvocationDeadline {
    /// Creates a deadline from an absolute monotonic instant.
    #[must_use]
    pub fn new(deadline: Instant) -> Self {
        Self { deadline }
    }

    /// Returns the absolute monotonic deadline.
    #[must_use]
    pub const fn instant(self) -> Instant {
        self.deadline
    }

    /// Returns time remaining, saturated at zero.
    #[must_use]
    pub fn remaining(self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }
}

#[derive(Clone)]
pub struct ToolContext {
    pub working_dir: PathBuf,
    pub session_id: String,
    pub cancel_token: tokio_util::sync::CancellationToken,
    // Rust guideline compliant 2026-02-21
    /// Parent model tool-call identifier for this specific invocation.
    pub tool_call_id: Option<String>,

    /// Deadline granted to this invocation, when the parent run is bounded.
    pub invocation_deadline: Option<InvocationDeadline>,
    /// Coarse mode captured for this request/tool invocation.
    pub session_mode: SessionMode,
    pub tool_runtime: ToolRuntimeState,
    pub extensions: Extensions,
}

/// Type-map for injecting custom data into the tool context.
#[derive(Clone, Default)]
pub struct Extensions {
    data: Arc<dashmap::DashMap<std::any::TypeId, Arc<dyn std::any::Any + Send + Sync>>>,
}

impl Extensions {
    pub fn insert<T: Send + Sync + 'static>(&self, val: T) {
        self.data.insert(std::any::TypeId::of::<T>(), Arc::new(val));
    }

    #[must_use]
    pub fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.data
            .get(&std::any::TypeId::of::<T>())
            .and_then(|v| Arc::clone(v.value()).downcast::<T>().ok())
    }
}
