use cersei_mcp::McpManager;
use std::path::PathBuf;
use std::sync::Arc;

use crate::runtime_state::ToolRuntimeState;
use crate::{permissions, tasks};

// ─── Tool context ────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct ToolContext {
    pub working_dir: PathBuf,
    pub session_id: String,
    pub permission_scope_id: String,
    pub cancel_token: tokio_util::sync::CancellationToken,
    pub permissions: Arc<dyn permissions::PermissionPolicy>,
    pub permission_grants: permissions::PermissionGrantStore,
    pub task_store: tasks::TaskStore,
    pub tool_runtime: ToolRuntimeState,
    pub mcp_manager: Option<Arc<McpManager>>,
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
