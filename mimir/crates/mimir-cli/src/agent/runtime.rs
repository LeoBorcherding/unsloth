use crate::session::SessionConfig;

const MIMIR_RUNTIME_DEFAULT_TOOL_RESULT_BUDGET: usize = 50_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MimirRuntimeOptions {
    pub(super) tool_result_budget: Option<usize>,
}

impl MimirRuntimeOptions {
    fn for_session(_session: &SessionConfig) -> Self {
        Self {
            tool_result_budget: None,
        }
    }

    pub(super) fn apply_to(self, mut builder: cersei::AgentBuilder) -> cersei::AgentBuilder {
        if let Some(tool_result_budget) = self.tool_result_budget {
            builder = builder.tool_result_budget(tool_result_budget);
        }
        builder
    }

    pub(super) fn effective_tool_result_budget(self) -> usize {
        self.tool_result_budget
            .unwrap_or(MIMIR_RUNTIME_DEFAULT_TOOL_RESULT_BUDGET)
    }

}

pub(super) fn mimir_runtime_options(session: &SessionConfig) -> MimirRuntimeOptions {
    MimirRuntimeOptions::for_session(session)
}

pub(super) const fn mimir_permission_policy() -> cersei::tools::permissions::AllowAll {
    cersei::tools::permissions::AllowAll
}
