use cersei_agent::{
    HistoryCheckpointEvent,
    events::{ContextSnapshot, TreeNavigationOutcome},
};
use cersei_memory::SessionProjectionSnapshot;

use super::super::App;

impl App {
    pub(super) fn handle_context_snapshot(&mut self, snapshot: &ContextSnapshot) {
        self.state.stats.update_context_snapshot(snapshot);
        self.state.request_redraw();
    }

    pub(super) fn handle_history_checkpoint(&mut self, checkpoint: &HistoryCheckpointEvent) {
        self.state.apply_history_checkpoint(checkpoint);
    }

    pub(super) fn handle_context_projection(
        &mut self,
        projection: &SessionProjectionSnapshot,
        usage: &cersei_agent::context_analyzer::PromptTokenUsage,
        context_window: u64,
    ) {
        self.apply_live_session_projection(projection, usage, context_window);
    }

    pub(super) fn handle_tree_navigation_finished(&mut self, outcome: &TreeNavigationOutcome) {
        let stream_rewind_prompt = self.take_stream_rewind_prompt();
        let was_stream_rewind = stream_rewind_prompt.is_some();
        match outcome {
            TreeNavigationOutcome::Succeeded {
                projection,
                editor_text,
            } => {
                self.apply_session_projection(projection);
                if let Some(editor_text) =
                    editor_text.as_deref().or(stream_rewind_prompt.as_deref())
                {
                    self.state.restore_prompt_text(editor_text);
                }
                let status = if was_stream_rewind {
                    "Stream rewound"
                } else {
                    "Tree branch selected"
                };
                self.state.view.finish_stream(status);
                self.state.set_status(status);
            }
            TreeNavigationOutcome::Cancelled => {
                self.state.view.finish_stream("Operation aborted");
                self.state.set_status("Operation aborted");
            }
            TreeNavigationOutcome::Failed(message) => {
                self.state.fail_stream(message);
            }
        }
    }
}
