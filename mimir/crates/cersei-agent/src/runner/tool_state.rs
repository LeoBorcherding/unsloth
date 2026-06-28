use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};

use cersei_tools::ToolContext;
use cersei_types::Message;
use tokio_util::sync::CancellationToken;

use crate::Agent;

use super::{
    context::{ContextVisibilityState, VisibleAnchoredRead, context_visibility_from_details},
    tool_result_guards::tool_path_key,
};

pub(super) type VisibleAnchorWordsByPath = HashMap<String, HashSet<String>>;

pub(super) struct ToolExecutionState {
    pub(super) tool_ctx: ToolContext,
    pub(super) visible_anchor_words: VisibleAnchorWordsByPath,
    pub(super) tool_error_counts: HashMap<String, u32>,
    pub(super) plan_submitted: bool,
}

impl ToolExecutionState {
    pub(super) fn new(agent: &Agent, cancel_token: CancellationToken) -> Self {
        let working_dir = agent.runtime.working_dir.clone();
        let messages = agent.conversation.messages.lock();
        let plan_submitted = has_prior_plan_submission(&messages);
        let visible_anchor_words = visible_anchor_words_from_history(&messages, &working_dir);
        drop(messages);

        Self {
            tool_ctx: ToolContext {
                working_dir,
                session_id: agent
                    .conversation
                    .session_id
                    .clone()
                    .expect("agent session id is assigned during build"),
                permission_scope_id: agent.runtime.permission_scope_id.clone(),
                cancel_token,
                permissions: Arc::clone(&agent.runtime.permission_policy),
                permission_grants: agent.runtime.permission_grants.clone(),
                task_store: agent.runtime.task_store.clone(),
                tool_runtime: agent.runtime.tool_runtime.clone(),
                mcp_manager: agent.integrations.mcp_manager.clone(),
                extensions: cersei_tools::Extensions::default(),
            },
            visible_anchor_words,
            tool_error_counts: HashMap::new(),
            plan_submitted,
        }
    }

    pub(super) fn set_visible_anchored_reads(&mut self, reads: &[VisibleAnchoredRead]) {
        self.visible_anchor_words.clear();
        for read in reads {
            let key = tool_path_key(&read.path, &self.tool_ctx.working_dir);
            self.visible_anchor_words
                .entry(key)
                .or_insert_with(|| read.anchor_words.clone());
        }
    }

    pub(super) fn set_visible_full_file_reads(&self, reads: &[cersei_tools::VisibleFullFileRead]) {
        self.tool_ctx
            .tool_runtime
            .set_visible_full_file_reads(&self.tool_ctx.session_id, reads.iter().cloned());
    }
}

fn has_prior_plan_submission(messages: &[Message]) -> bool {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .any(|result| {
            result.tool_name == cersei_tools::tool_names::SUBMIT_PLAN
                && !result.is_error
                && cersei_tools::submit_plan::proposal_from_details(&result.details).is_some()
        })
}

fn visible_anchor_words_from_history(
    messages: &[Message],
    working_dir: &Path,
) -> VisibleAnchorWordsByPath {
    let mut visible = VisibleAnchorWordsByPath::new();
    let mut seen_paths = HashSet::new();
    for result in messages.iter().filter_map(Message::as_tool_result).rev() {
        if result.is_error || result.tool_name != cersei_tools::tool_names::READ_FILE {
            continue;
        }
        let Some(visibility) = context_visibility_from_details(&result.details) else {
            continue;
        };
        if visibility.state != ContextVisibilityState::Full || !visibility.anchors_available {
            continue;
        }
        let anchor_words_by_path =
            super::context::visible_anchor_words_by_path(&result.display_content_text());
        for span in visibility
            .source_spans
            .into_iter()
            .filter(|span| span.anchors_available)
        {
            let key = tool_path_key(&span.path, working_dir);
            if seen_paths.contains(&key) {
                continue;
            }
            let Some(anchor_words) = anchor_words_by_path.get(&span.path) else {
                continue;
            };
            if !anchor_words.is_empty() {
                seen_paths.insert(key.clone());
                visible.insert(key, anchor_words.clone());
            }
        }
    }
    visible
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};

    struct NoopProvider;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            128_000
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            unreachable!("tool-state tests never call the provider")
        }
    }

    #[test]
    fn set_visible_anchored_reads_keeps_newest_normalized_path() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "new\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(NoopProvider)
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let mut state = ToolExecutionState::new(&agent, CancellationToken::new());

        state.set_visible_anchored_reads(&[
            VisibleAnchoredRead {
                path: "src/lib.rs".to_string(),
                tool_call_id: "edit-new".to_string(),
                content_fingerprint: "new".to_string(),
                visible_fingerprint: "new".to_string(),
                anchor_words: HashSet::from(["New".to_string()]),
            },
            VisibleAnchoredRead {
                path: file.to_string_lossy().into_owned(),
                tool_call_id: "read-old".to_string(),
                content_fingerprint: "old".to_string(),
                visible_fingerprint: "old".to_string(),
                anchor_words: HashSet::from(["Old".to_string()]),
            },
        ]);

        let key = tool_path_key(file.to_string_lossy().as_ref(), &state.tool_ctx.working_dir);
        assert_eq!(
            state.visible_anchor_words.get(&key),
            Some(&HashSet::from(["New".to_string()]))
        );
    }
}
