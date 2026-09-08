use mimir_tools::{ToolDisplayKind, ToolOutputProfile, ToolPreviewPolicy};

use crate::state::{SubagentToolInput, ToolCall, ToolStatus};

use super::super::{metadata::file_change_profile, shell_activity::shell_activity};
use super::{ToolDetailPolicy, ToolOutputMode};

fn has_retrieval_rows(tool: &ToolCall) -> bool {
    matches!(
        tool.output_profile.as_ref(),
        Some(ToolOutputProfile::Retrieval(profile)) if !profile.anchors.is_empty()
    )
}

pub(super) fn detail_policy(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> ToolDetailPolicy {
    if kind == ToolDisplayKind::Agent
        && let Some(policy) = agent_detail_policy(tool, output_mode)
    {
        return policy;
    }
    if let Some(policy) = structured_detail_policy(tool, kind, output_mode) {
        return policy;
    }
    if let Some(policy) = semantic_detail_policy(tool, kind, output_mode) {
        return policy;
    }
    preview_or_default(tool, output_mode)
}

fn structured_detail_policy(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> Option<ToolDetailPolicy> {
    if kind == ToolDisplayKind::FileRead && output_mode == ToolOutputMode::Preview {
        return Some(ToolDetailPolicy::Hidden);
    }
    if kind == ToolDisplayKind::FileChange && file_change_profile(tool).is_some() {
        return Some(ToolDetailPolicy::DefaultOutput);
    }
    if matches!(
        kind,
        ToolDisplayKind::FileContentSearch | ToolDisplayKind::FilePathSearch
    ) && has_retrieval_rows(tool)
    {
        return Some(ToolDetailPolicy::SearchResults);
    }
    None
}

fn semantic_detail_policy(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> Option<ToolDetailPolicy> {
    match kind {
        ToolDisplayKind::Web => Some(web_detail_policy(tool, output_mode)),
        ToolDisplayKind::ImageView | ToolDisplayKind::Plan if tool.status != ToolStatus::Error => {
            Some(ToolDetailPolicy::Hidden)
        }
        ToolDisplayKind::UserRequest => Some(ToolDetailPolicy::Hidden),
        ToolDisplayKind::Shell
            if output_mode == ToolOutputMode::Preview && shell_activity(tool, kind).is_some() =>
        {
            Some(ToolDetailPolicy::Hidden)
        }
        _ => None,
    }
}

fn agent_detail_policy(tool: &ToolCall, output_mode: ToolOutputMode) -> Option<ToolDetailPolicy> {
    if tool.status == ToolStatus::Done
        && matches!(
            tool.input.subagent,
            Some(SubagentToolInput::Launch {
                background: true,
                ..
            })
        )
    {
        return Some(ToolDetailPolicy::Hidden);
    }
    if matches!(tool.input.subagent, Some(SubagentToolInput::Result { .. })) {
        return Some(
            if (output_mode == ToolOutputMode::Full || tool.status == ToolStatus::Error)
                && tool.status.is_finished()
            {
                ToolDetailPolicy::DefaultOutput
            } else {
                ToolDetailPolicy::Hidden
            },
        );
    }
    if !tool.status.is_finished() {
        return None;
    }
    matches!(
        tool.input.subagent,
        Some(SubagentToolInput::Launch {
            background: false,
            ..
        })
    )
    .then_some(ToolDetailPolicy::DefaultOutput)
}

fn web_detail_policy(tool: &ToolCall, output_mode: ToolOutputMode) -> ToolDetailPolicy {
    if output_mode == ToolOutputMode::Preview && tool.name == mimir_tools::tool_names::WEB_FETCH {
        ToolDetailPolicy::Hidden
    } else if output_mode == ToolOutputMode::Preview
        && tool.input.query.is_some()
        && tool.status == ToolStatus::Done
    {
        ToolDetailPolicy::WebSearchSummary
    } else {
        preview_or_default(tool, output_mode)
    }
}

fn preview_or_default(tool: &ToolCall, output_mode: ToolOutputMode) -> ToolDetailPolicy {
    if output_mode == ToolOutputMode::Preview
        && tool.status != ToolStatus::Error
        && tool.presentation.preview == ToolPreviewPolicy::Compact
    {
        ToolDetailPolicy::Hidden
    } else {
        ToolDetailPolicy::DefaultOutput
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_tools::{
        FileChangeProfile, RetrievalAnchor, RetrievalProfile, ToolDisplayKind, ToolPresentation,
        ToolPreviewPolicy,
    };
    use serde_json::{Value, json};

    fn tool(kind: ToolDisplayKind, status: ToolStatus, preview: ToolPreviewPolicy) -> ToolCall {
        tool_with_input("test_tool", kind, status, preview, &Value::Null)
    }

    fn tool_with_input(
        name: &str,
        kind: ToolDisplayKind,
        status: ToolStatus,
        preview: ToolPreviewPolicy,
        input: &Value,
    ) -> ToolCall {
        let mut tool = ToolCall::running(
            "policy-test",
            name,
            input,
            ToolPresentation::new(kind, name).with_preview(preview),
        );
        tool.status = status;
        tool
    }

    #[test]
    fn detail_policy_matrix_preserves_preview_full_and_error_visibility() {
        let file_read = tool(
            ToolDisplayKind::FileRead,
            ToolStatus::Done,
            ToolPreviewPolicy::Full,
        );
        assert_eq!(
            detail_policy(
                &file_read,
                ToolDisplayKind::FileRead,
                ToolOutputMode::Preview
            ),
            ToolDetailPolicy::Hidden
        );
        assert_eq!(
            detail_policy(&file_read, ToolDisplayKind::FileRead, ToolOutputMode::Full),
            ToolDetailPolicy::DefaultOutput
        );

        let compact = tool(
            ToolDisplayKind::Generic,
            ToolStatus::Done,
            ToolPreviewPolicy::Compact,
        );
        assert_eq!(
            detail_policy(&compact, ToolDisplayKind::Generic, ToolOutputMode::Preview),
            ToolDetailPolicy::Hidden
        );
        let error = tool(
            ToolDisplayKind::Generic,
            ToolStatus::Error,
            ToolPreviewPolicy::Compact,
        );
        assert_eq!(
            detail_policy(&error, ToolDisplayKind::Generic, ToolOutputMode::Preview),
            ToolDetailPolicy::DefaultOutput
        );
    }

    #[test]
    fn agent_retrieval_and_file_change_detail_policies_are_distinct() {
        let mut foreground_agent = tool(
            ToolDisplayKind::Agent,
            ToolStatus::Done,
            ToolPreviewPolicy::Compact,
        );
        foreground_agent.input.subagent = Some(SubagentToolInput::Launch {
            agent: Some("explore".to_string()),
            description: Some("inspect".to_string()),
            handle: None,
            background: false,
        });
        let mut background_agent = foreground_agent.clone();
        background_agent.input.subagent = Some(SubagentToolInput::Launch {
            agent: Some("explore".to_string()),
            description: Some("inspect".to_string()),
            handle: None,
            background: true,
        });

        let mut retrieval = tool(
            ToolDisplayKind::FileContentSearch,
            ToolStatus::Done,
            ToolPreviewPolicy::Full,
        );
        retrieval.output_profile = Some(ToolOutputProfile::Retrieval(RetrievalProfile {
            subject: "needle".to_string(),
            total: Some(1),
            shown: Some(1),
            anchors: vec![RetrievalAnchor {
                label: None,
                read_path: Some("src/lib.rs".to_string()),
                start_line: Some(1),
                end_line: Some(1),
            }],
        }));

        let mut file_change = tool(
            ToolDisplayKind::FileChange,
            ToolStatus::Done,
            ToolPreviewPolicy::Compact,
        );
        file_change.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile {
            files: Vec::new(),
        }));

        let cases = [
            (
                "foreground agent result",
                &foreground_agent,
                ToolDisplayKind::Agent,
                ToolOutputMode::Preview,
                ToolDetailPolicy::DefaultOutput,
            ),
            (
                "background launch",
                &background_agent,
                ToolDisplayKind::Agent,
                ToolOutputMode::Full,
                ToolDetailPolicy::Hidden,
            ),
            (
                "retrieval rows",
                &retrieval,
                ToolDisplayKind::FileContentSearch,
                ToolOutputMode::Preview,
                ToolDetailPolicy::SearchResults,
            ),
            (
                "structured file change",
                &file_change,
                ToolDisplayKind::FileChange,
                ToolOutputMode::Preview,
                ToolDetailPolicy::DefaultOutput,
            ),
        ];
        for (label, tool, kind, mode, expected) in cases {
            assert_eq!(detail_policy(tool, kind, mode), expected, "{label}");
        }
    }

    #[test]
    fn web_and_shell_detail_policies_cover_preview_and_full_modes() {
        let web_search = tool_with_input(
            "web_search",
            ToolDisplayKind::Web,
            ToolStatus::Done,
            ToolPreviewPolicy::Full,
            &json!({ "query": "rust" }),
        );
        let web_fetch = tool_with_input(
            mimir_tools::tool_names::WEB_FETCH,
            ToolDisplayKind::Web,
            ToolStatus::Done,
            ToolPreviewPolicy::Full,
            &json!({ "url": "https://example.com" }),
        );
        let shell = tool_with_input(
            mimir_tools::tool_names::SHELL,
            ToolDisplayKind::Shell,
            ToolStatus::Done,
            ToolPreviewPolicy::Full,
            &json!({ "command": "ls src" }),
        );
        let cases = [
            (
                "web search summary",
                &web_search,
                ToolDisplayKind::Web,
                ToolOutputMode::Preview,
                ToolDetailPolicy::WebSearchSummary,
            ),
            (
                "web search full",
                &web_search,
                ToolDisplayKind::Web,
                ToolOutputMode::Full,
                ToolDetailPolicy::DefaultOutput,
            ),
            (
                "web fetch preview",
                &web_fetch,
                ToolDisplayKind::Web,
                ToolOutputMode::Preview,
                ToolDetailPolicy::Hidden,
            ),
            (
                "shell exploration preview",
                &shell,
                ToolDisplayKind::Shell,
                ToolOutputMode::Preview,
                ToolDetailPolicy::Hidden,
            ),
            (
                "shell exploration full",
                &shell,
                ToolDisplayKind::Shell,
                ToolOutputMode::Full,
                ToolDetailPolicy::DefaultOutput,
            ),
        ];
        for (label, tool, kind, mode, expected) in cases {
            assert_eq!(detail_policy(tool, kind, mode), expected, "{label}");
        }
    }

    #[test]
    fn image_plan_and_user_request_policies_cover_success_and_error_states() {
        for kind in [ToolDisplayKind::ImageView, ToolDisplayKind::Plan] {
            let done = tool(kind, ToolStatus::Done, ToolPreviewPolicy::Full);
            let error = tool(kind, ToolStatus::Error, ToolPreviewPolicy::Compact);
            assert_eq!(
                detail_policy(&done, kind, ToolOutputMode::Full),
                ToolDetailPolicy::Hidden,
                "{kind:?} success"
            );
            assert_eq!(
                detail_policy(&error, kind, ToolOutputMode::Preview),
                ToolDetailPolicy::DefaultOutput,
                "{kind:?} error"
            );
        }

        let user_request = tool(
            ToolDisplayKind::UserRequest,
            ToolStatus::Error,
            ToolPreviewPolicy::Compact,
        );
        assert_eq!(
            detail_policy(
                &user_request,
                ToolDisplayKind::UserRequest,
                ToolOutputMode::Full
            ),
            ToolDetailPolicy::Hidden
        );
    }
}
