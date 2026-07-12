use cersei_tools::{Tool, ToolContext};

use crate::plan_worker::PlanWorker;

use crate::turn_mode::tool_policy::ModelRequestKind;
use crate::turn_mode::{
    ModeSelection, TurnMode,
    spec::{WriteBoundary, build_mode_spec},
    tool_policy as turn_tool_policy,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolInvocationOrigin {
    Model,
    User,
}

pub(super) fn availability_denial(
    selection: &ModeSelection,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
    request_kind: ModelRequestKind,

    ctx: &ToolContext,
) -> Option<String> {
    match origin {
        ToolInvocationOrigin::Model => {
            let has_existing_plan = ctx.tool_runtime.plan_file(&ctx.session_id).is_some();
            if turn_tool_policy::model_visible_tool(
                selection,
                tool,
                has_existing_plan,
                request_kind,
            ) {
                None
            } else if !tool.is_available() {
                Some(format!("Tool '{}' is unavailable", tool.name()))
            } else {
                Some(format!(
                    "Tool '{}' is not visible in {} mode",
                    tool.name(),
                    selection.session_mode().as_str()
                ))
            }
        }
        ToolInvocationOrigin::User => {
            if tool.is_available() {
                None
            } else {
                Some(format!("Tool '{}' is unavailable", tool.name()))
            }
        }
    }
}

pub(super) fn model_plan_mode_denial(
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    tool: &dyn Tool,
    tool_input: &serde_json::Value,
) -> Option<String> {
    if origin != ToolInvocationOrigin::Model {
        return None;
    }
    PlanWorker::model_tool_denial(ctx, tool, tool_input)
}
pub(super) fn model_execution_denial(
    agent: &crate::Agent,
    selection: &ModeSelection,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    tool_input: &serde_json::Value,
    request_kind: ModelRequestKind,
) -> Option<String> {
    if origin != ToolInvocationOrigin::Model {
        return None;
    }

    let has_existing_plan = ctx.tool_runtime.plan_file(&ctx.session_id).is_some();
    if !turn_tool_policy::model_visible_tool(selection, tool, has_existing_plan, request_kind) {
        return Some(format!(
            "Tool '{}' is not visible in {} mode",
            tool.name(),
            selection.session_mode().as_str()
        ));
    }

    let write_boundary = selection
        .single_mode()
        .and_then(TurnMode::build_submode)
        .map(|mode| build_mode_spec(mode).capabilities.writes);
    if write_boundary == Some(WriteBoundary::BrainstormSpec)
        && matches!(
            tool.name(),
            cersei_tools::tool_names::CREATE | cersei_tools::tool_names::EDIT_FILE
        )
    {
        let expected_path = super::request::brainstorm_spec_path(agent, &ctx.session_id);
        if !invocation_writes_only(tool.name(), tool_input, &ctx.working_dir, &expected_path) {
            return Some("Brainstorm mode may write only its generated spec file".to_string());
        }
    }

    PlanWorker::model_tool_denial(ctx, tool, tool_input)
}

pub(super) fn model_plan_mode_input_error(
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> Option<String> {
    if origin != ToolInvocationOrigin::Model
        || !ctx.tool_runtime.is_plan_mode(&ctx.session_id)
        || tool_name != cersei_tools::tool_names::EDIT_FILE
        || ctx.tool_runtime.plan_file(&ctx.session_id).is_none()
    {
        return None;
    }

    cersei_tools::anchor_edit::input_error(tool_input)
}

pub(crate) fn invocation_writes_only(
    tool_name: &str,
    input: &serde_json::Value,
    working_dir: &std::path::Path,
    expected_path: impl AsRef<std::path::Path>,
) -> bool {
    let paths = match tool_name {
        cersei_tools::tool_names::CREATE => input
            .get("path")
            .and_then(serde_json::Value::as_str)
            .map(|path| vec![path]),
        cersei_tools::tool_names::EDIT_FILE => input
            .get("files")
            .and_then(serde_json::Value::as_array)
            .filter(|files| !files.is_empty())
            .and_then(|files| {
                files
                    .iter()
                    .map(|file| file.get("path").and_then(serde_json::Value::as_str))
                    .collect::<Option<Vec<_>>>()
            }),
        _ => None,
    };
    let Some(paths) = paths else {
        return false;
    };
    let expected = cersei_tools::tool_primitives::fs::resolve_path(expected_path, working_dir);
    paths
        .into_iter()
        .all(|path| cersei_tools::tool_primitives::fs::resolve_path(path, working_dir) == expected)
}

#[cfg(test)]
mod tests {
    use super::invocation_writes_only;
    use serde_json::json;

    #[test]
    fn writable_artifact_guard_requires_exact_normalized_create_path() {
        let root = std::env::temp_dir().join("mimir-mode-policy");
        let expected = root.join(".mimir/specs/session.md");

        assert!(invocation_writes_only(
            cersei_tools::tool_names::CREATE,
            &json!({ "path": ".mimir/specs/../specs/session.md" }),
            &root,
            &expected,
        ));
        assert!(!invocation_writes_only(
            cersei_tools::tool_names::CREATE,
            &json!({ "path": ".mimir/specs/other.md" }),
            &root,
            &expected,
        ));
        assert!(!invocation_writes_only(
            cersei_tools::tool_names::CREATE,
            &json!({}),
            &root,
            &expected,
        ));
    }

    #[test]
    fn writable_artifact_guard_rejects_mixed_or_malformed_edit_paths() {
        let root = std::env::temp_dir().join("mimir-mode-policy");
        let expected = root.join(".mimir/plans/session.md");

        assert!(invocation_writes_only(
            cersei_tools::tool_names::EDIT_FILE,
            &json!({ "files": [{ "path": expected }, { "path": ".mimir/plans/session.md" }] }),
            &root,
            &expected,
        ));
        assert!(!invocation_writes_only(
            cersei_tools::tool_names::EDIT_FILE,
            &json!({ "files": [{ "path": ".mimir/plans/session.md" }, { "path": "src/lib.rs" }] }),
            &root,
            &expected,
        ));
        assert!(!invocation_writes_only(
            cersei_tools::tool_names::EDIT_FILE,
            &json!({ "files": [] }),
            &root,
            &expected,
        ));
    }
}
