use cersei_tools::Tool;

use crate::{SessionMode, plan_worker::PlanWorker};
use cersei_types::SelectedMode;
/// Selects the canonical model-visible tool policy for a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRequestKind {
    Ordinary,
    Finalization,
}

/// Returns whether the selected execution policy permits a model tool.
#[must_use]
pub fn model_visible_tool(
    selection: &SelectedMode,
    tool: &dyn Tool,
    has_existing_plan: bool,
    request_kind: ModelRequestKind,
    active_goal: bool,
) -> bool {
    if !tool.is_available() {
        return false;
    }

    let session_mode = selection.session_mode();
    let scope = tool.use_scope();
    if active_goal && request_kind == ModelRequestKind::Finalization {
        return session_mode == SessionMode::Build && scope == cersei_tools::ToolUseScope::GoalOnly;
    }
    if scope == cersei_tools::ToolUseScope::GoalOnly {
        return active_goal && session_mode == SessionMode::Build;
    }
    if session_mode == SessionMode::Build {
        return scope.visible_in_build_mode();
    }

    if request_kind == ModelRequestKind::Finalization {
        return session_mode == SessionMode::Plan
            && matches!(
                tool.name(),
                cersei_tools::tool_names::SUBMIT | cersei_tools::tool_names::INTERMEDIATE_ANSWER
            )
            && PlanWorker::tool_visible(tool, has_existing_plan);
    }

    if session_mode == SessionMode::Plan {
        return PlanWorker::tool_visible(tool, has_existing_plan);
    }

    false
}

/// Returns whether a model-originated invocation is allowed for this request.
#[must_use]
pub fn model_tool_invocation_allowed(
    selection: &SelectedMode,
    tool: &dyn Tool,
    has_existing_plan: bool,
    request_kind: ModelRequestKind,
    active_goal: bool,
) -> bool {
    if selection.session_mode() == SessionMode::Build
        && request_kind == ModelRequestKind::Finalization
        && !active_goal
    {
        return false;
    }
    model_visible_tool(
        selection,
        tool,
        has_existing_plan,
        request_kind,
        active_goal,
    )
}

#[cfg(test)]
mod tests {
    use crate::turn_mode::{BuildSubmode, ModeSelectionOrigin, TurnMode};
    use async_trait::async_trait;
    use cersei_tools::{
        PermissionLevel, ToolContext, ToolDisplayKind, ToolResult, ToolUseScope, tool_names,
    };
    use serde_json::Value;

    use super::*;

    fn selected(mode: TurnMode) -> SelectedMode {
        SelectedMode::new(mode, ModeSelectionOrigin::Requested)
    }

    struct NamedTool {
        name: &'static str,
        available: bool,
        scope: ToolUseScope,
        permission: PermissionLevel,
    }

    #[async_trait]
    impl Tool for NamedTool {
        fn name(&self) -> &str {
            self.name
        }
        fn display_kind(&self) -> ToolDisplayKind {
            ToolDisplayKind::Generic
        }
        fn input_schema(&self) -> Value {
            serde_json::json!({"type": "object"})
        }
        fn permission_level(&self) -> PermissionLevel {
            self.permission
        }
        fn use_scope(&self) -> ToolUseScope {
            self.scope
        }
        fn is_available(&self) -> bool {
            self.available
        }
        async fn execute(&self, _input: Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[test]
    fn visibility_matrix_covers_modes_availability_scope_and_request_kind() {
        let modes = [
            TurnMode::Build(BuildSubmode::Chat),
            TurnMode::Build(BuildSubmode::Investigate),
            TurnMode::Build(BuildSubmode::Brainstorm),
            TurnMode::Build(BuildSubmode::RunVerify),
            TurnMode::Build(BuildSubmode::Code),
            TurnMode::Plan,
        ];
        let scopes = [ToolUseScope::AllModes, ToolUseScope::PlanOnly];
        let request_kinds = [ModelRequestKind::Ordinary, ModelRequestKind::Finalization];

        for mode in modes {
            for available in [false, true] {
                for scope in scopes {
                    for request_kind in request_kinds {
                        let tool = NamedTool {
                            name: match request_kind {
                                ModelRequestKind::Ordinary => tool_names::READ_FILE,
                                ModelRequestKind::Finalization => tool_names::SUBMIT,
                            },

                            permission: PermissionLevel::ReadOnly,
                            available,
                            scope,
                        };
                        let expected = available
                            && match (mode, request_kind) {
                                (TurnMode::Build(_), _) => scope == ToolUseScope::AllModes,
                                (TurnMode::Plan, _) => true,
                            };

                        assert_eq!(
                            model_visible_tool(&selected(mode), &tool, false, request_kind, false,),
                            expected,
                            "mode={mode:?}, available={available}, scope={scope:?}, request_kind={request_kind:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn finalization_names_and_existing_plan_are_independent_policy_dimensions() {
        let cases = [
            (
                TurnMode::Plan,
                tool_names::SUBMIT,
                PermissionLevel::ReadOnly,
                false,
                ModelRequestKind::Finalization,
                true,
            ),
            (
                TurnMode::Plan,
                tool_names::SUBMIT,
                PermissionLevel::ReadOnly,
                true,
                ModelRequestKind::Finalization,
                true,
            ),
            (
                TurnMode::Plan,
                tool_names::INTERMEDIATE_ANSWER,
                PermissionLevel::ReadOnly,
                true,
                ModelRequestKind::Finalization,
                true,
            ),
            (
                TurnMode::Plan,
                tool_names::READ_FILE,
                PermissionLevel::ReadOnly,
                true,
                ModelRequestKind::Finalization,
                false,
            ),
            (
                TurnMode::Build(BuildSubmode::Code),
                tool_names::SUBMIT,
                PermissionLevel::ReadOnly,
                false,
                ModelRequestKind::Finalization,
                false,
            ),
            (
                TurnMode::Plan,
                tool_names::EDIT_FILE,
                PermissionLevel::Write,
                false,
                ModelRequestKind::Ordinary,
                false,
            ),
            (
                TurnMode::Plan,
                tool_names::EDIT_FILE,
                PermissionLevel::Write,
                true,
                ModelRequestKind::Ordinary,
                true,
            ),
        ];

        for (mode, name, permission, has_existing_plan, request_kind, expected) in cases {
            let tool = NamedTool {
                name,
                available: true,
                scope: ToolUseScope::PlanOnly,
                permission,
            };
            assert_eq!(
                model_visible_tool(
                    &selected(mode),
                    &tool,
                    has_existing_plan,
                    request_kind,
                    false,
                ),
                expected,
                "mode={mode:?}, name={name}, has_existing_plan={has_existing_plan}, request_kind={request_kind:?}"
            );
        }
    }

    #[test]
    fn build_finalization_keeps_the_schema_but_rejects_invocations() {
        let tool = NamedTool {
            name: tool_names::READ_FILE,
            available: true,
            scope: ToolUseScope::AllModes,
            permission: PermissionLevel::ReadOnly,
        };
        let selection = selected(TurnMode::Build(BuildSubmode::Code));

        assert!(model_visible_tool(
            &selection,
            &tool,
            false,
            ModelRequestKind::Finalization,
            false,
        ));
        assert!(!model_tool_invocation_allowed(
            &selection,
            &tool,
            false,
            ModelRequestKind::Finalization,
            false,
        ));
    }
}
