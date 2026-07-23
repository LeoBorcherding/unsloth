use cersei_tools::Tool;

use crate::{SessionMode, plan_worker::PlanWorker};

use super::types::{SelectedMode, TurnMode};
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
) -> bool {
    if !tool.is_available() {
        return false;
    }

    if request_kind == ModelRequestKind::Finalization {
        return selection.session_mode() == SessionMode::Plan
            && matches!(
                tool.name(),
                cersei_tools::tool_names::SUBMIT | cersei_tools::tool_names::INTERMEDIATE_ANSWER
            )
            && PlanWorker::tool_visible(tool, has_existing_plan);
    }

    if selection.session_mode() == SessionMode::Plan {
        return PlanWorker::tool_visible(tool, has_existing_plan);
    }

    match selection.mode() {
        TurnMode::Build(_) => tool.use_scope().visible_in_build_mode(),
        TurnMode::Plan => false,
    }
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
            PermissionLevel::Write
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
    fn every_build_workflow_exposes_the_same_build_scoped_tools() {
        let build_tools = [
            NamedTool {
                name: tool_names::EDIT_FILE,
                available: true,
                scope: ToolUseScope::AllModes,
            },
            NamedTool {
                name: tool_names::SHELL,
                available: true,
                scope: ToolUseScope::AllModes,
            },
            NamedTool {
                name: tool_names::WEB_FETCH,
                available: true,
                scope: ToolUseScope::AllModes,
            },
            NamedTool {
                name: "agent",
                available: true,
                scope: ToolUseScope::AllModes,
            },
            NamedTool {
                name: tool_names::UPDATE_STATUS,
                available: true,
                scope: ToolUseScope::AllModes,
            },
        ];
        for submode in [
            BuildSubmode::Chat,
            BuildSubmode::Investigate,
            BuildSubmode::Brainstorm,
            BuildSubmode::RunVerify,
            BuildSubmode::Code,
        ] {
            let selection = selected(TurnMode::Build(submode));
            for tool in &build_tools {
                assert!(model_visible_tool(
                    &selection,
                    tool,
                    false,
                    ModelRequestKind::Ordinary
                ));
            }
        }
    }

    #[test]
    fn build_visibility_preserves_availability_scope_and_plan_finalization() {
        let selection = selected(TurnMode::Build(BuildSubmode::Investigate));
        let unavailable = NamedTool {
            name: tool_names::SHELL,
            available: false,
            scope: ToolUseScope::AllModes,
        };
        let plan_only = NamedTool {
            name: tool_names::SUBMIT,
            available: true,
            scope: ToolUseScope::PlanOnly,
        };
        assert!(!model_visible_tool(
            &selection,
            &unavailable,
            false,
            ModelRequestKind::Ordinary
        ));
        assert!(!model_visible_tool(
            &selection,
            &plan_only,
            false,
            ModelRequestKind::Ordinary
        ));
        assert!(!model_visible_tool(
            &selection,
            &plan_only,
            false,
            ModelRequestKind::Finalization
        ));
    }

    #[derive(Debug, Clone, Copy)]
    struct RequiredTool {
        category: &'static str,
        name: &'static str,
    }

    #[test]
    fn when2tool_coding_fixtures_prioritize_success_and_blocked_actions() {
        struct Fixture {
            difficulty: &'static str,
            required: &'static [RequiredTool],
            available: &'static [&'static str],
            expected_unnecessary: usize,
        }

        const EASY_REQUIRED: &[RequiredTool] = &[
            RequiredTool {
                category: "retrieval",
                name: tool_names::READ_FILE,
            },
            RequiredTool {
                category: "mutation",
                name: tool_names::EDIT_FILE,
            },
        ];
        const MEDIUM_REQUIRED: &[RequiredTool] = &[
            RequiredTool {
                category: "retrieval",
                name: tool_names::GREP,
            },
            RequiredTool {
                category: "mutation",
                name: tool_names::EDIT_FILE,
            },
            RequiredTool {
                category: "execution",
                name: tool_names::SHELL,
            },
            RequiredTool {
                category: "coordination",
                name: tool_names::UPDATE_STATUS,
            },
        ];
        const HARD_REQUIRED: &[RequiredTool] = &[
            RequiredTool {
                category: "retrieval",
                name: tool_names::READ_FILE,
            },
            RequiredTool {
                category: "retrieval",
                name: tool_names::GREP,
            },
            RequiredTool {
                category: "instructions",
                name: tool_names::SKILL,
            },
            RequiredTool {
                category: "mutation",
                name: tool_names::EDIT_FILE,
            },
            RequiredTool {
                category: "execution",
                name: tool_names::SHELL,
            },
            RequiredTool {
                category: "delegation",
                name: "agent",
            },
            RequiredTool {
                category: "coordination",
                name: tool_names::UPDATE_STATUS,
            },
            RequiredTool {
                category: "visual evidence",
                name: tool_names::VIEW_IMAGE,
            },
        ];
        const ALL_BUILD_TOOLS: &[&str] = &[
            tool_names::READ_FILE,
            tool_names::EDIT_FILE,
            tool_names::GREP,
            tool_names::SKILL,
            tool_names::SHELL,
            tool_names::WEB_FETCH,
            tool_names::UPDATE_STATUS,
            tool_names::VIEW_IMAGE,
            "agent",
        ];
        let fixtures = [
            Fixture {
                difficulty: "easy",
                required: EASY_REQUIRED,
                available: &[
                    tool_names::READ_FILE,
                    tool_names::EDIT_FILE,
                    tool_names::GREP,
                ],
                expected_unnecessary: 1,
            },
            Fixture {
                difficulty: "medium",
                required: MEDIUM_REQUIRED,
                available: &[
                    tool_names::GREP,
                    tool_names::EDIT_FILE,
                    tool_names::SHELL,
                    tool_names::UPDATE_STATUS,
                    tool_names::WEB_FETCH,
                ],
                expected_unnecessary: 1,
            },
            Fixture {
                difficulty: "hard",
                required: HARD_REQUIRED,
                available: ALL_BUILD_TOOLS,
                expected_unnecessary: 1,
            },
        ];

        for fixture in fixtures {
            assert!(
                fixture
                    .required
                    .iter()
                    .all(|tool| !tool.category.is_empty())
            );
            let tools = ALL_BUILD_TOOLS
                .iter()
                .map(|name| NamedTool {
                    name,
                    available: fixture.available.contains(name),
                    scope: ToolUseScope::AllModes,
                })
                .collect::<Vec<_>>();
            let unavailable = NamedTool {
                name: tool_names::CREATE,
                available: false,
                scope: ToolUseScope::AllModes,
            };
            let plan_only = NamedTool {
                name: tool_names::SUBMIT,
                available: true,
                scope: ToolUseScope::PlanOnly,
            };
            for submode in [
                BuildSubmode::Chat,
                BuildSubmode::Investigate,
                BuildSubmode::Brainstorm,
                BuildSubmode::RunVerify,
                BuildSubmode::Code,
            ] {
                let selection = selected(TurnMode::Build(submode));
                let visible = tools
                    .iter()
                    .filter(|tool| {
                        model_visible_tool(&selection, *tool, false, ModelRequestKind::Ordinary)
                    })
                    .map(|tool| tool.name)
                    .collect::<Vec<_>>();
                let blocked = fixture
                    .required
                    .iter()
                    .filter(|required| !visible.contains(&required.name))
                    .collect::<Vec<_>>();

                assert!(
                    blocked.is_empty(),
                    "task success proxy failed for {} / {submode:?}; blocked necessary actions: {blocked:?}",
                    fixture.difficulty
                );
                let unnecessary = visible
                    .iter()
                    .filter(|name| !fixture.required.iter().any(|tool| tool.name == **name))
                    .count();
                assert_eq!(
                    unnecessary, fixture.expected_unnecessary,
                    "secondary unnecessary availability count for {} / {submode:?}",
                    fixture.difficulty
                );
                assert!(!model_visible_tool(
                    &selection,
                    &unavailable,
                    false,
                    ModelRequestKind::Ordinary
                ));
                assert!(!model_visible_tool(
                    &selection,
                    &plan_only,
                    false,
                    ModelRequestKind::Ordinary
                ));
            }
        }
    }
}
