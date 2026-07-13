use cersei_tools::Tool;

use crate::{SessionMode, plan_worker::PlanWorker};

use super::{
    spec::build_mode_spec,
    types::{BuildSubmode, ModeSelection, TurnMode},
};

/// Selects the canonical model-visible tool policy for a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRequestKind {
    Ordinary,
    Finalization,
}

/// Returns whether the selected execution policy permits a model tool.
#[must_use]
pub fn model_visible_tool(
    selection: &ModeSelection,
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

    match selection.single_mode() {
        Some(TurnMode::Build(submode)) => build_mode_tool_visible(submode, tool),
        Some(TurnMode::Plan) | None => false,
    }
}

fn build_mode_tool_visible(submode: BuildSubmode, tool: &dyn Tool) -> bool {
    if !tool.use_scope().visible_in_build_mode() {
        return false;
    }

    build_mode_spec(submode)
        .capabilities
        .tools
        .allows(tool.name(), tool.permission_level())
}

#[cfg(test)]
mod tests {
    use crate::turn_mode::{BuildSubmode, TurnMode};
    use async_trait::async_trait;
    use cersei_tools::{
        PermissionLevel, ToolContext, ToolDisplayKind, ToolResult, ToolUseScope, tool_names,
    };
    use serde_json::Value;

    use super::*;

    struct NamedTool {
        name: &'static str,
        permission: PermissionLevel,
    }

    impl NamedTool {
        fn read(name: &'static str) -> Self {
            Self {
                name,
                permission: PermissionLevel::ReadOnly,
            }
        }

        fn write(name: &'static str) -> Self {
            Self {
                name,
                permission: PermissionLevel::Write,
            }
        }
    }

    #[async_trait]
    impl Tool for NamedTool {
        fn name(&self) -> &str {
            self.name
        }

        fn display_kind(&self) -> ToolDisplayKind {
            ToolDisplayKind::Generic
        }

        fn description(&self) -> &'static str {
            "test tool"
        }

        fn input_schema(&self) -> Value {
            serde_json::json!({"type": "object"})
        }

        fn permission_level(&self) -> PermissionLevel {
            self.permission
        }

        fn use_scope(&self) -> ToolUseScope {
            ToolUseScope::AllModes
        }

        async fn execute(&self, _input: Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[test]
    fn build_submodes_expose_only_contract_permitted_tools() {
        let create = NamedTool::write(tool_names::CREATE);
        let read = NamedTool::read(tool_names::WEB_SEARCH);
        let shell = NamedTool::write(tool_names::SHELL);
        let mcp = NamedTool {
            name: "mcp",
            permission: PermissionLevel::Execute,
        };
        let visible = |selection: &ModeSelection, tool: &dyn Tool| {
            model_visible_tool(selection, tool, false, ModelRequestKind::Ordinary)
        };

        let selection = ModeSelection::single(TurnMode::Build(BuildSubmode::Chat));
        assert!(!visible(&selection, &create));
        assert!(!visible(&selection, &read));
        assert!(!visible(&selection, &shell));
        assert!(!visible(&selection, &mcp));

        let advanced = ModeSelection::single(TurnMode::Build(BuildSubmode::AdvancedChat));
        assert!(visible(&advanced, &shell));
        assert!(visible(&advanced, &read));
        assert!(visible(&advanced, &mcp));

        let brainstorm = ModeSelection::single(TurnMode::Build(BuildSubmode::Brainstorm));
        assert!(!visible(&brainstorm, &shell));
        assert!(visible(&brainstorm, &read));
        assert!(!visible(&brainstorm, &mcp));

        let run_verify = ModeSelection::single(TurnMode::Build(BuildSubmode::RunVerify));
        assert!(!visible(&run_verify, &create));
        assert!(visible(&run_verify, &read));
        assert!(visible(&run_verify, &shell));
        assert!(visible(&run_verify, &mcp));

        for submode in [
            BuildSubmode::FastCode,
            BuildSubmode::Code,
            BuildSubmode::Setup,
            BuildSubmode::Niche,
        ] {
            let selection = ModeSelection::single(TurnMode::Build(submode));
            assert!(visible(&selection, &create));
            assert!(visible(&selection, &read));
            assert!(visible(&selection, &shell));
        }
    }

    #[test]
    fn status_tool_visibility_comes_from_each_catalog_capability() {
        let status = NamedTool::write(tool_names::UPDATE_STATUS);
        let status_modes = crate::turn_mode::spec::BUILD_MODE_SPECS
            .iter()
            .filter_map(|spec| {
                let selection = ModeSelection::single(TurnMode::Build(spec.mode));
                model_visible_tool(&selection, &status, false, ModelRequestKind::Ordinary)
                    .then_some(spec.mode)
            })
            .collect::<Vec<_>>();

        assert_eq!(
            status_modes,
            vec![
                BuildSubmode::Brainstorm,
                BuildSubmode::Code,
                BuildSubmode::Setup,
                BuildSubmode::Niche,
            ]
        );
    }
}
