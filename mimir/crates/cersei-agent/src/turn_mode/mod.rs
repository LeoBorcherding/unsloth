//! Request-local interaction modes for build runs.

pub mod prompts;
pub mod tool_policy;
pub mod types;

use async_trait::async_trait;
use cersei_tools::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolResult, ToolRetryPolicy,
};
use cersei_types::SessionMode;
use serde_json::Value;

pub use types::{BuildSubmode, ModeFamily, ModeSelection, ModeSelectionOrigin, TurnMode};

/// Model-visible tool name for switching the selected request mode.
pub const SWITCH_MODE_TOOL: &str = "switch_mode";

/// Returns Mimir's default request mode for a coarse session mode.
#[must_use]
pub fn default_selection_for_session_mode(mode: SessionMode) -> ModeSelection {
    match mode {
        SessionMode::Build => {
            ModeSelection::new(TurnMode::Build(BuildSubmode::Code), ModeFamily::CodeTask)
        }
        SessionMode::Plan => ModeSelection::single(TurnMode::Plan),
    }
}

/// Request-local mode switch tool.
#[derive(Debug, Clone, Copy, Default)]
pub struct SwitchModeTool;

#[async_trait]
impl Tool for SwitchModeTool {
    fn name(&self) -> &str {
        SWITCH_MODE_TOOL
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn description(&self) -> &'static str {
        "Switch the selected build mode when the active request cannot be completed under the current build mode."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "selected": {
                    "type": "string",
                    "enum": ["CHAT", "ANALYZE", "FAST_CODE", "CODE", "RUN_VERIFY", "SETUP", "NICHE"],
                    "description": "Build mode that should handle the next model request."
                },
                "reason": {
                    "type": "string",
                    "description": "Brief reason the active request cannot be completed under the current mode."
                }
            },
            "required": ["selected", "reason"]
        })
    }

    fn contract(&self) -> ToolContract {
        ToolContract {
            name: self.name().to_string(),
            summary: "Switch the persisted build mode.".to_string(),
            usage: "Use this only when the active request cannot be completed under the current selected build mode's constraints, such as a workflow limit or evidence that a different build mode's tools are required. Provide selected and a concrete reason so the next model request can be rebuilt with the new build-mode tools and contract text.".to_string(),
            schema: self.input_schema(),
            permission_level: self.permission_level(),
            mode_scope: self.use_scope(),
            examples: vec![
                r#"{"selected":"CODE","reason":"The verification failure requires source edits."}"#.to_string(),
                r#"{"selected":"RUN_VERIFY","reason":"The edit is complete and now needs evidence."}"#.to_string(),
            ],
            recovery: "Call this only when the current build mode cannot complete the active request. If the call fails, correct selected and reason.".to_string(),
        }
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        match parse_switch_mode_input(&input) {
            Ok((selected, family, reason)) => ToolResult::success(format!(
                "Switching mode to {} with family {}: {reason}",
                selected.mode_id(),
                family.as_str()
            ))
            .with_metadata(serde_json::json!({
                "selected": selected.mode_id(),
                "family": family.as_str(),
                "reason": reason,
            })),
            Err(error) => {
                ToolResult::error(error).with_retry_policy(ToolRetryPolicy::ContractRejected)
            }
        }
    }
}

pub(crate) fn parse_switch_mode_input(
    input: &Value,
) -> std::result::Result<(TurnMode, ModeFamily, String), String> {
    let selected = input
        .get("selected")
        .and_then(Value::as_str)
        .and_then(TurnMode::parse)
        .ok_or_else(|| {
            "switch_mode requires selected to be one of CHAT, ANALYZE, FAST_CODE, CODE, \
             RUN_VERIFY, SETUP, or NICHE"
                .to_string()
        })?;
    if matches!(selected, TurnMode::Plan) {
        return Err(
            "switch_mode can only switch between build modes; Plan mode is a typed user action"
                .to_string(),
        );
    }
    let family = ModeFamily::default_for_selected(selected);
    let reason = input
        .get("reason")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|reason| !reason.is_empty())
        .ok_or_else(|| "switch_mode requires a non-empty reason".to_string())?
        .to_string();

    Ok((selected, family, reason))
}
