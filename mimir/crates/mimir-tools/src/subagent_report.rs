//! Terminal typed-report tool for built-in subagents.

use std::sync::{Arc, Mutex};

use mimir_types::{SubagentReport, SubagentRole};
use serde_json::{Value, json};

use crate::{
    PermissionLevel, Tool, ToolContext, ToolDisplayKind, ToolPresentation, ToolResult,
    ToolRetryPolicy,
};

#[derive(Debug, Clone, Default)]
pub struct SubagentReportSink(Arc<Mutex<Option<SubagentReport>>>);

impl SubagentReportSink {
    pub fn store(&self, report: SubagentReport) {
        *self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(report);
    }

    pub fn clear(&self) {
        *self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    #[must_use]
    pub fn report(&self) -> Option<SubagentReport> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

/// Per-agent authorization bound into [`ToolContext`] for the shared report tool.
#[derive(Debug, Clone, Copy)]
pub struct SubagentReportRole(pub SubagentRole);

pub struct ReportSubagentResultTool;

impl ReportSubagentResultTool {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Default for ReportSubagentResultTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl Tool for ReportSubagentResultTool {
    fn name(&self) -> &str {
        crate::tool_names::REPORT_SUBAGENT_RESULT
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Agent, "Report findings")
            .with_running_title("Reporting findings")
            .with_semantic_content(mimir_types::ToolSemanticContent::ReportMarkdown)
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "role": {},
                "summary": {},
                "payload": {}
            },
            "anyOf": [
                SubagentReport::input_schema(SubagentRole::GeneralPurpose),
                SubagentReport::input_schema(SubagentRole::Explore),
                SubagentReport::input_schema(SubagentRole::Plan),
                SubagentReport::input_schema(SubagentRole::Review),
            ]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let report = match serde_json::from_value::<SubagentReport>(input) {
            Ok(report) => report,
            Err(error) => return rejected(format!("Invalid subagent report: {error}")),
        };
        let Some(expected_role) = ctx.extensions.get::<SubagentReportRole>() else {
            return ToolResult::error("Subagent report role is unavailable");
        };
        if report.role != expected_role.0 {
            return rejected(format!(
                "Report role must be '{}'",
                expected_role.0.as_str()
            ));
        }
        if let Err(error) = report.validate() {
            return rejected(error);
        }
        let Some(sink) = ctx.extensions.get::<SubagentReportSink>() else {
            return ToolResult::error("Subagent report sink is unavailable");
        };
        sink.store(report.clone());
        ToolResult::success(report.render_markdown())
            .with_metadata(json!({"subagent_report": report}))
    }
}

fn rejected(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message).with_retry_policy(ToolRetryPolicy::ContractRejected)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schemas_are_fixed_to_every_selected_role() {
        for role in [
            SubagentRole::GeneralPurpose,
            SubagentRole::Explore,
            SubagentRole::Plan,
            SubagentRole::Review,
        ] {
            let schema = SubagentReport::input_schema(role);
            assert_eq!(schema["properties"]["role"]["const"], role.as_str());
            assert!(schema["properties"]["payload"]["properties"]["kind"]["const"].is_string());
            assert_eq!(schema["additionalProperties"], false);
        }
    }

    #[test]
    fn report_presentation_authors_public_markdown_semantics() {
        assert_eq!(
            ReportSubagentResultTool
                .presentation(&Value::Null)
                .semantic_content,
            Some(mimir_types::ToolSemanticContent::ReportMarkdown)
        );
    }

    #[test]
    fn shared_schema_has_a_provider_compatible_root() {
        let schema = ReportSubagentResultTool.input_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["anyOf"].is_array());
        assert!(schema.get("oneOf").is_none());
    }
}
