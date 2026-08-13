//! Terminal typed-report tool for built-in subagents.

use std::sync::{Arc, Mutex};

use cersei_types::{SubagentReport, SubagentRole};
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

pub struct ReportSubagentResultTool {
    role: SubagentRole,
}

impl ReportSubagentResultTool {
    #[must_use]
    pub const fn new(role: SubagentRole) -> Self {
        Self { role }
    }
}

#[async_trait::async_trait]
impl Tool for ReportSubagentResultTool {
    fn name(&self) -> &str {
        crate::tool_names::REPORT_SUBAGENT_RESULT
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Generic)
    }

    fn input_schema(&self) -> Value {
        SubagentReport::input_schema(self.role)
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let report = match serde_json::from_value::<SubagentReport>(input) {
            Ok(report) => report,
            Err(error) => return rejected(format!("Invalid subagent report: {error}")),
        };
        if report.role != self.role {
            return rejected(format!("Report role must be '{}'", self.role.as_str()));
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
}
