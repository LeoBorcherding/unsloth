use crate::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolDisplayKind, ToolPresentation,
    ToolResult, ToolUseScope,
};
use async_trait::async_trait;
use serde_json::Value;

use super::execution::execute_codebase_tool;
use super::kind::CodebaseToolKind;

/// Finds compact Plan+Graph code candidates.
#[derive(Debug, Clone, Copy, Default)]
pub struct FindCodeContextTool;

/// Opens exact Plan+Graph code targets as source evidence.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadCodeContextTool;

/// Checks explicit Plan+Graph impact for opened targets.
#[derive(Debug, Clone, Copy, Default)]
pub struct CheckCodeImpactTool;

/// Finds indexed symbols, concepts, routes, and feature flows.
#[derive(Debug, Clone, Copy, Default)]
pub struct FindCodeTool;

/// Finds inbound callers for an exact graph symbol.
#[derive(Debug, Clone, Copy, Default)]
pub struct FindCallersTool;

/// Searches exact text and path-scoped indexed file contents.
#[derive(Debug, Clone, Copy, Default)]
pub struct SearchTextTool;

/// Traces callers, callees, data flow, and cross-service paths.
#[derive(Debug, Clone, Copy, Default)]
pub struct TraceSymbolTool;

/// Opens indexed source for a known qualified symbol.
#[derive(Debug, Clone, Copy, Default)]
pub struct OpenSymbolTool;

/// Returns the Plan+Graph context toolset.
#[must_use]
pub fn plan_context_tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(FindCodeContextTool),
        Box::new(ReadCodeContextTool),
        Box::new(CheckCodeImpactTool),
    ]
}

/// Returns raw Graph Mode discovery and source tools.
#[must_use]
pub fn raw_tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(FindCodeTool),
        Box::new(FindCallersTool),
        Box::new(TraceSymbolTool),
        Box::new(OpenSymbolTool),
        Box::new(SearchTextTool),
    ]
}

/// Returns the complete codebase-memory toolset.
#[must_use]
pub fn tools() -> Vec<Box<dyn Tool>> {
    let mut tools = plan_context_tools();
    tools.extend(raw_tools());
    tools
}

macro_rules! impl_codebase_tool {
    ($tool:ty, $kind:expr) => {
        #[async_trait]
        impl Tool for $tool {
            fn name(&self) -> &str {
                $kind.name()
            }

            fn display_kind(&self) -> ToolDisplayKind {
                ToolDisplayKind::Graph
            }

            fn presentation(&self) -> ToolPresentation {
                $kind.presentation()
            }

            fn description(&self) -> &str {
                $kind.description()
            }

            fn input_schema(&self) -> Value {
                $kind.input_schema()
            }

            fn contract(&self) -> crate::ToolContract {
                $kind.contract()
            }

            fn permission_level(&self) -> PermissionLevel {
                PermissionLevel::ReadOnly
            }

            fn use_scope(&self) -> ToolUseScope {
                $kind.use_scope()
            }

            fn category(&self) -> ToolCategory {
                ToolCategory::Mcp
            }

            async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
                execute_codebase_tool($kind, input, ctx).await
            }
        }
    };
}

impl_codebase_tool!(FindCodeContextTool, CodebaseToolKind::FindCodeContext);
impl_codebase_tool!(ReadCodeContextTool, CodebaseToolKind::ReadCodeContext);
impl_codebase_tool!(CheckCodeImpactTool, CodebaseToolKind::CheckCodeImpact);
impl_codebase_tool!(FindCodeTool, CodebaseToolKind::FindCode);
impl_codebase_tool!(FindCallersTool, CodebaseToolKind::FindCallers);
impl_codebase_tool!(SearchTextTool, CodebaseToolKind::SearchText);
impl_codebase_tool!(OpenSymbolTool, CodebaseToolKind::OpenSymbol);
impl_codebase_tool!(TraceSymbolTool, CodebaseToolKind::TraceSymbol);
