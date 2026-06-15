use crate::{ToolDisplayLabels, ToolPresentation, tool_names};
use serde_json::Value;

use super::schema;

pub(super) const SEARCH_GRAPH_TOOL: &str = "search_graph";
pub(super) const SEARCH_CODE_TOOL: &str = "search_code";
pub(super) const TRACE_PATH_TOOL: &str = "trace_path";
pub(super) const GET_CODE_SNIPPET_TOOL: &str = "get_code_snippet";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CodebaseToolKind {
    FindCode,
    SearchText,
    OpenSymbol,
    TraceSymbol,
}

impl CodebaseToolKind {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::FindCode => tool_names::CODEBASE_FIND_CODE,
            Self::SearchText => tool_names::CODEBASE_SEARCH_TEXT,
            Self::OpenSymbol => tool_names::CODEBASE_OPEN_SYMBOL,
            Self::TraceSymbol => tool_names::CODEBASE_TRACE_SYMBOL,
        }
    }

    pub(super) const fn mcp_name(self) -> &'static str {
        match self {
            Self::FindCode => SEARCH_GRAPH_TOOL,
            Self::SearchText => SEARCH_CODE_TOOL,
            Self::OpenSymbol => GET_CODE_SNIPPET_TOOL,
            Self::TraceSymbol => TRACE_PATH_TOOL,
        }
    }

    pub(super) const fn description(self) -> &'static str {
        match self {
            Self::FindCode => {
                "First-choice Codebase Mode discovery for functions, methods, classes, routes, variables, concepts, and feature flows. Use before shell/file fallback. For trace recovery, pass the returned recovery name_pattern, then copy the exact qualified_name/open handle."
            }
            Self::SearchText => {
                "Codebase Mode exact-text search for strings, errors, config values, docs, and path-scoped text. Prefer over Bash/Grep for repository text discovery. Open/read returned anchors before broadening again."
            }
            Self::OpenSymbol => {
                "Open indexed source using an exact open handle from find_code or search_text. Do not construct handles. Use opened source as evidence for final answers and plans."
            }
            Self::TraceSymbol => {
                "Trace callers, callees, data flow, or cross-service paths. Use only after search/open identifies an exact qualified_name/open handle. If not found, run find_code with the recovery name_pattern and retry with the returned exact handle."
            }
        }
    }

    pub(super) fn presentation(self) -> ToolPresentation {
        let labels = match self {
            Self::FindCode => ToolDisplayLabels::new()
                .running("Searching code graph")
                .success("Searched code graph")
                .no_matches("No code graph matches")
                .error("Code graph search failed"),
            Self::SearchText => ToolDisplayLabels::new()
                .running("Searching text")
                .success("Searched text")
                .no_matches("No text matches")
                .error("Text search failed"),
            Self::OpenSymbol => ToolDisplayLabels::new()
                .running("Opening symbol")
                .success("Opened symbol")
                .error("Symbol open failed"),
            Self::TraceSymbol => ToolDisplayLabels::new()
                .running("Tracing symbol")
                .success("Traced symbol")
                .no_matches("No trace results")
                .error("Symbol trace failed"),
        };
        ToolPresentation::new(crate::ToolDisplayKind::Codebase).with_labels(labels)
    }

    pub(super) fn input_schema(self) -> Value {
        schema::input_schema(self)
    }
}
