use crate::{ToolContract, ToolDisplayLabels, ToolPresentation, tool_names};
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
            Self::FindCode => tool_names::GRAPH_FIND_CODE,
            Self::SearchText => tool_names::GRAPH_SEARCH_TEXT,
            Self::OpenSymbol => tool_names::GRAPH_OPEN_SYMBOL,
            Self::TraceSymbol => tool_names::GRAPH_TRACE_SYMBOL,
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
                "First-choice Graph Mode discovery for functions, methods, classes, routes, variables, concepts, and feature flows. Use graph tools for code discovery. For trace recovery, pass the returned recovery name_pattern, then copy the exact qualified_name/open handle."
            }
            Self::SearchText => {
                "Graph Mode exact-text search for strings, errors, config values, docs, and path-scoped text. Use this for repository text discovery in Graph Mode. Open/read returned anchors before broadening again."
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
        ToolPresentation::new(crate::ToolDisplayKind::Graph).with_labels(labels)
    }

    pub(super) fn input_schema(self) -> Value {
        schema::input_schema(self)
    }

    pub(super) fn contract(self) -> ToolContract {
        ToolContract {
            name: self.name().to_string(),
            summary: self.summary().to_string(),
            usage: self.usage().to_string(),
            schema: self.input_schema(),
            permission_level: crate::PermissionLevel::ReadOnly,
            mode_scope: crate::ToolUseScope::GraphModeOnly,
            examples: self
                .examples()
                .iter()
                .map(|example| (*example).to_string())
                .collect(),
            recovery: self.recovery().to_string(),
        }
    }

    const fn summary(self) -> &'static str {
        match self {
            Self::FindCode => "Find indexed code symbols, concepts, routes, and feature flows.",
            Self::SearchText => "Search exact text in indexed repository content.",
            Self::OpenSymbol => "Open indexed source for an exact graph handle.",
            Self::TraceSymbol => "Trace callers, callees, data flow, or cross-service paths.",
        }
    }

    const fn usage(self) -> &'static str {
        match self {
            Self::FindCode => {
                "Use find_code first in Graph Mode for codebase discovery. Query by symbol, feature, route, or concept, then copy returned qualified_name or open handles exactly into trace_symbol or open_symbol."
            }
            Self::SearchText => {
                "Use search_text for exact strings, error messages, config values, docs, and path-scoped text in Graph Mode. Use returned anchors as evidence or to open exact source."
            }
            Self::OpenSymbol => {
                "Use open_symbol only with an exact qualified_name or open handle returned by find_code, search_text, or trace_symbol. Do not invent handles."
            }
            Self::TraceSymbol => {
                "Use trace_symbol after graph search identifies an exact symbol or handle. Choose inbound, outbound, both, data_flow, or cross_service based on the investigation."
            }
        }
    }

    const fn examples(self) -> &'static [&'static str] {
        match self {
            Self::FindCode => &[r#"{"query":"plan mode tool visibility","limit":10}"#],
            Self::SearchText => {
                &[r#"{"pattern":"Graph Mode setup failed","path_filter":"crates/mimir-cli/src"}"#]
            }
            Self::OpenSymbol => &[
                r#"{"qualified_name":"crates.cersei-agent.src.plan_mode.PlanModeContract.tool_visible"}"#,
            ],
            Self::TraceSymbol => &[
                r#"{"function_name":"crates.cersei-agent.src.plan_mode.PlanModeContract.tool_visible","direction":"inbound","mode":"calls","depth":2}"#,
            ],
        }
    }

    const fn recovery(self) -> &'static str {
        match self {
            Self::FindCode => {
                "If results are too broad, narrow the query or use name_pattern/qn_pattern from previous graph output. If nothing matches, try another project term or exact identifier."
            }
            Self::SearchText => {
                "If no text matches, check spelling and path filters, then broaden within graph-indexed text. Use find_code for concept discovery."
            }
            Self::OpenSymbol => {
                "If the symbol cannot be opened, rerun find_code or trace_symbol and copy an exact returned qualified_name or open handle."
            }
            Self::TraceSymbol => {
                "If trace fails or is ambiguous, rerun find_code with a narrower query or returned name_pattern, then retry with an exact handle."
            }
        }
    }
}
