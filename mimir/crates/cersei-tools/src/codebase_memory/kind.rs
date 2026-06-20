use crate::{ToolContract, ToolDisplayLabels, ToolPresentation, tool_names};
use serde_json::Value;

use super::schema;

pub(super) const SEARCH_GRAPH_TOOL: &str = "search_graph";
pub(super) const SEARCH_CODE_TOOL: &str = "search_code";
pub(super) const TRACE_PATH_TOOL: &str = "trace_path";
pub(super) const GET_CODE_SNIPPET_TOOL: &str = "get_code_snippet";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CodebaseToolKind {
    FindCodeContext,
    ReadCodeContext,
    CheckCodeImpact,
    FindCode,
    FindCallers,
    SearchText,
    OpenSymbol,
    TraceSymbol,
}

impl CodebaseToolKind {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::FindCodeContext => tool_names::GRAPH_FIND_CODE_CONTEXT,
            Self::ReadCodeContext => tool_names::GRAPH_OPEN_CODE_CONTEXT,
            Self::CheckCodeImpact => tool_names::GRAPH_CHECK_CODE_IMPACT,
            Self::FindCode => tool_names::GRAPH_FIND_CODE,
            Self::FindCallers => tool_names::GRAPH_FIND_CALLERS,
            Self::SearchText => tool_names::GRAPH_SEARCH_TEXT,
            Self::OpenSymbol => tool_names::GRAPH_OPEN_SYMBOL,
            Self::TraceSymbol => tool_names::GRAPH_TRACE_SYMBOL,
        }
    }

    pub(super) const fn mcp_name(self) -> &'static str {
        match self {
            Self::FindCodeContext | Self::ReadCodeContext | Self::CheckCodeImpact => "composite",
            Self::FindCode => SEARCH_GRAPH_TOOL,
            Self::FindCallers => TRACE_PATH_TOOL,
            Self::SearchText => SEARCH_CODE_TOOL,
            Self::OpenSymbol => GET_CODE_SNIPPET_TOOL,
            Self::TraceSymbol => TRACE_PATH_TOOL,
        }
    }

    pub(super) const fn description(self) -> &'static str {
        match self {
            Self::FindCodeContext => {
                "Plan+Graph discovery tool. Use it to locate relevant code candidates for a planning task. Include why_needed to name the first source evidence, or after source has been inspected, the missing fact or delivery-step fact this search can change. It combines graph symbol search with optional compact literal anchors and returns open handles for open_code_context; it does not dump source."
            }
            Self::ReadCodeContext => {
                "Plan+Graph source evidence tool. Use it on exact targets from find_code_context. Include why_needed to name the first opened source evidence, or after source has been inspected, the missing fact or delivery-step fact this source can change. It opens selected source only; it does not run caller, same-name, or test impact checks."
            }
            Self::CheckCodeImpact => {
                "Plan+Graph impact check tool. Use it only after opening source, and only for symbols the plan will modify or whose behavior is directly affected. Include why_needed and explicit checks. It checks callers, same-name implementations, and/or test anchors without dumping source."
            }
            Self::FindCode => {
                "First-choice Graph Mode discovery for functions, methods, classes, routes, variables, concepts, and feature flows. Use exactly one primary mode: query, name_pattern, qn_pattern, or semantic_query. After concrete symbols are found and opened, stop broadening unless a critical unknown remains."
            }
            Self::FindCallers => {
                "Find inbound callers for an exact function, method, or qualified symbol. Thin wrapper over call tracing with mode=calls and direction=inbound; use after opening a concrete symbol."
            }
            Self::SearchText => {
                "Graph Mode literal-text search for strings, errors, config values, docs, and path-scoped text. Set path/path_filter whenever possible. Set regex=true for regex patterns; if regex is omitted, obvious regex syntax may be auto-enabled and reported. Use compact match anchors, then open source with open_symbol handles. Do not page broad unscoped results or search opened source again unless a critical missing fact requires it."
            }
            Self::OpenSymbol => {
                "Open indexed source using an exact open handle from find_code or search_text. Do not construct handles. Use opened source as evidence for final answers and plans."
            }
            Self::TraceSymbol => {
                "Trace outbound callees, bidirectional call neighborhoods, data flow, or cross-service paths. Use find_callers for inbound callers. Use only after search/open identifies an exact qualified_name/open handle. If not found, run find_code with the recovery name_pattern and retry with the returned exact handle."
            }
        }
    }

    pub(super) fn presentation(self) -> ToolPresentation {
        let labels = match self {
            Self::FindCodeContext => ToolDisplayLabels::new()
                .running("Finding code context")
                .success("Found code context")
                .no_matches("No code context found")
                .error("Code context search failed"),
            Self::ReadCodeContext => ToolDisplayLabels::new()
                .running("Opening code context")
                .success("Opened code context")
                .no_matches("No code context opened")
                .error("Code context open failed"),
            Self::CheckCodeImpact => ToolDisplayLabels::new()
                .running("Checking code impact")
                .success("Checked code impact")
                .no_matches("No code impact found")
                .error("Code impact check failed"),
            Self::FindCode => ToolDisplayLabels::new()
                .running("Searching code graph")
                .success("Searched code graph")
                .no_matches("No code graph matches")
                .error("Code graph search failed"),
            Self::FindCallers => ToolDisplayLabels::new()
                .running("Finding callers")
                .success("Found callers")
                .no_matches("No callers found")
                .error("Caller search failed"),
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

    pub(super) const fn use_scope(self) -> crate::ToolUseScope {
        match self {
            Self::FindCodeContext | Self::ReadCodeContext | Self::CheckCodeImpact => {
                crate::ToolUseScope::PlanOnly
            }
            Self::FindCode
            | Self::FindCallers
            | Self::SearchText
            | Self::OpenSymbol
            | Self::TraceSymbol => crate::ToolUseScope::GraphModeOnly,
        }
    }

    const fn summary(self) -> &'static str {
        match self {
            Self::FindCodeContext => "Find compact graph candidates for Plan+Graph investigation.",
            Self::ReadCodeContext => "Open exact Plan+Graph targets as source evidence.",
            Self::CheckCodeImpact => "Check caller, same-name, or test impact explicitly.",
            Self::FindCode => "Find indexed code symbols, concepts, routes, and feature flows.",
            Self::FindCallers => "Find inbound callers for an exact graph symbol.",
            Self::SearchText => "Search exact text in indexed repository content.",
            Self::OpenSymbol => "Open indexed source for an exact graph handle.",
            Self::TraceSymbol => {
                "Trace outbound calls, data flow, cross-service paths, or bidirectional neighborhoods."
            }
        }
    }

    const fn usage(self) -> &'static str {
        match self {
            Self::FindCodeContext => {
                "Use find_code_context as the first Plan+Graph investigation step. Provide why_needed, a task-focused query, optional intent, optional path_filter, and optional literal_terms. why_needed may say first source evidence only before any source was inspected; after that it must name the missing fact/delivery step this search can change. It returns ranked candidates and open handles only; open selected handles only when they can change the plan."
            }
            Self::ReadCodeContext => {
                "Use open_code_context after find_code_context. Pass why_needed plus exact targets from returned open handles or qualified names. why_needed may say first opened source evidence only before any source was inspected; after that it must name the missing fact/delivery step this source can change. Do not open generated .mimir plan/session handles as source evidence. This tool opens source only; after opening targets, submit the plan unless a listed missing fact changes a delivery step."
            }
            Self::CheckCodeImpact => {
                "Use check_code_impact after open_code_context only when the plan will modify or directly affect the target symbols. Pass why_needed, exact targets, and explicit checks: callers, same_name, and/or tests. Do not use it to map adjacent framework, lifecycle, constructor, default, run, setup, or test-helper branches. After impact checks, submit_plan unless a listed missing fact changes a delivery step."
            }
            Self::FindCode => {
                "Use find_code first in Graph Mode for codebase discovery. Choose one of query, name_pattern, qn_pattern, or semantic_query; use other fields only as filters. After finding a concrete symbol, use open_symbol when an open: handle is returned. Before final blast-radius claims, check same-name implementations with an exact name_pattern for modified or affected symbols only."
            }
            Self::FindCallers => {
                "Use find_callers after open_symbol verifies the concrete symbol. It always traces inbound call edges with depth defaulting to 2 and risk_labels defaulting to true."
            }
            Self::SearchText => {
                "Use search_text for literal strings, error messages, config values, docs, and path-scoped text in Graph Mode. Set path/path_filter whenever possible. Use compact output, or files only when you only need matching paths; do not request full source output or page broad unscoped results. Set regex=true for alternation or other regex syntax; set regex=false when regex-looking characters are meant literally. Prefer open_symbol for any returned open: handle, and do not repeat searches in files whose relevant source is already opened."
            }
            Self::OpenSymbol => {
                "Use open_symbol only with an exact qualified_name or open handle returned by find_code, search_text, or trace_symbol. Do not invent handles. Omit include_neighbors unless adjacent definitions are required."
            }
            Self::TraceSymbol => {
                "Use trace_symbol after graph search identifies an exact symbol or handle. Use find_callers for inbound callers. Use outbound or both for call neighborhoods, data_flow for parameter/value propagation, and cross_service for HTTP/async route paths."
            }
        }
    }

    const fn examples(self) -> &'static [&'static str] {
        match self {
            Self::FindCodeContext => &[
                r#"{"query":"plan mode graph tool visibility","why_needed":"first source evidence for plan-mode tool visibility","intent":"implementation","max_candidates":5}"#,
                r#"{"query":"submit plan contract","why_needed":"delivery step depends on submit_plan contract files","literal_terms":["submit_plan","Plan Mode"],"path_filter":"crates/cersei-agent"}"#,
            ],
            Self::ReadCodeContext => &[
                r#"{"targets":["crates.cersei-agent.src.runner.request.build_completion_request_with_nudges"],"why_needed":"first opened source evidence for visible plan-mode tools","question":"What plan-mode tools are visible?"}"#,
            ],
            Self::CheckCodeImpact => &[
                r#"{"targets":["crates.cersei-agent.src.runner.request.build_completion_request_with_nudges"],"why_needed":"delivery step modifies request tool visibility","checks":["callers","tests"]}"#,
            ],
            Self::FindCode => &[r#"{"query":"plan mode tool visibility","limit":10}"#],
            Self::FindCallers => {
                &[r#"{"function_name":"crates.agent.PlanModeContract.tool_visible","depth":2}"#]
            }
            Self::SearchText => &[
                r#"{"pattern":"Graph Mode setup failed","path_filter":"crates/mimir-cli/src"}"#,
                r#"{"pattern":"_CANCEL_REGISTRY|_PENDING_CANCELS","regex":true,"path":"studio/backend"}"#,
            ],
            Self::OpenSymbol => &[
                r#"{"qualified_name":"crates.cersei-agent.src.plan_mode.PlanModeContract.tool_visible"}"#,
            ],
            Self::TraceSymbol => &[
                r#"{"function_name":"crates.cersei-agent.src.runner.request.build_completion_request_with_nudges","direction":"outbound","mode":"calls","depth":2}"#,
                r#"{"function_name":"crates.cersei-tools.src.codebase_memory.execution.execute_codebase_tool","mode":"data_flow","parameter_name":"input","depth":2}"#,
                r#"{"function_name":"crates.api.routes.submit_job","mode":"cross_service","depth":2}"#,
            ],
        }
    }

    const fn recovery(self) -> &'static str {
        match self {
            Self::FindCodeContext => {
                "If candidates are too broad, rerun once with a narrower query, path_filter, or literal_terms. Then open selected returned targets with open_code_context."
            }
            Self::ReadCodeContext => {
                "If a target cannot be opened, rerun find_code_context and copy an exact returned open handle."
            }
            Self::CheckCodeImpact => {
                "If an impact check is broad or empty, do not increase limits. Submit the plan with the checked risk, or rerun only for a target that changes a delivery step."
            }
            Self::FindCode => {
                "If results are too broad, narrow the query or make a second call with one exact primary mode such as name_pattern/qn_pattern. Do not combine primary modes."
            }
            Self::FindCallers => {
                "If no callers are found but active use matters, rerun find_code with an exact name_pattern for same-name implementations and trace the returned handles."
            }
            Self::SearchText => {
                "If no text matches, check spelling and path filters. If results are broad, rerun with path/path_filter instead of increasing limit. If the pattern was intended as regex, set regex=true. Use find_code for concept discovery."
            }
            Self::OpenSymbol => {
                "If the symbol cannot be opened, rerun find_code or trace_symbol and copy an exact returned qualified_name or open handle. Keep include_neighbors omitted unless adjacent definitions are necessary."
            }
            Self::TraceSymbol => {
                "If trace fails or is ambiguous, rerun find_code with a narrower query or returned name_pattern, then retry with an exact handle. For inbound caller questions, open the symbol and use find_callers."
            }
        }
    }
}
