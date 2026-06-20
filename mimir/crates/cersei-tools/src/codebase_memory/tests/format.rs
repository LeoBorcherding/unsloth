use super::super::format::tool_result_from_output;
use super::super::kind::{CodebaseToolKind, SEARCH_CODE_TOOL, SEARCH_GRAPH_TOOL, TRACE_PATH_TOOL};
use crate::{
    RetrievalKind, RetrievalProfile, ToolDisplayKind, ToolOutputProfile, ToolResultState,
    tool_names,
};
use serde_json::json;

fn format_fixture(
    kind: CodebaseToolKind,
    project: &str,
    input: serde_json::Value,
    output: serde_json::Value,
) -> crate::ToolResult {
    let output = serde_json::to_string(&output).expect("fixture should serialize");
    tool_result_from_output(kind, project, &input, &output)
}

#[test]
fn formats_search_graph_response_for_models() {
    let result = format_fixture(
        CodebaseToolKind::FindCode,
        "home-alice-code-cersei",
        json!({"query": "search provider"}),
        json!({
            "total": 2,
            "search_mode": "bm25",
            "results": [{
                "name": "execute_exa_search",
                "qualified_name": "home-alice-code-cersei.crates.cersei-tools.src.exa_search.execute_exa_search",
                "label": "Function",
                "file_path": "crates/cersei-tools/src/exa_search.rs",
                "start_line": 198,
                "end_line": 271,
                "rank": -24.4
            }],
            "has_more": true
        }),
    );

    assert!(!result.is_error);
    assert!(
        result.content.contains(
            "find_code results\nquery: \"search provider\"\nmode: bm25\ntotal: 2\nshown: 1"
        )
    );
    assert!(
        result
            .content
            .contains("1.\nname: execute_exa_search\nkind: Function\nfile: crates/cersei-tools/src/exa_search.rs:198-271")
    );
    assert!(result.content.contains(
        "open: home-alice-code-cersei.crates.cersei-tools.src.exa_search.execute_exa_search"
    ));
    assert!(
        !result
            .content
            .contains("read: crates/cersei-tools/src/exa_search.rs:198-271")
    );
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["format"], "codebase_graph_search");
    assert_eq!(metadata["mcp_tool"], SEARCH_GRAPH_TOOL);
    assert_eq!(metadata["shown"], 1);
    assert_eq!(metadata["zero_result"], false);
    assert_eq!(metadata["anchor_count"], 1);
    let presentation = result
        .presentation
        .as_ref()
        .expect("formatted result should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Graph);
    assert_eq!(presentation.result_state, ToolResultState::Normal);
    assert!(matches!(
        result.output_profile,
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            ..
        })
    ));
}

#[test]
fn graph_search_no_matches_sets_presentation_state() {
    let result = format_fixture(
        CodebaseToolKind::FindCode,
        "home-alice-code-cersei",
        json!({"query": "missing provider"}),
        json!({
            "total": 0,
            "search_mode": "bm25",
            "results": [],
            "has_more": false
        }),
    );

    assert!(!result.is_error);
    let presentation = result
        .presentation
        .as_ref()
        .expect("no-match result should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Graph);
    assert_eq!(presentation.result_state, ToolResultState::NoMatches);
    assert_eq!(
        presentation.summary.as_deref(),
        Some("query=\"missing provider\"")
    );
    assert_eq!(
        result
            .metadata
            .as_ref()
            .expect("metadata should be present")["zero_result"],
        true
    );
}

#[test]
fn formats_semantic_search_graph_response_for_models() {
    let result = format_fixture(
        CodebaseToolKind::FindCode,
        "home-alice-code-cersei",
        json!({"semantic_query": ["formatter anchors"]}),
        json!({
            "total": 1,
            "semantic_results": [{
                "name": "format_search_graph",
                "qualified_name": "home-alice-code-cersei.crates.cersei-tools.src.codebase_memory.format.format_search_graph",
                "label": "Function",
                "file_path": "crates/cersei-tools/src/codebase_memory/format.rs",
                "start_line": 82,
                "end_line": 146
            }],
            "has_more": false
        }),
    );

    assert!(!result.is_error);
    assert!(
        result.content.contains(
            "find_code results\nsemantic_query: [\"formatter anchors\"]\nmode: semantic\ntotal: 1\nshown: 1"
        )
    );
    assert!(result.content.contains("open: home-alice-code-cersei."));
    assert!(matches!(
        result.output_profile,
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            ..
        })
    ));
}

#[test]
fn formats_search_code_response_for_models() {
    let result = format_fixture(
        CodebaseToolKind::SearchText,
        "home-alice-code-cersei",
        json!({
            "pattern": "anchored path filter",
            "path_filter": "^crates/cersei-tools/src/codebase_memory\\.rs$",
            "limit": 6,
            "mode": "compact",
            "regex": false
        }),
        json!({
            "results": [{
                "node": "search_request",
                "qualified_name": "home-alice-code-cersei.crates.cersei-tools.src.codebase_memory.text_args",
                "label": "Function",
                "file": "crates/cersei-tools/src/codebase_memory.rs",
                "start_line": 846,
                "end_line": 879,
                "match_lines": [859]
            }],
            "raw_matches": [],
            "directories": {"crates/": 1},
            "total_grep_matches": 3,
            "total_results": 1,
            "raw_match_count": 0
        }),
    );

    assert!(!result.is_error);
    assert!(
        result
            .content
            .contains("search_text results\npattern: \"anchored path filter\"")
    );
    assert!(result.content.contains("regex: false"));
    assert!(result.content.contains(
        "1.\nname: search_request\nkind: Function (graph-enriched containing symbol; verify by opening source)\nfile: crates/cersei-tools/src/codebase_memory.rs:846-879"
    ));
    assert!(
        !result
            .content
            .contains("read: crates/cersei-tools/src/codebase_memory.rs:859")
    );
    assert!(
        result
            .content
            .contains("open_candidate: home-alice-code-cersei.")
    );
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["format"], "codebase_text_search");
    assert_eq!(metadata["mcp_tool"], SEARCH_CODE_TOOL);
    assert_eq!(metadata["total_grep_matches"], 3);
    assert_eq!(metadata["effective_regex"], false);
    assert_eq!(metadata["suppressed_open_anchor"], false);
    assert_eq!(
        metadata["path_filter"],
        "^crates/cersei-tools/src/codebase_memory\\.rs$"
    );
    let presentation = result
        .presentation
        .as_ref()
        .expect("formatted result should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Graph);
    assert_eq!(presentation.result_state, ToolResultState::Normal);
    assert!(matches!(
        result.output_profile,
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            ..
        })
    ));
}

#[test]
fn text_search_caps_graph_enriched_results_for_models() {
    let results = (0..8)
        .map(|index| {
            json!({
                "node": format!("candidate_{index}"),
                "qualified_name": format!("project.module.candidate_{index}"),
                "label": "Function",
                "file": format!("src/candidate_{index}.rs"),
                "start_line": 10,
                "end_line": 20,
                "match_lines": [12]
            })
        })
        .collect::<Vec<_>>();
    let output = serde_json::to_string(&json!({
        "results": results,
        "raw_matches": [],
        "total_grep_matches": 8,
        "total_results": 8,
        "raw_match_count": 0
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::SearchText,
        "project",
        &json!({
            "pattern": "scan_folder",
            "limit": 20,
            "mode": "compact",
            "regex": false
        }),
        &output,
    );

    assert!(!result.is_error);
    assert!(result.content.contains("shown: 5"));
    assert!(result.content.contains("name: candidate_4"));
    assert!(!result.content.contains("name: candidate_5"));
    assert!(
        result
            .content
            .contains("Do not page broad unscoped text results.")
    );
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["shown"], 5);
    assert_eq!(metadata["anchor_count"], 5);
}

#[test]
fn text_search_prefers_raw_matches_over_approximate_symbols() {
    let output = serde_json::to_string(&json!({
        "results": [{
            "node": "_resolve_openai_cloud_client",
            "qualified_name": "project.routes.inference._resolve_openai_cloud_client",
            "label": "Function",
            "file": "studio/backend/routes/inference.py",
            "start_line": 3072,
            "end_line": 3100,
            "match_lines": [3101]
        }],
        "raw_matches": [{
            "file": "studio/backend/routes/inference.py",
            "line": 3101,
            "text": "async def cancel_inference(request: Request) -> JSONResponse:"
        }],
        "total_grep_matches": 1,
        "total_results": 1,
        "raw_match_count": 1
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::SearchText,
        "project",
        &json!({"pattern": "def cancel_inference", "regex": false}),
        &output,
    );

    assert!(!result.is_error);
    assert!(result.content.contains("Exact text matches:"));
    assert!(result.content.contains("match: async def cancel_inference"));
    assert!(
        result
            .content
            .contains("Graph-enriched containing symbols:")
    );
    assert!(
        result
            .content
            .contains("graph-enriched containing symbol; verify by opening source")
    );
    assert!(
        result.content.contains(
            "open_candidate: suppressed because the text match is outside this symbol span"
        )
    );
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["suppressed_open_anchor"], true);
    assert_eq!(metadata["anchor_count"], 2);
}

#[test]
fn text_search_no_matches_sets_presentation_state() {
    let output = serde_json::to_string(&json!({
        "results": [],
        "raw_matches": [],
        "files": [],
        "total_grep_matches": 0,
        "total_results": 0,
        "raw_match_count": 0
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::SearchText,
        "home-alice-code-cersei",
        &json!({
            "pattern": "missing symbol",
            "path_filter": "^crates/",
            "regex": false
        }),
        &output,
    );

    assert!(!result.is_error);
    let presentation = result
        .presentation
        .as_ref()
        .expect("no-match result should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Graph);
    assert_eq!(presentation.result_state, ToolResultState::NoMatches);
    assert_eq!(
        presentation.summary.as_deref(),
        Some("pattern=\"missing symbol\"; path_filter=\"^crates/\"")
    );
}

#[test]
fn formats_code_snippet_as_source_block() {
    let output = serde_json::to_string(&json!({
        "name": "Widget",
        "qualified_name": "project.src.widget.Widget",
        "label": "Class",
        "file_path": "/repo/src/widget.rs",
        "start_line": 10,
        "end_line": 12,
        "source": "pub struct Widget;\n"
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::OpenSymbol,
        "project",
        &json!({"qualified_name": "project.src.widget.Widget"}),
        &output,
    );

    assert!(!result.is_error);
    assert!(result.content.contains("  10 | pub struct Widget;\n"));
    assert!(!result.content.contains("name: Widget"));
    assert!(!result.content.contains("file: /repo/src/widget.rs"));
    assert!(
        !result
            .content
            .contains("open: open_symbol qualified_name=\"project.src.widget.Widget\"")
    );
    assert!(!result.content.contains("```"));
    let presentation = result
        .presentation
        .as_ref()
        .expect("source result should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Graph);
    assert_eq!(
        presentation.summary.as_deref(),
        Some("project.src.widget.Widget")
    );
    assert_eq!(
        presentation.primary_anchor.as_deref(),
        Some("/repo/src/widget.rs:10-12")
    );
    assert!(matches!(
        result.output_profile,
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Source,
            ..
        })
    ));
}

#[test]
fn formats_trace_path_response_for_models() {
    let output = serde_json::to_string(&json!({
        "function": "build_agent",
        "direction": "both",
        "mode": "calls",
        "callers": [{
            "name": "main",
            "qualified_name": "project.src.main",
            "hop": 1
        }],
        "callees": []
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::TraceSymbol,
        "project",
        &json!({"function_name": "build_agent"}),
        &output,
    );

    assert!(!result.is_error);
    assert!(
        result
            .content
            .contains("trace_symbol trace\nfunction: build_agent\nmode: calls\ndirection: both")
    );
    assert!(result.content.contains("Callers:\n1.\nname: main\nhop: 1"));
    assert!(result.content.contains("open: project.src.main"));
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["format"], "codebase_trace");
    assert_eq!(metadata["mcp_tool"], TRACE_PATH_TOOL);
    assert_eq!(metadata["anchor_count"], 1);
    let presentation = result
        .presentation
        .as_ref()
        .expect("formatted result should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Graph);
    assert_eq!(presentation.result_state, ToolResultState::Normal);
    assert!(matches!(
        result.output_profile,
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Trace,
            ..
        })
    ));
}

#[test]
fn graph_search_collapses_duplicate_route_nodes_without_empty_read_hints() {
    let output = serde_json::to_string(&json!({
        "total": 2,
        "search_mode": "bm25",
        "results": [
            {
                "name": "/api/jobs",
                "qualified_name": "__route__GET__/api/jobs",
                "label": "Route",
                "file_path": "",
                "start_line": 0,
                "end_line": 0
            },
            {
                "name": "/api/jobs",
                "qualified_name": "__route__POST__/api/jobs",
                "label": "Route",
                "file_path": "",
                "start_line": 0,
                "end_line": 0
            }
        ],
        "has_more": false
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::FindCode,
        "project",
        &json!({"query": "jobs route"}),
        &output,
    );

    assert!(!result.is_error);
    assert!(result.content.contains("shown: 1"));
    assert!(result.content.contains("name: /api/jobs\nkind: Route"));
    assert!(result.content.contains("methods: GET, POST"));
    assert!(!result.content.contains("read:"));
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["shown"], 1);
    assert_eq!(metadata["anchor_count"], 1);
}

#[test]
fn trace_no_matches_sets_presentation_state() {
    let output = serde_json::to_string(&json!({
        "function": "project.src.missing",
        "direction": "both",
        "mode": "calls",
        "callers": [],
        "callees": []
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::TraceSymbol,
        "project",
        &json!({"function_name": "project.src.missing"}),
        &output,
    );

    assert!(!result.is_error);
    let presentation = result
        .presentation
        .as_ref()
        .expect("no-match result should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Graph);
    assert_eq!(presentation.result_state, ToolResultState::NoMatches);
    assert_eq!(presentation.summary.as_deref(), Some("project.src.missing"));
}

#[test]
fn formats_codebase_error_as_tool_error() {
    let output = serde_json::to_string(&json!({
        "error": "function not found",
        "hint": "Use search_graph first."
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::TraceSymbol,
        "project",
        &json!({"function_name": "missing"}),
        &output,
    );

    assert!(result.is_error);
    assert!(
        result
            .content
            .contains("Graph tool failed: function not found")
    );
    assert!(result.content.contains("Hint: Use find_code first."));
    assert!(!result.content.contains("search_graph"));
    assert!(result.content.contains("Recovery: run find_code"));
    assert!(result.content.contains("name_pattern=\".*missing.*\""));
    assert_eq!(
        result
            .metadata
            .as_ref()
            .expect("metadata should be present")["format"],
        "error"
    );
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["recovery_tool"], tool_names::GRAPH_FIND_CODE);
    assert_eq!(metadata["recovery_name_pattern"], ".*missing.*");
}

#[test]
fn inbound_trace_error_recommends_find_callers() {
    let output = serde_json::to_string(&json!({
        "error": "function not found"
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::TraceSymbol,
        "project",
        &json!({
            "function_name": "missing",
            "mode": "calls",
            "direction": "inbound"
        }),
        &output,
    );

    assert!(result.is_error);
    assert!(
        result
            .content
            .contains("then use find_callers for inbound callers")
    );
    assert!(!result.content.contains("retry trace_symbol"));
    let metadata = result.metadata.expect("metadata should be present");
    assert!(
        metadata["recovery_action"]
            .as_str()
            .expect("recovery action should be text")
            .contains("use find_callers for inbound callers")
    );
}

#[test]
fn codebase_open_errors_explain_exact_handle_usage() {
    let output = serde_json::to_string(&json!({
        "error": "symbol not found"
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::OpenSymbol,
        "project",
        &json!({"qualified_name": "project.src.made_up"}),
        &output,
    );

    assert!(result.is_error);
    assert!(result.content.contains("copy an exact `open:` handle"));
    assert!(result.content.contains("Do not construct qualified names"));
}

#[test]
fn malformed_output_is_protocol_error() {
    let result = tool_result_from_output(
        CodebaseToolKind::FindCode,
        "project",
        &json!({"query": "provider"}),
        "not json",
    );

    assert!(result.is_error);
    assert_eq!(
        result.content,
        "Graph tool returned malformed protocol output"
    );
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["format"], "protocol_error");
    assert_eq!(metadata["error_code"], "invalid_json");
    assert_eq!(metadata["mcp_tool"], SEARCH_GRAPH_TOOL);
    let presentation = result
        .presentation
        .expect("protocol errors should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Graph);
}
