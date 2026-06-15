use super::super::format::tool_result_from_output;
use super::super::kind::{CodebaseToolKind, SEARCH_CODE_TOOL, SEARCH_GRAPH_TOOL, TRACE_PATH_TOOL};
use crate::{
    RetrievalKind, RetrievalProfile, ToolDisplayKind, ToolOutputProfile, ToolResultState,
    tool_names,
};
use serde_json::json;

#[test]
fn formats_search_graph_response_for_models() {
    let output = serde_json::to_string(&json!({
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
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::FindCode,
        "home-alice-code-cersei",
        &json!({"query": "search provider"}),
        &output,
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
        "read: Read file_path=\"crates/cersei-tools/src/exa_search.rs\" offset=197 limit=74"
    ));
    assert!(
        result.content.contains(
            "open: open_symbol qualified_name=\"home-alice-code-cersei.crates.cersei-tools.src.exa_search.execute_exa_search\""
        )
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
    assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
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
    let output = serde_json::to_string(&json!({
        "total": 0,
        "search_mode": "bm25",
        "results": [],
        "has_more": false
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::FindCode,
        "home-alice-code-cersei",
        &json!({"query": "missing provider"}),
        &output,
    );

    assert!(!result.is_error);
    let presentation = result
        .presentation
        .as_ref()
        .expect("no-match result should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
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
    let output = serde_json::to_string(&json!({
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
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::FindCode,
        "home-alice-code-cersei",
        &json!({"semantic_query": ["formatter anchors"]}),
        &output,
    );

    assert!(!result.is_error);
    assert!(
        result.content.contains(
            "find_code results\nsemantic_query: [\"formatter anchors\"]\nmode: semantic\ntotal: 1\nshown: 1"
        )
    );
    assert!(
        result
            .content
            .contains("open: open_symbol qualified_name=\"home-alice-code-cersei.")
    );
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
    let output = serde_json::to_string(&json!({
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
    }))
    .expect("fixture should serialize");

    let result = tool_result_from_output(
        CodebaseToolKind::SearchText,
        "home-alice-code-cersei",
        &json!({
            "pattern": "anchored path filter",
            "path_filter": "^crates/cersei-tools/src/codebase_memory\\.rs$",
            "limit": 6,
            "mode": "compact",
            "regex": false
        }),
        &output,
    );

    assert!(!result.is_error);
    assert!(
        result
            .content
            .contains("search_text results\npattern: \"anchored path filter\"")
    );
    assert!(result.content.contains(
        "1.\nname: search_request\nkind: Function\nfile: crates/cersei-tools/src/codebase_memory.rs:846-879"
    ));
    assert!(result.content.contains(
        "read: Read file_path=\"crates/cersei-tools/src/codebase_memory.rs\" offset=858 limit=1"
    ));
    assert!(
        result
            .content
            .contains("open: open_symbol qualified_name=\"home-alice-code-cersei.")
    );
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["format"], "codebase_text_search");
    assert_eq!(metadata["mcp_tool"], SEARCH_CODE_TOOL);
    assert_eq!(metadata["total_grep_matches"], 3);
    assert_eq!(
        metadata["path_filter"],
        "^crates/cersei-tools/src/codebase_memory\\.rs$"
    );
    let presentation = result
        .presentation
        .as_ref()
        .expect("formatted result should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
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
    assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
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
    assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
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
    assert!(
        result
            .content
            .contains("open: open_symbol qualified_name=\"project.src.main\"")
    );
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["format"], "codebase_trace");
    assert_eq!(metadata["mcp_tool"], TRACE_PATH_TOOL);
    assert_eq!(metadata["anchor_count"], 1);
    let presentation = result
        .presentation
        .as_ref()
        .expect("formatted result should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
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
    assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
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
            .contains("Codebase tool failed: function not found")
    );
    assert!(result.content.contains("Hint: Use search_graph first."));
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
    assert_eq!(metadata["recovery_tool"], tool_names::CODEBASE_FIND_CODE);
    assert_eq!(metadata["recovery_name_pattern"], ".*missing.*");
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
        "Codebase tool returned malformed protocol output"
    );
    let metadata = result.metadata.expect("metadata should be present");
    assert_eq!(metadata["format"], "protocol_error");
    assert_eq!(metadata["error_code"], "invalid_json");
    assert_eq!(metadata["mcp_tool"], SEARCH_GRAPH_TOOL);
    let presentation = result
        .presentation
        .expect("protocol errors should carry presentation metadata");
    assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
}
