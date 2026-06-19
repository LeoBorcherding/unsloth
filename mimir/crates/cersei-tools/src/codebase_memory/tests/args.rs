use super::super::args::{
    GraphInput, OpenInput, TextInput, TraceInput, graph_args, open_args, text_args, trace_args,
};
use super::super::project_name_for_path;
use std::path::Path;

#[test]
fn graph_search_maps_directly_to_search_graph_arguments() {
    let args = graph_args(
        "home-alice-code-cersei",
        &GraphInput {
            query: Some("tool registry behavior".into()),
            name_pattern: None,
            qn_pattern: None,
            semantic_query: None,
            label: Some("Function".into()),
            file_pattern: Some("crates/cersei-tools/.*".into()),
            relationship: None,
            limit: Some(20),
            offset: Some(10),
            min_degree: None,
            max_degree: None,
            exclude_entry_points: Some(true),
            include_connected: None,
        },
    )
    .expect("graph args should build");

    assert_eq!(args["project"], "home-alice-code-cersei");
    assert_eq!(args["query"], "tool registry behavior");
    assert_eq!(args["label"], "Function");
    assert_eq!(args["file_pattern"], "crates/cersei-tools/.*");
    assert_eq!(args["limit"], 20);
    assert_eq!(args["offset"], 10);
    assert_eq!(args["exclude_entry_points"], true);
    assert!(args.get("pattern").is_none());
}

#[test]
fn graph_search_normalizes_relationship_case() {
    let args = graph_args(
        "home-alice-code-cersei",
        &GraphInput {
            query: None,
            name_pattern: Some("ExportPage".into()),
            qn_pattern: None,
            semantic_query: None,
            label: None,
            file_pattern: None,
            relationship: Some(" calls ".into()),
            limit: None,
            offset: None,
            min_degree: None,
            max_degree: None,
            exclude_entry_points: None,
            include_connected: None,
        },
    )
    .expect("relationship should normalize");

    assert_eq!(args["relationship"], "CALLS");
}

#[test]
fn graph_search_rejects_empty_semantic_query_after_trimming() {
    let error = graph_args(
        "home-alice-code-cersei",
        &GraphInput {
            query: None,
            name_pattern: None,
            qn_pattern: None,
            semantic_query: Some(vec!["  ".into()]),
            label: None,
            file_pattern: None,
            relationship: None,
            limit: None,
            offset: None,
            min_degree: None,
            max_degree: None,
            exclude_entry_points: None,
            include_connected: None,
        },
    )
    .expect_err("blank semantic query should be rejected");

    assert!(error.contains("semantic_query is required"));
}

#[test]
fn text_search_maps_directly_to_search_code_arguments() {
    let args = text_args(
        "home-alice-code-cersei",
        Path::new("/home/alice/code/cersei"),
        &TextInput {
            pattern: "streamTrainingProgress".into(),
            path: None,
            path_filter: Some("^studio/frontend/".into()),
            regex: Some(false),
            mode: Some("compact".into()),
            file_pattern: Some("*.ts".into()),
            context: Some(2),
            limit: Some(30),
        },
    )
    .expect("text args should build");

    assert_eq!(args["project"], "home-alice-code-cersei");
    assert_eq!(args["pattern"], "streamTrainingProgress");
    assert_eq!(args["path_filter"], "^studio/frontend/");
    assert_eq!(args["regex"], false);
    assert_eq!(args["mode"], "compact");
    assert_eq!(args["file_pattern"], "*.ts");
    assert_eq!(args["context"], 2);
    assert_eq!(args["limit"], 30);
    assert!(args.get("query").is_none());
}

#[test]
fn text_search_normalizes_content_mode_to_compact() {
    let args = text_args(
        "home-alice-code-cersei",
        Path::new("/home/alice/code/cersei"),
        &TextInput {
            pattern: "defaultSaveDirectory".into(),
            path: Some("studio/frontend/src/features/export/export-page.tsx".into()),
            path_filter: None,
            regex: None,
            mode: Some("content".into()),
            file_pattern: None,
            context: Some(2),
            limit: None,
        },
    )
    .expect("content mode should normalize");

    assert_eq!(args["mode"], "compact");
    assert_eq!(
        args["path_filter"],
        "^studio/frontend/src/features/export/export-page\\.tsx$"
    );
}

#[test]
fn text_search_path_becomes_anchored_regex() {
    let root = Path::new("/home/alice/code/unsloth");
    let args = text_args(
        "home-alice-code-unsloth",
        root,
        &TextInput {
            pattern: "reconnect".into(),
            path: Some("studio/frontend/src/features/training".into()),
            path_filter: None,
            regex: None,
            mode: None,
            file_pattern: None,
            context: None,
            limit: None,
        },
    )
    .expect("text args should build");

    assert_eq!(
        args["path_filter"],
        "^studio/frontend/src/features/training(/|$)"
    );
}

#[test]
fn text_search_absolute_file_path_becomes_exact_anchored_regex() {
    let root = Path::new("/home/alice/code/cersei");
    let args = text_args(
        "home-alice-code-cersei",
        root,
        &TextInput {
            pattern: "search_text".into(),
            path: Some("/home/alice/code/cersei/crates/cersei-tools/src/codebase_memory.rs".into()),
            path_filter: None,
            regex: None,
            mode: None,
            file_pattern: None,
            context: None,
            limit: None,
        },
    )
    .expect("text args should build");

    assert_eq!(
        args["path_filter"],
        "^crates/cersei-tools/src/codebase_memory\\.rs$"
    );
}

#[test]
fn text_search_path_filter_passes_through_unchanged() {
    let args = text_args(
        "project",
        Path::new("/repo"),
        &TextInput {
            pattern: "error".into(),
            path: None,
            path_filter: Some("studio|frontend|training".into()),
            regex: None,
            mode: None,
            file_pattern: None,
            context: None,
            limit: None,
        },
    )
    .expect("text args should build");

    assert_eq!(args["path_filter"], "studio|frontend|training");
}

#[test]
fn text_search_path_filter_wins_when_path_is_also_present() {
    let args = text_args(
        "project",
        Path::new("/repo"),
        &TextInput {
            pattern: "error".into(),
            path: Some("src".into()),
            path_filter: Some("^src/".into()),
            regex: None,
            mode: None,
            file_pattern: None,
            context: None,
            limit: None,
        },
    )
    .expect("mixed path filters should normalize");

    assert_eq!(args["path_filter"], "^src/");
}

#[test]
fn project_name_matches_codebase_memory_path_slug() {
    assert_eq!(
        project_name_for_path(Path::new("/home/alice/code/cersei")),
        "home-alice-code-cersei"
    );
    assert_eq!(
        project_name_for_path(Path::new("/tmp/my.repo")),
        "tmp-my.repo"
    );
}

#[test]
fn trace_maps_to_trace_path_arguments() {
    let args = trace_args(
        "home-alice-code-cersei",
        &TraceInput {
            function_name: "build_agent".into(),
            mode: Some("calls".into()),
            direction: Some("outbound".into()),
            depth: Some(4),
            parameter_name: None,
            include_tests: Some(false),
            risk_labels: Some(true),
        },
    )
    .expect("trace args should build");

    assert_eq!(args["project"], "home-alice-code-cersei");
    assert_eq!(args["function_name"], "build_agent");
    assert_eq!(args["mode"], "calls");
    assert_eq!(args["direction"], "outbound");
    assert_eq!(args["depth"], 4);
    assert_eq!(args["include_tests"], false);
    assert_eq!(args["risk_labels"], true);
}

#[test]
fn trace_normalizes_direction_case_and_aliases() {
    for (input, expected) in [
        (" OUTBOUND ", "outbound"),
        ("INBOUND", "inbound"),
        ("callers", "inbound"),
        ("callees", "outbound"),
    ] {
        let args = trace_args(
            "home-alice-code-cersei",
            &TraceInput {
                function_name: "exportGGUF".into(),
                mode: Some("calls".into()),
                direction: Some(input.into()),
                depth: None,
                parameter_name: None,
                include_tests: None,
                risk_labels: None,
            },
        )
        .expect("direction should normalize");

        assert_eq!(args["direction"], expected);
    }
}

#[test]
fn open_maps_to_get_code_snippet_arguments() {
    let args = open_args(
        "home-alice-code-cersei",
        &OpenInput {
            qualified_name: Some(
                "home-alice-code-cersei.crates.mimir-cli.src.agent.mod.build_agent".into(),
            ),
            file_path: None,
            include_neighbors: Some(true),
        },
    )
    .expect("open args should build");

    assert_eq!(args["project"], "home-alice-code-cersei");
    assert_eq!(
        args["qualified_name"],
        "home-alice-code-cersei.crates.mimir-cli.src.agent.mod.build_agent"
    );
    assert_eq!(args["include_neighbors"], true);
}

#[test]
fn open_rejects_file_path_with_actionable_error() {
    let error = open_args(
        "home-alice-code-cersei",
        &OpenInput {
            qualified_name: None,
            file_path: Some("studio/frontend/src/features/export/export-page.tsx".into()),
            include_neighbors: None,
        },
    )
    .expect_err("file path is not an open handle");

    assert!(error.contains("got file_path=studio/frontend/src/features/export/export-page.tsx"));
    assert!(error.contains("Use read_file for file paths"));
    assert!(error.contains("open:"));
}
