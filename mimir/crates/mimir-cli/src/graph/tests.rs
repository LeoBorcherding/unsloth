use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde_json::json;

use cersei::tools::codebase_memory::protocol::parse_last_json_line;

use super::protocol::{
    CliIndexStatus, SidecarErrorCode, SidecarFailure, decode_cli_index_status,
    index_repository_request, index_status_request, project_list_contains,
};
use super::sidecar::{
    CBM_CACHE_ENV, SIDECAR_ENV, SIDECAR_NAME, cache_dir_for_home, missing_sidecar_message,
    resolve_sidecar_binary, sidecar_server_config,
};
use super::{GraphStatus, IndexState, graph_unavailable_message};

#[test]
fn resolves_env_override_before_packaged_binary() {
    let binary = resolve_sidecar_binary(
        Path::new("/opt/mimir/mimir"),
        Some(OsString::from("/tmp/cbm")),
    );

    assert_eq!(binary, PathBuf::from("/tmp/cbm"));
}

#[test]
fn resolves_packaged_binary_beside_mimir() {
    let binary = resolve_sidecar_binary(Path::new("/opt/mimir/mimir"), None);

    assert_eq!(binary, PathBuf::from("/opt/mimir/codebase-memory-mcp"));
}

#[test]
fn cache_dir_lives_under_mimir_home() {
    assert_eq!(
        cache_dir_for_home(Path::new("/home/wasim")),
        PathBuf::from("/home/alice/.mimir/codebase-memory/cache")
    );
}

#[test]
fn sidecar_config_sets_cache_env() {
    let config = sidecar_server_config(
        Path::new("/opt/mimir/codebase-memory-mcp"),
        Path::new("/home/alice/.mimir/codebase-memory/cache"),
    );

    assert_eq!(config.name, SIDECAR_NAME);
    assert_eq!(
        config.command.as_deref(),
        Some("/opt/mimir/codebase-memory-mcp")
    );
    assert_eq!(
        config.env.get(CBM_CACHE_ENV).map(String::as_str),
        Some("/home/alice/.mimir/codebase-memory/cache")
    );
}

#[test]
fn missing_sidecar_message_names_packaged_path_and_override() {
    let message = missing_sidecar_message(Path::new("/opt/mimir/codebase-memory-mcp"));

    assert!(message.contains("/opt/mimir/codebase-memory-mcp"));
    assert!(message.contains(SIDECAR_ENV));
    assert!(message.contains("beside mimir"));
}

#[test]
fn auto_index_requests_use_current_repo() {
    assert_eq!(
        index_status_request("home-alice-code-cersei"),
        json!({ "project": "home-alice-code-cersei" })
    );
    assert_eq!(
        index_repository_request(Path::new("/home/alice/code/cersei")),
        json!({
            "repo_path": "/home/alice/code/cersei",
            "mode": "fast",
        })
    );
}

#[test]
fn graph_unavailable_message_reports_pre_turn_failure() {
    let mut status = GraphStatus::enabled();
    status.index = IndexState::AutoIndexOff;
    status.project = Some("home-alice-code-cersei".to_string());
    status.repo_root = Some(PathBuf::from("/home/alice/code/cersei"));

    let message = graph_unavailable_message(&status);

    assert!(message.contains("before the agent turn"));
    assert!(message.contains("auto-index off"));
    assert!(message.contains("home-alice-code-cersei"));
}

#[test]
fn project_list_contains_uses_project_names() {
    let output = json!({
        "projects": [
            {
                "name": "home-alice-code-cersei",
                "root_path": "/home/alice/code/cersei",
                "nodes": 9922,
                "edges": 33398
            }
        ]
    });

    assert!(
        project_list_contains(&output, "home-alice-code-cersei")
            .expect("projects response should decode")
    );
    assert!(
        !project_list_contains(&output, "other-project").expect("projects response should decode")
    );
}

#[test]
fn project_list_requires_structured_projects() {
    let output = json!({
        "error": "project not found or not indexed"
    });

    let error = project_list_contains(&output, "home-alice-code-cersei")
        .expect_err("error output is not a project list");

    assert_eq!(
        error.to_string(),
        "codebase-memory CLI list_projects response missing projects"
    );
}

#[test]
fn index_status_decodes_known_statuses() {
    assert_eq!(
        decode_cli_index_status(&json!({ "status": "ready" })).expect("ready status should decode"),
        CliIndexStatus::Ready
    );
    assert_eq!(
        decode_cli_index_status(&json!({ "status": "not_indexed" }))
            .expect("missing status should decode"),
        CliIndexStatus::Missing
    );
}

#[test]
fn index_status_rejects_untyped_status_response() {
    let error = decode_cli_index_status(&json!({ "project": "home-alice-code-cersei" }))
        .expect_err("status is required");

    assert_eq!(
        error.to_string(),
        "codebase-memory CLI index_status response missing status"
    );
}

#[test]
fn sidecar_error_code_comes_from_code_field_only() {
    let coded = json!({
        "code": "PROJECT_NOT_INDEXED",
        "error": "the wording can change"
    });
    let coded_failure = SidecarFailure::from_cli_output("index_status", Some(&coded), "");

    assert_eq!(
        coded_failure.code,
        Some(SidecarErrorCode::ProjectNotIndexed)
    );

    let uncoded = json!({
        "error": "project not found or not indexed"
    });
    let uncoded_failure = SidecarFailure::from_cli_output("index_status", Some(&uncoded), "");

    assert_eq!(uncoded_failure.code, None);
    assert_eq!(uncoded_failure.message, "project not found or not indexed");
}

#[test]
fn parses_last_json_line_after_logs() {
    let parsed = parse_last_json_line(
        "level=info msg=mem.init\n{\"project\":\"home-alice-code-cersei\",\"status\":\"ready\"}",
    )
    .expect("json line should parse");

    assert_eq!(parsed["status"], "ready");
}
