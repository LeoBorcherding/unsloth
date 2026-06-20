use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use serde_json::json;

use cersei::tools::codebase_memory::protocol::parse_last_json_line;

use super::protocol::{SidecarFailure, delete_project_request, index_repository_request};
use super::sidecar::{
    CBM_CACHE_ENV, SIDECAR_ENV, SIDECAR_NAME, cache_dir_for_home, missing_sidecar_message,
    resolve_sidecar_binary, sidecar_server_config,
};
use super::{GraphSettings, GraphStatus, IndexState, graph_unavailable_message, prepare};
use crate::session::ToolProfile;

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    key: &'static str,
    previous: Option<OsString>,
}

impl EnvGuard {
    fn set(key: &'static str, value: impl AsRef<OsStr>) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: these tests serialize all reads and writes for this env var.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: these tests serialize all reads and writes for this env var.
        unsafe {
            match &self.previous {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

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
        delete_project_request("home-alice-code-cersei"),
        json!({ "project": "home-alice-code-cersei" })
    );
    assert_eq!(
        index_repository_request(Path::new("/home/alice/code/cersei")),
        json!({
            "repo_path": "/home/alice/code/cersei",
            "mode": "fast",
            "persistence": false,
        })
    );
}

#[cfg(unix)]
#[tokio::test]
async fn graph_startup_indexes_repo_even_when_cache_would_be_ready() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let repo = temp.path().join("repo");
    std::fs::create_dir(&repo).expect("repo dir should be created");
    let status = Command::new("git")
        .arg("init")
        .arg("-q")
        .arg(&repo)
        .status()
        .expect("git init should run");
    assert!(status.success(), "git init should succeed");

    let log_path = temp.path().join("fake-codebase-memory.log");
    let sidecar_path = temp.path().join("fake-codebase-memory-mcp");
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$2\" >> '{}'\ncase \"$2\" in\n  delete_project) echo '{{\"project\":\"fake\",\"status\":\"deleted\"}}' ;;\n  index_repository) echo '{{\"project\":\"fake\",\"status\":\"indexed\"}}' ;;\n  index_status) echo '{{\"project\":\"fake\",\"status\":\"ready\"}}' ;;\n  list_projects) echo '{{\"projects\":[{{\"name\":\"fake\"}}]}}' ;;\n  *) echo '{{\"error\":\"unexpected tool\"}}' ; exit 1 ;;\nesac\n",
        log_path.display()
    );
    std::fs::write(&sidecar_path, script).expect("fake sidecar should be written");
    let chmod = Command::new("chmod")
        .arg("+x")
        .arg(&sidecar_path)
        .status()
        .expect("chmod should run");
    assert!(chmod.success(), "chmod should succeed");

    let _sidecar_env = EnvGuard::set(SIDECAR_ENV, &sidecar_path);
    let _home_env = EnvGuard::set("HOME", temp.path());

    let status = prepare(ToolProfile::Graph, &GraphSettings::default(), &repo).await;

    assert_eq!(status.index, IndexState::Ready);
    assert_eq!(
        std::fs::read_to_string(log_path).expect("fake sidecar log should exist"),
        "delete_project\nindex_repository\n"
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
fn sidecar_failure_uses_structured_error_message() {
    let coded = json!({
        "code": "PROJECT_NOT_INDEXED",
        "error": "the wording can change"
    });
    let coded_failure = SidecarFailure::from_cli_output("index_status", Some(&coded), "");

    assert_eq!(coded_failure.message, "the wording can change");
    assert_eq!(coded_failure.status, None);

    let not_found = json!({
        "project": "home-alice-code-cersei",
        "status": "not_found"
    });
    let not_found_failure = SidecarFailure::from_cli_output("delete_project", Some(&not_found), "");

    assert_eq!(not_found_failure.status.as_deref(), Some("not_found"));
}

#[test]
fn parses_last_json_line_after_logs() {
    let parsed = parse_last_json_line(
        "level=info msg=mem.init\n{\"project\":\"home-alice-code-cersei\",\"status\":\"ready\"}",
    )
    .expect("json line should parse");

    assert_eq!(parsed["status"], "ready");
}
