use std::fmt::{self, Display, Formatter};
use std::path::Path;

use color_eyre::eyre::{Result, eyre};
use serde_json::{Value, json};

use cersei::tools::codebase_memory::protocol::parse_last_json_line;

use super::sidecar::CBM_CACHE_ENV;

pub(super) async fn cli_index_repository(
    binary: &Path,
    cache_dir: &Path,
    repo_root: &Path,
) -> Result<()> {
    let output = run_cli_tool(
        binary,
        cache_dir,
        "index_repository",
        index_repository_request(repo_root),
    )
    .await?;

    match output {
        Ok(_) => Ok(()),
        Err(failure) => Err(eyre!(failure)),
    }
}

pub(super) async fn cli_delete_project(
    binary: &Path,
    cache_dir: &Path,
    project: &str,
) -> Result<()> {
    let output = run_cli_tool(
        binary,
        cache_dir,
        "delete_project",
        delete_project_request(project),
    )
    .await?;

    match output {
        Ok(_) => Ok(()),
        Err(failure) if failure.status.as_deref() == Some("not_found") => Ok(()),
        Err(failure) => Err(eyre!(failure)),
    }
}

pub(super) fn delete_project_request(project: &str) -> Value {
    json!({ "project": project })
}

pub(super) fn index_repository_request(repo_root: &Path) -> Value {
    json!({
        "repo_path": repo_root.display().to_string(),
        "mode": "fast",
        "persistence": false,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SidecarFailure {
    pub(super) message: String,
    pub(super) status: Option<String>,
    tool_name: String,
}

impl SidecarFailure {
    pub(super) fn from_cli_output(tool_name: &str, parsed: Option<&Value>, fallback: &str) -> Self {
        Self {
            message: sidecar_error_message(parsed, fallback),
            status: sidecar_status(parsed),
            tool_name: tool_name.to_string(),
        }
    }
}

impl Display for SidecarFailure {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "codebase-memory CLI {} failed", self.tool_name)?;
        write!(formatter, ": {}", self.message)
    }
}

async fn run_cli_tool(
    binary: &Path,
    cache_dir: &Path,
    tool_name: &str,
    request: Value,
) -> Result<std::result::Result<Value, SidecarFailure>> {
    let request = serde_json::to_string(&request)?;
    let output = tokio::process::Command::new(binary)
        .arg("cli")
        .arg(tool_name)
        .arg(request)
        .env(CBM_CACHE_ENV, cache_dir)
        .output()
        .await?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}\n{stderr}");
    let parsed = parse_last_json_line(&combined);

    if output.status.success() {
        let value =
            parsed.ok_or_else(|| eyre!("codebase-memory CLI {tool_name} returned no JSON"))?;
        return Ok(Ok(value));
    }

    Ok(Err(SidecarFailure::from_cli_output(
        tool_name,
        parsed.as_ref(),
        &combined,
    )))
}

fn sidecar_error_message(parsed: Option<&Value>, fallback: &str) -> String {
    let message = parsed
        .and_then(|value| value.get("message").or_else(|| value.get("error")))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|message| !message.is_empty())
        .map_or_else(|| fallback.trim().to_string(), ToString::to_string);

    if message.is_empty() {
        "no diagnostic output".to_string()
    } else {
        message
    }
}

fn sidecar_status(parsed: Option<&Value>) -> Option<String> {
    parsed
        .and_then(|value| value.get("status"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
}
