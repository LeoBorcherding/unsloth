use std::fmt::{self, Display, Formatter};
use std::path::Path;

use color_eyre::eyre::{Result, eyre};
use serde_json::{Value, json};

use cersei::tools::codebase_memory::protocol::parse_last_json_line;

use super::sidecar::CBM_CACHE_ENV;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CliIndexStatus {
    Ready,
    Missing,
}

pub(super) async fn cli_index_status(
    binary: &Path,
    cache_dir: &Path,
    project: &str,
) -> Result<CliIndexStatus> {
    if !cli_project_exists(binary, cache_dir, project).await? {
        return Ok(CliIndexStatus::Missing);
    }

    let output = run_cli_tool(
        binary,
        cache_dir,
        "index_status",
        index_status_request(project),
    )
    .await?;
    match output {
        Ok(value) => decode_cli_index_status(&value),
        Err(failure) if failure.code == Some(SidecarErrorCode::ProjectNotIndexed) => {
            Ok(CliIndexStatus::Missing)
        }
        Err(failure) => Err(eyre!(failure)),
    }
}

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

pub(super) fn index_status_request(project: &str) -> Value {
    json!({ "project": project })
}

pub(super) fn index_repository_request(repo_root: &Path) -> Value {
    json!({
        "repo_path": repo_root.display().to_string(),
        "mode": "fast",
    })
}

pub(super) fn decode_cli_index_status(value: &Value) -> Result<CliIndexStatus> {
    match value.get("status").and_then(Value::as_str) {
        Some("ready") => Ok(CliIndexStatus::Ready),
        Some("missing" | "not_indexed" | "indexing") => Ok(CliIndexStatus::Missing),
        Some(status) => Err(eyre!(
            "codebase-memory CLI index_status returned unsupported status {status:?}"
        )),
        None => Err(eyre!(
            "codebase-memory CLI index_status response missing status"
        )),
    }
}

pub(super) fn project_list_contains(value: &Value, project: &str) -> Result<bool> {
    let projects = value
        .get("projects")
        .and_then(Value::as_array)
        .ok_or_else(|| eyre!("codebase-memory CLI list_projects response missing projects"))?;

    Ok(projects
        .iter()
        .filter_map(|project| project.get("name").and_then(Value::as_str))
        .any(|name| name == project))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SidecarErrorCode {
    ProjectNotIndexed,
}

impl SidecarErrorCode {
    const PROJECT_NOT_INDEXED: &'static str = "PROJECT_NOT_INDEXED";

    const fn as_str(self) -> &'static str {
        match self {
            Self::ProjectNotIndexed => Self::PROJECT_NOT_INDEXED,
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            Self::PROJECT_NOT_INDEXED => Some(Self::ProjectNotIndexed),
            _ => None,
        }
    }
}

impl Display for SidecarErrorCode {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SidecarFailure {
    pub(super) code: Option<SidecarErrorCode>,
    pub(super) message: String,
    tool_name: String,
}

impl SidecarFailure {
    pub(super) fn from_cli_output(tool_name: &str, parsed: Option<&Value>, fallback: &str) -> Self {
        Self {
            code: sidecar_error_code(parsed),
            message: sidecar_error_message(parsed, fallback),
            tool_name: tool_name.to_string(),
        }
    }
}

impl Display for SidecarFailure {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "codebase-memory CLI {} failed", self.tool_name)?;
        if let Some(code) = self.code {
            write!(formatter, " [{code}]")?;
        }
        write!(formatter, ": {}", self.message)
    }
}

async fn cli_project_exists(binary: &Path, cache_dir: &Path, project: &str) -> Result<bool> {
    let output = run_cli_tool(binary, cache_dir, "list_projects", json!({})).await?;
    let output = output.map_err(|failure| eyre!(failure))?;
    project_list_contains(&output, project)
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

fn sidecar_error_code(parsed: Option<&Value>) -> Option<SidecarErrorCode> {
    parsed
        .and_then(|value| value.get("code"))
        .and_then(Value::as_str)
        .and_then(SidecarErrorCode::parse)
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
