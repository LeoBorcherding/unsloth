use std::ffi::OsString;
use std::fmt::{self, Display, Formatter};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use color_eyre::eyre::{Result, eyre};
use serde_json::{Value, json};

use cersei::tools::codebase_memory::protocol::parse_last_json_line;
use cersei::tools::tool_primitives::git;

const SIDECAR_NAME: &str = "codebase-memory";
const SIDECAR_ENV: &str = "MIMIR_CODEBASE_MEMORY_MCP";
const CBM_CACHE_ENV: &str = "CBM_CACHE_DIR";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodebaseSettings {
    pub enabled: bool,
    pub auto_index: bool,
}

impl Default for CodebaseSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            auto_index: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarState {
    Disabled,
    StartsWithModel,
    Missing,
    Available,
    Connected,
    Error,
}

impl Display for SidecarState {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let value = match self {
            Self::Disabled => "disabled",
            Self::StartsWithModel => "starts with model",
            Self::Missing => "missing",
            Self::Available => "available",
            Self::Connected => "connected",
            Self::Error => "error",
        };
        formatter.write_str(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexState {
    NotChecked,
    NotGitRepo,
    AutoIndexOff,
    Indexing,
    Ready,
    Error,
}

impl Display for IndexState {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let value = match self {
            Self::NotChecked => "not checked",
            Self::NotGitRepo => "not a git repo",
            Self::AutoIndexOff => "auto-index off",
            Self::Indexing => "indexing",
            Self::Ready => "ready",
            Self::Error => "error",
        };
        formatter.write_str(value)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodebaseStatus {
    pub sidecar: SidecarState,
    pub index: IndexState,
    pub project: Option<String>,
    pub repo_root: Option<PathBuf>,
    pub error: Option<String>,
}

impl CodebaseStatus {
    pub fn disabled() -> Self {
        Self {
            sidecar: SidecarState::Disabled,
            index: IndexState::NotChecked,
            project: None,
            repo_root: None,
            error: None,
        }
    }

    pub fn enabled() -> Self {
        Self {
            sidecar: SidecarState::StartsWithModel,
            index: IndexState::NotChecked,
            project: None,
            repo_root: None,
            error: None,
        }
    }

    pub fn has_error(&self) -> bool {
        self.error.is_some()
    }
}

impl Default for CodebaseStatus {
    fn default() -> Self {
        Self::disabled()
    }
}

#[derive(Debug, Clone)]
struct SidecarRuntime {
    binary: PathBuf,
    cache_dir: PathBuf,
}

impl SidecarRuntime {
    fn current() -> Self {
        Self {
            binary: sidecar_binary(),
            cache_dir: default_cache_dir(),
        }
    }

    async fn ensure_cache_dir(&self) -> Result<()> {
        tokio::fs::create_dir_all(&self.cache_dir).await?;
        Ok(())
    }

    async fn exists(&self) -> bool {
        sidecar_exists(&self.binary).await
    }

    async fn connect(&self) -> Result<Arc<cersei::mcp::McpManager>> {
        self.ensure_cache_dir().await?;
        if !self.exists().await {
            return Err(eyre!(missing_sidecar_message(&self.binary)));
        }
        let config = sidecar_server_config(&self.binary, &self.cache_dir);
        let manager = Arc::new(cersei::mcp::McpManager::connect(&[config]).await?);
        let statuses = manager.server_statuses().await;
        if !statuses.contains_key(SIDECAR_NAME) {
            return Err(eyre!("codebase sidecar did not connect"));
        }
        Ok(manager)
    }
}

#[derive(Debug, Clone)]
struct ResolvedRepo {
    root: PathBuf,
    project: String,
}

#[derive(Debug, Clone)]
struct PreparedCodebase {
    status: CodebaseStatus,
    sidecar: Option<SidecarRuntime>,
}

pub async fn prepare(settings: &CodebaseSettings, cwd: &Path) -> CodebaseStatus {
    prepare_codebase(settings, cwd).await.status
}

async fn prepare_codebase(settings: &CodebaseSettings, cwd: &Path) -> PreparedCodebase {
    if !settings.enabled {
        return PreparedCodebase {
            status: CodebaseStatus::disabled(),
            sidecar: None,
        };
    }

    let sidecar = SidecarRuntime::current();
    let mut status = CodebaseStatus::enabled();
    let Some(repo_root) = git::repo_root(cwd).await else {
        status.index = IndexState::NotGitRepo;
        return PreparedCodebase {
            status,
            sidecar: Some(sidecar),
        };
    };

    let repo = ResolvedRepo {
        project: cersei::tools::codebase_memory::project_name_for_path(&repo_root),
        root: repo_root,
    };
    status.project = Some(repo.project.clone());
    status.repo_root = Some(repo.root.clone());

    if !settings.auto_index {
        status.index = IndexState::AutoIndexOff;
        return PreparedCodebase {
            status,
            sidecar: Some(sidecar),
        };
    }

    if let Err(error) = sidecar.ensure_cache_dir().await {
        status.index = IndexState::Error;
        status.error = Some(format!("Failed to create codebase cache: {error}"));
        return PreparedCodebase {
            status,
            sidecar: Some(sidecar),
        };
    }

    if !sidecar.exists().await {
        status.sidecar = SidecarState::Missing;
        status.index = IndexState::NotChecked;
        status.error = Some(missing_sidecar_message(&sidecar.binary));
        return PreparedCodebase {
            status,
            sidecar: Some(sidecar),
        };
    }
    status.sidecar = SidecarState::Available;

    match cli_index_status(&sidecar.binary, &sidecar.cache_dir, &repo.project).await {
        Ok(CliIndexStatus::Ready) => {
            status.index = IndexState::Ready;
        }
        Ok(CliIndexStatus::Missing) => {
            status.index = IndexState::Indexing;
            match cli_index_repository(&sidecar.binary, &sidecar.cache_dir, &repo.root).await {
                Ok(()) => status.index = IndexState::Ready,
                Err(error) => {
                    status.index = IndexState::Error;
                    status.error = Some(error.to_string());
                }
            }
        }
        Err(error) => {
            status.index = IndexState::Error;
            status.error = Some(error.to_string());
        }
    }

    PreparedCodebase {
        status,
        sidecar: Some(sidecar),
    }
}

pub async fn prepare_mcp_manager(
    settings: &CodebaseSettings,
    cwd: &Path,
) -> (CodebaseStatus, Result<Option<Arc<cersei::mcp::McpManager>>>) {
    let PreparedCodebase {
        mut status,
        sidecar,
    } = prepare_codebase(settings, cwd).await;
    if !settings.enabled {
        return (status, Ok(None));
    }

    if let Some(error) = status.error.clone() {
        return (status, Err(eyre!(error)));
    }

    let Some(sidecar) = sidecar else {
        return (status, Ok(None));
    };

    match sidecar.connect().await {
        Ok(manager) => {
            status.sidecar = SidecarState::Connected;
            (status, Ok(Some(manager)))
        }
        Err(error) => {
            status.sidecar = SidecarState::Error;
            status.error = Some(error.to_string());
            (status, Err(error))
        }
    }
}

pub async fn connect_sidecar() -> Result<Arc<cersei::mcp::McpManager>> {
    SidecarRuntime::current().connect().await
}

pub(crate) fn sidecar_binary() -> PathBuf {
    let current_exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("mimir"));
    resolve_sidecar_binary(&current_exe, std::env::var_os(SIDECAR_ENV))
}

pub(crate) fn resolve_sidecar_binary(
    current_exe: &Path,
    env_override: Option<OsString>,
) -> PathBuf {
    if let Some(path) = env_override.filter(|value| !value.is_empty()) {
        return PathBuf::from(path);
    }

    current_exe
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(platform_sidecar_name())
}

pub(crate) fn default_cache_dir() -> PathBuf {
    home_dir()
        .join(".mimir")
        .join("codebase-memory")
        .join("cache")
}

#[cfg(test)]
pub(crate) fn cache_dir_for_home(home: &Path) -> PathBuf {
    home.join(".mimir").join("codebase-memory").join("cache")
}

pub(crate) fn sidecar_server_config(
    binary: &Path,
    cache_dir: &Path,
) -> cersei::mcp::McpServerConfig {
    let mut config =
        cersei::mcp::McpServerConfig::stdio(SIDECAR_NAME, binary.display().to_string(), &[]);
    config
        .env
        .insert(CBM_CACHE_ENV.to_string(), cache_dir.display().to_string());
    config
}

pub(crate) fn index_status_request(project: &str) -> Value {
    json!({ "project": project })
}

pub(crate) fn index_repository_request(repo_root: &Path) -> Value {
    json!({
        "repo_path": repo_root.display().to_string(),
        "mode": "fast",
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CliIndexStatus {
    Ready,
    Missing,
}

async fn cli_index_status(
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

async fn cli_index_repository(binary: &Path, cache_dir: &Path, repo_root: &Path) -> Result<()> {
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

async fn cli_project_exists(binary: &Path, cache_dir: &Path, project: &str) -> Result<bool> {
    let output = run_cli_tool(binary, cache_dir, "list_projects", json!({})).await?;
    let output = output.map_err(|failure| eyre!(failure))?;
    project_list_contains(&output, project)
}

fn decode_cli_index_status(value: &Value) -> Result<CliIndexStatus> {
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

fn project_list_contains(value: &Value, project: &str) -> Result<bool> {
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
enum SidecarErrorCode {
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
struct SidecarFailure {
    tool_name: String,
    code: Option<SidecarErrorCode>,
    message: String,
}

impl SidecarFailure {
    fn from_cli_output(tool_name: &str, parsed: Option<&Value>, fallback: &str) -> Self {
        Self {
            tool_name: tool_name.to_string(),
            code: sidecar_error_code(parsed),
            message: sidecar_error_message(parsed, fallback),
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

async fn sidecar_exists(binary: &Path) -> bool {
    tokio::fs::metadata(binary)
        .await
        .is_ok_and(|metadata| metadata.is_file())
}

fn missing_sidecar_message(binary: &Path) -> String {
    format!(
        "Codebase sidecar not found at {}. Place codebase-memory-mcp beside mimir or set {SIDECAR_ENV}.",
        binary.display()
    )
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from)
}

const fn platform_sidecar_name() -> &'static str {
    if cfg!(windows) {
        "codebase-memory-mcp.exe"
    } else {
        "codebase-memory-mcp"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            !project_list_contains(&output, "other-project")
                .expect("projects response should decode")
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
            decode_cli_index_status(&json!({ "status": "ready" }))
                .expect("ready status should decode"),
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
}
