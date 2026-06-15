use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use color_eyre::eyre::{Result, eyre};

pub(super) const SIDECAR_NAME: &str = "codebase-memory";
pub(super) const SIDECAR_ENV: &str = "MIMIR_CODEBASE_MEMORY_MCP";
pub(super) const CBM_CACHE_ENV: &str = "CBM_CACHE_DIR";

#[derive(Debug, Clone)]
pub(super) struct SidecarRuntime {
    pub(super) binary: PathBuf,
    pub(super) cache_dir: PathBuf,
}

impl SidecarRuntime {
    pub(super) fn current() -> Self {
        Self {
            binary: sidecar_binary(),
            cache_dir: default_cache_dir(),
        }
    }

    pub(super) async fn ensure_cache_dir(&self) -> Result<()> {
        tokio::fs::create_dir_all(&self.cache_dir).await?;
        Ok(())
    }

    pub(super) async fn exists(&self) -> bool {
        sidecar_exists(&self.binary).await
    }

    pub(super) async fn connect(&self) -> Result<Arc<cersei::mcp::McpManager>> {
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

pub(super) fn sidecar_binary() -> PathBuf {
    let current_exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("mimir"));
    resolve_sidecar_binary(&current_exe, std::env::var_os(SIDECAR_ENV))
}

pub(super) fn resolve_sidecar_binary(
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

pub(super) fn default_cache_dir() -> PathBuf {
    home_dir()
        .join(".mimir")
        .join("codebase-memory")
        .join("cache")
}

#[cfg(test)]
pub(super) fn cache_dir_for_home(home: &Path) -> PathBuf {
    home.join(".mimir").join("codebase-memory").join("cache")
}

pub(super) fn sidecar_server_config(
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

pub(super) async fn sidecar_exists(binary: &Path) -> bool {
    tokio::fs::metadata(binary)
        .await
        .is_ok_and(|metadata| metadata.is_file())
}

pub(super) fn missing_sidecar_message(binary: &Path) -> String {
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
