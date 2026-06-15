mod protocol;
mod sidecar;
mod status;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use color_eyre::eyre::{Result, eyre};

use cersei::tools::tool_primitives::git;

use self::protocol::{CliIndexStatus, cli_index_repository, cli_index_status};
use self::sidecar::{SidecarRuntime, missing_sidecar_message};
pub use self::status::{CodebaseSettings, CodebaseStatus, IndexState, SidecarState};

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
