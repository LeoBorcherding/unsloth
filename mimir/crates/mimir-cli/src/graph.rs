mod protocol;
mod sidecar;
mod status;

#[cfg(test)]
mod tests;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use color_eyre::eyre::{Result, eyre};

use cersei::tools::tool_primitives::git;

use self::protocol::{CliIndexStatus, cli_index_repository, cli_index_status};
use self::sidecar::{SidecarRuntime, missing_sidecar_message};
pub use self::status::{GraphSettings, GraphStatus, IndexState, SidecarState};
use crate::session::ToolProfile;

#[derive(Debug, Clone)]
struct ResolvedRepo {
    root: PathBuf,
    project: String,
}

#[derive(Debug, Clone)]
struct PreparedGraph {
    status: GraphStatus,
    sidecar: Option<SidecarRuntime>,
}

pub async fn prepare(profile: ToolProfile, settings: &GraphSettings, cwd: &Path) -> GraphStatus {
    prepare_graph(profile, settings, cwd).await.status
}

async fn prepare_graph(
    profile: ToolProfile,
    settings: &GraphSettings,
    cwd: &Path,
) -> PreparedGraph {
    if !profile.is_graph() {
        return PreparedGraph {
            status: GraphStatus::disabled(),
            sidecar: None,
        };
    }

    let sidecar = SidecarRuntime::current();
    let mut status = GraphStatus::enabled();
    let Some(repo_root) = git::repo_root(cwd).await else {
        status.index = IndexState::NotGitRepo;
        return PreparedGraph {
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
        return PreparedGraph {
            status,
            sidecar: Some(sidecar),
        };
    }

    if let Err(error) = sidecar.ensure_cache_dir().await {
        status.index = IndexState::Error;
        status.error = Some(format!("Failed to create graph cache: {error}"));
        return PreparedGraph {
            status,
            sidecar: Some(sidecar),
        };
    }

    if !sidecar.exists().await {
        status.sidecar = SidecarState::Missing;
        status.index = IndexState::NotChecked;
        status.error = Some(missing_sidecar_message(&sidecar.binary));
        return PreparedGraph {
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

    PreparedGraph {
        status,
        sidecar: Some(sidecar),
    }
}

pub async fn prepare_mcp_manager(
    profile: ToolProfile,
    settings: &GraphSettings,
    cwd: &Path,
) -> (GraphStatus, Result<Option<Arc<cersei::mcp::McpManager>>>) {
    let PreparedGraph {
        mut status,
        sidecar,
    } = prepare_graph(profile, settings, cwd).await;
    if !profile.is_graph() {
        return (status, Ok(None));
    }

    if let Some(error) = status.error.clone() {
        return (status, Err(eyre!(error)));
    }

    if status.index != IndexState::Ready {
        let error = graph_unavailable_message(&status);
        status.error = Some(error.clone());
        return (status, Err(eyre!(error)));
    }

    let Some(sidecar) = sidecar else {
        let error = "Graph Mode setup failed: sidecar did not start.".to_string();
        status.error = Some(error.clone());
        return (status, Err(eyre!(error)));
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

fn graph_unavailable_message(status: &GraphStatus) -> String {
    let mut message = format!(
        "Graph Mode setup failed before the agent turn: index is {}",
        status.index
    );
    if let Some(project) = &status.project {
        let _ = write!(message, " for project {project}");
    }
    if let Some(repo_root) = &status.repo_root {
        let _ = write!(message, " at {}", repo_root.display());
    }
    message
}

pub async fn connect_sidecar() -> Result<Arc<cersei::mcp::McpManager>> {
    SidecarRuntime::current().connect().await
}
