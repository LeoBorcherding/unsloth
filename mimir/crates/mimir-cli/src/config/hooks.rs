use std::path::{Path, PathBuf};

use mimir_hooks::{CommandFile, CommandProcess};

use super::{ConfigStore, json_io::read_optional_json};
use crate::trust::ProjectResource;

impl ConfigStore {
    pub fn hooks_path(&self) -> PathBuf {
        self.agent_dir.join("hooks.json")
    }

    pub(crate) fn load_configured_hooks(
        &self,
        cwd: &Path,
        project_trusted: bool,
    ) -> (Vec<CommandProcess>, Vec<String>) {
        let mut warnings = Vec::new();
        let mut hooks = load_hooks_file(&self.hooks_path(), &mut warnings);
        let project_path = ProjectResource::Hooks.path(cwd);
        if project_trusted {
            hooks.extend(load_hooks_file(&project_path, &mut warnings));
        } else if project_path.exists() {
            warnings.push(format!(
                "Skipping project hooks {} because the project is not trusted",
                project_path.display()
            ));
        }
        (hooks, warnings)
    }
}

#[cfg(test)]
pub(super) fn project_hooks_path(cwd: &Path) -> PathBuf {
    ProjectResource::Hooks.path(cwd)
}

fn load_hooks_file(path: &Path, warnings: &mut Vec<String>) -> Vec<CommandProcess> {
    let Some(value) = read_optional_json(path, warnings) else {
        return Vec::new();
    };
    let hook_file = match serde_json::from_value::<CommandFile>(value) {
        Ok(hook_file) => hook_file,
        Err(error) => {
            warnings.push(format!("Ignoring hooks file {}: {error}", path.display()));
            return Vec::new();
        }
    };

    let source = path.display().to_string();
    let mut hooks = Vec::new();
    for (event, definitions) in hook_file.hooks {
        for definition in definitions {
            match CommandProcess::from_definition_with_source(
                event,
                definition,
                Some(source.clone()),
            ) {
                Ok(hook) => hooks.push(hook),
                Err(error) => warnings.push(format!("{}: {error}", path.display())),
            }
        }
    }
    hooks
}
