//! `mimir plugin new` scaffolds a plugin project; `mimir plugin dev` builds,
//! installs and rebuilds it on every change. Running sessions reload installed
//! plugins at their next idle moment, so an edit shows up between turns.

use std::{
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use color_eyre::eyre::{Result, bail, eyre};
use notify::{RecursiveMode, Watcher};

use crate::runtime::RuntimeHost;

const TARGET: &str = "wasm32-wasip2";
const TEMPLATE_CARGO: &str = include_str!("../../mimir-plugin-sdk/template/Cargo.toml");
const TEMPLATE_MANIFEST: &str = include_str!("../../mimir-plugin-sdk/template/mimir-plugin.toml");
const TEMPLATE_LIB: &str = include_str!("../../mimir-plugin-sdk/template/src/lib.rs");
const TEMPLATE_README: &str = "# Mimir plugin\n\nRun `cargo generate-lockfile` before the first build. Use `mimir plugin check .` to validate the package.\n";
/// Present when Mimir runs from a source checkout.
const CHECKOUT_SDK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../mimir-plugin-sdk");

pub(crate) fn new_project(directory: &Path) -> Result<()> {
    if directory.exists() {
        bail!("{} already exists", directory.display());
    }
    let slug = directory
        .file_name()
        .and_then(|name| name.to_str())
        .map(slug)
        .filter(|slug| !slug.is_empty())
        .ok_or_else(|| eyre!("cannot derive a plugin name from {}", directory.display()))?;
    let sdk = Path::new(CHECKOUT_SDK).canonicalize().map_or_else(
        |_| r#"{ git = "https://github.com/wasimysaid/mimir" }"#.to_string(),
        |path| format!("{{ path = {:?} }}", path.display().to_string()),
    );
    let cargo = TEMPLATE_CARGO
        .replace("name = \"mimir-counter\"", &format!("name = \"{slug}\""))
        .replace(
            &format!("mimir-plugin-sdk = \"{}\"", sdk_version()),
            &format!("mimir-plugin-sdk = {sdk}"),
        );
    let manifest = TEMPLATE_MANIFEST.replace(
        "id = \"example.counter\"",
        &format!("id = \"local.{slug}\"\nname = \"{slug}\""),
    );
    std::fs::create_dir_all(directory.join("src"))?;
    std::fs::write(directory.join("Cargo.toml"), cargo)?;
    std::fs::write(directory.join("mimir-plugin.toml"), manifest)?;
    std::fs::write(directory.join("src/lib.rs"), TEMPLATE_LIB)?;
    std::fs::write(directory.join("README.md"), TEMPLATE_README)?;
    std::fs::write(directory.join(".gitignore"), "/target\n/Cargo.lock\n")?;
    println!(
        "Created plugin local.{slug} in {}.\nNext: mimir plugin dev {}",
        directory.display(),
        directory.display()
    );
    Ok(())
}

pub(crate) async fn dev(runtime: &RuntimeHost, directory: &Path) -> Result<()> {
    let directory = directory.canonicalize()?;
    if !target_installed() {
        bail!("the {TARGET} target is missing; run `rustup target add {TARGET}`");
    }
    let project = Project::read(&directory)?;
    let (notify_change, mut changes) = tokio::sync::mpsc::unbounded_channel();
    let target_dir = project.target_dir.clone();
    let mut watcher = notify::recommended_watcher(move |event: notify::Result<notify::Event>| {
        if let Ok(event) = event
            && !event.kind.is_access()
            && event
                .paths
                .iter()
                .any(|path| !path.starts_with(&target_dir) && !path.ends_with("Cargo.lock"))
        {
            let _ = notify_change.send(());
        }
    })?;
    watcher.watch(&directory, RecursiveMode::Recursive)?;
    loop {
        match build_and_install(runtime, &project).await {
            Ok(id) => println!(
                "Installed {id}; running sessions reload it when idle. Logs: mimir plugin logs -f {id}"
            ),
            Err(error) => eprintln!("{error}"),
        }
        println!("Watching {} (Ctrl-C to stop)…", directory.display());
        tokio::select! {
            change = changes.recv() => if change.is_none() { return Ok(()) },
            _ = tokio::signal::ctrl_c() => return Ok(()),
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        while changes.try_recv().is_ok() {}
    }
}

struct Project {
    directory: PathBuf,
    target_dir: PathBuf,
    /// The cdylib file name produced by Cargo, e.g. `my_plugin.wasm`.
    wasm: String,
}

impl Project {
    fn read(directory: &Path) -> Result<Self> {
        let output = Command::new("cargo")
            .args(["metadata", "--no-deps", "--format-version", "1"])
            .current_dir(directory)
            .output()?;
        if !output.status.success() {
            bail!(
                "cargo metadata failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let metadata: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        let target = metadata["packages"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|package| package["targets"].as_array().into_iter().flatten())
            .find(|target| {
                target["kind"]
                    .as_array()
                    .is_some_and(|kinds| kinds.iter().any(|kind| kind == "cdylib"))
            })
            .ok_or_else(|| eyre!("{} has no cdylib target", directory.display()))?;
        Ok(Self {
            directory: directory.to_path_buf(),
            target_dir: metadata["target_directory"]
                .as_str()
                .map(PathBuf::from)
                .ok_or_else(|| eyre!("cargo metadata has no target directory"))?,
            wasm: format!(
                "{}.wasm",
                target["name"]
                    .as_str()
                    .unwrap_or_default()
                    .replace('-', "_")
            ),
        })
    }
}

/// Build in release mode, then install a staged package holding the manifest
/// and the artifact at the manifest's `artifact` path.
async fn build_and_install(runtime: &RuntimeHost, project: &Project) -> Result<String> {
    let status = Command::new("cargo")
        .args(["build", "--release", "--target", TARGET])
        .current_dir(&project.directory)
        .status()?;
    if !status.success() {
        bail!("build failed; fix the errors above and save again");
    }
    let manifest_path = project.directory.join(mimir_plugin::MANIFEST_FILE_NAME);
    let manifest: toml::Table = toml::from_str(&std::fs::read_to_string(&manifest_path)?)?;
    let artifact = manifest
        .get("artifact")
        .and_then(toml::Value::as_str)
        .ok_or_else(|| eyre!("{} has no artifact", manifest_path.display()))?;
    let staged = tempfile::tempdir()?;
    let destination = staged.path().join(artifact);
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::copy(
        project
            .target_dir
            .join(TARGET)
            .join("release")
            .join(&project.wasm),
        destination,
    )?;
    std::fs::copy(
        &manifest_path,
        staged.path().join(mimir_plugin::MANIFEST_FILE_NAME),
    )?;
    let package =
        crate::extensions::plugins::install(runtime, &staged.path().display().to_string(), None)
            .await?;
    Ok(package.id)
}

fn target_installed() -> bool {
    Command::new("rustc")
        .args(["--print", "target-libdir", "--target", TARGET])
        .output()
        .is_ok_and(|output| {
            output.status.success()
                && Path::new(String::from_utf8_lossy(&output.stdout).trim()).is_dir()
        })
}

fn sdk_version() -> &'static str {
    TEMPLATE_CARGO
        .lines()
        .find_map(|line| line.strip_prefix("mimir-plugin-sdk = \""))
        .and_then(|rest| rest.strip_suffix('"'))
        .expect("the template depends on a released SDK version")
}

fn slug(name: &str) -> String {
    name.chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_project_points_at_the_checkout_sdk() {
        let temp = tempfile::tempdir().unwrap();
        let directory = temp.path().join("My Plugin");
        new_project(&directory).unwrap();
        let cargo = std::fs::read_to_string(directory.join("Cargo.toml")).unwrap();
        assert!(cargo.contains("name = \"my-plugin\""), "{cargo}");
        assert!(cargo.contains("mimir-plugin-sdk = { path = "), "{cargo}");
        let manifest = std::fs::read_to_string(directory.join("mimir-plugin.toml")).unwrap();
        assert!(manifest.contains("id = \"local.my-plugin\""), "{manifest}");
        assert!(new_project(&directory).is_err(), "never overwrites");
    }
}
