//! `mimir plugin new` scaffolds a plugin project; `mimir plugin dev` builds,
//! installs and rebuilds it on every change. Running sessions reload installed
//! plugins at their next idle moment, so an edit shows up between turns.

use std::{
    path::{Path, PathBuf},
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
    if !target_installed(&directory) {
        bail!("the {TARGET} target is missing; run `rustup target add {TARGET}`");
    }
    let (notify_change, mut changes) = tokio::sync::mpsc::unbounded_channel();
    let root = directory.clone();
    let mut watcher = notify::recommended_watcher(move |event: notify::Result<notify::Event>| {
        if let Ok(event) = event
            && !event.kind.is_access()
            && event.paths.iter().any(|path| is_source(&root, path))
        {
            let _ = notify_change.send(());
        }
    })?;
    // Watch everything but build output, which would add a watch per directory.
    watcher.watch(&directory, RecursiveMode::NonRecursive)?;
    for entry in std::fs::read_dir(&directory)? {
        let path = entry?.path();
        if path.is_dir() && is_source(&directory, &path) {
            watcher.watch(&path, RecursiveMode::Recursive)?;
        }
    }
    let interrupt = tokio::signal::ctrl_c();
    tokio::pin!(interrupt);
    loop {
        tokio::select! {
            biased;
            _ = &mut interrupt => return Ok(()),
            result = build_and_install(runtime, &directory) => match result {
                Ok(id) => println!(
                    "Installed {id}; running sessions reload it when idle. Logs: mimir plugin logs -f {id}"
                ),
                Err(error) => eprintln!("{error}"),
            },
        }
        println!("Watching {} (Ctrl-C to stop)…", directory.display());
        tokio::select! {
            biased;
            _ = &mut interrupt => return Ok(()),
            change = changes.recv() => if change.is_none() { return Ok(()) },
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        while changes.try_recv().is_ok() {}
    }
}

/// Changes outside `target/` and `Cargo.lock` trigger a rebuild.
fn is_source(root: &Path, path: &Path) -> bool {
    let relative = path.strip_prefix(root).unwrap_or(path);
    !relative.starts_with("target") && !relative.ends_with("Cargo.lock")
}

/// Build in release mode, then install a staged package holding the manifest
/// and the artifact at the manifest's `artifact` path.
async fn build_and_install(runtime: &RuntimeHost, directory: &Path) -> Result<String> {
    let wasm = build(directory).await?;
    let manifest_path = directory.join(mimir_plugin::MANIFEST_FILE_NAME);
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
    std::fs::copy(wasm, destination)?;
    std::fs::copy(
        &manifest_path,
        staged.path().join(mimir_plugin::MANIFEST_FILE_NAME),
    )?;
    let package =
        crate::extensions::plugins::install(runtime, &staged.path().display().to_string(), None)
            .await?;
    Ok(package.id)
}

/// Cargo's own report of the component it built for this directory's package,
/// so workspaces with several plugins and renamed crates resolve correctly.
async fn build(directory: &Path) -> Result<PathBuf> {
    let output = tokio::process::Command::new("cargo")
        .args([
            "build",
            "--release",
            "--target",
            TARGET,
            "--message-format=json-render-diagnostics",
        ])
        .current_dir(directory)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .kill_on_drop(true)
        .output()
        .await?;
    if !output.status.success() {
        bail!("build failed; fix the errors above and save again");
    }
    let manifest = directory.join("Cargo.toml");
    component_artifact(&String::from_utf8_lossy(&output.stdout), &manifest)
        .ok_or_else(|| eyre!("{} built no cdylib component", manifest.display()))
}

/// The `.wasm` among the compiler artifacts of the package at `manifest`.
fn component_artifact(messages: &str, manifest: &Path) -> Option<PathBuf> {
    messages
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|message| {
            message["reason"] == "compiler-artifact"
                && message["manifest_path"].as_str().map(Path::new) == Some(manifest)
        })
        .flat_map(|message| message["filenames"].as_array().cloned().unwrap_or_default())
        .filter_map(|file| file.as_str().map(PathBuf::from))
        .find(|file| {
            file.extension()
                .is_some_and(|extension| extension == "wasm")
        })
}

/// Run in the project so its `rust-toolchain.toml` applies.
fn target_installed(directory: &Path) -> bool {
    std::process::Command::new("rustc")
        .args(["--print", "target-libdir", "--target", TARGET])
        .current_dir(directory)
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

/// A Cargo package name: lowercase words joined by `-`, not starting with a digit.
fn slug(name: &str) -> String {
    let slug = name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    if slug.starts_with(|character: char| character.is_ascii_digit()) {
        format!("plugin-{slug}")
    } else {
        slug
    }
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
        assert_eq!(slug("2048"), "plugin-2048");
    }

    #[test]
    fn the_component_is_the_one_built_for_this_package() {
        let artifact = |package: &str| {
            serde_json::json!({
                "reason": "compiler-artifact",
                "manifest_path": format!("/ws/{package}/Cargo.toml"),
                "filenames": [format!("/ws/target/wasm32-wasip2/release/{package}.wasm")],
            })
            .to_string()
        };
        let messages = [artifact("alpha"), artifact("beta")].join("\n");
        assert_eq!(
            component_artifact(&messages, Path::new("/ws/beta/Cargo.toml")),
            Some(PathBuf::from("/ws/target/wasm32-wasip2/release/beta.wasm"))
        );
        assert_eq!(
            component_artifact(&messages, Path::new("/ws/gamma/Cargo.toml")),
            None
        );
    }
}
