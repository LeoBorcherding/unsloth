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

pub(crate) fn new_project(directory: &Path, sdk: Option<&Path>) -> Result<()> {
    if directory.exists() {
        bail!("{} already exists", directory.display());
    }
    let slug = directory
        .file_name()
        .and_then(|name| name.to_str())
        .map(slug)
        .filter(|slug| !slug.is_empty())
        .ok_or_else(|| eyre!("cannot derive a plugin name from {}", directory.display()))?;
    let mut cargo: toml::Table = toml::from_str(TEMPLATE_CARGO)?;
    cargo["package"]["name"] = slug.clone().into();
    if let Some(sdk) = sdk {
        let sdk = sdk.canonicalize()?;
        let sdk_manifest: toml::Table =
            toml::from_str(&std::fs::read_to_string(sdk.join("Cargo.toml"))?)?;
        let package = sdk_manifest
            .get("package")
            .and_then(toml::Value::as_table)
            .ok_or_else(|| eyre!("SDK manifest has no package"))?;
        if package.get("name").and_then(toml::Value::as_str) != Some("mimir-plugin-sdk") {
            bail!("--sdk must point to the mimir-plugin-sdk package");
        }
        let version = package
            .get("version")
            .and_then(toml::Value::as_str)
            .ok_or_else(|| eyre!("SDK needs an explicit package version"))?;
        semver::Version::parse(version)?;
        let path = sdk
            .to_str()
            .ok_or_else(|| eyre!("SDK path must be valid UTF-8"))?;
        cargo["dependencies"]["mimir-plugin-sdk"] = toml::Value::Table(toml::Table::from_iter([
            ("version".into(), format!("={version}").into()),
            ("path".into(), path.into()),
        ]));
    }
    let cargo = toml::to_string_pretty(&cargo)?;
    let manifest = TEMPLATE_MANIFEST.replace(
        "id = \"example.counter\"",
        &format!("id = \"local.{slug}\"\nname = \"{slug}\""),
    );
    std::fs::create_dir_all(directory.join("src"))?;
    std::fs::write(directory.join("Cargo.toml"), cargo)?;
    std::fs::write(directory.join("mimir-plugin.toml"), manifest)?;
    std::fs::write(directory.join("src/lib.rs"), TEMPLATE_LIB)?;
    std::fs::write(directory.join("README.md"), TEMPLATE_README)?;
    std::fs::write(directory.join(".gitignore"), "/target\n")?;
    println!(
        "Created plugin local.{slug} in {}.\nGenerate and retain Cargo.lock, then run: mimir plugin dev {} --locked",
        directory.display(),
        directory.display()
    );
    if sdk.is_none() {
        println!(
            "The manifest pins the registry SDK. For unpublished SDKs, create a project with --sdk <extracted-package-or-source-path>."
        );
    }
    Ok(())
}

pub(crate) async fn dev(runtime: &RuntimeHost, directory: &Path, locked: bool) -> Result<()> {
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
            result = build_and_install(runtime, &directory, locked) => match result {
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

fn is_source(root: &Path, path: &Path) -> bool {
    let relative = path.strip_prefix(root).unwrap_or(path);
    !relative.starts_with("target") && !relative.starts_with(".git")
}

async fn build_and_install(
    runtime: &RuntimeHost,
    directory: &Path,
    locked: bool,
) -> Result<String> {
    let wasm = build(directory, locked).await?;
    let staged = tempfile::tempdir()?;
    let package =
        mimir_plugin::Package::stage_built(directory, &wasm, &staged.path().join("package"))
            .map_err(|error| eyre!(error))?;
    crate::runtime::check_configuration_schema(&package).map_err(|error| eyre!(error))?;
    let receipt = mimir_plugin::InstallReceipt {
        requested: directory.display().to_string(),
        resolved: directory.display().to_string(),
        archive_sha256: None,
    };
    let package = runtime
        .plugin_engine()?
        .install_with_receipt(
            &package.package_path,
            &runtime.config_store().agent_dir().join("plugins"),
            Some(&receipt),
        )
        .map_err(|error| eyre!(error))?;
    Ok(package.id)
}

/// Cargo's own report of the component it built for this directory's package,
/// so workspaces with several plugins and renamed crates resolve correctly.
async fn build(directory: &Path, locked: bool) -> Result<PathBuf> {
    let mut command = tokio::process::Command::new("cargo");
    command.args([
        "build",
        "--release",
        "--target",
        TARGET,
        "--message-format=json-render-diagnostics",
    ]);
    if locked {
        command.arg("--locked");
    }
    let output = command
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
    fn new_project_pins_sdk_without_implicit_checkout_or_git() {
        let temp = tempfile::tempdir().unwrap();
        let directory = temp.path().join("My Plugin");
        new_project(&directory, None).unwrap();
        let cargo: toml::Table =
            toml::from_str(&std::fs::read_to_string(directory.join("Cargo.toml")).unwrap())
                .unwrap();
        assert_eq!(cargo["package"]["name"].as_str(), Some("my-plugin"));
        assert_eq!(
            cargo["dependencies"]["mimir-plugin-sdk"].as_str(),
            Some("=0.17.0")
        );
        let manifest = std::fs::read_to_string(directory.join("mimir-plugin.toml")).unwrap();
        assert!(manifest.contains("id = \"local.my-plugin\""), "{manifest}");
        let parsed: toml::Table = toml::from_str(&manifest).unwrap();
        assert_eq!(parsed["assets"].as_array().unwrap(), &[]);
        assert_eq!(
            std::fs::read_to_string(directory.join(".gitignore")).unwrap(),
            "/target\n"
        );
        assert!(new_project(&directory, None).is_err(), "never overwrites");
        assert_eq!(slug("2048"), "plugin-2048");
        assert!(is_source(&directory, &directory.join("Cargo.lock")));
        assert!(!is_source(&directory, &directory.join("target/build")));
    }

    #[test]
    fn explicit_sdk_selection_preserves_version_and_quoted_path() {
        let temp = tempfile::tempdir().unwrap();
        let sdk = temp.path().join("sdk ' quoted");
        std::fs::create_dir(&sdk).unwrap();
        std::fs::write(
            sdk.join("Cargo.toml"),
            "[package]\nname = 'mimir-plugin-sdk'\nversion = '9.2.1'\n",
        )
        .unwrap();
        let directory = temp.path().join("plugin");
        new_project(&directory, Some(&sdk)).unwrap();
        let cargo: toml::Table =
            toml::from_str(&std::fs::read_to_string(directory.join("Cargo.toml")).unwrap())
                .unwrap();
        let dependency = &cargo["dependencies"]["mimir-plugin-sdk"];
        assert_eq!(dependency["version"].as_str(), Some("=9.2.1"));
        assert_eq!(
            dependency["path"].as_str(),
            sdk.canonicalize().unwrap().to_str()
        );
    }

    #[test]
    fn invalid_sdk_never_creates_a_project_or_falls_back() {
        let temp = tempfile::tempdir().unwrap();
        let sdk = temp.path().join("sdk");
        std::fs::create_dir(&sdk).unwrap();
        for manifest in [
            "not toml",
            "[package]\nname = 'other'\nversion = '1.0.0'",
            "[package]\nname = 'mimir-plugin-sdk'\nversion = 'invalid'",
            "[package]\nname = 'mimir-plugin-sdk'\nversion.workspace = true",
        ] {
            std::fs::write(sdk.join("Cargo.toml"), manifest).unwrap();
            let directory = temp.path().join("plugin");
            assert!(new_project(&directory, Some(&sdk)).is_err());
            assert!(!directory.exists());
        }
    }

    #[tokio::test]
    async fn locked_build_preserves_lock_and_refuses_stale_resolution() {
        let temp = tempfile::tempdir().unwrap();
        let directory = temp.path().canonicalize().unwrap();
        std::fs::create_dir(directory.join("src")).unwrap();
        let manifest = "[package]\nname = 'locked-build-probe'\nversion = '0.1.0'\nedition = '2024'\n[workspace]\n[lib]\ncrate-type = ['cdylib']\n";
        std::fs::write(directory.join("Cargo.toml"), manifest).unwrap();
        std::fs::write(
            directory.join("src/lib.rs"),
            "pub fn number() -> u32 { 1 }\n",
        )
        .unwrap();
        let generated = std::process::Command::new("cargo")
            .arg("generate-lockfile")
            .current_dir(&directory)
            .status()
            .unwrap();
        assert!(generated.success());
        let original = std::fs::read(directory.join("Cargo.lock")).unwrap();
        assert!(build(&directory, true).await.unwrap().is_file());
        assert_eq!(
            std::fs::read(directory.join("Cargo.lock")).unwrap(),
            original
        );
        let dependency = directory.join("dependency");
        std::fs::create_dir_all(dependency.join("src")).unwrap();
        std::fs::write(
            dependency.join("Cargo.toml"),
            "[package]\nname = 'lock-dependency'\nversion = '0.1.0'\nedition = '2024'\n",
        )
        .unwrap();
        std::fs::write(dependency.join("src/lib.rs"), "").unwrap();
        std::fs::write(
            directory.join("Cargo.toml"),
            format!("{manifest}\n[dependencies]\nlock-dependency = {{ path = 'dependency' }}\n"),
        )
        .unwrap();
        assert!(build(&directory, true).await.is_err());
        assert_eq!(
            std::fs::read(directory.join("Cargo.lock")).unwrap(),
            original
        );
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
