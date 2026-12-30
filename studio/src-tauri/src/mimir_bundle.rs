// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Puts the bundled coding agent in Studio's folder, where Code and the `unsloth` command look for it.
//! Run from the app itself, it would vanish with an AppImage mount and lock files a Windows update replaces.

use log::{info, warn};
use std::fs;
use std::io;
use std::path::Path;
use std::sync::Mutex;
use tauri::Manager;

const AGENT: &str = if cfg!(windows) { "mimir.exe" } else { "mimir" };
/// Names the build in use. Read by studio/backend/core/coding_install.py.
const CURRENT: &str = "current";

static INSTALLING: Mutex<()> = Mutex::new(());

pub(crate) fn install_in_background(app: &tauri::AppHandle) {
    let Ok(bundle) = app
        .path()
        .resolve("mimir", tauri::path::BaseDirectory::Resource)
    else {
        return;
    };
    // Only release builds carry the agent.
    if !bundle.join("build").is_file() {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("coding-agent".to_string())
        .spawn(move || {
            let _one = INSTALLING.lock().unwrap_or_else(|error| error.into_inner());
            let studio = crate::diagnostics::studio_dir();
            // Studio's installer refuses a folder that holds files it did not put there.
            if !studio.join("unsloth_studio").is_dir() {
                return;
            }
            if let Err(error) = install(&bundle, &studio.join("mimir")) {
                warn!("Could not install the coding agent: {error}");
            }
        });
    if let Err(error) = spawned {
        warn!("Could not start installing the coding agent: {error}");
    }
}

fn install(bundle: &Path, root: &Path) -> io::Result<()> {
    let build = fs::read_to_string(bundle.join("build"))?.trim().to_owned();
    let previous = fs::read_to_string(root.join(CURRENT)).unwrap_or_default();
    let previous = previous.trim();
    let target = root.join(&build);
    if !target.join(AGENT).is_file() {
        let staged = root.join(format!(".{build}.tmp-{}", std::process::id()));
        remove(&staged)?;
        remove(&target)?;
        copy_dir(bundle, &staged)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(staged.join(AGENT), fs::Permissions::from_mode(0o755))?;
        }
        fs::rename(&staged, &target)?;
    }
    if previous == build {
        return Ok(());
    }
    let pointer = root.join(format!(".{CURRENT}.tmp-{}", std::process::id()));
    fs::write(&pointer, &build)?;
    fs::rename(&pointer, root.join(CURRENT))?;
    info!("Installed coding agent {build}");
    // The previous build may still be running a terminal session, so it stays until the next update.
    for entry in fs::read_dir(root)?.flatten() {
        let name = entry.file_name();
        if name != CURRENT && name != build.as_str() && name != previous {
            let _ = remove(&entry.path());
        }
    }
    Ok(())
}

fn remove(path: &Path) -> io::Result<()> {
    let removed = if path.is_dir() {
        fs::remove_dir_all(path)
    } else {
        fs::remove_file(path)
    };
    match removed {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

fn copy_dir(from: &Path, to: &Path) -> io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            // Not fs::copy, which on macOS keeps the download's quarantine flag.
            io::copy(
                &mut fs::File::open(entry.path())?,
                &mut fs::File::create(target)?,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundle(root: &Path, build: &str) -> std::path::PathBuf {
        let bundle = root.join(format!("app-{build}")).join("mimir");
        fs::create_dir_all(bundle.join("plugins/studio-frontend")).unwrap();
        fs::write(bundle.join("build"), format!("{build}\n")).unwrap();
        fs::write(bundle.join(AGENT), build).unwrap();
        fs::write(bundle.join("plugins/studio-frontend/plugin.wasm"), "wasm").unwrap();
        bundle
    }

    fn installed(root: &Path) -> Vec<String> {
        let mut names: Vec<_> = fs::read_dir(root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn an_update_switches_builds_and_keeps_only_the_previous_one() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("studio/mimir");
        for build in ["0.2.55-aaa", "0.2.56-bbb", "0.2.57-ccc"] {
            // The app installs at launch and again when it starts Studio.
            for _ in 0..2 {
                install(&bundle(temp.path(), build), &root).unwrap();
            }
            assert_eq!(fs::read_to_string(root.join(CURRENT)).unwrap(), build);
            assert_eq!(
                fs::read_to_string(root.join(build).join(AGENT)).unwrap(),
                build
            );
        }
        assert_eq!(installed(&root), ["0.2.56-bbb", "0.2.57-ccc", CURRENT]);
        assert!(root
            .join("0.2.57-ccc/plugins/studio-frontend/plugin.wasm")
            .is_file());

        // Going back to an older app brings its agent back.
        install(&bundle(temp.path(), "0.2.56-bbb"), &root).unwrap();
        assert_eq!(
            fs::read_to_string(root.join(CURRENT)).unwrap(),
            "0.2.56-bbb"
        );
    }

    #[test]
    fn a_removed_agent_is_put_back() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("mimir");
        let bundle = bundle(temp.path(), "1");
        install(&bundle, &root).unwrap();
        fs::remove_file(root.join("1").join(AGENT)).unwrap();
        install(&bundle, &root).unwrap();
        assert!(root.join("1").join(AGENT).is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(root.join("1").join(AGENT))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o111, 0o111);
        }
    }
}
