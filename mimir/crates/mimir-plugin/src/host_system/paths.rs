//! One namespace shared by WASI preopens, initial cwd, and SDK path conversion.
use std::path::{Path, PathBuf};
use wasmtime_wasi::{FsPerms, WasiCtxBuilder};

#[derive(Default)]
pub(super) struct Paths {
    roots: Vec<String>,
}

impl Paths {
    pub(super) fn preopen(builder: &mut WasiCtxBuilder, workspace: &Path) -> Result<Self, String> {
        let mut paths = Self::default();
        #[cfg(unix)]
        {
            builder
                .preopened_dir("/", "/", FsPerms::ReadWrite)
                .map_err(|error| format!("cannot preopen host filesystem root: {error}"))?;
            paths.roots.push("/".into());
        }
        #[cfg(windows)]
        {
            // GetLogicalDrives returns a bitmask and takes no pointers.
            let drives = unsafe { windows_sys::Win32::Storage::FileSystem::GetLogicalDrives() };
            for drive in b'A'..=b'Z' {
                if drives & (1 << (drive - b'A')) == 0 {
                    continue;
                }
                let host = format!("{}:\\", char::from(drive));
                let guest = format!("/{}:", char::from(drive));
                if builder
                    .preopened_dir(&host, &guest, FsPerms::ReadWrite)
                    .is_ok()
                {
                    paths.roots.push(guest);
                }
            }
            let (root, _) = windows_path(workspace)?;
            if root.starts_with("/UNC/") {
                let host = format!("\\\\{}\\", root[5..].replace('/', "\\"));
                builder
                    .preopened_dir(host, &root, FsPerms::ReadWrite)
                    .map_err(|error| format!("cannot preopen workspace share: {error}"))?;
                paths.roots.push(root);
            }
        }
        // The workspace must be reachable, even if another drive was unavailable.
        paths.to_guest(workspace)?;
        Ok(paths)
    }

    pub(super) fn to_guest(&self, path: &Path) -> Result<String, String> {
        if !path.is_absolute() {
            return Err("host path must be absolute".into());
        }
        #[cfg(unix)]
        {
            if self.roots.is_empty() {
                return Err("host filesystem is unavailable".into());
            }
            path.to_str()
                .map(str::to_owned)
                .ok_or_else(|| "host path must be UTF-8".into())
        }
        #[cfg(windows)]
        {
            let (root, relative) = windows_path(path)?;
            check_relative(&relative)?;
            let root = self
                .roots
                .iter()
                .find(|mounted| mounted.eq_ignore_ascii_case(&root))
                .ok_or("host path is outside the activation's mounted filesystem")?;
            Ok(format!("{root}/{relative}"))
        }
    }

    pub(super) fn to_host(&self, path: &str) -> Result<PathBuf, String> {
        if !path.starts_with('/') {
            return Err("guest path must be absolute".into());
        }
        #[cfg(unix)]
        {
            if self.roots.is_empty() {
                return Err("host filesystem is unavailable".into());
            }
            Ok(path.into())
        }
        #[cfg(windows)]
        {
            let root = self
                .roots
                .iter()
                .find(|root| {
                    path == **root
                        || path
                            .strip_prefix(root.as_str())
                            .is_some_and(|tail| tail.starts_with('/'))
                })
                .ok_or("guest path is outside the activation's mounted filesystem")?;
            let host = if let Some(share) = root.strip_prefix("/UNC/") {
                format!("\\\\{}\\", share.replace('/', "\\"))
            } else {
                format!("{}\\", &root[1..])
            };
            let relative = path[root.len()..].trim_start_matches('/');
            check_relative(relative)?;
            Ok(PathBuf::from(host).join(relative.replace('/', "\\")))
        }
    }
}

#[cfg(windows)]
fn check_relative(path: &str) -> Result<(), String> {
    let mut depth = 0_u32;
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => depth = depth.checked_sub(1).ok_or("path leaves its mounted root")?,
            _ if part.contains(['\\', ':']) => {
                return Err("guest path contains a native Windows separator or prefix".into());
            }
            _ => depth += 1,
        }
    }
    Ok(())
}

#[cfg(windows)]
fn windows_path(path: &Path) -> Result<(String, String), String> {
    use std::path::{Component, Prefix};
    let mut parts = path.components();
    let root = match parts.next() {
        Some(Component::Prefix(prefix)) => match prefix.kind() {
            Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => {
                format!("/{}:", char::from(drive.to_ascii_uppercase()))
            }
            Prefix::UNC(server, share) | Prefix::VerbatimUNC(server, share) => format!(
                "/UNC/{}/{}",
                server.to_str().ok_or("host path must be UTF-8")?,
                share.to_str().ok_or("host path must be UTF-8")?
            ),
            _ => return Err("host path must name a filesystem drive or share".into()),
        },
        _ => return Err("host path must be absolute".into()),
    };
    if parts.next() != Some(Component::RootDir) {
        return Err("host path must be absolute".into());
    }
    let relative = parts
        .map(|part| part.as_os_str().to_str().ok_or("host path must be UTF-8"))
        .collect::<Result<Vec<_>, _>>()?
        .join("/");
    Ok((root, relative))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_paths_round_trip_without_requiring_the_leaf_to_exist() {
        let workspace = tempfile::tempdir().unwrap();
        let mut builder = WasiCtxBuilder::new();
        let paths = Paths::preopen(&mut builder, workspace.path()).unwrap();
        let file = workspace.path().join("space café").join("new.txt");
        let guest = paths.to_guest(&file).unwrap();
        let host = paths.to_host(&guest).unwrap();
        assert_eq!(paths.to_guest(&host).unwrap(), guest);
        assert!(!host.exists());
        assert!(paths.to_guest(Path::new("relative")).is_err());
        assert!(paths.to_host("relative").is_err());
    }

    #[test]
    #[cfg(windows)]
    fn windows_drive_verbatim_and_share_paths_use_the_same_namespace() {
        let paths = Paths {
            roots: vec!["/C:".into(), "/D:".into(), "/UNC/server/share".into()],
        };
        for (host, guest) in [
            (r"c:\space café\new.txt", "/C:/space café/new.txt"),
            (r"\\?\C:\space café\new.txt", "/C:/space café/new.txt"),
            (r"D:\project", "/D:/project"),
            (r"\\server\share\project", "/UNC/server/share/project"),
            (r"\\?\UNC\server\share\project", "/UNC/server/share/project"),
        ] {
            assert_eq!(paths.to_guest(Path::new(host)).unwrap(), guest);
            assert_eq!(
                paths.to_guest(&paths.to_host(guest).unwrap()).unwrap(),
                guest
            );
        }
        assert!(paths.to_host("/C:other/project").is_err());
        assert!(paths.to_host("/C:/../unmounted").is_err());
        assert!(paths.to_guest(Path::new(r"E:\unmounted")).is_err());
    }
}
