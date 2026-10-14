//! One-use inherited capability, consumed before threads, plugins or subprocesses start.
use super::StudioLocal;
use serde::Deserialize;
use std::io::Read;

const LIMIT: u64 = 16 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Bootstrap {
    origin: String,
    key: String,
    incarnation: String,
}

impl Bootstrap {
    /// Called only at process entry, before any other owner can wrap inherited FDs.
    /// The launcher transfers ownership of a read-only pipe and closes its writer.
    pub(crate) fn from_env() -> Result<Option<Self>, String> {
        if [
            "MIMIR_STUDIO_LOCAL_KEY",
            "MIMIR_STUDIO_LOCAL_URL",
            "MIMIR_STUDIO_LOCAL_INCARNATION",
        ]
        .iter()
        .any(|name| std::env::var_os(name).is_some())
        {
            return Err("Legacy Studio local environment bootstrap is refused; use the private inherited pipe.".into());
        }
        let Some(descriptor) = std::env::var_os("MIMIR_STUDIO_LOCAL_FD") else {
            return Ok(None);
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileTypeExt;
            let fd = descriptor
                .to_str()
                .and_then(|text| text.parse::<i32>().ok())
                .filter(|fd| *fd >= 3)
                .ok_or("Studio local bootstrap descriptor is invalid.")?;
            let file = take_inherited_read_pipe(fd)?;
            if !file
                .metadata()
                .map_err(|_| "Studio local bootstrap pipe is unavailable.")?
                .file_type()
                .is_fifo()
            {
                return Err("Studio local bootstrap requires an inherited read-only pipe.".into());
            }
            Self::read(file).map(Some)
        }
        #[cfg(not(unix))]
        {
            let _ = descriptor;
            Err("Studio local inherited-pipe bootstrap is unavailable on this platform.".into())
        }
    }

    fn read(reader: impl Read) -> Result<Self, String> {
        let mut bytes = Vec::new();
        reader
            .take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "Studio local bootstrap pipe could not be read.")?;
        if bytes.len() as u64 > LIMIT {
            return Err("Studio local bootstrap exceeds its size limit.".into());
        }
        serde_json::from_slice(&bytes).map_err(|_| "Studio local bootstrap is invalid.".into())
    }

    pub(crate) fn connect(self) -> Result<StudioLocal, String> {
        StudioLocal::new(&self.origin, self.key, self.incarnation)
    }
}

/// Only process entry calls this: no other owner or worker exists yet. The raw
/// OS capability is supplied by the launcher, never by the deserialized payload.
#[cfg(unix)]
fn take_inherited_read_pipe(fd: i32) -> Result<std::fs::File, String> {
    use std::os::fd::FromRawFd;
    // SAFETY: fcntl validates a raw integer without borrowing or owning it.
    let flags = unsafe { nix::libc::fcntl(fd, nix::libc::F_GETFL) };
    if flags < 0 || flags & nix::libc::O_ACCMODE != nix::libc::O_RDONLY {
        return Err("Studio local bootstrap requires an inherited read-only pipe.".into());
    }
    // SAFETY: the validated inherited FD is exclusively transferred by the
    // trusted launcher. Entry-point consumption precedes all other FD owners.
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn studio_local_bootstrap_is_bounded_and_strict_without_diagnostic_secrets() {
        let input = serde_json::json!({"origin":"http://127.0.0.1:1234", "key":"bounded-bootstrap-fixture", "incarnation":uuid::Uuid::new_v4().to_string()});
        assert!(Bootstrap::read(input.to_string().as_bytes()).is_ok());
        for bytes in [
            vec![b'x'; LIMIT as usize + 1],
            b"{\"key\":\"bounded-bootstrap-fixture\"}".to_vec(),
            b"not-json".to_vec(),
        ] {
            let error = Bootstrap::read(bytes.as_slice()).err().unwrap();
            assert!(!error.contains("bounded-bootstrap-fixture"));
        }
        let mut extra = input;
        extra["unexpected"] = true.into();
        assert!(Bootstrap::read(extra.to_string().as_bytes()).is_err());
    }
}
