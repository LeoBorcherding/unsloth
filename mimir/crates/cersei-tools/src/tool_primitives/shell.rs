//! Platform shell detection and state-wrapper helpers.
//!
//! The model-facing shell tool is a thin adapter over this runtime module.

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const STATE_VERSION: u8 = 1;
const STATE_BEGIN_PREFIX: &str = "__MIMIR_STATE_BEGIN:";
const STATE_END_PREFIX: &str = "__MIMIR_STATE_END:";
const RAW_ENV_BEGIN: &str = "__MIMIR_ENV_BEGIN__";
const POWERSHELL_UTF8_PREFIX: &str = "try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}\ntry { $OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}\n";

/// Supported platform shell families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellKind {
    Sh,
    Bash,
    Zsh,
    PowerShell,
    Cmd,
}

impl ShellKind {
    /// Returns whether this shell uses POSIX command syntax.
    #[must_use]
    pub const fn is_posix(self) -> bool {
        matches!(self, Self::Sh | Self::Bash | Self::Zsh)
    }

    /// Returns the stable display name for this shell family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sh => "sh",
            Self::Bash => "bash",
            Self::Zsh => "zsh",
            Self::PowerShell => "powershell",
            Self::Cmd => "cmd",
        }
    }
}

/// A concrete shell executable selected for command execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedShell {
    pub kind: ShellKind,
    pub path: PathBuf,
}

impl DetectedShell {
    /// Creates a detected shell from a concrete path.
    #[must_use]
    pub fn new(kind: ShellKind, path: impl Into<PathBuf>) -> Self {
        Self {
            kind,
            path: path.into(),
        }
    }

    /// Returns a deterministic fallback for the current platform.
    #[must_use]
    pub fn fallback() -> Self {
        if cfg!(windows) {
            Self::new(ShellKind::Cmd, "cmd")
        } else {
            Self::new(ShellKind::Sh, "sh")
        }
    }

    /// Builds argv for a non-interactive shell invocation.
    #[must_use]
    pub fn command_args(&self, command: &str) -> Vec<String> {
        match self.kind {
            ShellKind::Sh | ShellKind::Bash | ShellKind::Zsh => {
                vec!["-c".to_string(), command.to_string()]
            }
            ShellKind::PowerShell => vec![
                "-NoLogo".to_string(),
                "-NoProfile".to_string(),
                "-NonInteractive".to_string(),
                "-Command".to_string(),
                command.to_string(),
            ],
            ShellKind::Cmd => vec!["/V:ON".to_string(), "/C".to_string(), command.to_string()],
        }
    }

    /// Returns the path rendered for metadata.
    #[must_use]
    pub fn path_display(&self) -> String {
        self.path.display().to_string()
    }
}

/// Detects the default platform shell for Mimir command execution.
#[must_use]
pub fn default_shell() -> DetectedShell {
    detect_default_shell().unwrap_or_else(DetectedShell::fallback)
}

fn detect_default_shell() -> Option<DetectedShell> {
    if cfg!(windows) {
        detect_windows_shell()
    } else {
        detect_posix_shell()
    }
}

fn detect_windows_shell() -> Option<DetectedShell> {
    which_shell("pwsh", ShellKind::PowerShell)
        .or_else(|| which_shell("pwsh.exe", ShellKind::PowerShell))
        .or_else(|| which_shell("powershell", ShellKind::PowerShell))
        .or_else(|| which_shell("powershell.exe", ShellKind::PowerShell))
        .or_else(detect_known_windows_shell)
        .or_else(|| which_shell("cmd", ShellKind::Cmd))
        .or_else(|| which_shell("cmd.exe", ShellKind::Cmd))
}

fn which_shell(program: &str, kind: ShellKind) -> Option<DetectedShell> {
    which::which(program)
        .ok()
        .map(|path| DetectedShell::new(kind, path))
}

fn detect_known_windows_shell() -> Option<DetectedShell> {
    known_windows_shell_candidates()
        .into_iter()
        .find_map(|(kind, path)| path.exists().then(|| DetectedShell::new(kind, path)))
}

fn known_windows_shell_candidates() -> Vec<(ShellKind, PathBuf)> {
    let mut candidates = Vec::new();
    for root in ["ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"] {
        if let Some(root) = std::env::var_os(root) {
            let root = PathBuf::from(root);
            candidates.push((
                ShellKind::PowerShell,
                root.join("PowerShell").join("7").join("pwsh.exe"),
            ));
            candidates.push((
                ShellKind::PowerShell,
                root.join("PowerShell").join("7-preview").join("pwsh.exe"),
            ));
        }
    }
    if let Some(root) = std::env::var_os("SystemRoot") {
        let root = PathBuf::from(root);
        candidates.push((
            ShellKind::PowerShell,
            root.join("System32")
                .join("WindowsPowerShell")
                .join("v1.0")
                .join("powershell.exe"),
        ));
        candidates.push((ShellKind::Cmd, root.join("System32").join("cmd.exe")));
    }
    candidates.push((
        ShellKind::PowerShell,
        PathBuf::from(r"C:\Program Files\PowerShell\7\pwsh.exe"),
    ));
    candidates.push((
        ShellKind::PowerShell,
        PathBuf::from(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"),
    ));
    candidates.push((
        ShellKind::Cmd,
        PathBuf::from(r"C:\Windows\System32\cmd.exe"),
    ));
    candidates
}

fn detect_posix_shell() -> Option<DetectedShell> {
    std::env::var_os("SHELL")
        .and_then(|path| {
            let path = PathBuf::from(path);
            shell_kind_from_path(&path).map(|kind| DetectedShell::new(kind, path))
        })
        .or_else(|| which_posix_shell("bash", ShellKind::Bash))
        .or_else(|| which_posix_shell("zsh", ShellKind::Zsh))
        .or_else(|| which_posix_shell("sh", ShellKind::Sh))
}

fn which_posix_shell(program: &str, kind: ShellKind) -> Option<DetectedShell> {
    which::which(program)
        .ok()
        .map(|path| DetectedShell::new(kind, path))
}

fn shell_kind_from_path(path: &Path) -> Option<ShellKind> {
    let name = path.file_stem()?.to_string_lossy().to_ascii_lowercase();
    match name.as_str() {
        "sh" => Some(ShellKind::Sh),
        "bash" => Some(ShellKind::Bash),
        "zsh" => Some(ShellKind::Zsh),
        "pwsh" | "powershell" => Some(ShellKind::PowerShell),
        "cmd" => Some(ShellKind::Cmd),
        _ => None,
    }
}

/// Captured shell state emitted by a wrapped command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellStatePayload {
    pub version: u8,
    pub cwd: String,
    pub env: Vec<(String, String)>,
    #[serde(rename = "exitCode")]
    pub exit_code: i32,
}

impl ShellStatePayload {
    /// Creates a state payload with the current contract version.
    #[must_use]
    pub fn new(cwd: String, env: Vec<(String, String)>, exit_code: i32) -> Self {
        Self {
            version: STATE_VERSION,
            cwd,
            env,
            exit_code,
        }
    }
}

/// Returns the wrapped command and marker UUID used for state parsing.
#[must_use]
pub fn wrap_state_command(shell: ShellKind, command: &str) -> (String, String) {
    let marker = uuid::Uuid::new_v4().to_string();
    let wrapped = match shell {
        ShellKind::Sh | ShellKind::Bash | ShellKind::Zsh => wrap_posix(command, &marker),
        ShellKind::PowerShell => wrap_powershell(command, &marker),
        ShellKind::Cmd => wrap_cmd(command, &marker),
    };
    (wrapped, marker)
}

/// Removes a final state block from stdout.
#[must_use]
pub fn strip_state_block(stdout: &str, marker: &str) -> (String, Option<ShellStatePayload>) {
    let begin = format!("{STATE_BEGIN_PREFIX}{marker}__");
    let end = format!("{STATE_END_PREFIX}{marker}__");
    let Some(begin_index) = stdout.rfind(&begin) else {
        return (stdout.to_string(), None);
    };
    let payload_start = begin_index + begin.len();
    let Some(relative_end_index) = stdout[payload_start..].find(&end) else {
        return (stdout.to_string(), None);
    };

    let trailing_start = payload_start + relative_end_index + end.len();
    if !stdout[trailing_start..]
        .trim_matches(|ch| ch == '\r' || ch == '\n')
        .is_empty()
    {
        return (stdout.to_string(), None);
    }
    let payload_end = payload_start + relative_end_index;
    let payload_text =
        stdout[payload_start..payload_end].trim_matches(|ch| ch == '\r' || ch == '\n');
    let user_output = stdout[..begin_index]
        .trim_end_matches(|ch| ch == '\r' || ch == '\n')
        .to_string();
    let payload = parse_encoded_payload(payload_text).or_else(|| parse_raw_payload(payload_text));
    (user_output, payload)
}

fn parse_encoded_payload(payload_text: &str) -> Option<ShellStatePayload> {
    let encoded = payload_text
        .lines()
        .find(|line| !line.trim().is_empty())?
        .trim();
    let json = URL_SAFE_NO_PAD.decode(encoded.as_bytes()).ok()?;
    let payload: ShellStatePayload = serde_json::from_slice(&json).ok()?;
    (payload.version == STATE_VERSION).then_some(payload)
}

fn parse_raw_payload(payload_text: &str) -> Option<ShellStatePayload> {
    let mut cwd = None;
    let mut exit_code = None;
    let mut env = Vec::new();
    let mut in_env = false;
    for line in payload_text.lines().map(|line| line.trim_end_matches('\r')) {
        if line == RAW_ENV_BEGIN {
            in_env = true;
            continue;
        }
        if in_env {
            if let Some((key, value)) = line.split_once('=') {
                env.push((key.to_string(), value.to_string()));
            }
            continue;
        }
        if let Some(value) = line.strip_prefix("cwd=") {
            cwd = Some(value.to_string());
        } else if let Some(value) = line.strip_prefix("exitCode=") {
            exit_code = value.trim().parse::<i32>().ok();
        }
    }
    Some(ShellStatePayload::new(cwd?, env, exit_code?))
}

fn wrap_posix(command: &str, marker: &str) -> String {
    format!(
        r#"__mimir_user_command() {{
{command}
}}
__mimir_user_command
__mimir_exit=$?
printf '\n{STATE_BEGIN_PREFIX}{marker}__\n'
printf 'cwd='
pwd
printf 'exitCode=%s\n' "$__mimir_exit"
printf '{RAW_ENV_BEGIN}\n'
env
printf '{STATE_END_PREFIX}{marker}__\n'
exit $__mimir_exit"#
    )
}

fn wrap_powershell(command: &str, marker: &str) -> String {
    format!(
        r#"{POWERSHELL_UTF8_PREFIX}$__mimir_exit = 0
try {{
    $__mimir_error_count = $global:Error.Count
    $__mimir_error_head = if ($global:Error.Count -gt 0) {{ $global:Error[0] }} else {{ $null }}
    $global:LASTEXITCODE = $null
    & {{
{command}
    }}
    $__mimir_success = $?
    $__mimir_native_exit = $global:LASTEXITCODE
    $__mimir_powershell_error = ($global:Error.Count -gt $__mimir_error_count) -or ($global:Error.Count -gt 0 -and -not [object]::ReferenceEquals($global:Error[0], $__mimir_error_head))
    if (-not $__mimir_success -and -not $__mimir_powershell_error -and $null -ne $__mimir_native_exit) {{
        $__mimir_exit = [int]$__mimir_native_exit
    }} elseif (-not $__mimir_success) {{
        $__mimir_exit = 1
    }} else {{
        $__mimir_exit = 0
    }}
}} catch {{
    Write-Error $_
    $__mimir_exit = 1
}}
$__mimir_env = @(Get-ChildItem Env: | Sort-Object Name | ForEach-Object {{ ,@($_.Name, [string]$_.Value) }})
$__mimir_state = [ordered]@{{ version = 1; cwd = (Get-Location).ProviderPath; env = $__mimir_env; exitCode = $__mimir_exit }}
$__mimir_json = $__mimir_state | ConvertTo-Json -Compress -Depth 6
$__mimir_b64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($__mimir_json)).TrimEnd('=').Replace('+', '-').Replace('/', '_')
Write-Output "{STATE_BEGIN_PREFIX}{marker}__"
Write-Output $__mimir_b64
Write-Output "{STATE_END_PREFIX}{marker}__"
exit $__mimir_exit"#
    )
}

fn wrap_cmd(command: &str, marker: &str) -> String {
    format!(
        r#"{command}
set "__mimir_exit=!ERRORLEVEL!"
echo {STATE_BEGIN_PREFIX}{marker}__
echo cwd=!CD!
echo exitCode=!__mimir_exit!
echo {RAW_ENV_BEGIN}
set
echo {STATE_END_PREFIX}{marker}__
exit /B !__mimir_exit!"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoded_state_block_round_trips_and_strips_user_output() {
        let marker = "test-marker";
        let payload = ShellStatePayload::new(
            "/tmp/mimir".to_string(),
            vec![("MIMIR_TEST".to_string(), "snowman ☃".to_string())],
            7,
        );
        let encoded =
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&payload).expect("payload should serialize"));
        let stdout = format!(
            "fake {STATE_BEGIN_PREFIX}{marker}__ marker\nreal output\n{STATE_BEGIN_PREFIX}{marker}__\n{encoded}\n{STATE_END_PREFIX}{marker}__\n"
        );

        let (visible, parsed) = strip_state_block(&stdout, marker);

        assert_eq!(
            visible,
            format!("fake {STATE_BEGIN_PREFIX}{marker}__ marker\nreal output")
        );
        assert_eq!(parsed, Some(payload));
    }

    #[test]
    fn non_final_state_block_is_preserved_without_persisting_state() {
        let marker = "test-marker";
        let payload = ShellStatePayload::new("/tmp/mimir".to_string(), Vec::new(), 0);
        let encoded =
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&payload).expect("payload should serialize"));
        let stdout = format!(
            "real output\n{STATE_BEGIN_PREFIX}{marker}__\n{encoded}\n{STATE_END_PREFIX}{marker}__\ntrailing output"
        );

        let (visible, parsed) = strip_state_block(&stdout, marker);

        assert_eq!(visible, stdout);
        assert!(parsed.is_none());
    }

    #[test]
    fn raw_state_block_parses_cmd_or_posix_payload() {
        let marker = "raw-marker";
        let stdout = format!(
            "hello\n{STATE_BEGIN_PREFIX}{marker}__\ncwd=C:\\Project With Spaces\nexitCode=3\n{RAW_ENV_BEGIN}\nMIMIR_TEST=ok\nPATH=C:\\Windows\n{STATE_END_PREFIX}{marker}__\n"
        );

        let (visible, parsed) = strip_state_block(&stdout, marker);

        assert_eq!(visible, "hello");
        let parsed = parsed.expect("state should parse");
        assert_eq!(parsed.cwd, "C:\\Project With Spaces");
        assert_eq!(parsed.exit_code, 3);
        assert!(
            parsed
                .env
                .contains(&("MIMIR_TEST".to_string(), "ok".to_string()))
        );
    }

    #[test]
    fn malformed_state_block_is_visible_without_persisting_state() {
        let marker = "bad-marker";
        let stdout = format!(
            "output\n{STATE_BEGIN_PREFIX}{marker}__\nnot-base64\n{STATE_END_PREFIX}{marker}__\n"
        );

        let (visible, parsed) = strip_state_block(&stdout, marker);

        assert_eq!(visible, "output");
        assert!(parsed.is_none());
    }

    #[test]
    fn wrappers_include_expected_state_contract_markers() {
        let (powershell, marker) = wrap_state_command(ShellKind::PowerShell, "Write-Output 'hi'");
        let (cmd, cmd_marker) = wrap_state_command(ShellKind::Cmd, "echo hi");
        assert_ne!(marker, cmd_marker);
        assert!(powershell.contains("ForEach-Object { ,@"));
        assert!(powershell.contains("$__mimir_success = $?"));
        assert!(powershell.contains("-not $__mimir_success"));
        assert!(powershell.contains("$__mimir_powershell_error"));
        assert!(powershell.contains("-not $__mimir_powershell_error"));

        assert!(cmd.contains(STATE_BEGIN_PREFIX));
        assert!(cmd.contains(RAW_ENV_BEGIN));
        assert!(cmd.contains("ERRORLEVEL"));
    }

    #[tokio::test]
    async fn powershell_stale_native_exit_is_ignored_after_cmdlet_error_when_available() {
        let Some(shell) = powershell_for_test() else {
            return;
        };
        let marker = "pwsh-stale-native";
        let native_failure = if cfg!(windows) {
            "cmd /c exit 7"
        } else {
            "/bin/sh -c 'exit 7'"
        };
        let wrapped = wrap_powershell(
            &format!("{native_failure}\nGet-Item MIMIR_MISSING_FILE_FOR_EXIT_TEST"),
            marker,
        );

        let output = tokio::process::Command::new(shell)
            .arg("-NoProfile")
            .arg("-NonInteractive")
            .arg("-Command")
            .arg(wrapped)
            .output()
            .await
            .expect("available PowerShell should run");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let (_, payload) = strip_state_block(&stdout, marker);
        let payload = payload.expect("PowerShell wrapper should emit state");

        assert_eq!(payload.exit_code, 1);
        assert_eq!(output.status.code(), Some(1));
    }

    fn powershell_for_test() -> Option<&'static str> {
        ["pwsh", "powershell"].into_iter().find(|candidate| {
            std::process::Command::new(candidate)
                .arg("-NoProfile")
                .arg("-NonInteractive")
                .arg("-Command")
                .arg("$PSVersionTable.PSVersion.Major")
                .output()
                .is_ok()
        })
    }
}
