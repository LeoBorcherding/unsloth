//! Cross-platform process tree control for shell commands.

use std::time::Duration;

const TERMINATION_GRACE: Duration = Duration::from_millis(100);

/// Gives a spawned shell a tree boundary when the platform supports it.
pub fn configure_shell_command(command: &mut tokio::process::Command) {
    configure_platform_command(command);
}

#[cfg(unix)]
fn configure_platform_command(command: &mut tokio::process::Command) {
    command.process_group(0);
}

#[cfg(windows)]
fn configure_platform_command(command: &mut tokio::process::Command) {
    // Isolate each shell in its own Windows process group. `taskkill /T` then owns a stable
    // descendant root even when the host itself is already running inside a job object.
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    command.creation_flags(CREATE_NEW_PROCESS_GROUP);
}

#[cfg(not(any(unix, windows)))]
fn configure_platform_command(_command: &mut tokio::process::Command) {}

/// Terminates a shell process tree and waits briefly for shutdown.
pub async fn terminate_process_tree(pid: u32) {
    soft_terminate_process_tree_blocking(pid);
    // Keep the delay short: this is used in cancellation paths where returning promptly matters,
    // but a small grace period lets SIGTERM/taskkill reap cooperative children before fallback.
    tokio::time::sleep(TERMINATION_GRACE).await;
    force_terminate_process_tree_blocking(pid);
}

/// Terminates what is left of a shell's process group after the shell itself
/// was reaped. Only the group is signalled: the reaped PID may already name an
/// unrelated process, but the group ID stays reserved while any member lives.
pub async fn terminate_process_group(pid: u32) {
    signal_process_group(pid, false);
    tokio::time::sleep(TERMINATION_GRACE).await;
    signal_process_group(pid, true);
}

#[cfg(unix)]
fn signal_process_group(pid: u32, force: bool) {
    let Ok(pid) = i32::try_from(pid) else {
        return;
    };
    let signal = if force {
        nix::sys::signal::Signal::SIGKILL
    } else {
        nix::sys::signal::Signal::SIGTERM
    };
    let _ = nix::sys::signal::kill(nix::unistd::Pid::from_raw(-pid), signal);
}

// Windows trees are addressed through the root PID, which is gone once reaped.
#[cfg(not(unix))]
fn signal_process_group(_pid: u32, _force: bool) {}

/// Terminates a shell process tree from synchronous teardown paths.
pub fn terminate_process_tree_blocking(pid: u32) {
    soft_terminate_process_tree_blocking(pid);
    std::thread::sleep(TERMINATION_GRACE);
    force_terminate_process_tree_blocking(pid);
}

#[cfg(unix)]
fn soft_terminate_process_tree_blocking(pid: u32) {
    let Ok(pid) = i32::try_from(pid) else {
        return;
    };
    let group = nix::unistd::Pid::from_raw(-pid);
    let child = nix::unistd::Pid::from_raw(pid);
    let _ = nix::sys::signal::kill(group, nix::sys::signal::Signal::SIGTERM);
    let _ = nix::sys::signal::kill(child, nix::sys::signal::Signal::SIGTERM);
}

#[cfg(unix)]
fn force_terminate_process_tree_blocking(pid: u32) {
    let Ok(pid) = i32::try_from(pid) else {
        return;
    };
    let group = nix::unistd::Pid::from_raw(-pid);
    let child = nix::unistd::Pid::from_raw(pid);
    let _ = nix::sys::signal::kill(group, nix::sys::signal::Signal::SIGKILL);
    let _ = nix::sys::signal::kill(child, nix::sys::signal::Signal::SIGKILL);
}

#[cfg(windows)]
fn soft_terminate_process_tree_blocking(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

#[cfg(windows)]
fn force_terminate_process_tree_blocking(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

#[cfg(not(any(unix, windows)))]
fn soft_terminate_process_tree_blocking(_pid: u32) {}

#[cfg(not(any(unix, windows)))]
fn force_terminate_process_tree_blocking(_pid: u32) {}
