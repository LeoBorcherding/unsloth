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

#[cfg(not(unix))]
fn configure_platform_command(_command: &mut tokio::process::Command) {}

/// Terminates a shell process tree and waits briefly for shutdown.
pub async fn terminate_process_tree(pid: u32) {
    soft_terminate_process_tree_blocking(pid);
    // Keep the delay short: this is used in cancellation paths where returning promptly matters,
    // but a small grace period lets SIGTERM/taskkill reap cooperative children before fallback.
    tokio::time::sleep(TERMINATION_GRACE).await;
    force_terminate_process_tree_blocking(pid);
}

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
        .status();
}

#[cfg(windows)]
fn force_terminate_process_tree_blocking(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .status();
}

#[cfg(not(any(unix, windows)))]
fn soft_terminate_process_tree_blocking(_pid: u32) {}

#[cfg(not(any(unix, windows)))]
fn force_terminate_process_tree_blocking(_pid: u32) {}
