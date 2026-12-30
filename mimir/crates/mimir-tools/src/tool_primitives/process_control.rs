// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

const TERMINATION_GRACE: Duration = Duration::from_millis(100);

#[cfg(target_os = "linux")]
mod owner_loss;

#[must_use = "keep shell ownership alive through process and output settlement"]
pub struct ShellOwnership {
    #[cfg(target_os = "linux")]
    protection: owner_loss::Ownership,
    #[cfg(target_os = "macos")]
    group: Option<u32>,
}

#[derive(Clone)]
pub struct ShellRetirement {
    #[cfg(target_os = "linux")]
    protection: owner_loss::Retirement,
}

impl ShellRetirement {
    pub async fn terminate(&self) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        self.protection.terminate().await?;
        Ok(())
    }

    pub fn force(&self) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        self.protection.force()?;
        Ok(())
    }
}

impl ShellOwnership {
    pub fn retirement(&self) -> Option<ShellRetirement> {
        #[cfg(target_os = "linux")]
        {
            self.protection
                .retirement()
                .map(|protection| ShellRetirement { protection })
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    pub fn watch(&mut self, pid: u32) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        self.protection.watch(pid)?;
        #[cfg(target_os = "macos")]
        {
            self.group = Some(pid);
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let _ = pid;
        Ok(())
    }

    pub fn has_other_processes(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.protection.has_other_processes()
        }
        #[cfg(target_os = "macos")]
        {
            self.group.is_some_and(process_group_exists)
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            false
        }
    }

    /// Returns whether the command `deadline` expired before the group retired.
    pub async fn retire(self, deadline: tokio::time::Instant) -> std::io::Result<bool> {
        #[cfg(target_os = "linux")]
        {
            self.protection.retire(deadline).await
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = deadline;
            #[cfg(target_os = "macos")]
            if let Some(group) = self.group.filter(|group| process_group_exists(*group)) {
                terminate_process_group(group).await;
            }
            Ok(false)
        }
    }
}

/// Linux also requires kernel pidfds, so abrupt loss of the native owner retires the process group.
pub fn configure_shell_command(
    command: &mut tokio::process::Command,
) -> std::io::Result<ShellOwnership> {
    configure_platform_command(command);
    #[cfg(target_os = "linux")]
    let ownership = ShellOwnership {
        protection: owner_loss::configure(command)?,
    };
    #[cfg(not(target_os = "linux"))]
    let ownership = ShellOwnership {
        #[cfg(target_os = "macos")]
        group: None,
    };
    Ok(ownership)
}

#[cfg(unix)]
pub fn configure_platform_command(command: &mut tokio::process::Command) {
    command.process_group(0);
}

#[cfg(windows)]
pub fn configure_platform_command(command: &mut tokio::process::Command) {
    // Own group gives `taskkill /T` a stable descendant root even when the host already runs in a job object.
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    command.creation_flags(CREATE_NEW_PROCESS_GROUP);
}

#[cfg(not(any(unix, windows)))]
pub fn configure_platform_command(_command: &mut tokio::process::Command) {}

#[cfg(not(target_os = "linux"))]
pub async fn terminate_process_tree(pid: u32) {
    soft_terminate_process_tree_blocking(pid);
    // Keep short: cancellation paths must return promptly; the grace only lets cooperative children be reaped.
    tokio::time::sleep(TERMINATION_GRACE).await;
    #[cfg(test)]
    crate::test_support::before_shell_force().await;
    force_terminate_process_tree_blocking(pid);
}

/// Signals only the group: the reaped PID may already name an unrelated process.
#[cfg(not(target_os = "linux"))]
pub async fn terminate_process_group(pid: u32) {
    signal_process_group(pid, false);
    tokio::time::sleep(TERMINATION_GRACE).await;
    signal_process_group(pid, true);
}

#[cfg(all(unix, not(target_os = "linux")))]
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

/// Asks once the shell is reaped, so any member is something it left behind.
#[cfg(target_os = "macos")]
fn process_group_exists(pid: u32) -> bool {
    i32::try_from(pid)
        .is_ok_and(|pid| nix::sys::signal::kill(nix::unistd::Pid::from_raw(-pid), None).is_ok())
}

// Windows trees are addressed through the root PID, which is gone once reaped.
#[cfg(not(unix))]
fn signal_process_group(_pid: u32, _force: bool) {}

#[cfg(not(target_os = "linux"))]
pub fn terminate_process_tree_blocking(pid: u32) {
    soft_terminate_process_tree_blocking(pid);
    std::thread::sleep(TERMINATION_GRACE);
    force_terminate_process_tree_blocking(pid);
}

#[cfg(all(unix, not(target_os = "linux")))]
fn soft_terminate_process_tree_blocking(pid: u32) {
    let Ok(pid) = i32::try_from(pid) else {
        return;
    };
    let group = nix::unistd::Pid::from_raw(-pid);
    let child = nix::unistd::Pid::from_raw(pid);
    let _ = nix::sys::signal::kill(group, nix::sys::signal::Signal::SIGTERM);
    let _ = nix::sys::signal::kill(child, nix::sys::signal::Signal::SIGTERM);
}

#[cfg(all(unix, not(target_os = "linux")))]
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
