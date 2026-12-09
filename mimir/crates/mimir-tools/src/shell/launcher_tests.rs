//! Real processes started through a shell launcher program.
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{ShellLaunch, ShellLaunchPolicy, ShellLauncher, ShellTool, is_host_owned_env_key};
use crate::{Tool, ToolContext, ToolResult, ToolRetryPolicy};

/// Answers every launch the same way and keeps what it was offered.
struct Policy {
    answer: Result<Option<ShellLauncher>, String>,
    offered: Mutex<Vec<(String, std::path::PathBuf)>>,
}

#[async_trait::async_trait]
impl ShellLaunchPolicy for Policy {
    async fn launcher(&self, launch: ShellLaunch) -> Result<Option<ShellLauncher>, String> {
        self.offered
            .lock()
            .unwrap()
            .push((launch.command, launch.working_directory));
        self.answer.clone()
    }
}

fn sh_launcher(script: &str, extra: &[&str]) -> ShellLauncher {
    ShellLauncher {
        program: "sh".into(),
        arguments: ["-c", script, "launcher"]
            .into_iter()
            .chain(extra.iter().copied())
            .map(String::from)
            .collect(),
    }
}

fn launched_ctx(
    workspace: &Path,
    answer: Result<Option<ShellLauncher>, String>,
) -> (ToolContext, Arc<Policy>) {
    let policy = Arc::new(Policy {
        answer,
        offered: Mutex::default(),
    });
    let ctx = crate::test_support::tool_context_with_session(workspace, "launched-shell");
    ctx.extensions
        .insert::<Arc<dyn ShellLaunchPolicy>>(Arc::clone(&policy) as Arc<dyn ShellLaunchPolicy>);
    (ctx, policy)
}

async fn run(ctx: &ToolContext, input: serde_json::Value) -> (ToolResult, serde_json::Value) {
    let result = ShellTool.execute(input, ctx).await;
    let metadata = result
        .metadata
        .clone()
        .unwrap_or_else(|| panic!("{}", result.content));
    (result, metadata)
}

#[cfg(target_os = "linux")]
fn running(pid: &str) -> bool {
    std::fs::read_to_string(format!("/proc/{}/stat", pid.trim())).is_ok_and(|stat| {
        stat.rsplit(") ")
            .next()
            .is_some_and(|rest| !rest.starts_with('Z'))
    })
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_launched_server_yields_streams_and_dies_on_terminate() {
    let workspace = tempfile::tempdir().unwrap();
    let request = workspace.path().join("request.json");
    let (ctx, _) = launched_ctx(
        workspace.path(),
        Ok(Some(sh_launcher(
            r#"cat > "$1"; shift; exec "$@""#,
            &[request.to_str().unwrap()],
        ))),
    );

    let (started, metadata) = run(
        &ctx,
        serde_json::json!({
            "command": "echo $$ > server.pid; echo listening; exec sleep 60",
            "timeout_seconds": 3600,
            "yield_time_ms": 500,
        }),
    )
    .await;
    assert_eq!(metadata["status"], "running", "{}", started.content);
    assert!(started.content.contains("listening"), "{}", started.content);

    let request: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&request).unwrap()).unwrap();
    let state_file = request["env"][crate::tool_primitives::shell::STATE_FILE_ENV]
        .as_str()
        .unwrap();
    assert_eq!(request["env"]["NO_COLOR"], "1");
    assert_eq!(
        request["writable"],
        serde_json::json!([Path::new(state_file).parent().unwrap()])
    );

    let session_id = metadata["sessionId"].clone();
    let (inspected, inspected_metadata) = run(
        &ctx,
        serde_json::json!({"action": "inspect", "session_id": session_id, "yield_time_ms": 5000}),
    )
    .await;
    assert_eq!(
        inspected_metadata["status"], "running",
        "{}",
        inspected.content
    );

    let pid = std::fs::read_to_string(workspace.path().join("server.pid")).unwrap();
    assert!(running(&pid));
    let (stopped, stopped_metadata) = run(
        &ctx,
        serde_json::json!({"action": "terminate", "session_id": session_id}),
    )
    .await;
    assert_eq!(
        stopped_metadata["status"], "terminated",
        "{}",
        stopped.content
    );
    ctx.tool_runtime.settle_shell().await;
    assert!(!running(&pid), "terminate must kill the launched command");
    assert!(
        !Path::new(state_file).parent().unwrap().exists(),
        "the private state directory ends with the launch"
    );
}

#[tokio::test]
async fn launched_commands_keep_cd_and_exports_across_commands() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::create_dir(workspace.path().join("sub")).unwrap();
    let (ctx, policy) = launched_ctx(
        workspace.path(),
        Ok(Some(sh_launcher(r#"cat >/dev/null; exec "$@""#, &[]))),
    );

    let (first, _) = run(
        &ctx,
        serde_json::json!({"command": "cd sub && export LAUNCH_EXPORT=kept"}),
    )
    .await;
    assert!(!first.is_error, "{}", first.content);
    let (second, _) = run(
        &ctx,
        serde_json::json!({"command": "pwd; echo \"export=$LAUNCH_EXPORT\""}),
    )
    .await;
    assert!(second.content.contains("/sub\n"), "{}", second.content);
    assert!(second.content.contains("export=kept"), "{}", second.content);

    let offered = policy.offered.lock().unwrap().clone();
    assert_eq!(
        offered[0],
        (
            "cd sub && export LAUNCH_EXPORT=kept".into(),
            workspace.path().to_path_buf()
        )
    );
    assert!(offered[1].1.ends_with("sub"), "{offered:?}");
}

/// A launcher that builds its own environment, as a sandbox does, must not
/// make its additions and omissions look like the command's own.
#[tokio::test]
async fn a_launcher_environment_is_not_taken_for_the_command_exports() {
    let workspace = tempfile::tempdir().unwrap();
    let dropped = std::env::vars()
        .map(|(key, _)| key)
        .find(|key| {
            key != "PATH" && !key.starts_with("MIMIR") && !is_host_owned_env_key(key, false)
        })
        .unwrap_or_else(|| "MIMIR_ABSENT".into());
    let (ctx, _) = launched_ctx(
        workspace.path(),
        Ok(Some(sh_launcher(
            r#"cat >/dev/null; dropped=$1; shift; exec env -u "$dropped" LAUNCHER_ONLY=1 "$@""#,
            &[&dropped],
        ))),
    );

    let (first, _) = run(
        &ctx,
        serde_json::json!({"command": "export LAUNCH_EXPORT=kept"}),
    )
    .await;
    assert!(!first.is_error, "{}", first.content);
    let state = ctx.tool_runtime.shell_state_snapshot();
    assert_eq!(
        state.env_vars.keys().collect::<Vec<_>>(),
        ["LAUNCH_EXPORT"],
        "{state:?}"
    );
    assert!(state.removed_env_vars.is_empty(), "{state:?}");

    let (second, _) = run(
        &ctx,
        serde_json::json!({"command": "echo \"export=$LAUNCH_EXPORT\""}),
    )
    .await;
    assert!(second.content.contains("export=kept"), "{}", second.content);
}

#[tokio::test]
async fn a_refused_launch_reports_the_reason_and_starts_nothing() {
    let workspace = tempfile::tempdir().unwrap();
    let (ctx, _) = launched_ctx(workspace.path(), Err("commands need approval first".into()));

    let result = ShellTool
        .execute(serde_json::json!({"command": "touch started"}), &ctx)
        .await;

    assert!(result.is_error);
    assert_eq!(
        result.content,
        "Shell launch refused: commands need approval first"
    );
    assert_eq!(result.retry_policy, ToolRetryPolicy::PolicyDenied);
    assert!(!workspace.path().join("started").exists());
    assert!(ctx.tool_runtime.retained_terminals().is_empty());
}

#[tokio::test]
async fn a_policy_without_a_launcher_starts_the_command_directly() {
    let workspace = tempfile::tempdir().unwrap();
    let (ctx, policy) = launched_ctx(workspace.path(), Ok(None));

    let result = tokio::time::timeout(
        Duration::from_secs(30),
        ShellTool.execute(serde_json::json!({"command": "printf direct"}), &ctx),
    )
    .await
    .unwrap();

    assert_eq!(result.content, "Process completed, exit code 0\ndirect");
    assert_eq!(policy.offered.lock().unwrap().len(), 1);
}
