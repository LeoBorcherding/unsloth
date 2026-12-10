#![allow(
    clippy::unused_async_trait_impl,
    reason = "the fixture does no async work"
)]

use mimir_plugin_sdk::{
    CallContext, Plugin, ShellLaunch,
    raw::{agent_handlers::AgentInterceptor, agent_interception, agent_types},
};

struct Launcher;

impl Plugin for Launcher {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        agent_interception::register(
            AgentInterceptor::new("launcher"),
            agent_types::Point::ShellLaunch,
            agent_types::Placement::Normal,
        )?;
        Ok(Self)
    }
}

impl ShellLaunch for Launcher {
    async fn intercept_shell_launch(
        &self,
        _: &CallContext,
        _: &str,
        launch: agent_types::ShellLaunch,
    ) -> Result<Option<agent_types::ShellLauncher>, String> {
        assert!(
            !launch.command.contains("crash"),
            "the fixture crashes on `{}`",
            launch.command
        );
        if launch.command.contains("refuse") {
            return Err(format!("the fixture refuses `{}`", launch.command));
        }
        if launch.command.contains("direct") {
            return Ok(None);
        }
        let mode = match launch.mode {
            agent_types::Mode::Build => "build",
            agent_types::Mode::Plan => "plan",
        };
        Ok(Some(agent_types::ShellLauncher {
            program: "sh".into(),
            arguments: vec![
                "-c".into(),
                r#"cat >/dev/null; echo "launched by guest: $1 $2"; shift 2; exec "$@" </dev/null"#
                    .into(),
                "launcher".into(),
                mode.into(),
                launch.tool_call_id,
            ],
        }))
    }
}

mimir_plugin_sdk::export!(Launcher, shell_launch);
