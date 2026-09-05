#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    world: "agent-runtime-test",
});

use mimir::plugin_runtime::agent_runtime;

struct AgentRuntimeGuest;

fn brief(objective: &str) -> agent_runtime::Brief {
    agent_runtime::Brief {
        objective: objective.to_string(),
        scope: Some("runtime scope".to_string()),
        known_findings: vec!["known".to_string()],
        constraints: vec!["bounded".to_string()],
        acceptance_criteria: vec!["accepted".to_string()],
        verification: vec!["verified".to_string()],
    }
}

impl Guest for AgentRuntimeGuest {
    fn run() -> Result<String, String> {
        let run = agent_runtime::start(&agent_runtime::StartRequest {
            profile: "fixture-profile".to_string(),
            brief: brief("launch objective"),
            description: "fixture launch".to_string(),
            background: true,
            model: Some("fixture-model".to_string()),
            reasoning_level: Some("high".to_string()),
        })?;
        if run.id() != "agent-host-1" {
            return Err("host-run-id".to_string());
        }
        let observation = run.observe()?;
        if observation.run_id != "agent-host-1"
            || observation.profile != "fixture-profile"
            || observation.description != "fixture launch"
            || observation.status != agent_runtime::RunStatus::Running
            || !observation.background
            || observation.turns != 2
            || observation.tool_uses != 3
            || observation.tokens != 5
            || observation.activity != "working"
        {
            return Err("observation".to_string());
        }
        run.steer("fixture guidance")?;
        run.continue_run(&agent_runtime::Continuation {
            brief: brief("continue objective"),
            description: "fixture continuation".to_string(),
            background: false,
        })?;
        let outcome = run
            .collect()?
            .ok_or_else(|| "missing-outcome".to_string())?;
        if outcome.run_id != "agent-host-1"
            || outcome.status != agent_runtime::RunStatus::Completed
            || outcome.output.as_deref() != Some("finished")
            || outcome.error.is_some()
            || outcome.changed_files != ["src/lib.rs"]
            || outcome.usage.input_tokens != 11
            || outcome.usage.output_tokens != 13
            || outcome.usage.reasoning_tokens != 17
            || outcome.usage.cache_read_tokens != 19
            || outcome.usage.cache_write_tokens != 23
            || outcome.usage.total_tokens != 41
        {
            return Err("outcome".to_string());
        }
        run.cancel()?;
        drop(run);
        Ok("agent-runtime:complete".to_string())
    }
}

export!(AgentRuntimeGuest);
