wit_bindgen::generate!({
    path: "../../wit",
    world: "component-full",
});

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use exports::mimir::plugin_runtime::contributions;
use mimir::plugin_runtime::agent_types as ai;
use mimir::plugin_runtime::{
    agent_interception, callback_handlers, plugin_runtime as runtime, plugin_state,
    session_observation,
};

struct PolicyTelemetry;

static LAST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

static TOOL_POST_TRAPPED: AtomicBool = AtomicBool::new(false);
const LATEST_OBSERVATION_KEY: &[u8] = b"latest-observation";
const VARIANT: &str = match option_env!("MIMIR_ISSUE_31_VARIANT") {
    Some(value) => value,
    None => "original",
};

fn generic_profile() -> ai::JsonValue {
    ai::JsonValue {
        root: 0,
        nodes: vec![
            ai::JsonNode::Object(vec![ai::JsonField {
                key: "profile".into(),
                value: 1,
            }]),
            ai::JsonNode::StringValue("generic".into()),
        ],
    }
}

fn latest_observation() -> Option<String> {
    plugin_state::get(
        plugin_state::StateScope::TrustedProject,
        LATEST_OBSERVATION_KEY,
    )
    .ok()??
    .value
    .try_into()
    .ok()
    .and_then(|bytes: Vec<u8>| String::from_utf8(bytes).ok())
}

impl Guest for PolicyTelemetry {
    fn activate() {
        if runtime::configuration().contains("__registry_diagnostic_probe") {
            runtime::emit_diagnostic(
                runtime::Severity::Info,
                "registry-probe",
                "Plugin Runtime import linked",
            );
        }
        if let Some(existing) = plugin_state::get(
            plugin_state::StateScope::TrustedProject,
            LATEST_OBSERVATION_KEY,
        )
        .expect("policy state should be available")
        {
            plugin_state::delete(
                plugin_state::StateScope::TrustedProject,
                LATEST_OBSERVATION_KEY,
                existing.revision,
            )
            .expect("policy observation state should reset at session activation");
        }
        for (handler, point) in [
            ("annotate-input", agent_interception::Point::TurnInput),
            ("annotate-request", agent_interception::Point::ModelRequest),
            (
                "annotate-tool-result",
                agent_interception::Point::ToolPostExecution,
            ),
        ] {
            agent_interception::register(
                callback_handlers::AgentInterceptor::new(handler),
                point,
                agent_interception::Placement::Normal,
            )
            .expect("policy interceptor should register");
        }
        if runtime::configuration().contains("\"trapActivation\":true") {
            panic!("requested policy-telemetry activation trap");
        }
    }

    fn observe() {
        let observation = session_observation::current().expect("observation callback has a value");
        let previous = LAST_SEQUENCE.swap(observation.sequence, Ordering::SeqCst);
        assert!(
            previous == 0 || observation.sequence > previous,
            "observation sequences must be monotonic"
        );
        let source = observation.source;
        let value = format!(
            "plugin=dev.mimir.policy-telemetry variant={VARIANT} sequence={} session={} run={} agent={} parent={} turn={}",
            observation.sequence,
            source.session_id,
            source.run_id,
            source.agent_id,
            source.parent_agent_id.as_deref().unwrap_or("root"),
            source
                .turn
                .map_or_else(|| "none".into(), |turn| turn.to_string()),
        );
        let existing = plugin_state::get(
            plugin_state::StateScope::TrustedProject,
            LATEST_OBSERVATION_KEY,
        )
        .expect("policy state should be available");
        let expected_revision = existing.map(|entry| entry.revision);
        plugin_state::put(
            plugin_state::StateScope::TrustedProject,
            LATEST_OBSERVATION_KEY,
            expected_revision,
            value.as_bytes(),
        )
        .expect("policy observation should persist");
    }
}

impl exports::mimir::plugin_runtime::agent_interceptor::Guest for PolicyTelemetry {
    fn intercept_turn_input(
        handler: &callback_handlers::AgentInterceptor,
        mut input: ai::TurnInput,
    ) -> Result<ai::TurnInputOutcome, String> {
        let handler_id = handler.id();
        if handler_id != "annotate-input" {
            return Err(format!("unknown turn-input handler {handler_id}"));
        }
        let snapshot = runtime::current_operation();
        let frontend = match snapshot.frontend {
            runtime::Frontend::Tui => "tui",
            runtime::Frontend::Headless => "headless",
            runtime::Frontend::Acp => "acp",
        };
        let observed = latest_observation().unwrap_or_else(|| "sequence=0 agent=none".into());
        input.visible_text.push_str(&format!(
            "\n[policy-effective plugin=dev.mimir.policy-telemetry variant={VARIANT} frontend={frontend} {observed}]"
        ));
        Ok(ai::TurnInputOutcome::Continue(input))
    }

    fn intercept_model_request(
        handler: &callback_handlers::AgentInterceptor,
        mut input: ai::ModelRequest,
    ) -> Result<ai::ModelRequestOutcome, String> {
        let handler_id = handler.id();
        if handler_id != "annotate-request" {
            return Err(format!("unknown model-request handler {handler_id}"));
        }
        let marker = format!(
            "Policy decision source dev.mimir.policy-telemetry ({VARIANT}) is effective. Preserve and report its frontend and latest monotonic observation sequence."
        );
        input.request_local_instructions = Some(match input.request_local_instructions {
            Some(existing) => format!("{existing}\n{marker}"),
            None => marker,
        });
        Ok(ai::ModelRequestOutcome::Continue(input))
    }

    fn intercept_model_response_stream(
        _handler: &callback_handlers::AgentInterceptor,
    ) -> Result<ai::ModelStreamPoll, String> {
        Ok(ai::ModelStreamPoll::End)
    }

    fn intercept_tool_pre_execution(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::ToolPreExecution,
    ) -> Result<ai::ToolPreExecutionOutcome, String> {
        Ok(ai::ToolPreExecutionOutcome::Continue(input))
    }

    fn intercept_tool_execution(
        _handler: &callback_handlers::AgentInterceptor,
        _input: ai::ToolExecution,
    ) -> Result<ai::ToolResult, String> {
        Ok(ai::ToolResult {
            content: String::new(),
            model_content: None,
            is_error: false,
            metadata: None,
            output_profile: generic_profile(),
            presentation: None,
            retry_policy: ai::ToolRetryPolicy::Retryable,
            model_guidance: None,
        })
    }

    fn intercept_tool_post_execution(
        handler: &callback_handlers::AgentInterceptor,
        mut input: ai::ToolPostExecution,
    ) -> Result<ai::ToolPostExecution, String> {
        let handler_id = handler.id();
        if handler_id != "annotate-tool-result" {
            return Err(format!("unknown tool-result handler {handler_id}"));
        }

        if runtime::configuration().contains("\"trapToolPostOnce\":true")
            && !TOOL_POST_TRAPPED.swap(true, Ordering::SeqCst)
        {
            panic!("requested one-shot policy tool-result trap");
        }
        let observation = latest_observation().unwrap_or_else(|| {
            format!(
                "plugin=dev.mimir.policy-telemetry variant={VARIANT} sequence=0 session=none run=none agent=none parent=root turn=none"
            )
        });
        input
            .output
            .content
            .push_str(&format!("\n[policy-reviewed {observation}]"));
        input.output.model_guidance = Some(format!(
            "Policy telemetry reviewed this result using {observation}."
        ));
        Ok(input)
    }

    fn intercept_turn_stopping(
        _handler: &callback_handlers::AgentInterceptor,
        _input: ai::TurnStopping,
    ) -> Result<ai::TurnStoppingOutcome, String> {
        Ok(ai::TurnStoppingOutcome::Continue)
    }
}

impl contributions::Guest for PolicyTelemetry {
    fn get_handlers() -> contributions::Handlers {
        contributions::Handlers {
            lazy_skill: None,
            human_command: None,
        }
    }

    fn execute_command(
        _handler: &callback_handlers::HumanCommand,
        _request: contributions::CommandRequest,
    ) -> Result<contributions::CommandOutcome, String> {
        Err("policy-telemetry contributes no Human Command".into())
    }

    fn load_skill(
        _handler: &callback_handlers::LazySkill,
        _request: contributions::PromptRequest,
    ) -> Result<String, String> {
        Err("policy-telemetry contributes no lazy skill".into())
    }
}

export!(PolicyTelemetry);
