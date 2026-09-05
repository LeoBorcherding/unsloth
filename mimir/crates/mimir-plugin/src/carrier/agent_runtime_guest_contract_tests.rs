use super::*;

mod guest_bindings {
    wasmtime::component::bindgen!({
        path: "../mimir-plugin-sdk/wit",
        world: "agent-runtime-test",
    });
}

use guest_bindings::mimir::plugin_runtime::agent_runtime as guest_agent;

#[derive(Default)]
#[expect(
    clippy::struct_field_names,
    reason = "field names retain explicit units and domain identity in serialized data or contract assertions"
)]
struct ContractHost {
    start_calls: usize,
    observe_calls: usize,
    continuation_calls: usize,
    steer_calls: usize,
    cancel_calls: usize,
    collect_calls: usize,
    drop_calls: usize,
}

fn assert_brief(brief: &guest_agent::Brief, objective: &str) {
    assert_eq!(brief.objective, objective);
    assert_eq!(brief.scope.as_deref(), Some("runtime scope"));
    assert_eq!(brief.known_findings, ["known"]);
    assert_eq!(brief.constraints, ["bounded"]);
    assert_eq!(brief.acceptance_criteria, ["accepted"]);
    assert_eq!(brief.verification, ["verified"]);
}

impl guest_agent::Host for ContractHost {
    fn contribute_profile(&mut self, _profile: guest_agent::Profile) -> Result<(), String> {
        Err("profile contribution is outside this fixture".to_string())
    }

    fn start(
        &mut self,
        request: guest_agent::StartRequest,
    ) -> Result<Resource<guest_agent::Run>, String> {
        self.start_calls += 1;
        assert_eq!(request.profile, "fixture-profile");
        assert_brief(&request.brief, "launch objective");
        assert_eq!(request.description, "fixture launch");
        assert!(request.background);
        assert_eq!(request.model.as_deref(), Some("fixture-model"));
        assert_eq!(request.reasoning_level.as_deref(), Some("high"));
        Ok(Resource::new_own(1))
    }
}

impl guest_agent::HostRun for ContractHost {
    fn id(&mut self, _run: Resource<guest_agent::Run>) -> String {
        "agent-host-1".to_string()
    }

    fn observe(
        &mut self,
        _run: Resource<guest_agent::Run>,
    ) -> Result<guest_agent::Observation, String> {
        self.observe_calls += 1;
        Ok(guest_agent::Observation {
            run_id: "agent-host-1".to_string(),
            profile: "fixture-profile".to_string(),
            description: "fixture launch".to_string(),
            status: guest_agent::RunStatus::Running,
            background: true,
            turns: 2,
            tool_uses: 3,
            tokens: 5,
            activity: "working".to_string(),
        })
    }

    fn continue_run(
        &mut self,
        _run: Resource<guest_agent::Run>,
        request: guest_agent::Continuation,
    ) -> Result<(), String> {
        self.continuation_calls += 1;
        assert_brief(&request.brief, "continue objective");
        assert_eq!(request.description, "fixture continuation");
        assert!(!request.background);
        Ok(())
    }

    fn steer(&mut self, _run: Resource<guest_agent::Run>, message: String) -> Result<(), String> {
        self.steer_calls += 1;
        assert_eq!(message, "fixture guidance");
        Ok(())
    }

    fn cancel(&mut self, _run: Resource<guest_agent::Run>) -> Result<(), String> {
        self.cancel_calls += 1;
        Ok(())
    }

    fn collect(
        &mut self,
        _run: Resource<guest_agent::Run>,
    ) -> Result<Option<guest_agent::Outcome>, String> {
        self.collect_calls += 1;
        Ok(Some(guest_agent::Outcome {
            run_id: "agent-host-1".to_string(),
            status: guest_agent::RunStatus::Completed,
            output: Some("finished".to_string()),
            error: None,
            changed_files: vec!["src/lib.rs".to_string()],
            usage: guest_agent::Usage {
                input_tokens: 11,
                output_tokens: 13,
                reasoning_tokens: 17,
                cache_read_tokens: 19,
                cache_write_tokens: 23,
                total_tokens: 41,
            },
        }))
    }

    fn drop(&mut self, _run: Resource<guest_agent::Run>) -> wasmtime::Result<()> {
        self.drop_calls += 1;
        Ok(())
    }
}

#[test]
fn executable_guest_round_trips_the_complete_run_resource_contract() {
    let engine = Engine::default();
    let component =
        component::Component::new(&engine, include_bytes!("../agent_runtime_guest.wasm")).unwrap();
    let mut linker = component::Linker::<ContractHost>::new(&engine);
    guest_agent::add_to_linker::<_, component::HasSelf<ContractHost>>(&mut linker, |host| host)
        .unwrap();
    let mut store = Store::new(&engine, ContractHost::default());
    let bindings =
        guest_bindings::AgentRuntimeTest::instantiate(&mut store, &component, &linker).unwrap();

    assert_eq!(
        bindings.call_run(&mut store).unwrap().unwrap(),
        "agent-runtime:complete"
    );
    let host = store.data();
    assert_eq!(host.start_calls, 1);
    assert_eq!(host.observe_calls, 1);
    assert_eq!(host.continuation_calls, 1);
    assert_eq!(host.steer_calls, 1);
    assert_eq!(host.cancel_calls, 1);
    assert_eq!(host.collect_calls, 1);
    assert_eq!(host.drop_calls, 1);
}
