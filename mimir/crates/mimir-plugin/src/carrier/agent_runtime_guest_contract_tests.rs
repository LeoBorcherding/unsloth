use super::*;

fn assert_brief(brief: &AgentRunBrief, objective: &str) {
    assert_eq!(brief.objective, objective);
    assert_eq!(brief.scope.as_deref(), Some("runtime scope"));
    assert_eq!(brief.known_findings, ["known"]);
    assert_eq!(brief.constraints, ["bounded"]);
    assert_eq!(brief.acceptance_criteria, ["accepted"]);
    assert_eq!(brief.verification, ["verified"]);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one guest run verifies launch, continuation, observation, cancellation, and release together"
)]
async fn executable_guest_round_trips_the_complete_run_resource_contract() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let seen = calls.clone();
    let service = AgentRuntimeService::new(
        |_, _, _, _| Err("unused profile contribution".into()),
        move |request, context| {
            assert_eq!(context.plugin_id, "com.example.contract");
            assert_eq!(request.profile, "fixture-profile");
            assert_brief(&request.brief, "launch objective");
            assert_eq!(request.description, "fixture launch");
            assert!(request.background);
            assert_eq!(request.model.as_deref(), Some("fixture-model"));
            assert_eq!(request.reasoning_level.as_deref(), Some("high"));
            seen.lock().unwrap().push("start");
            Ok(AgentRun::new(
                "agent-host-1",
                {
                    let seen = seen.clone();
                    move || {
                        seen.lock().unwrap().push("observe");
                        Ok(AgentRunObservation {
                            run_id: "agent-host-1".into(),
                            attempt: 7,
                            profile: "fixture-profile".into(),
                            description: "fixture launch".into(),
                            status: AgentRunStatus::Running,
                            background: true,
                            turns: 2,
                            tool_uses: 3,
                            tokens: 5,
                            activity: "working".into(),
                        })
                    }
                },
                {
                    let seen = seen.clone();
                    move |request, context| {
                        seen.lock().unwrap().push("continue");
                        assert_eq!(context.plugin_id, "com.example.contract");
                        assert_brief(&request.brief, "continue objective");
                        assert_eq!(request.description, "fixture continuation");
                        assert!(!request.background);
                        Ok(())
                    }
                },
                {
                    let seen = seen.clone();
                    move |attempt, message| {
                        assert_eq!(attempt, 7);
                        seen.lock().unwrap().push("steer");
                        assert_eq!(message, "fixture guidance");
                        Ok(())
                    }
                },
                {
                    let seen = seen.clone();
                    move || {
                        seen.lock().unwrap().push("cancel");
                        Ok(())
                    }
                },
                {
                    let seen = seen.clone();
                    move || {
                        seen.lock().unwrap().push("collect");
                        Ok(Some(AgentRunOutcome {
                            run_id: "agent-host-1".into(),
                            status: AgentRunStatus::Completed,
                            output: Some("finished".into()),
                            error: None,
                            changed_files: vec!["src/lib.rs".into()],
                            usage: crate::AgentRunUsage {
                                input_tokens: 11,
                                output_tokens: 13,
                                reasoning_tokens: 17,
                                cache_read_tokens: 19,
                                cache_write_tokens: 23,
                                total_tokens: 41,
                            },
                        }))
                    }
                },
                {
                    let seen = seen.clone();
                    move || {
                        seen.lock().unwrap().push("wait");
                        async { Ok(()) }
                    }
                },
            ))
        },
        {
            let calls = calls.clone();
            move || {
                calls.lock().unwrap().push("capacity");
                Ok(crate::AgentCapacitySnapshot {
                    max_concurrent: 10,
                    running: 3,
                    queued: 2,
                })
            }
        },
        SessionObservationService::new(|_, _, _| Err("unused observation".into())),
        AgentInterceptionService::new(|_, _, _, _, _, _, _| Err("unused interceptor".into())),
    );
    let (mut store, instance, context) =
        contract_tests::instantiate(include_bytes!("../agent_runtime_guest.wasm")).await;
    store.data_mut().activation.as_mut().unwrap().agent_runtime = Some(service);
    assert_eq!(
        contract_tests::run(&mut store, &instance).await.unwrap(),
        "agent-runtime:complete"
    );
    assert_eq!(
        *calls.lock().unwrap(),
        [
            "capacity", "start", "observe", "steer", "continue", "wait", "collect", "cancel",
            "cancel"
        ]
    );
    assert!(store.data().agent_runs.is_empty());
    let runs = store.data_mut().take_agent_runs();
    drop(store);
    for run in runs {
        run.shutdown().await.unwrap();
    }
    context.shutdown().await;
}
