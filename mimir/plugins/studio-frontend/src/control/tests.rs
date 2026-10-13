use super::*;

fn event(value: observed::Event, sequence: u64) -> api::ViewEvent {
    api::ViewEvent {
        position: sequence,
        item: api::ViewItem::Observation(api::ViewObservation {
            request_id: Some("request".into()),
            child_attempt: None,
            answer: None,
            observation: observed::Observation {
                sequence,
                source: observed::Source {
                    session_id: "conversation".into(),
                    run_id: "run".into(),
                    agent_id: "root".into(),
                    parent_agent_id: None,
                    turn: Some(1),
                    model_attempt: Some(1),
                    tool_call_id: None,
                },
                event: value,
            },
        }),
    }
}
#[test]
fn effective_descriptors_arguments_aliases_and_exact_outcomes() {
    let descriptor = commands::Descriptor {
        name: "contributor.command".into(),
        aliases: vec!["alias".into()],
        description: "Contributed".into(),
        argument: commands::Argument::Optional("tail".into()),
        availability: commands::Availability::IdleOnly,
        order: 0,
    };
    let value = catalog("conversation", &[descriptor]).unwrap();
    assert_eq!(
        value["commands"][0],
        json!({"name":"contributor.command","aliases":["alias"],"description":"Contributed","argument":"tail","availability":"idle-only"})
    );
    assert_eq!(
        outcome("c", &api::CommandResult::Handled),
        json!({"conversation_id":"c","outcome":"handled"})
    );
    assert_eq!(
        outcome(
            "c",
            &api::CommandResult::Submitted("exact-native-id".into())
        )["request_id"],
        "exact-native-id"
    );
    let display = outcome("c", &api::CommandResult::Display("🦀".repeat(MAX_TEXT)));
    assert_eq!(display["outcome"], "display");
    assert_eq!(display["clipped"], true);
    assert!(display["text"].as_str().unwrap().len() <= MAX_TEXT);
}
#[test]
fn descriptor_bound_does_not_silently_drop_effective_commands() {
    let d = commands::Descriptor {
        name: "name".into(),
        aliases: vec![],
        description: "🦀".repeat(1024),
        argument: commands::Argument::None,
        availability: commands::Availability::Any,
        order: 0,
    };
    let value = catalog("c", std::slice::from_ref(&d)).unwrap();
    assert_eq!(value["commands"][0]["argument"], Value::Null);
    assert_eq!(value["clipped"], true);
    assert_eq!(
        catalog("c", &vec![d; MAX_COMMANDS + 1]).unwrap_err().code,
        "limit"
    );
}
#[test]
fn context_is_metadata_only_even_with_secret_message_and_provider_payload() {
    let snapshot = api::ContextSnapshot {
        session_id: "PRIVATE_SESSION".into(),
        revision: api::ContextRevision {
            generation: 7,
            leaf: Some("PRIVATE_LEAF".into()),
        },
        messages: vec![agent::Message::User(agent::UserMessage {
            content: agent::MessageContent::Text("sk-PRIVATE_SECRET".into()),
            details: mimir_plugin_sdk::json::encode(json!({"authorization":"Bearer PRIVATE"})),
        })],
        omitted_messages: 8,
        incomplete_messages: 1,
        bytes: 64,
    };
    let public = context(&snapshot);
    assert_eq!(public["roles"], json!(["user"]));
    assert_eq!(public["revision"]["generation"], 7);
    assert_eq!(public["content_exposed"], false);
    assert!(!public.to_string().contains("PRIVATE"));
    assert!(public.to_string().len() < 4096);
}
#[test]
fn retry_diagnostics_are_bounded_deduplicated_and_strip_private_reasons() {
    let mut diagnostics = Diagnostics::default();
    for sequence in 1..=32 {
        let value = event(
            observed::Event::ModelRetryScheduled(observed::ModelRetry {
                attempt: sequence as u32,
                max_attempts: 32,
                delay_ms: 100,
                retry_after_ms: Some(200),
                reason: "Authorization: Bearer PRIVATE_TOKEN https://user:password@provider".into(),
            }),
            sequence,
        );
        assert!(diagnostics.event(&value));
        assert!(
            diagnostics.event(&value),
            "another view still needs publication"
        );
    }
    let public = diagnostics.read(DiagnosticKind::Retry);
    assert_eq!(public["attempts"].as_array().unwrap().len(), MAX_RETRIES);
    assert_eq!(public["omitted_attempts"], 24);
    assert!(!public.to_string().contains("PRIVATE"));
    assert!(!public.to_string().contains("password"));
    assert!(public.to_string().len() < 4096);
}
#[test]
fn numeric_usage_preserves_confirmed_estimated_and_omits_provider_data() {
    let mut diagnostics = Diagnostics::default();
    assert_eq!(diagnostics.usage()["prompt_tokens"], Value::Null);
    assert_eq!(diagnostics.read(DiagnosticKind::Tokens)["available"], false);
    let value: observed::ContextSnapshot = serde_json::from_value(json!({"turn":1,"message_count":4,"used_prompt_tokens":100,"confirmed_prompt_tokens":90,"estimated_tail_tokens":10,"provider_confirmed":true,"system_prompt_tokens":20,"tool_definitions_tokens":30,"conversation_history_tokens":40,"tool_results_tokens":5,"attachments_tokens":5,"context_window":1000,"tool_result_chars":20,"tool_results_by_tool":[{"tool_name":"PRIVATE","count":1,"chars":20}]})).unwrap();
    assert!(diagnostics.event(&event(observed::Event::ContextSnapshot(value), 1)));
    assert_eq!(
        diagnostics.usage()["prompt_tokens"]["provider_confirmed"],
        true
    );
    assert_eq!(
        diagnostics.usage()["prompt_tokens"]["estimated_tail_tokens"],
        10
    );
    assert_eq!(diagnostics.usage()["context_window"], 1000);
    let usage = agent::Usage {
        input_tokens: 9,
        output_tokens: 8,
        reasoning_tokens: 7,
        cache_read_tokens: 6,
        cache_write_tokens: 5,
        total_tokens: 35,
        provider_usage: mimir_plugin_sdk::json::encode(json!({"secret":"PRIVATE"})),
    };
    diagnostics.event(&event(
        observed::Event::CumulativeUsage(observed::CumulativeUsage {
            request: usage.clone(),
            cumulative: usage,
        }),
        2,
    ));
    assert_eq!(
        diagnostics.usage()["request_usage"],
        json!({"input_tokens":9,"output_tokens":8})
    );
    assert!(
        !diagnostics
            .read(DiagnosticKind::Tokens)
            .to_string()
            .contains("PRIVATE")
    );
    assert!(!diagnostics.usage().to_string().contains("PRIVATE"));
}
#[test]
fn compression_phase_is_not_terminal_cleanup_and_failure_details_are_private() {
    let mut diagnostics = Diagnostics::default();
    diagnostics.compression_started("exact-compression");
    diagnostics.event(&event(
        observed::Event::HistoryCheckpoint(observed::Checkpoint {
            trigger: "manual".into(),
            phase: "applied".into(),
            reason: Some("PRIVATE_CONTEXT".into()),
            duration_ms: Some(42),
            execution: None,
        }),
        1,
    ));
    assert_eq!(
        diagnostics.compression().as_ref().unwrap()["phase"],
        "applied"
    );
    assert_eq!(
        diagnostics.compression().as_ref().unwrap()["status"],
        "running"
    );
    let completed: api::Completion = serde_json::from_value(json!({"request_id":"exact-compression","stop_reason":"error","error":"Bearer PRIVATE_CREDENTIAL"})).unwrap();
    diagnostics.event(&api::ViewEvent {
        position: 2,
        item: api::ViewItem::Completed(completed),
    });
    assert_eq!(
        diagnostics.compression().as_ref().unwrap()["status"],
        "failed"
    );
    assert!(
        !diagnostics
            .read(DiagnosticKind::Execution)
            .to_string()
            .contains("PRIVATE")
    );
}
#[test]
fn children_cannot_replace_root_diagnostics() {
    let mut diagnostics = Diagnostics::default();
    let mut value = event(
        observed::Event::ModelRetryScheduled(observed::ModelRetry {
            attempt: 1,
            max_attempts: 2,
            delay_ms: 100,
            retry_after_ms: None,
            reason: "PRIVATE".into(),
        }),
        1,
    );
    let api::ViewItem::Observation(observation) = &mut value.item else {
        unreachable!()
    };
    observation.child_attempt = Some(1);
    assert!(!diagnostics.event(&value));
    assert!(
        diagnostics.read(DiagnosticKind::Retry)["attempts"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn receipts_reconcile_lost_replies_without_replaying_or_eviction() {
    let mut receipts = Receipts::default();
    assert_eq!(
        receipts.read("c", "lost-process").unwrap_err().code,
        "not_found"
    );
    receipts.reserve("operation").unwrap();
    assert_eq!(
        receipts.read("c", "operation").unwrap()["status"],
        "pending"
    );
    assert_eq!(receipts.reserve("operation").unwrap_err().code, "conflict");
    let result = json!({"conversation_id":"c","operation_id":"operation","outcome":"submitted","request_id":"exact"});
    receipts.settle("operation", &Ok(result.clone()));
    let receipt = receipts.read("c", "operation").unwrap();
    assert_eq!(receipt["status"], "completed");
    assert_eq!(receipt["result"], result);
    assert_eq!(receipts.reserve("operation").unwrap_err().code, "conflict");
    for i in 1..MAX_COMMANDS {
        receipts.reserve(&format!("other-{i}")).unwrap();
    }
    assert_eq!(receipts.reserve("overflow").unwrap_err().code, "limit");
    assert_eq!(
        receipts.read("c", "operation").unwrap(),
        receipt,
        "original identity is never evicted"
    );
    receipts.settle(
        "other-1",
        &Err(Error {
            code: "busy",
            message: "Native conversation is busy.".into(),
            overlap: None,
        }),
    );
    assert_eq!(
        receipts.read("c", "other-1").unwrap()["error"]["code"],
        "busy"
    );
}

#[test]
fn retained_receipts_interrupt_retirement_until_every_completion_is_reconciled() {
    use crate::retention::{RETENTION_NS, Retention};

    let mut receipts = Receipts::default();
    let mut retention = Retention::default();
    assert!(!receipts.has_pending());
    assert_eq!(retention.observe(|| 0, false, Some(7)), None);
    receipts.reserve("unpolled").unwrap();
    receipts.reserve("other").unwrap();
    assert!(receipts.has_pending());
    assert_eq!(
        retention.observe(|| RETENTION_NS, receipts.has_pending(), Some(7)),
        None,
        "retained commands are busy even before native admission"
    );
    receipts.settle("unpolled", &Ok(json!({"outcome":"handled"})));
    assert!(receipts.has_pending(), "another completion is still owed");
    assert_eq!(receipts.reserve("unpolled").unwrap_err().code, "conflict");
    receipts.settle("other", &Err(Error::invalid()));
    assert!(!receipts.has_pending(), "failures also settle activity");
    assert_eq!(
        retention.observe(|| RETENTION_NS, receipts.has_pending(), Some(7)),
        None,
        "eligibility restarts after the final completion"
    );
    assert_eq!(
        retention.observe(|| 2 * RETENTION_NS - 1, receipts.has_pending(), Some(7)),
        None
    );
    assert_eq!(
        retention.observe(|| 2 * RETENTION_NS, receipts.has_pending(), Some(7)),
        Some(7)
    );
}

#[test]
fn execution_and_request_diagnostics_omit_guidance_hashes_and_error_strings() {
    let mut diagnostics = Diagnostics::default();
    let value: observed::ModelRequestStarted = serde_json::from_value(json!({"turn":1,"message_count":3,"token_estimate":44,
        "system_prompt_tokens":1,"tool_definitions_tokens":2,"conversation_history_tokens":3,"tool_results_tokens":4,"attachments_tokens":5,
        "request_local_guidance":["Bearer PRIVATE_CREDENTIAL"],"acceptance_pack_ids":["PRIVATE_ID"],"workspace_revision":1,
        "current_validation_count":2,"stale_validation_count":3,"stable_instructions_hash":"PRIVATE_HASH","tool_schema_hash":"PRIVATE_TOOL_HASH",
        "prompt_cache_key_hash":"PRIVATE_CACHE","provider_session_id_hash":"PRIVATE_SESSION"})).unwrap();
    diagnostics.event(&event(observed::Event::ModelRequestStarted(value), 1));
    assert_eq!(
        diagnostics.read(DiagnosticKind::Tokens)["breakdown"]["estimated"],
        true
    );
    assert!(
        !diagnostics
            .read(DiagnosticKind::Tokens)
            .to_string()
            .contains("PRIVATE")
    );
    let execution = observed::ExecutionSnapshot {
        elapsed_ms: 50,
        remaining_ms: None,
        hard_deadline_reached: false,
        model_calls: 1,
        tool_calls: 2,
        budget_source: observed::ExecutionBudgetSource::InteractiveUnbounded,
        finalization_reserve_active: false,
    };
    diagnostics.event(&event(observed::Event::ExecutionStarted(execution), 2));
    assert_eq!(
        diagnostics.read(DiagnosticKind::Execution)["latest"]["snapshot"]["remaining_ms"],
        Value::Null
    );
    assert!(
        diagnostics
            .read(DiagnosticKind::Execution)
            .to_string()
            .len()
            < 4096
    );
}

#[test]
fn every_view_publishes_usage_compression_and_retry_without_double_aggregation() {
    let mut diagnostics = Diagnostics::default();
    diagnostics.compression_started("compression");
    let events = [
        event(observed::Event::ContextSnapshot(serde_json::from_value(json!({"turn":1,"message_count":4,"used_prompt_tokens":100,"confirmed_prompt_tokens":90,"estimated_tail_tokens":10,"provider_confirmed":true,"system_prompt_tokens":20,"tool_definitions_tokens":30,"conversation_history_tokens":40,"tool_results_tokens":5,"attachments_tokens":5,"context_window":1000,"tool_result_chars":20,"tool_results_by_tool":[]})).unwrap()),1),
        event(observed::Event::HistoryCheckpoint(observed::Checkpoint {trigger:"manual".into(),phase:"applied".into(),reason:None,duration_ms:Some(10),execution:None}),2),
        event(observed::Event::ModelRetryScheduled(observed::ModelRetry {attempt:1,max_attempts:2,delay_ms:10,retry_after_ms:None,reason:"PRIVATE".into()}),3),
    ];
    for value in events {
        assert!(diagnostics.event(&value), "first view must publish");
        let usage = diagnostics.usage();
        let compression = diagnostics.compression().clone();
        assert!(
            diagnostics.event(&value),
            "second view must also publish the safe projection"
        );
        assert_eq!(diagnostics.usage(), usage);
        assert_eq!(*diagnostics.compression(), compression);
    }
    assert_eq!(
        diagnostics.read(DiagnosticKind::Retry)["attempts"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        diagnostics.compression().as_ref().unwrap()["phase"],
        "applied"
    );
}
