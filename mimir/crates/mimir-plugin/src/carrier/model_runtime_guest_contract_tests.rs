use super::*;

fn native_settings() -> crate::NativeModelSettings {
    crate::NativeModelSettings {
        provider_id: "fixture".into(),
        model_id: "model".into(),
        name: Some("Fixture".into()),
        effective: crate::json_types::JsonValue {
            root: 0,
            nodes: vec![crate::json_types::JsonNode::Object(vec![])],
        },
        overrides: crate::json_types::JsonValue {
            root: 0,
            nodes: vec![crate::json_types::JsonNode::Object(vec![])],
        },
    }
}

fn fixture_model() -> crate::ModelDescriptor {
    crate::ModelDescriptor {
        id: "fixture/model".into(),
        name: Some("Fixture".into()),
        context_window: Some(4096),
        max_output_tokens: Some(256),
        capabilities: crate::ModelCapabilities {
            streaming: true,
            tool_use: false,
            vision: false,
            thinking: false,
            system_prompt: true,
            caching: false,
        },
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn executable_guest_streams_usage_and_drains_cancelled_and_dropped_inferences() {
    struct DropSignal(Arc<AtomicUsize>);
    impl Drop for DropSignal {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let started = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicUsize::new(0));
    let saves = Arc::new(AtomicUsize::new(0));
    let service = ModelRuntimeService::new(
        vec![fixture_model()],
        {
            let started = started.clone();
            let dropped = dropped.clone();
            move |request, context| {
                assert_eq!(request.model, "fixture/model");
                assert_eq!(context.plugin_id, "com.example.contract");
                let index = started.fetch_add(1, Ordering::SeqCst);
                let signal = DropSignal(dropped.clone());
                async move {
                    let mut events = std::collections::VecDeque::from([
                        agent_types::ModelStreamEvent::TextDelta(agent_types::TextDelta {
                            index: 0,
                            text: "complete".into(),
                        }),
                        agent_types::ModelStreamEvent::MessageDelta(agent_types::MessageDelta {
                            stop_reason: Some(agent_types::StopReason::EndTurn),
                            usage: Some(agent_types::Usage {
                                input_tokens: 11,
                                output_tokens: 13,
                                reasoning_tokens: 0,
                                cache_read_tokens: 0,
                                cache_write_tokens: 0,
                                total_tokens: 24,
                                provider_usage: agent_types::JsonValue {
                                    root: 0,
                                    nodes: vec![crate::json_types::JsonNode::Null],
                                },
                            }),
                        }),
                        agent_types::ModelStreamEvent::MessageStop,
                    ]);
                    if index > 0 {
                        events.truncate(1);
                    }
                    Ok(crate::ModelEventStream::new(move || {
                        let _signal = &signal;
                        let event = events.pop_front();
                        async move {
                            if index > 0 && event.is_none() {
                                std::future::pending().await
                            } else {
                                event
                            }
                        }
                    }))
                }
            }
        },
    ).with_native_configuration(
        move || Ok(vec![native_settings()]),
        {
            let saves = saves.clone();
            move |provider, model, patch, remove, context| {
                assert_eq!(provider, "fixture");
                assert_eq!(model, "model");
                assert_eq!(patch.root, 0);
                assert!(matches!(&patch.nodes[..], [crate::json_types::JsonNode::Object(fields)] if fields.is_empty()));
                assert_eq!(remove, ["/limit/context"]);
                assert_eq!(context.plugin_id, "com.example.contract");
                saves.fetch_add(1, Ordering::SeqCst);
                async move { Ok(native_settings()) }
            }
        },
    );
    let (mut store, instance, context) =
        contract_tests::instantiate(&mimir_test_support::guest("model_runtime")).await;
    store.data_mut().activation.as_mut().unwrap().model_runtime = Some(service);
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        contract_tests::run(&mut store, &instance),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(result, "model-runtime:complete");
    assert_eq!(started.load(Ordering::SeqCst), 3);
    assert_eq!(saves.load(Ordering::SeqCst), 1);
    assert!(store.data().model_inferences.is_empty());
    let inferences = store.data_mut().take_model_inferences();
    drop(store);
    for inference in inferences {
        inference.shutdown().await;
    }
    assert_eq!(dropped.load(Ordering::SeqCst), 3);
    context.shutdown().await;
}
