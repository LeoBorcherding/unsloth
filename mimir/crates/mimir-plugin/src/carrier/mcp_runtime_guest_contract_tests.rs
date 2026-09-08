use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn executable_guest_covers_discovery_progress_completion_and_all_operation_families() {
    let requests = Arc::new(Mutex::new(Vec::new()));
    let seen = requests.clone();
    let service = McpRuntimeService::new(
        || {
            vec![crate::McpServerDescriptor {
                name: "fixture".into(),
                connected: true,
                capabilities: Some(crate::McpCapabilities {
                    tools: true,
                    resources: true,
                    resource_subscriptions: true,
                    prompts: true,
                    completion: true,
                    logging: true,
                }),
            }]
        },
        move |request, context| {
            assert_eq!(context.plugin_id, "com.example.contract");
            assert_eq!(request.server(), "fixture");
            seen.lock().unwrap().push(request.clone());
            async move {
                context
                    .emit_progress(crate::McpProgress {
                        progress: 1.0,
                        total: Some(1.0),
                        message: Some("complete".into()),
                    })
                    .await?;
                let empty = || agent_types::JsonValue {
                    root: 0,
                    nodes: vec![crate::json_types::JsonNode::Object(Vec::new())],
                };
                Ok(match request {
                    McpRequest::ListTools { cursor, .. } => {
                        assert!(cursor.is_none());
                        McpResponse::Tools(empty())
                    }
                    McpRequest::CallTool { name, .. } => {
                        assert_eq!(name, "fixture-tool");
                        McpResponse::Tool(empty())
                    }
                    McpRequest::ListResources { cursor, .. } => {
                        assert!(cursor.is_none());
                        McpResponse::Resources(empty())
                    }
                    McpRequest::ListResourceTemplates { cursor, .. } => {
                        assert!(cursor.is_none());
                        McpResponse::ResourceTemplates(empty())
                    }
                    McpRequest::ReadResource { uri, .. } => {
                        assert_eq!(uri, "fixture://resource");
                        McpResponse::ResourceResult(empty())
                    }
                    McpRequest::SubscribeResource { uri, .. } => {
                        assert_eq!(uri, "fixture://resource");
                        McpResponse::Subscribed
                    }
                    McpRequest::UnsubscribeResource { uri, .. } => {
                        assert_eq!(uri, "fixture://resource");
                        McpResponse::Unsubscribed
                    }
                    McpRequest::ListPrompts { cursor, .. } => {
                        assert!(cursor.is_none());
                        McpResponse::Prompts(empty())
                    }
                    McpRequest::GetPrompt { name, .. } => {
                        assert_eq!(name, "fixture-prompt");
                        McpResponse::Prompt(empty())
                    }
                    McpRequest::Direct { method, .. } => {
                        assert_eq!(method, "fixture/direct");
                        McpResponse::Direct(empty())
                    }
                })
            }
        },
    );
    let (mut store, instance, context) =
        contract_tests::instantiate(include_bytes!("../mcp_runtime_guest.wasm")).await;
    store.data_mut().activation.as_mut().unwrap().mcp_runtime = Some(service);
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        contract_tests::run(&mut store, &instance),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(result, "mcp-runtime:fixture:true");
    assert_eq!(requests.lock().unwrap().len(), 10);
    assert!(store.data().mcp_operations.is_empty());
    let operations = store.data_mut().take_mcp_operations();
    drop(store);
    for operation in operations {
        operation.shutdown().await;
    }
    context.shutdown().await;
}
