use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use async_trait::async_trait;
use mimir_agent::{
    Agent, AgentInterception, InterceptionOwner, InterceptionPlacement, ModelRequestOutcome,
    RunInput,
};
use mimir_provider::{
    CompletionOutcome, CompletionRequest, CompletionStream, ProviderCacheHintPolicy,
    ProviderCapabilities,
    catalog::{InvocationContext, ModelDescriptor, ModelProviderCatalog, ProviderFactory},
};
use mimir_types::{StopReason, StreamEvent, Usage};

struct RecordingFactory {
    descriptor: ModelDescriptor,
    starts: AtomicUsize,
    request: Mutex<Option<CompletionRequest>>,
}

#[async_trait]
impl ProviderFactory for RecordingFactory {
    async fn discover(&self) -> mimir_types::Result<Vec<ModelDescriptor>> {
        Ok(vec![self.descriptor.clone()])
    }

    async fn start(
        &self,
        request: CompletionRequest,
        _context: InvocationContext,
    ) -> mimir_types::Result<CompletionStream> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        *self.request.lock().expect("request lock") = Some(request.clone());
        let (events, receiver) = tokio::sync::mpsc::channel(8);
        let (stream, finished) = CompletionStream::pending(receiver, _context.cancellation);
        tokio::spawn(async move {
            for event in [
                StreamEvent::MessageStart {
                    id: "message-1".to_string(),
                    model: request.model,
                },
                StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                },
                StreamEvent::TextDelta {
                    index: 0,
                    text: "dispatched".to_string(),
                },
                StreamEvent::ContentBlockStop { index: 0 },
                StreamEvent::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: Some(Usage::default()),
                },
                StreamEvent::MessageStop,
            ] {
                if events.send(event).await.is_err() {
                    return;
                }
            }
            finished.finish(CompletionOutcome::end(
                StopReason::EndTurn,
                Some(Usage::default()),
            ));
        });
        Ok(stream)
    }
}

fn descriptor(cache_hints: ProviderCacheHintPolicy, max_output_tokens: u32) -> ModelDescriptor {
    ModelDescriptor {
        id: "model".to_string(),
        name: None,
        context_window: Some(32_768),
        max_output_tokens: Some(max_output_tokens),
        capabilities: ProviderCapabilities {
            streaming: true,
            ..ProviderCapabilities::default()
        },
        cache_hints,
        thinking_level_map: None,
        thinking_toggle: false,
    }
}

#[tokio::test]
async fn post_interception_selection_dispatches_only_effective_provider_generation() {
    let catalog = ModelProviderCatalog::new();
    let provider_a = Arc::new(RecordingFactory {
        descriptor: descriptor(ProviderCacheHintPolicy::openai_api(), 4_096),
        starts: AtomicUsize::new(0),
        request: Mutex::new(None),
    });
    let provider_b = Arc::new(RecordingFactory {
        descriptor: descriptor(ProviderCacheHintPolicy::disabled(), 64),
        starts: AtomicUsize::new(0),
        request: Mutex::new(None),
    });
    let _a = catalog
        .register("test", "a", provider_a.clone())
        .await
        .expect("provider a registration");
    let _b = catalog
        .register("test", "b", provider_b.clone())
        .await
        .expect("provider b registration");

    let interception = AgentInterception::default();
    let _rewrite = interception.intercept_model_request(
        InterceptionOwner::native("test-rewrite"),
        InterceptionPlacement::Normal,
        |mut request| async move {
            request.model = "b/model".to_string();
            Ok(ModelRequestOutcome::Continue(request))
        },
    );
    let agent = Agent::builder()
        .model_catalog(catalog)
        .model("a/model")
        .max_tokens(2_048)
        .thinking_budget(1_024)
        .agent_interception(interception)
        .build()
        .expect("catalog-backed agent");

    let output = agent
        .run(RunInput::new("dispatch once"))
        .await
        .expect("effective provider inference");

    assert_eq!(output.message.display_text(), "dispatched");
    assert_eq!(provider_a.starts.load(Ordering::SeqCst), 0);
    assert_eq!(provider_b.starts.load(Ordering::SeqCst), 1);
    let request = provider_b
        .request
        .lock()
        .expect("request lock")
        .clone()
        .expect("provider b request");
    assert_eq!(request.model, "model");
    assert_eq!(request.max_tokens, 64);
    assert_eq!(request.options.thinking_budget, None);
    assert_eq!(request.options.reasoning_effort, None);
    assert_eq!(
        request.options.cache_affinity,
        mimir_provider::CacheAffinity::default()
    );
    assert!(!request.options.prompt_cache_breakpoint);
}

async fn assert_post_interception_target_rejected(target: &'static str) {
    let catalog = ModelProviderCatalog::new();
    let provider = Arc::new(RecordingFactory {
        descriptor: descriptor(ProviderCacheHintPolicy::disabled(), 1_024),
        starts: AtomicUsize::new(0),
        request: Mutex::new(None),
    });
    let _registration = catalog
        .register("test", "only", provider.clone())
        .await
        .expect("provider registration");

    let interception = AgentInterception::default();
    let _rewrite = interception.intercept_model_request(
        InterceptionOwner::native("invalid-target"),
        InterceptionPlacement::Normal,
        move |mut request| async move {
            request.model = target.to_string();
            Ok(ModelRequestOutcome::Continue(request))
        },
    );
    let agent = Agent::builder()
        .model_catalog(catalog)
        .model("only/model")
        .agent_interception(interception)
        .build()
        .expect("catalog-backed agent");

    let error = agent
        .run(RunInput::new("do not fall back"))
        .await
        .expect_err("invalid effective model must fail");

    assert!(error.to_string().contains(target));
    assert_eq!(provider.starts.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn post_interception_bare_target_fails_without_provider_fallback() {
    assert_post_interception_target_rejected("model").await;
}

#[tokio::test]
async fn post_interception_unknown_qualified_target_fails_without_provider_fallback() {
    assert_post_interception_target_rejected("missing/model").await;
}
