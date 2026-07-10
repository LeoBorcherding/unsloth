use async_trait::async_trait;
use cersei_memory::{InMemorySessionStore, SessionStore};
use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei_types::{CerseiError, Message};

use crate::{Agent, SessionMode};

struct NoopProvider;

#[async_trait]
impl Provider for NoopProvider {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn context_window(&self, _: &str) -> u64 {
        4096
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
        Err(CerseiError::Provider("noop provider should not run".into()))
    }
}

#[test]
fn builder_constructs_agent_through_single_sync_path() {
    let agent = Agent::builder()
        .provider(NoopProvider)
        .build()
        .expect("agent should build synchronously");

    assert_eq!(agent.mode(), SessionMode::Build);
}

#[test]
fn session_mode_facade_is_session_scoped() {
    let runtime = cersei_tools::ToolRuntimeState::new();
    let first = Agent::builder()
        .provider(NoopProvider)
        .session_id("first")
        .inherited_tool_runtime(runtime.clone())
        .build()
        .expect("first agent should build");
    let second = Agent::builder()
        .provider(NoopProvider)
        .session_id("second")
        .inherited_tool_runtime(runtime)
        .build()
        .expect("second agent should build");

    assert_eq!(first.mode(), SessionMode::Build);
    assert_eq!(first.toggle_plan_mode(), SessionMode::Plan);
    assert_eq!(first.mode(), SessionMode::Plan);
    assert_eq!(second.mode(), SessionMode::Build);

    first.set_mode(SessionMode::Build);
    assert_eq!(first.mode(), SessionMode::Build);
}

#[tokio::test]
async fn append_message_preserves_loaded_history_shape() {
    let memory = InMemorySessionStore::new();
    memory
        .checkpoint(
            "session-a",
            &[Message::assistant("first"), Message::assistant("second")],
            &[],
        )
        .await
        .expect("initial history should checkpoint");

    let agent = Agent::builder()
        .provider(NoopProvider)
        .memory(memory.clone())
        .session_id("session-a")
        .build()
        .expect("agent should build");

    agent
        .append_message(Message::user("next"))
        .await
        .expect("append should not rewrite loaded history");

    let messages = memory
        .load("session-a")
        .await
        .expect("history should load after append");
    let texts = messages
        .iter()
        .map(Message::display_text)
        .collect::<Vec<_>>();

    assert_eq!(texts, ["first", "second", "next"]);
}
