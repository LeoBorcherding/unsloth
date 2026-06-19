use tokio::sync::mpsc;

use crate::{
    Agent,
    conversation::normalize_consecutive_assistant_messages,
    events::{LifecycleEvent, SessionEvent},
};
use cersei_types::Result;

pub(super) async fn load_session_history(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
) -> Result<()> {
    if !agent.conversation.messages.lock().is_empty() {
        return Ok(());
    }

    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };

    let mut history = memory.load(session_id).await?;
    if history.is_empty() {
        return Ok(());
    }

    normalize_consecutive_assistant_messages(&mut history);
    let count = history.len();
    agent.restore_status_state(&history);
    *agent.conversation.cumulative_usage.lock() =
        crate::conversation::persisted_usage_from_messages(&history);
    agent.conversation.messages.lock().extend(history);
    let event = SessionEvent::Lifecycle(LifecycleEvent::Loaded {
        session_id: session_id.clone(),
        message_count: count,
    });
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
    Ok(())
}

pub(super) async fn persist_session_history(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };

    let messages = {
        let mut messages = agent.conversation.messages.lock();
        normalize_consecutive_assistant_messages(&mut messages);
        messages.clone()
    };
    memory.store(session_id, &messages).await?;
    let event = SessionEvent::Lifecycle(LifecycleEvent::Saved {
        session_id: session_id.clone(),
    });
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
    Ok(())
}
