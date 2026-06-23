use tokio::sync::mpsc;

use crate::{
    Agent,
    events::{LifecycleEvent, SessionEvent},
};
use cersei_types::Result;

pub(super) async fn load_session_history(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
) -> Result<()> {
    let Some((session_id, count)) = load_persisted_session_history(agent).await? else {
        return Ok(());
    };
    let event = SessionEvent::Lifecycle(LifecycleEvent::Loaded {
        session_id,
        message_count: count,
    });
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
    Ok(())
}

pub(super) async fn load_session_history_silent(agent: &Agent) -> Result<()> {
    load_persisted_session_history(agent).await?;
    Ok(())
}

async fn load_persisted_session_history(agent: &Agent) -> Result<Option<(String, usize)>> {
    if !agent.conversation.messages.lock().is_empty() {
        return Ok(None);
    }

    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(None);
    };

    let history = memory.load(session_id).await?;
    if history.is_empty() {
        return Ok(None);
    }

    let count = history.len();
    agent.restore_status_state(&history);
    *agent.conversation.cumulative_usage.lock() =
        crate::conversation::persisted_usage_from_messages(&history);
    agent.conversation.messages.lock().extend(history);
    Ok(Some((session_id.clone(), count)))
}

pub(super) async fn persist_session_history(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
) -> Result<()> {
    checkpoint_session_history(agent).await?;
    let Some(session_id) = &agent.conversation.session_id else {
        return Ok(());
    };

    let event = SessionEvent::Lifecycle(LifecycleEvent::Saved {
        session_id: session_id.clone(),
    });
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
    Ok(())
}

pub(super) async fn checkpoint_session_history(agent: &Agent) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };

    let messages = agent.conversation.messages.lock().clone();
    memory.store(session_id, &messages).await?;
    Ok(())
}
