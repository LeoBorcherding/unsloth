//! Bounded read-only pages of the visible conversation, not compacted model context.
use std::io::{self, Write};

use mimir_memory::{SessionDisplayItem, SessionProjectionSnapshot};

use super::{super::SessionController, SessionError, api};

#[cfg(test)]
#[path = "messages_tests.rs"]
mod tests;

pub(super) async fn read(
    controller: &SessionController,
    selection: api::MessageSelection,
) -> Result<api::MessagePage, SessionError> {
    if !(1..=4096).contains(&selection.max_messages)
        || !(1..=4 * 1024 * 1024).contains(&selection.max_bytes)
    {
        return Err(SessionError::Invalid(
            "message selection requires 1..4096 messages and 1..4 MiB".into(),
        ));
    }
    ensure_active(controller)?;
    // Capture messages and revision together under the store's lock. Unlike
    // controller.projection(), this never flushes pending cancellations.
    let projection = controller
        .memory
        .resume_session(&controller.session_id)
        .await
        .map_err(|error| {
            SessionError::Failed(format!("failed to read visible messages: {error}"))
        })?;
    let page = select(&controller.session_id, &projection, selection)?;
    ensure_active(controller)?;
    Ok(page)
}

fn ensure_active(controller: &SessionController) -> Result<(), SessionError> {
    controller
        .lifecycle
        .lock()
        .expect("session lifecycle mutex poisoned")
        .ensure_active()
        .map_err(|_| SessionError::Closed)
}

fn select(
    session_id: &str,
    projection: &SessionProjectionSnapshot,
    selection: api::MessageSelection,
) -> Result<api::MessagePage, SessionError> {
    let visible = || {
        projection.display_items.iter().filter_map(|entry| {
            if let SessionDisplayItem::Message(message) = &entry.item {
                Some(message)
            } else {
                None
            }
        })
    };
    let total = u64::try_from(visible().count())
        .map_err(|_| SessionError::Failed("message count exceeds u64".into()))?;
    let start = selection
        .start
        .unwrap_or_else(|| total.saturating_sub(u64::from(selection.max_messages)));
    if start > total {
        return Err(SessionError::Invalid(format!(
            "message start {start} exceeds total {total}"
        )));
    }
    let mut messages = Vec::new();
    let mut bytes = 0;
    for message in visible()
        .skip(
            usize::try_from(start)
                .map_err(|_| SessionError::Invalid("start exceeds usize".into()))?,
        )
        .take(selection.max_messages as usize)
    {
        // Conversion and JSON sizing happen only within the requested window,
        // never for the rest of the conversation. No JSON Value or byte buffer.
        let message = crate::agent::guest_interception_codec::message_to_wit(message)
            .map_err(SessionError::Failed)?;
        let mut size = JsonSize::default();
        serde_json::to_writer(&mut size, &message)
            .map_err(|error| SessionError::Failed(format!("failed to size message: {error}")))?;
        if size.0 > u64::from(selection.max_bytes) - bytes {
            if messages.is_empty() {
                return Err(SessionError::Invalid(format!(
                    "message at index {start} requires {} bytes, exceeding max-bytes {}",
                    size.0, selection.max_bytes
                )));
            }
            break;
        }
        bytes += size.0;
        messages.push(message);
    }
    let revision = projection.revision();
    Ok(api::MessagePage {
        session_id: session_id.to_string(),
        revision: api::ContextRevision {
            generation: revision.generation,
            leaf: revision.active_leaf.entry_id().map(str::to_string),
        },
        start,
        end: start + u64::try_from(messages.len()).expect("bounded page length fits u64"),
        total_messages: total,
        messages,
        bytes,
    })
}

#[derive(Default)]
struct JsonSize(u64);

impl Write for JsonSize {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        self.0 += u64::try_from(buffer.len()).map_err(io::Error::other)?;
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
