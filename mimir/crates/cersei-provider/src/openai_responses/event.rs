use super::slots::{
    OpenAiResponsesStreamState, ResponsesOutputSlot, ResponsesSlotKind, append_thinking_delta,
    event_slot_keys, final_text_delta, final_thinking_delta, finish_summary_part,
    finish_summary_text, mark_summary_part_finished,
};
use crate::tool_names::ProviderToolNameMapper;
use cersei_types::*;
use tokio::sync::mpsc;

#[derive(Clone, Copy)]
enum WireEventName {
    Created,
    Text(TextEvent),
    Thinking(ThinkingEvent),
    OutputItem,
    ToolArguments(ToolArgumentsEvent),
    Terminal(TerminalEvent),
    Error,
    Ignored,
    Unknown,
}

#[derive(Clone, Copy)]
enum TextEvent {
    Delta,
    Done,
}

#[derive(Clone, Copy)]
enum ThinkingEvent {
    HiddenDelta,
    SummaryDelta,
    HiddenDone,
    SummaryDone,
    SummaryPartAdded,
    SummaryPartDone,
}

#[derive(Clone, Copy)]
enum ToolArgumentsEvent {
    Delta,
    Done,
}

#[derive(Clone, Copy)]
enum TerminalEvent {
    Completed,
    Incomplete,
}

/// Exhaustive mapping from Responses wire event names to cohesive parser families.
fn wire_event_name(name: Option<&str>) -> WireEventName {
    match name {
        Some("response.created") => WireEventName::Created,
        Some("response.output_text.delta" | "response.refusal.delta") => {
            WireEventName::Text(TextEvent::Delta)
        }
        Some("response.output_text.done" | "response.refusal.done") => {
            WireEventName::Text(TextEvent::Done)
        }
        Some("response.reasoning_text.delta") => {
            WireEventName::Thinking(ThinkingEvent::HiddenDelta)
        }
        Some("response.reasoning_summary_text.delta") => {
            WireEventName::Thinking(ThinkingEvent::SummaryDelta)
        }
        Some("response.reasoning_text.done") => WireEventName::Thinking(ThinkingEvent::HiddenDone),
        Some("response.reasoning_summary_text.done") => {
            WireEventName::Thinking(ThinkingEvent::SummaryDone)
        }
        Some("response.reasoning_summary_part.added") => {
            WireEventName::Thinking(ThinkingEvent::SummaryPartAdded)
        }
        Some("response.reasoning_summary_part.done") => {
            WireEventName::Thinking(ThinkingEvent::SummaryPartDone)
        }
        Some("response.output_item.added" | "response.output_item.done") => {
            WireEventName::OutputItem
        }
        Some("response.function_call_arguments.delta") => {
            WireEventName::ToolArguments(ToolArgumentsEvent::Delta)
        }
        Some("response.function_call_arguments.done") => {
            WireEventName::ToolArguments(ToolArgumentsEvent::Done)
        }
        Some("response.completed" | "response.done") => {
            WireEventName::Terminal(TerminalEvent::Completed)
        }
        Some("response.incomplete") => WireEventName::Terminal(TerminalEvent::Incomplete),
        Some("response.failed" | "error") => WireEventName::Error,
        Some(
            "response.queued"
            | "response.in_progress"
            | "response.content_part.added"
            | "response.content_part.done",
        ) => WireEventName::Ignored,
        Some(_) | None => WireEventName::Unknown,
    }
}

pub(super) async fn handle_event(
    tx: &mpsc::Sender<StreamEvent>,
    json: &serde_json::Value,
    state: &mut OpenAiResponsesStreamState,
) -> bool {
    match wire_event_name(json["type"].as_str()) {
        WireEventName::Created => {
            let response = &json["response"];
            state.response_id = response["id"].as_str().map(str::to_string);
            let _ = tx
                .send(StreamEvent::MessageStart {
                    id: response["id"].as_str().unwrap_or_default().to_string(),
                    model: response["model"].as_str().unwrap_or_default().to_string(),
                })
                .await;
            false
        }
        WireEventName::Text(event) => {
            handle_text_event(tx, state, json, event).await;
            false
        }
        WireEventName::Thinking(event) => {
            handle_thinking_event(tx, state, json, event).await;
            false
        }
        WireEventName::OutputItem => {
            handle_output_item(tx, state, json).await;
            false
        }
        WireEventName::ToolArguments(event) => {
            handle_tool_arguments(state, json, event);
            false
        }
        WireEventName::Terminal(event) => handle_terminal_event(tx, state, json, event).await,
        WireEventName::Error => handle_error_event(tx, json).await,
        WireEventName::Ignored | WireEventName::Unknown => false,
    }
}

async fn handle_text_event(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    event: TextEvent,
) {
    match event {
        TextEvent::Delta => {
            if let Some(delta) = non_empty_str(&json["delta"]) {
                send_text_delta(tx, state, json, delta).await;
            }
        }
        TextEvent::Done => {
            if let Some(text) = final_text_from_event(json) {
                send_text_done(tx, state, json, text).await;
            }
        }
    }
}

async fn handle_thinking_event(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    event: ThinkingEvent,
) {
    match event {
        ThinkingEvent::HiddenDelta => {
            handle_thinking_delta_event(tx, state, json, ThinkingKind::Hidden).await;
        }
        ThinkingEvent::SummaryDelta => {
            handle_thinking_delta_event(tx, state, json, ThinkingKind::Summary).await;
        }
        ThinkingEvent::HiddenDone => {
            if let Some(text) = final_text_from_event(json) {
                send_thinking_done(tx, state, json, text, ThinkingKind::Hidden).await;
            }
        }
        ThinkingEvent::SummaryDone => {
            if let Some(text) = final_text_from_event(json) {
                send_summary_text_done(tx, state, json, text).await;
            }
        }
        ThinkingEvent::SummaryPartAdded => {
            let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
            let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
            start_slot(tx, state, &key).await;
        }
        ThinkingEvent::SummaryPartDone => send_summary_part_done(tx, state, json).await,
    }
}

async fn handle_thinking_delta_event(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    kind: ThinkingKind,
) {
    if let Some(delta) = non_empty_str(&json["delta"]) {
        send_thinking_delta(tx, state, json, delta, kind).await;
    }
}

fn handle_tool_arguments(
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    event: ToolArgumentsEvent,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::ToolCall, json);
    let key = state.ensure_slot(ResponsesSlotKind::ToolCall, &keys);
    if state.slots.get(&key).is_some_and(|slot| slot.stopped) {
        return;
    }
    let value = match event {
        ToolArgumentsEvent::Delta => json["delta"].as_str(),
        ToolArgumentsEvent::Done => json["arguments"].as_str(),
    };
    if let Some(value) = value {
        match event {
            ToolArgumentsEvent::Delta => state.slot_mut(&key).args.push_str(value),
            ToolArgumentsEvent::Done => state.slot_mut(&key).args = value.to_string(),
        }
    }
}

async fn handle_terminal_event(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    event: TerminalEvent,
) -> bool {
    let response = &json["response"];

    if !response.is_object() {
        return false;
    }
    if let Some(id) = response["id"].as_str() {
        state.response_id = Some(id.to_string());
    }
    send_usage(tx, response).await;
    let stop = match event {
        TerminalEvent::Completed if has_tool_call(state) => StopReason::ToolUse,
        TerminalEvent::Completed => StopReason::EndTurn,
        TerminalEvent::Incomplete
            if response["incomplete_details"]["reason"].as_str() == Some("max_output_tokens") =>
        {
            StopReason::MaxTokens
        }
        TerminalEvent::Incomplete => StopReason::EndTurn,
    };
    finish_stream(tx, state, stop).await;
    true
}

fn has_tool_call(state: &OpenAiResponsesStreamState) -> bool {
    state
        .slots
        .values()
        .any(|slot| slot.kind == ResponsesSlotKind::ToolCall && !slot.name.is_empty())
}

async fn handle_error_event(tx: &mpsc::Sender<StreamEvent>, json: &serde_json::Value) -> bool {
    let message = json["response"]["error"]["message"]
        .as_str()
        .or_else(|| json["error"]["message"].as_str())
        .or_else(|| json["message"].as_str())
        .unwrap_or("OpenAI Responses stream failed")
        .to_string();
    crate::provider_http::send_stream_error(
        tx,
        crate::provider_http::stream_failure(message, false),
    )
    .await;
    true
}

async fn send_text_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    text: &str,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Text, json);
    let key = state.ensure_slot(ResponsesSlotKind::Text, &keys);
    if state.slots.get(&key).is_some_and(|slot| slot.stopped) {
        return;
    }
    start_slot(tx, state, &key).await;
    let index = {
        let slot = state.slot_mut(&key);
        slot.text.push_str(text);
        slot.block_index
    };
    let _ = tx
        .send(StreamEvent::TextDelta {
            index,
            text: text.to_string(),
        })
        .await;
}

async fn send_text_done(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    text: &str,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Text, json);
    let key = state.ensure_slot(ResponsesSlotKind::Text, &keys);
    start_slot(tx, state, &key).await;
    send_final_text_delta(tx, state, &key, text).await;
}

async fn send_thinking_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    thinking: &str,
    kind: ThinkingKind,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
    let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
    if state.slots.get(&key).is_some_and(|slot| slot.stopped) {
        return;
    }
    start_slot(tx, state, &key).await;
    let Some(delta) = append_thinking_delta(state.slot_mut(&key), thinking, kind) else {
        return;
    };
    let index = state.slot_mut(&key).block_index;
    let _ = tx
        .send(StreamEvent::ThinkingDelta {
            index,
            thinking: delta,
            kind,
        })
        .await;
}

async fn send_thinking_done(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    thinking: &str,
    kind: ThinkingKind,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
    let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
    start_slot(tx, state, &key).await;
    send_final_thinking_delta(tx, state, &key, thinking, kind).await;
}

async fn send_summary_text_done(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    text: &str,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
    let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
    start_slot(tx, state, &key).await;
    send_summary_delta(tx, state, &key, finish_summary_text, text).await;
}

async fn send_summary_part_done(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
    let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
    start_slot(tx, state, &key).await;
    if let Some(text) = non_empty_str(&json["part"]["text"]) {
        send_summary_delta(tx, state, &key, finish_summary_part, text).await;
    } else {
        mark_summary_part_finished(state.slot_mut(&key));
    }
}
async fn send_summary_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    key: &str,
    finish: fn(&mut ResponsesOutputSlot, &str) -> Option<String>,
    text: &str,
) {
    let Some(delta) = finish(state.slot_mut(key), text) else {
        return;
    };
    let index = state.slot_mut(key).block_index;
    let _ = tx
        .send(StreamEvent::ThinkingDelta {
            index,
            thinking: delta,
            kind: ThinkingKind::Summary,
        })
        .await;
}

async fn handle_output_item(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
) {
    let item = &json["item"];
    if json["type"].as_str() == Some("response.output_item.done")
        && item["type"].as_str() != Some("function_call_output")
    {
        record_completed_item(state, item);
    }
    match item["type"].as_str() {
        Some("message") => handle_message_item(tx, state, json, item).await,
        Some("reasoning") => handle_reasoning_item(tx, state, json, item).await,
        Some("function_call") => handle_tool_call_item(tx, state, json, item).await,
        _ => {}
    }
}

fn record_completed_item(state: &mut OpenAiResponsesStreamState, item: &serde_json::Value) {
    let Some(item_id) = non_empty_str(&item["id"]) else {
        state.completed_items.push(item.clone());
        return;
    };
    if let Some(existing) = state
        .completed_items
        .iter_mut()
        .find(|existing| existing["id"].as_str() == Some(item_id))
    {
        *existing = item.clone();
    } else {
        state.completed_items.push(item.clone());
    }
}

async fn handle_message_item(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    item: &serde_json::Value,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Text, json);
    let key = state.ensure_slot(ResponsesSlotKind::Text, &keys);

    merge_item_metadata(state.slot_mut(&key), item);
    start_slot(tx, state, &key).await;
    if json["type"].as_str() == Some("response.output_item.done") {
        let final_text = message_item_text(item);
        send_final_text_delta(tx, state, &key, &final_text).await;
        finish_slot(tx, state, &key).await;
    }
}

async fn handle_reasoning_item(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    item: &serde_json::Value,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
    let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);

    if json["type"].as_str() == Some("response.output_item.done")
        && state.slots.get(&key).is_some_and(|slot| slot.stopped)
    {
        return;
    }
    merge_item_metadata(state.slot_mut(&key), item);
    start_slot(tx, state, &key).await;
    if json["type"].as_str() == Some("response.output_item.done") {
        let (final_text, kind) = reasoning_item_text(item);
        send_final_thinking_delta(tx, state, &key, &final_text, kind).await;
        let index = state.slot_mut(&key).block_index;
        let _ = tx
            .send(StreamEvent::ThinkingSignatureDelta {
                index,
                signature: item.to_string(),
            })
            .await;
        finish_slot(tx, state, &key).await;
    }
}

async fn handle_tool_call_item(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    item: &serde_json::Value,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::ToolCall, json);
    let key = state.ensure_slot(ResponsesSlotKind::ToolCall, &keys);
    {
        let call = state.slot_mut(&key);
        merge_tool_call_item(call, item);
    }
    if json["type"].as_str() == Some("response.output_item.done") {
        finish_slot(tx, state, &key).await;
    } else if state.slot_mut(&key).name.is_empty() {
        // Wait until the final item carries the function name.
    } else {
        start_slot(tx, state, &key).await;
    }
}

fn merge_item_metadata(slot: &mut ResponsesOutputSlot, item: &serde_json::Value) {
    if let Some(item_id) = non_empty_str(&item["id"]) {
        slot.item_id = item_id.to_string();
    }
    slot.phase = match item["phase"].as_str() {
        Some("commentary") => Some(OpenAiResponsesPhase::Commentary),
        Some("final_answer") => Some(OpenAiResponsesPhase::FinalAnswer),
        _ => slot.phase,
    };
}

fn merge_tool_call_item(call: &mut ResponsesOutputSlot, item: &serde_json::Value) {
    merge_item_metadata(call, item);
    if let Some(id) = non_empty_str(&item["call_id"]).or_else(|| non_empty_str(&item["id"])) {
        call.id = id.to_string();
    }
    if let Some(name) = non_empty_str(&item["name"]) {
        call.name = ProviderToolNameMapper::to_original_name(name);
    }
    if let Some(args) = item["arguments"].as_str().filter(|args| !args.is_empty()) {
        call.args = args.to_string();
    }
}

async fn start_slot(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    key: &str,
) {
    let Some(slot) = state.slots.get_mut(key) else {
        return;
    };
    if slot.started {
        return;
    }
    let provider_data = responses_provider_metadata(&slot.item_id, slot.phase);
    let (block_type, id, name) = match slot.kind {
        ResponsesSlotKind::Text => ("text", None, None),
        ResponsesSlotKind::Thinking => ("thinking", None, None),
        ResponsesSlotKind::ToolCall => ("tool_use", Some(slot.id.clone()), Some(slot.name.clone())),
    };
    slot.started = true;
    let _ = tx
        .send(StreamEvent::ContentBlockStart {
            index: slot.block_index,
            block_type: block_type.into(),
            id,
            name,
            provider_data,
        })
        .await;
}

async fn finish_slot(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    key: &str,
) {
    if state
        .slots
        .get(key)
        .is_some_and(|slot| slot.kind == ResponsesSlotKind::ToolCall && slot.name.is_empty())
    {
        return;
    }
    start_slot(tx, state, key).await;
    let Some(slot) = state.slots.get_mut(key) else {
        return;
    };
    if slot.stopped {
        return;
    }
    if slot.kind == ResponsesSlotKind::ToolCall && !slot.args.is_empty() {
        let _ = tx
            .send(StreamEvent::InputJsonDelta {
                index: slot.block_index,
                partial_json: slot.args.clone(),
            })
            .await;
    }
    slot.stopped = true;
    let _ = tx
        .send(StreamEvent::ContentBlockStop {
            index: slot.block_index,
        })
        .await;
}

async fn send_final_text_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    key: &str,
    final_text: &str,
) {
    if let Some(delta) = final_text_delta(state.slot_mut(key), final_text) {
        let index = state.slot_mut(key).block_index;
        let _ = tx.send(StreamEvent::TextDelta { index, text: delta }).await;
    }
}

async fn send_final_thinking_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    key: &str,
    final_text: &str,
    kind: ThinkingKind,
) {
    if let Some(delta) = final_thinking_delta(state.slot_mut(key), final_text, kind) {
        let index = state.slot_mut(key).block_index;
        let _ = tx
            .send(StreamEvent::ThinkingDelta {
                index,
                thinking: delta,
                kind,
            })
            .await;
    }
}

fn final_text_from_event(json: &serde_json::Value) -> Option<&str> {
    non_empty_str(&json["text"]).or_else(|| non_empty_str(&json["refusal"]))
}

fn message_item_text(item: &serde_json::Value) -> String {
    item["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|content| {
            content["text"]
                .as_str()
                .or_else(|| content["refusal"].as_str())
        })
        .collect()
}

fn reasoning_item_text(item: &serde_json::Value) -> (String, ThinkingKind) {
    let summary = text_array_field(item, "summary");
    if summary.is_empty() {
        (text_array_field(item, "content"), ThinkingKind::Hidden)
    } else {
        (summary, ThinkingKind::Summary)
    }
}

fn text_array_field(item: &serde_json::Value, field: &str) -> String {
    item[field]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| entry["text"].as_str())
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn responses_provider_metadata(
    item_id: &str,
    phase: Option<OpenAiResponsesPhase>,
) -> serde_json::Value {
    if item_id.is_empty() {
        return serde_json::Value::Null;
    }
    serde_json::to_value(ProviderMetadata::openai_responses(item_id, phase))
        .expect("provider metadata serialization should be infallible")
}

async fn send_usage(tx: &mpsc::Sender<StreamEvent>, response: &serde_json::Value) {
    let usage = &response["usage"];
    if !usage.is_object() {
        return;
    }
    let prompt_tokens = usage["input_tokens"].as_u64().unwrap_or(0);
    let cache_read_tokens = response_cache_read_tokens(usage);
    let cache_write_tokens = response_cache_write_tokens(usage);
    let output_with_reasoning = usage["output_tokens"].as_u64().unwrap_or(0);
    let total_tokens = usage["total_tokens"]
        .as_u64()
        .unwrap_or(prompt_tokens + output_with_reasoning);
    let reasoning_tokens = usage["output_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .unwrap_or(0);
    let output_tokens = output_with_reasoning.saturating_sub(reasoning_tokens);
    let provider_usage = responses_provider_usage(usage, cache_read_tokens, cache_write_tokens);
    let _ = tx
        .send(StreamEvent::MessageDelta {
            stop_reason: None,
            usage: Some(Usage {
                input_tokens: prompt_tokens,
                output_tokens,
                reasoning_tokens,
                cache_read_tokens,
                cache_write_tokens,
                total_tokens,
                provider_usage,
            }),
        })
        .await;
}

pub(super) fn responses_provider_usage(
    usage: &serde_json::Value,
    cache_read_tokens: u64,
    cache_write_tokens: u64,
) -> serde_json::Value {
    let mut provider_usage = serde_json::Map::new();
    if let Some(prompt_tokens) = positive_usage_token(usage.get("input_tokens")) {
        provider_usage.insert("cache_prompt_tokens".to_string(), prompt_tokens.into());
    }
    if cache_read_tokens > 0 {
        provider_usage.insert("cache_read_tokens".to_string(), cache_read_tokens.into());
    }
    if cache_write_tokens > 0 {
        provider_usage.insert("cache_write_tokens".to_string(), cache_write_tokens.into());
    }
    provider_usage.insert("openai".to_string(), usage.clone());
    serde_json::Value::Object(provider_usage)
}

pub(super) fn response_cache_read_tokens(usage: &serde_json::Value) -> u64 {
    positive_usage_token(
        usage
            .get("input_tokens_details")
            .and_then(|details| details.get("cached_tokens")),
    )
    .unwrap_or(0)
}

pub(super) fn response_cache_write_tokens(usage: &serde_json::Value) -> u64 {
    positive_usage_token(
        usage
            .get("input_tokens_details")
            .and_then(|details| details.get("cache_write_tokens")),
    )
    .unwrap_or(0)
}

fn positive_usage_token(value: Option<&serde_json::Value>) -> Option<u64> {
    value
        .and_then(serde_json::Value::as_u64)
        .filter(|tokens| *tokens > 0)
}

async fn finish_stream(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    stop_reason: StopReason,
) {
    let keys = state.ordered_slot_keys();
    for key in keys {
        finish_slot(tx, state, &key).await;
    }

    let _ = tx
        .send(StreamEvent::MessageDelta {
            stop_reason: Some(stop_reason),
            usage: None,
        })
        .await;
    let _ = tx.send(StreamEvent::MessageStop).await;
}

fn non_empty_str(value: &serde_json::Value) -> Option<&str> {
    value.as_str().filter(|text| !text.is_empty())
}
