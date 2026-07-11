//! Per-tool background summary slots.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use cersei_memory::SessionProjectionSnapshot;
use cersei_provider::CompletionRequest;
#[cfg(test)]
use cersei_provider::Provider;

use cersei_types::Message;
use parking_lot::Mutex;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use crate::{
    ToolOutputProjection, history_compression::policy::select_normal_checkpoint,
    summary_runtime::SummaryRuntime,
};

const SUMMARY_TIMEOUT: Duration = Duration::from_secs(20);
const SUMMARY_MAX_TOKENS: u32 = 512;
const SUMMARY_MAX_CHARS: usize = 2_000;

// The centralized normal-checkpoint policy selects fewer candidates than this live-work buffer.
const MAX_SUMMARY_SLOTS: usize = 64;

pub(crate) struct ToolSummarySlots {
    inner: Arc<ToolSummarySlotsInner>,
    timeout: Duration,
}

impl Default for ToolSummarySlots {
    fn default() -> Self {
        Self {
            inner: Arc::new(ToolSummarySlotsInner::default()),
            timeout: SUMMARY_TIMEOUT,
        }
    }
}

struct ToolSummarySlotsInner {
    slots: Mutex<HashMap<String, SummarySlot>>,

    order: Mutex<VecDeque<String>>,
    next_generation: AtomicU64,

    changes: watch::Sender<u64>,
}

impl Default for ToolSummarySlotsInner {
    fn default() -> Self {
        let (changes, _) = watch::channel(0);
        Self {
            slots: Mutex::new(HashMap::new()),

            order: Mutex::new(VecDeque::new()),
            next_generation: AtomicU64::new(1),

            changes,
        }
    }
}

enum SummarySlot {
    Pending {
        cancel: CancellationToken,
        generation: u64,
    },
    Ready(String),
    Failed,
    Unavailable,
}

enum SummaryAttempt {
    Ready(String),
    Failed,
    Unavailable,
}

impl ToolSummarySlots {
    pub(crate) fn schedule(
        &self,
        tool_call_id: String,
        tool_name: String,
        projection: &ToolOutputProjection,
        summary: Arc<SummaryRuntime>,
    ) {
        let Some(candidate) = projection.summary_candidate() else {
            return;
        };
        let cancel = CancellationToken::new();

        let generation = self.inner.next_generation.fetch_add(1, Ordering::Relaxed);
        {
            let mut slots = self.inner.slots.lock();
            if slots.contains_key(&tool_call_id) {
                return;
            }
            let mut order = self.inner.order.lock();
            while slots.len() >= MAX_SUMMARY_SLOTS {
                let Some(obsolete_id) = order.pop_front() else {
                    break;
                };
                if let Some(SummarySlot::Pending { cancel, .. }) = slots.remove(&obsolete_id) {
                    cancel.cancel();
                }
            }
            slots.insert(
                tool_call_id.clone(),
                SummarySlot::Pending {
                    cancel: cancel.clone(),

                    generation,
                },
            );
            order.push_back(tool_call_id.clone());
        }

        let inner = Arc::clone(&self.inner);
        let timeout = self.timeout;
        let candidate = candidate.to_string();
        let failure_lines = projection.retention.failure.critical_lines.clone();
        let is_error = projection.retention.failure.is_error;
        tokio::spawn(async move {
            let task = tokio::spawn(summarize(
                summary,
                tool_name,
                candidate,
                is_error,
                failure_lines,
                timeout,
                cancel,
            ));
            let attempt = task.await.unwrap_or(SummaryAttempt::Failed);
            let mut slots = inner.slots.lock();
            if matches!(
                slots.get(&tool_call_id),
                Some(SummarySlot::Pending {
                    generation: active_generation,
                    ..
                }) if *active_generation == generation
            ) {
                slots.insert(tool_call_id, SummarySlot::from(attempt));
                drop(slots);
                inner.changes.send_modify(|version| {
                    *version = version.wrapping_add(1);
                });
            }
        });
    }

    pub(crate) async fn collect_for_preparation(
        &self,
        snapshot: &SessionProjectionSnapshot,
        summary: Arc<SummaryRuntime>,
        cancel: &CancellationToken,
    ) -> Option<HashMap<String, String>> {
        let selection = select_normal_checkpoint(snapshot);
        let relevant_ids = selection
            .summary_candidates()
            .iter()
            .map(|candidate| candidate.tool_call_id.clone())
            .collect::<HashSet<_>>();
        self.retain_selected(&relevant_ids);
        for candidate in selection.summary_candidates() {
            self.schedule(
                candidate.tool_call_id.clone(),
                candidate.tool_name.clone(),
                &candidate.projection,
                Arc::clone(&summary),
            );
        }

        let mut changes = self.inner.changes.subscribe();
        loop {
            let (ready, pending) = self.ready_and_pending(&relevant_ids);
            if !pending {
                return Some(ready);
            }
            tokio::select! {
                result = changes.changed() => {
                    if result.is_err() {
                        return Some(ready);
                    }
                }
                () = cancel.cancelled() => return None,
            }
        }
    }

    pub(crate) fn collect_ready(
        &self,
        snapshot: &SessionProjectionSnapshot,
    ) -> HashMap<String, String> {
        let selection = select_normal_checkpoint(snapshot);
        let relevant_ids = selection
            .summary_candidates()
            .iter()
            .map(|candidate| candidate.tool_call_id.clone())
            .collect::<HashSet<_>>();
        self.ready_and_pending(&relevant_ids).0
    }

    fn ready_and_pending(&self, relevant_ids: &HashSet<String>) -> (HashMap<String, String>, bool) {
        let slots = self.inner.slots.lock();
        let ready = relevant_ids
            .iter()
            .filter_map(|id| match slots.get(id) {
                Some(SummarySlot::Ready(summary)) => Some((id.clone(), summary.clone())),
                Some(SummarySlot::Pending { .. })
                | Some(SummarySlot::Failed | SummarySlot::Unavailable)
                | None => None,
            })
            .collect();
        let pending = relevant_ids
            .iter()
            .any(|id| matches!(slots.get(id), Some(SummarySlot::Pending { .. })));
        (ready, pending)
    }

    fn retain_selected(&self, selected_ids: &HashSet<String>) {
        let mut slots = self.inner.slots.lock();
        let mut order = self.inner.order.lock();
        slots.retain(|id, slot| {
            let retain = selected_ids.contains(id);
            if !retain && let SummarySlot::Pending { cancel, .. } = slot {
                cancel.cancel();
            }
            retain
        });
        order.retain(|id| selected_ids.contains(id));
    }

    pub(crate) fn finalize_checkpoint(&self, compacted_ids: &[String]) {
        let compacted_ids = compacted_ids.iter().collect::<HashSet<_>>();
        let mut slots = self.inner.slots.lock();
        let mut order = self.inner.order.lock();
        for id in &compacted_ids {
            if let Some(SummarySlot::Pending { cancel, .. }) = slots.remove(*id) {
                cancel.cancel();
            }
        }
        order.retain(|id| !compacted_ids.contains(id));
    }

    pub(crate) fn cancel_all(&self) {
        for (_, slot) in self.inner.slots.lock().drain() {
            if let SummarySlot::Pending { cancel, .. } = slot {
                cancel.cancel();
            }
        }
        self.inner.order.lock().clear();
    }
}

impl From<SummaryAttempt> for SummarySlot {
    fn from(attempt: SummaryAttempt) -> Self {
        match attempt {
            SummaryAttempt::Ready(summary) => Self::Ready(summary),
            SummaryAttempt::Failed => Self::Failed,
            SummaryAttempt::Unavailable => Self::Unavailable,
        }
    }
}

async fn summarize(
    summary: Arc<SummaryRuntime>,
    tool_name: String,
    output: String,
    is_error: bool,
    failure_lines: Vec<String>,
    timeout: Duration,
    cancel: CancellationToken,
) -> SummaryAttempt {
    let failure_context = if failure_lines.is_empty() {
        String::new()
    } else {
        format!(
            "\nTyped failure lines that must remain exact:\n{}",
            failure_lines.join("\n")
        )
    };
    let output = output.trim();
    // Mimir keeps short tool outputs verbatim instead of asking an LLM to paraphrase them.
    if output.chars().count() <= 100 && output.lines().count() <= 3 {
        return SummaryAttempt::Ready(output.to_string());
    }
    let request = CompletionRequest {
        model: String::new(),
        messages: vec![Message::user(format!(
            "Tool: {tool_name}\nFailed: {is_error}\n\nResponse:\n{output}{failure_context}"
        ))],
        system: Some(
            "Compress only the observed tool response for later continuation. For tests or scripts, report success/failure and exact failing cases or reasons; for installations, report software and version or the failure reason; otherwise preserve the few facts useful later. Do not repeat or explain the tool call, speculate, or draw conclusions. Keep exact diagnostics, paths, artifact references, and unresolved actions when they matter. Return one compact line without labels such as command, response, or summary."
                .to_string(),
        ),
        request_context: None,
        tools: Vec::new(),
        max_tokens: SUMMARY_MAX_TOKENS,
        temperature: Some(0.0),
        stop_sequences: Vec::new(),
        options: cersei_provider::ProviderOptions::default(),
    };

    let response = tokio::select! {
        result = tokio::time::timeout(timeout, summary.complete(request)) => {
            match result {
                Ok(Ok(response)) => response,
                Ok(Err(_)) | Err(_) => return SummaryAttempt::Failed,
            }
        }
        () = cancel.cancelled() => return SummaryAttempt::Unavailable,
    };
    let summary = response.message.display_text().trim().to_string();
    if summary.is_empty() {
        return SummaryAttempt::Unavailable;
    }
    SummaryAttempt::Ready(bounded(&summary, SUMMARY_MAX_CHARS))
}

fn bounded(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let text = chars.by_ref().take(max_chars).collect::<String>();
    if chars.next().is_some() {
        format!("{text}\n...[summary truncated]")
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use cersei_memory::{
        InMemorySessionStore, SessionAppendItem, SessionAppendParent, SessionLeafTarget,
        SessionStore,
    };
    use cersei_provider::{CompletionStream, ProviderCapabilities};
    use cersei_types::{
        CerseiError, Message, StopReason, StreamEvent, ToolResultContent, ToolResultMessage, Usage,
    };
    use tokio::sync::{Semaphore, mpsc};

    use crate::{
        ToolDisplayAvailability, ToolDisplayProjection, ToolFailureFacts, ToolRetentionFacts,
        ToolSummaryEligibility,
        history_compression::policy::{CompressionPolicy, fingerprint, prepare_checkpoint},
    };

    #[derive(Clone)]
    enum TestResponse {
        Summary(String),
        Fail,
    }

    #[derive(Clone)]
    struct TestProvider {
        calls: Arc<AtomicUsize>,
        gate: Option<Arc<Semaphore>>,
        response: TestResponse,
    }

    #[async_trait]
    impl Provider for TestProvider {
        fn name(&self) -> &'static str {
            "summary-test"
        }

        fn context_window(&self, _: &str) -> u64 {
            100_000
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(gate) = self.gate.as_ref() {
                gate.acquire()
                    .await
                    .expect("test gate should remain open")
                    .forget();
            }
            match &self.response {
                TestResponse::Summary(summary) => Ok(summary_stream(summary.clone())),
                TestResponse::Fail => Err(CerseiError::Provider("summary failed".to_string())),
            }
        }
    }

    fn summary_stream(summary: String) -> CompletionStream {
        let (tx, rx) = mpsc::channel(8);
        tokio::spawn(async move {
            let _ = tx
                .send(StreamEvent::MessageStart {
                    id: "summary-message".to_string(),
                    model: "summary-test".to_string(),
                })
                .await;
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                })
                .await;
            let _ = tx
                .send(StreamEvent::TextDelta {
                    index: 0,
                    text: summary,
                })
                .await;
            let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
            let _ = tx
                .send(StreamEvent::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: Some(Usage::default()),
                })
                .await;
            let _ = tx.send(StreamEvent::MessageStop).await;
        });
        CompletionStream::new(rx)
    }

    fn provider(
        response: TestResponse,
        gate: Option<Arc<Semaphore>>,
    ) -> (Arc<SummaryRuntime>, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let provider: Arc<dyn Provider> = Arc::new(TestProvider {
            calls: Arc::clone(&calls),
            gate,
            response,
        });
        (
            Arc::new(SummaryRuntime::new(
                provider,
                "summary-test".to_string(),
                "model".to_string(),
                None,
            )),
            calls,
        )
    }

    fn eligible_result(id: &str, is_error: bool) -> (Message, ToolOutputProjection) {
        let model_text = format!("output for {id}").repeat(500);
        let projection = ToolOutputProjection {
            display: ToolDisplayProjection {
                text: model_text.clone(),
                availability: ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: model_text.clone(),
            raw_artifact: None,
            reductions: Vec::new(),
            retention: ToolRetentionFacts {
                shell: None,
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: ToolFailureFacts {
                    is_error,
                    retry_policy: "none".to_string(),
                    critical_lines: is_error
                        .then(|| vec![format!("typed failure for {id}")])
                        .unwrap_or_default(),
                },
                summary_eligibility: ToolSummaryEligibility::Eligible,
            },
        };
        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        (
            Message::ToolResult(ToolResultMessage {
                tool_call_id: id.to_string(),
                tool_name: "custom_tool".to_string(),
                content: ToolResultContent::Text(model_text),
                is_error,
                details,
            }),
            projection,
        )
    }

    async fn snapshot(results: Vec<Message>) -> Arc<SessionProjectionSnapshot> {
        let memory = InMemorySessionStore::new();
        let mut entries = vec![SessionAppendItem::Message(Message::user(
            "large completed task ".repeat(1_000),
        ))];
        entries.extend(results.into_iter().map(SessionAppendItem::Message));
        entries.push(SessionAppendItem::Message(Message::assistant(
            "completed outcome ".repeat(500),
        )));
        memory
            .append_entries("summary", SessionAppendParent::Active, &entries)
            .await
            .expect("summary fixture should append");
        memory
            .project_session("summary", SessionLeafTarget::Default)
            .await
            .expect("summary fixture should project")
    }

    async fn wait_for_calls(calls: &AtomicUsize, expected: usize) {
        for _ in 0..1_000 {
            if calls.load(Ordering::SeqCst) >= expected {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("provider did not receive {expected} calls");
    }

    #[tokio::test]
    async fn short_outputs_are_kept_verbatim_without_provider_noise() {
        let (provider, calls) = provider(TestResponse::Fail, None);
        let attempt = summarize(
            provider,
            "shell".to_string(),
            "3 tests passed\nfinished in 0.2s".to_string(),
            false,
            Vec::new(),
            SUMMARY_TIMEOUT,
            CancellationToken::new(),
        )
        .await;

        assert!(matches!(
            attempt,
            SummaryAttempt::Ready(ref summary)
                if summary == "3 tests passed\nfinished in 0.2s"
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn pending_job_finishes_during_preparation_and_is_rendered() {
        let (message, projection) = eligible_result("pending", false);
        let snapshot = snapshot(vec![message]).await;
        let gate = Arc::new(Semaphore::new(0));
        let (provider, calls) = provider(
            TestResponse::Summary("pending semantic summary".to_string()),
            Some(Arc::clone(&gate)),
        );
        let slots = Arc::new(ToolSummarySlots::default());
        slots.schedule(
            "pending".to_string(),
            "shell".to_string(),
            &projection,
            Arc::clone(&provider),
        );
        wait_for_calls(&calls, 1).await;

        let collecting = {
            let slots = Arc::clone(&slots);
            let snapshot = Arc::clone(&snapshot);
            let provider = Arc::clone(&provider);
            tokio::spawn(async move {
                slots
                    .collect_for_preparation(&snapshot, provider, &CancellationToken::new())
                    .await
                    .expect("preparation should not be cancelled")
            })
        };
        gate.add_permits(1);
        let summaries = collecting.await.expect("collector should finish");
        let prepared = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("summary-test", "model", CompressionPolicy::Normal),
            &summaries,
        );

        assert!(prepared.summary.contains("pending semantic summary"));
        assert_eq!(prepared.rendered_tool_summary_ids, ["pending"]);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn missing_persisted_result_launches_after_restart() {
        let (message, _) = eligible_result("restored", false);
        let snapshot = snapshot(vec![message]).await;
        let (provider, calls) =
            provider(TestResponse::Summary("restored summary".to_string()), None);
        let slots = ToolSummarySlots::default();

        let summaries = slots
            .collect_for_preparation(&snapshot, provider, &CancellationToken::new())
            .await
            .expect("preparation should not be cancelled");

        assert_eq!(
            summaries.get("restored").map(String::as_str),
            Some("restored summary")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn multiple_missing_jobs_start_in_parallel() {
        let results = (0..12)
            .map(|index| eligible_result(&format!("other-{index}"), false).0)
            .collect();
        let snapshot = snapshot(results).await;

        let expected = select_normal_checkpoint(&snapshot)
            .summary_candidates()
            .len();
        assert!(expected <= 8);
        let gate = Arc::new(Semaphore::new(0));
        let (provider, calls) = provider(
            TestResponse::Summary("parallel summary".to_string()),
            Some(Arc::clone(&gate)),
        );
        let slots = Arc::new(ToolSummarySlots::default());
        let collecting = {
            let slots = Arc::clone(&slots);
            let snapshot = Arc::clone(&snapshot);
            tokio::spawn(async move {
                slots
                    .collect_for_preparation(&snapshot, provider, &CancellationToken::new())
                    .await
            })
        };

        wait_for_calls(&calls, expected).await;
        gate.add_permits(expected);
        let summaries = collecting
            .await
            .expect("collector should finish")
            .expect("collector should not be cancelled");
        assert_eq!(summaries.len(), expected);
    }

    #[tokio::test]
    async fn failure_and_timeout_fall_back_without_retrying() {
        let (message, _) = eligible_result("failed", true);
        let snapshot = snapshot(vec![message]).await;
        let (failing, failure_calls) = provider(TestResponse::Fail, None);
        let slots = ToolSummarySlots::default();
        let summaries = slots
            .collect_for_preparation(&snapshot, Arc::clone(&failing), &CancellationToken::new())
            .await
            .expect("failed summary is terminal");
        let repeated = slots
            .collect_for_preparation(&snapshot, failing, &CancellationToken::new())
            .await
            .expect("failed summary remains terminal");
        assert!(summaries.is_empty());
        assert!(repeated.is_empty());
        assert_eq!(failure_calls.load(Ordering::SeqCst), 1);

        let prepared = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("summary-test", "model", CompressionPolicy::Normal),
            &summaries,
        );
        assert!(prepared.summary.contains("typed failure for failed"));
        assert!(prepared.summary.contains("output for failed"));

        let gate = Arc::new(Semaphore::new(0));
        let (waiting, timeout_calls) =
            provider(TestResponse::Summary("too late".to_string()), Some(gate));
        let mut timeout_slots = ToolSummarySlots::default();
        timeout_slots.timeout = Duration::from_millis(20);
        let timed_out = timeout_slots
            .collect_for_preparation(&snapshot, waiting, &CancellationToken::new())
            .await
            .expect("timeout is terminal");
        assert!(timed_out.is_empty());
        assert_eq!(timeout_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn one_job_per_tool_call_id() {
        let (message, projection) = eligible_result("unique", false);
        let snapshot = snapshot(vec![message]).await;
        let gate = Arc::new(Semaphore::new(0));
        let (provider, calls) = provider(
            TestResponse::Summary("one summary".to_string()),
            Some(Arc::clone(&gate)),
        );
        let slots = ToolSummarySlots::default();
        for _ in 0..2 {
            slots.schedule(
                "unique".to_string(),
                "shell".to_string(),
                &projection,
                Arc::clone(&provider),
            );
        }
        wait_for_calls(&calls, 1).await;
        gate.add_permits(1);
        let summaries = slots
            .collect_for_preparation(&snapshot, Arc::clone(&provider), &CancellationToken::new())
            .await
            .expect("collector should finish");
        slots.schedule(
            "unique".to_string(),
            "shell".to_string(),
            &projection,
            provider,
        );

        assert_eq!(summaries.len(), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancelled_collection_preserves_result_for_replacement() {
        let (message, _) = eligible_result("replacement", false);
        let snapshot = snapshot(vec![message]).await;
        let gate = Arc::new(Semaphore::new(0));
        let (provider, calls) = provider(
            TestResponse::Summary("reusable summary".to_string()),
            Some(Arc::clone(&gate)),
        );
        let slots = Arc::new(ToolSummarySlots::default());
        let preparation_cancel = CancellationToken::new();
        let first = {
            let slots = Arc::clone(&slots);
            let snapshot = Arc::clone(&snapshot);
            let provider = Arc::clone(&provider);
            let cancel = preparation_cancel.clone();
            tokio::spawn(async move {
                slots
                    .collect_for_preparation(&snapshot, provider, &cancel)
                    .await
            })
        };
        wait_for_calls(&calls, 1).await;
        preparation_cancel.cancel();
        assert!(
            first
                .await
                .expect("cancelled collector should finish")
                .is_none()
        );

        gate.add_permits(1);
        let summaries = slots
            .collect_for_preparation(&snapshot, provider, &CancellationToken::new())
            .await
            .expect("replacement should collect reusable result");
        assert_eq!(
            summaries.get("replacement").map(String::as_str),
            Some("reusable summary")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn ready_collection_never_launches_or_waits() {
        let (message, projection) = eligible_result("overflow", false);
        let snapshot = snapshot(vec![message]).await;
        let gate = Arc::new(Semaphore::new(0));
        let (provider, calls) = provider(
            TestResponse::Summary("overflow ready summary".to_string()),
            Some(Arc::clone(&gate)),
        );
        let slots = ToolSummarySlots::default();

        assert!(slots.collect_ready(&snapshot).is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        slots.schedule(
            "overflow".to_string(),
            "shell".to_string(),
            &projection,
            provider,
        );
        wait_for_calls(&calls, 1).await;
        assert!(slots.collect_ready(&snapshot).is_empty());
        gate.add_permits(1);
        for _ in 0..1_000 {
            let ready = slots.collect_ready(&snapshot);
            if !ready.is_empty() {
                assert_eq!(
                    ready.get("overflow").map(String::as_str),
                    Some("overflow ready summary")
                );
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("ready summary did not become observable");
    }

    #[test]
    fn finalization_retires_every_compacted_slot() {
        let slots = ToolSummarySlots::default();
        {
            let mut entries = slots.inner.slots.lock();
            entries.insert(
                "rendered".to_string(),
                SummarySlot::Ready("rendered summary".to_string()),
            );
            entries.insert(
                "excluded".to_string(),
                SummarySlot::Ready("over-cap summary".to_string()),
            );
        }

        slots.finalize_checkpoint(&["rendered".to_string(), "excluded".to_string()]);

        assert!(slots.inner.slots.lock().is_empty());
    }

    #[tokio::test]
    async fn live_slot_state_evicts_oldest_jobs_at_the_bound() {
        let (_, projection) = eligible_result("bounded", false);
        let gate = Arc::new(Semaphore::new(0));
        let (provider, _) = provider(
            TestResponse::Summary("bounded summary".to_string()),
            Some(gate),
        );
        let slots = ToolSummarySlots::default();
        for index in 0..MAX_SUMMARY_SLOTS + 1 {
            slots.schedule(
                format!("slot-{index}"),
                "custom_tool".to_string(),
                &projection,
                Arc::clone(&provider),
            );
        }

        let entries = slots.inner.slots.lock();
        assert_eq!(entries.len(), MAX_SUMMARY_SLOTS);
        assert!(!entries.contains_key("slot-0"));
        assert!(entries.contains_key(&format!("slot-{MAX_SUMMARY_SLOTS}")));
    }
}
