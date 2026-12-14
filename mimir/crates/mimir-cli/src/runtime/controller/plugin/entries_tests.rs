use super::*;
use crate::runtime::{RuntimeHost, SessionFrontend, SessionHost};
use mimir_memory::{
    PlanLifecycleStatus, PluginDisplaySnapshot, PluginSnapshotAnchor, PluginSnapshotEmphasis,
    PluginSnapshotLine, PluginSnapshotSpan, PluginSnapshotTone, SessionAppendItem,
    SessionAppendParent, SessionCompaction, SessionCompactionTrigger, SessionLeafTarget,
    SessionPlanLifecycle,
};
use mimir_plugin::session_control::PluginSession;
use mimir_types::Message;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

#[path = "entries_guest_tests.rs"]
mod guest;

#[path = "entries_artifact_tests.rs"]
mod artifacts;

#[path = "entries_answer_tests.rs"]
mod answers;

#[path = "entries_perf_tests.rs"]
mod perf;

pub(super) struct Fixture {
    pub(super) temp: tempfile::TempDir,
    runtime: RuntimeHost,
    pub(super) controller: Arc<SessionController>,
}

impl Fixture {
    pub(super) fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "visible-entries");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            SessionFrontend::Headless,
        );
        let controller = Arc::new(SessionController::new(
            runtime.clone(),
            SessionHost::for_test(config),
            Arc::new(Mutex::new(CancellationToken::new())),
        ));
        Self {
            temp,
            runtime,
            controller,
        }
    }

    pub(super) async fn append(&self, items: &[SessionAppendItem]) -> Vec<String> {
        self.controller
            .memory
            .append_entries(
                &self.controller.session_id,
                SessionAppendParent::Active,
                items,
            )
            .await
            .unwrap()
            .entry_ids
    }

    async fn messages(&self, messages: &[Message]) -> Vec<String> {
        self.append(
            &messages
                .iter()
                .cloned()
                .map(SessionAppendItem::Message)
                .collect::<Vec<_>>(),
        )
        .await
    }

    pub(super) async fn cut(&self) -> api::JournalCut {
        let leaf = self
            .controller
            .memory
            .active_leaf_target(&self.controller.session_id)
            .await
            .unwrap();
        api::JournalCut {
            journal: api::JournalRef::Root,
            leaf: match leaf {
                SessionLeafTarget::Entry(id) => Some(id),
                _ => None,
            },
        }
    }

    fn access(&self) -> super::super::SessionAccess {
        super::super::SessionAccess::Ambient(Arc::downgrade(&self.controller))
    }

    async fn page(
        &self,
        cut: &api::JournalCut,
        anchor: api::EntryAnchor,
        max_entries: u32,
        max_bytes: u32,
    ) -> Result<api::EntryPage, SessionError> {
        self.access()
            .read_entries(api::EntrySelection {
                cut: cut.clone(),
                anchor,
                max_entries,
                max_bytes,
            })
            .await
    }

    async fn content(&self, cut: &api::JournalCut, id: &str) -> Result<Vec<u8>, SessionError> {
        let (send, mut receive) = tokio::sync::mpsc::channel(2);
        let access = self.access();
        let producing = access.public_entry(cut.clone(), id.into(), send, CancellationToken::new());
        let reading = async {
            let mut bytes = Vec::new();
            while let Some(text) = receive.recv().await {
                assert!(!text.is_empty() && text.len() <= CONTENT_CHUNK_BYTES);
                bytes.extend_from_slice(text.as_bytes());
                tokio::task::yield_now().await;
            }
            bytes
        };
        let (result, bytes) = tokio::join!(producing, reading);
        result?;
        Ok(bytes)
    }

    async fn latest(&self, max_entries: u32) -> api::EntryPage {
        let cut = self.cut().await;
        self.page(&cut, api::EntryAnchor::Latest, max_entries, 4 * 1024 * 1024)
            .await
            .unwrap()
    }

    async fn close(self) {
        self.controller.retire();
        self.controller.shutdown().await.unwrap();
        self.runtime.shutdown().await.unwrap();
    }
}

fn wit_size(message: &Message) -> u32 {
    let entry = api::DisplayEntry {
        answer: None,
        id: "x".repeat(36),
        // A saved entry's time has this fixed width.
        at: "2026-12-09T13:52:03.681Z".into(),
        item: api::DisplayItem::Message(
            crate::agent::guest_interception_codec::message_to_wit(message).unwrap(),
        ),
    };
    u32::try_from(serde_json::to_vec(&entry).unwrap().len()).unwrap()
}

fn texts(page: &api::EntryPage) -> Vec<String> {
    page.entries
        .iter()
        .map(|entry| match entry {
            api::PageEntry::Entry(api::DisplayEntry {
                item: api::DisplayItem::Message(message),
                ..
            }) => {
                let value = serde_json::to_value(message).unwrap();
                value.to_string()
            }
            api::PageEntry::Entry(entry) => format!("{:?}", entry.item),
            api::PageEntry::Oversized(header) => format!("oversized {}", header.bytes),
        })
        .collect()
}

fn ids(page: &api::EntryPage) -> Vec<String> {
    page.entries
        .iter()
        .map(|entry| match entry {
            api::PageEntry::Entry(entry) => entry.id.clone(),
            api::PageEntry::Oversized(header) => header.id.clone(),
        })
        .collect()
}

#[tokio::test]
async fn bounded_reads_do_not_materialize_the_whole_journal() {
    const CHILD: &str = "MIMIR_BOUNDED_READ_COUNTER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "runtime::controller::plugin::entries::tests::bounded_reads_do_not_materialize_the_whole_journal",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed;"),
            "{stdout}\n{stderr}"
        );
        eprint!("{stderr}");
        return;
    }
    let fixture = Fixture::new();
    let journal = fixture
        .messages(
            &(0..2048)
                .map(|i| {
                    let text = format!("message {i} {}", "payload ".repeat(512));
                    if i % 2 == 0 {
                        Message::user(text)
                    } else {
                        Message::assistant(text)
                    }
                })
                .collect::<Vec<_>>(),
        )
        .await;
    if let Some(directory) = std::env::var_os("MIMIR_PERF_FIXTURE_DIR") {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::copy(
            fixture.temp.path().join("sessions/visible-entries.jsonl"),
            directory.join("visible-entries.jsonl"),
        )
        .unwrap();
    }
    let cut = fixture.cut().await;
    let before = mimir_types::metrics::snapshot();
    let page = fixture.latest(3).await;
    assert_eq!(ids(&page), journal[2045..]);
    assert!(page.older && !page.newer);
    let materialized =
        mimir_types::metrics::snapshot().jsonl_display_entries - before.jsonl_display_entries;
    eprintln!("latest entries=3 materialized={materialized}");
    assert_eq!(materialized, 3);

    let before = mimir_types::metrics::snapshot();
    let page = fixture
        .page(&cut, api::EntryAnchor::Latest, 4096, 1024)
        .await
        .unwrap();
    assert!(!page.entries.is_empty());
    assert!(
        page.entries
            .iter()
            .all(|entry| matches!(entry, api::PageEntry::Oversized(_)))
    );
    assert!(page.bytes <= 1024 && page.older && !page.newer);
    let materialized =
        mimir_types::metrics::snapshot().jsonl_display_entries - before.jsonl_display_entries;
    eprintln!(
        "byte-limited entries={} materialized={materialized}",
        page.entries.len()
    );
    assert_eq!(materialized, page.entries.len() as u64 + 1);

    let before = mimir_types::metrics::snapshot();
    let bytes = fixture.content(&cut, &journal[128]).await.unwrap();
    let rows: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(rows[0]["entry_id"], journal[128]);
    assert!(
        rows[0]["text"]
            .as_str()
            .unwrap()
            .starts_with("message 128 ")
    );
    assert!(bytes.len() > 1024);
    let materialized =
        mimir_types::metrics::snapshot().jsonl_display_entries - before.jsonl_display_entries;
    eprintln!("chunk entries=1 materialized={materialized}");
    assert_eq!(materialized, 1);
    fixture.close().await;
}

#[tokio::test]
async fn pages_walk_latest_before_and_after_a_cut_within_count_bounds() {
    let fixture = Fixture::new();
    let empty = fixture.latest(3).await;
    assert!(empty.entries.is_empty() && !empty.older && !empty.newer);
    assert_eq!(
        empty.cut.leaf, None,
        "an empty journal has an explicit empty cut"
    );

    let messages = (0..7)
        .map(|i| Message::user(format!("message {i}")))
        .collect::<Vec<_>>();
    let journal = fixture.messages(&messages).await;
    let cut = fixture.cut().await;
    assert_eq!(cut.leaf.as_deref(), Some(journal[6].as_str()));

    let latest = fixture.latest(3).await;
    assert_eq!(ids(&latest), journal[4..]);
    assert!(latest.older && !latest.newer);

    let older = fixture
        .page(&cut, api::EntryAnchor::Before(journal[4].clone()), 3, 4096)
        .await
        .unwrap();
    assert_eq!(ids(&older), journal[1..4]);
    assert!(older.older && older.newer);

    let oldest = fixture
        .page(&cut, api::EntryAnchor::Before(journal[1].clone()), 3, 4096)
        .await
        .unwrap();
    assert_eq!(ids(&oldest), journal[..1]);
    assert!(!oldest.older && oldest.newer);

    let after = fixture
        .page(&cut, api::EntryAnchor::After(journal[2].clone()), 2, 4096)
        .await
        .unwrap();
    assert_eq!(ids(&after), journal[3..5]);
    assert!(after.older && after.newer);

    let none_after = fixture
        .page(&cut, api::EntryAnchor::After(journal[6].clone()), 2, 4096)
        .await
        .unwrap();
    assert!(none_after.entries.is_empty() && none_after.older && !none_after.newer);

    for (count, bytes) in [(0, 4096), (4097, 4096), (1, 0), (1, 4 * 1024 * 1024 + 1)] {
        assert!(matches!(
            fixture
                .page(&cut, api::EntryAnchor::Latest, count, bytes)
                .await,
            Err(SessionError::Invalid(_))
        ));
    }
    for anchor in [
        api::EntryAnchor::Before("missing".into()),
        api::EntryAnchor::After("missing".into()),
    ] {
        assert!(matches!(
            fixture.page(&cut, anchor, 1, 4096).await,
            Err(SessionError::NotFound(_))
        ));
    }
    let foreign = api::JournalCut {
        journal: api::JournalRef::Root,
        leaf: Some("not-in-this-journal".into()),
    };
    assert!(matches!(
        fixture
            .page(&foreign, api::EntryAnchor::Latest, 1, 4096)
            .await,
        Err(SessionError::NotFound(_))
    ));
    fixture.close().await;
}

#[tokio::test]
async fn page_bytes_are_sdk_json_and_stop_before_the_next_entry() {
    let fixture = Fixture::new();
    // Budgets start at 1 KiB; entries above it make the fill stop between them.
    let messages = [
        Message::user(format!("é🦀\n\"\\{}", "a".repeat(1100))),
        Message::assistant(format!("second{}", "b".repeat(1100))),
        Message::user("last"),
    ];
    let journal = fixture.messages(&messages).await;
    let cut = fixture.cut().await;
    let sizes = messages.iter().map(wit_size).collect::<Vec<_>>();
    let first = fixture
        .page(&cut, api::EntryAnchor::After(String::new()), 3, 4096)
        .await;
    assert!(
        matches!(first, Err(SessionError::NotFound(_))),
        "an empty anchor is not a journal entry"
    );
    let root_page =
        |bytes| fixture.page(&cut, api::EntryAnchor::Before(journal[2].clone()), 3, bytes);
    let page = root_page(sizes[1]).await.unwrap();
    assert_eq!(
        ids(&page),
        journal[1..2],
        "newest-first fill stops at the budget"
    );
    let page = root_page(sizes[0] + sizes[1]).await.unwrap();
    assert_eq!(ids(&page), journal[..2]);
    assert_eq!(page.bytes, u64::from(sizes[0] + sizes[1]));
    let utf8 = page
        .entries
        .iter()
        .map(|entry| match entry {
            api::PageEntry::Entry(entry) => {
                String::from_utf8(serde_json::to_vec(entry).unwrap()).unwrap()
            }
            api::PageEntry::Oversized(_) => unreachable!("small entries are inline"),
        })
        .collect::<String>();
    assert!(
        utf8.contains("é🦀"),
        "bytes count UTF-8 JSON, not characters"
    );
    fixture.close().await;
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn owned_content_materializes_once_per_transfer_including_above_32_mib() {
    const CHILD: &str = "MIMIR_OWNED_CONTENT_COUNTER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "runtime::controller::plugin::entries::tests::owned_content_materializes_once_per_transfer_including_above_32_mib", "--nocapture"])
            .env(CHILD, "1").output().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        return;
    }
    let fixture = Fixture::new();
    let other = Fixture::new();
    let small = "🦀é\"\\\n".repeat(2 * 1024 * 1024 / 9);
    let large = "漢🙂\"\\\n".repeat(20 * 1024 * 1024 / 10);
    let ids = fixture
        .messages(&[
            Message::user(small.clone()),
            Message::assistant(large.clone()),
        ])
        .await;
    let cut = fixture.cut().await;
    let second = other.messages(&[Message::assistant(large.clone())]).await;
    let other_cut = other.cut().await;
    fixture.controller.subagents().restore(vec![
        crate::subagents::test_support::delegation_record(
            "agent-child",
            mimir_types::SubagentRunStatus::Completed,
        ),
    ]);
    let child = fixture
        .controller
        .child_journals()
        .append_entries(
            "agent-child",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant(
                large.clone(),
            ))],
        )
        .await
        .unwrap()
        .entry_ids;
    let child_cut = api::JournalCut {
        journal: api::JournalRef::Child("agent-child".into()),
        leaf: Some(child[0].clone()),
    };
    for (target, target_cut, target_id) in [
        (&fixture, &cut, &ids[1]),
        (&fixture, &child_cut, &child[0]),
        (&other, &other_cut, &second[0]),
    ] {
        let before = mimir_types::metrics::snapshot().jsonl_display_entries;
        let (a, b, page) = tokio::join!(
            fixture.content(&cut, &ids[0]),
            target.content(target_cut, target_id),
            fixture.page(&cut, api::EntryAnchor::Latest, 8, 1024)
        );
        let page = page.unwrap();
        assert_eq!(self::ids(&page), ids);
        assert!(
            page.entries
                .iter()
                .all(|entry| matches!(entry, api::PageEntry::Oversized(_)))
        );
        assert_eq!(
            mimir_types::metrics::snapshot().jsonl_display_entries - before,
            4
        );
        for (bytes, text, id) in [
            (a.unwrap(), &small, &ids[0]),
            (b.unwrap(), &large, target_id),
        ] {
            let rows: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(rows.as_array().unwrap().len(), 1);
            assert_eq!(rows[0]["entry_id"], *id);
            assert_eq!(rows[0]["text"], *text);
            assert_eq!(rows[0]["clipped"], false);
        }
    }
    let before = mimir_types::metrics::snapshot().jsonl_display_entries;
    let (a, b) = tokio::join!(
        fixture.content(&cut, &ids[1]),
        fixture.content(&cut, &ids[1])
    );
    assert_eq!(a.unwrap(), b.unwrap());
    assert_eq!(
        mimir_types::metrics::snapshot().jsonl_display_entries - before,
        2
    );
    let huge = "🦀".repeat(33 * 1024 * 1024 / 4);
    let id = fixture
        .messages(&[Message::assistant(huge.clone())])
        .await
        .remove(0);
    let cut = fixture.cut().await;
    let before = mimir_types::metrics::snapshot().jsonl_display_entries;
    let bytes = fixture.content(&cut, &id).await.unwrap();
    assert_eq!(
        mimir_types::metrics::snapshot().jsonl_display_entries - before,
        1
    );
    let rows: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(rows[0]["text"], huge);
    eprintln!(
        "owned content matrix: 2+20 MiB root/root, root/child, different owners; identical readers; 33 MiB materializations=1; exact UTF-8 and bounded chunks"
    );
    fixture.close().await;
    other.close().await;
}

#[tokio::test]
async fn public_content_checks_exact_cut_child_membership_and_retirement() {
    let fixture = Fixture::new();
    let journal = fixture
        .messages(&[Message::user("one"), Message::assistant("two")])
        .await;
    let both = fixture.cut().await;
    let first = api::JournalCut {
        journal: api::JournalRef::Root,
        leaf: Some(journal[0].clone()),
    };
    assert!(matches!(
        fixture.content(&first, &journal[1]).await,
        Err(SessionError::NotFound(_))
    ));
    fixture
        .controller
        .memory
        .move_active_leaf(
            &fixture.controller.session_id,
            SessionLeafTarget::entry(&journal[0]),
            None,
        )
        .await
        .unwrap();
    fixture.messages(&[Message::assistant("sibling")]).await;
    assert!(matches!(
        fixture.content(&fixture.cut().await, &journal[1]).await,
        Err(SessionError::NotFound(_))
    ));
    assert!(fixture.content(&both, &journal[1]).await.is_ok());
    let foreign = api::JournalCut {
        journal: api::JournalRef::Child("foreign".into()),
        leaf: both.leaf.clone(),
    };
    assert!(matches!(
        fixture.content(&foreign, &journal[1]).await,
        Err(SessionError::NotFound(_))
    ));
    fixture.controller.retire();
    assert!(matches!(
        fixture.content(&both, &journal[1]).await,
        Err(SessionError::Closed)
    ));
    fixture.close().await;
}

#[tokio::test]
async fn cancellation_releases_queued_and_backpressured_native_producers() {
    let fixture = Fixture::new();
    let id = fixture
        .messages(&[Message::user("x".repeat(2 * 1024 * 1024))])
        .await
        .remove(0);
    let cut = fixture.cut().await;
    let (send, mut receive) = tokio::sync::mpsc::channel(1);
    let cancel = CancellationToken::new();
    let controller = fixture.controller.clone();
    let pending = tokio::spawn(produce(
        controller,
        cut.clone(),
        id.clone(),
        send,
        cancel.clone(),
    ));
    assert!(
        tokio::time::timeout(std::time::Duration::from_secs(30), receive.recv())
            .await
            .unwrap()
            .is_some()
    );
    let (queued_send, _queued_receive) = tokio::sync::mpsc::channel(1);
    let queued_cancel = CancellationToken::new();
    let queued = produce(
        fixture.controller.clone(),
        cut,
        id,
        queued_send,
        queued_cancel.clone(),
    );
    tokio::pin!(queued);
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(20), &mut queued)
            .await
            .is_err()
    );
    queued_cancel.cancel();
    assert!(matches!(queued.await, Err(SessionError::Cancelled)));
    cancel.cancel();
    assert!(matches!(
        tokio::time::timeout(std::time::Duration::from_secs(30), pending)
            .await
            .unwrap()
            .unwrap(),
        Err(SessionError::Cancelled)
    ));
    drop(receive);
    fixture.close().await;
}

#[tokio::test]
async fn pages_carry_every_public_entry_kind_with_its_journal_identity() {
    let fixture = Fixture::new();
    let root = fixture
        .messages(&[Message::user("before compaction")])
        .await
        .remove(0);
    let source_revision = fixture
        .controller
        .memory
        .session_revision(&fixture.controller.session_id)
        .await
        .unwrap();
    let mut completion = mimir_types::PromptCommandSubagentCompletion::new(
        "agent-1",
        "reviewer",
        "Review the change",
        mimir_types::SubagentRunStatus::Completed,
        "looks good",
    );
    completion.changed_files = vec!["src/lib.rs".into()];
    let mut command = mimir_agent::RunInput::new("")
        .prompt_command("prompt-1", mimir_memory::PromptCommandStatus::Started);
    command.subagent_completions = vec![completion];
    let journal = fixture
        .append(&[
            SessionAppendItem::Compaction(SessionCompaction {
                trigger: SessionCompactionTrigger::Manual,
                source_revision,
                source_boundary: root.clone(),
                usage: mimir_types::Usage::default(),
                messages: vec![Message::user("model-only summary")],
            }),
            SessionAppendItem::PlanLifecycle(SessionPlanLifecycle {
                artifact: mimir_types::PlanArtifactIdentity::new("plan-1", "ship-it", "Ship it"),
                status: PlanLifecycleStatus::ReviewPending,
                fingerprint: "0".repeat(64),
                markdown: None,
            }),
            SessionAppendItem::PromptCommand(command),
            SessionAppendItem::PluginSnapshot(PluginDisplaySnapshot {
                plugin_id: "example.plugin".into(),
                title: "Status".into(),
                revision: 3,
                anchor: PluginSnapshotAnchor {
                    turn: 1,
                    part: 0,
                    sequence: 1,
                },
                lines: vec![PluginSnapshotLine {
                    spans: vec![PluginSnapshotSpan {
                        text: "ready".into(),
                        tone: PluginSnapshotTone::Success,
                        emphasis: PluginSnapshotEmphasis::Bold,
                        style: None,
                        italic: true,
                        underline: false,
                        link: Some("https://example.invalid".into()),
                    }],
                }],
                fallback: "ready".into(),
            }),
        ])
        .await;
    let page = fixture.latest(16).await;
    assert_eq!(
        ids(&page),
        [vec![root], journal.clone()].concat(),
        "public entries keep their immutable journal IDs"
    );
    let items = page
        .entries
        .iter()
        .map(|entry| match entry {
            api::PageEntry::Entry(entry) => entry.item.clone(),
            api::PageEntry::Oversized(_) => unreachable!("entries are small"),
        })
        .collect::<Vec<_>>();
    assert!(matches!(&items[0], api::DisplayItem::Message(_)));
    assert!(matches!(
        &items[1],
        api::DisplayItem::Compaction(api::Compaction { trigger: api::CompactionTrigger::Manual, messages, .. }) if messages.len() == 1
    ));
    assert!(matches!(
        &items[2],
        api::DisplayItem::PlanLifecycle(api::PlanLifecycle { plan_id, name, status: api::PlanStatus::ReviewPending, .. })
            if plan_id == "plan-1" && name == "Ship it"
    ));
    assert!(matches!(
        &items[3],
        api::DisplayItem::SubagentCompletions(completions)
            if completions[0].result_preview == "looks good"
                && completions[0].changed_files == ["src/lib.rs"]
                && completions[0].run.agent_id == "agent-1"
    ));
    assert!(matches!(
        &items[4],
        api::DisplayItem::PluginSnapshot(snapshot)
            if snapshot.lines[0][0].tone == api::SnapshotTone::Success
                && snapshot.lines[0][0].link.as_deref() == Some("https://example.invalid")
    ));
    fixture.close().await;
}

#[tokio::test]
async fn goal_changes_page_as_goal_events_with_their_save_time() {
    let fixture = Fixture::new();
    fixture
        .append(&[SessionAppendItem::GoalChange(mimir_types::GoalChange {
            goal: serde_json::from_value(serde_json::json!({"id": "goal-1", "revision": 3,
                    "objective": "deliver", "phase": "active", "cause": "review_gap",
                    "reason": null, "workRoundsStarted": 2, "completion": null,
                    "doneWhen": [{"text": "tests pass", "evidence": "9 passed"}],
                    "startedAt": "2026-10-13T05:00:00Z"}))
            .unwrap(),
            newly_met: vec![0],
        })])
        .await;
    let page = fixture.latest(16).await;
    let [api::PageEntry::Entry(entry)] = page.entries.as_slice() else {
        panic!("one goal entry")
    };
    assert!(matches!(
        &entry.item,
        api::DisplayItem::GoalEvent(event)
            if event.kind == api::GoalEventKind::CriteriaMet
                && event.newly_met == [0]
                && event.goal.revision == 3
    ));
    assert!(
        chrono::DateTime::parse_from_rfc3339(&entry.at).is_ok(),
        "the goal row carries the time it was saved: {}",
        entry.at
    );
    fixture.close().await;
}

#[tokio::test]
async fn saved_tool_results_page_with_their_outcome_or_none_from_older_journals() {
    let fixture = Fixture::new();
    let result = |call: &str, outcome| mimir_types::ToolResultMessage {
        tool_call_id: call.into(),
        tool_name: "shell".into(),
        invocation_id: None,
        presentation: None,
        display_content: Vec::new(),
        content: mimir_types::ToolResultContent::Text("refused".into()),
        is_error: true,
        details: serde_json::Value::Null,
        outcome,
    };
    fixture
        .append(&[
            SessionAppendItem::ToolFinished(result(
                "refused",
                Some(mimir_types::ToolOutcome::Refused {
                    reason: "network access is off".into(),
                }),
            )),
            SessionAppendItem::ToolFinished(result("older", None)),
        ])
        .await;
    let outcomes =
        fixture
            .latest(16)
            .await
            .entries
            .into_iter()
            .map(|entry| match entry {
                api::PageEntry::Entry(api::DisplayEntry {
                    item:
                        api::DisplayItem::Message(mimir_plugin::agent_types::Message::ToolResult(
                            result,
                        )),
                    ..
                }) => result.outcome,
                _ => panic!("a saved tool result"),
            })
            .collect::<Vec<_>>();
    assert!(matches!(
        outcomes.as_slice(),
        [Some(mimir_plugin::agent_types::ToolOutcome::Refused(reason)), None]
            if reason == "network access is off"
    ));
    fixture.close().await;
}

#[tokio::test]
async fn a_cut_stays_readable_while_work_and_branch_changes_continue() {
    let fixture = Fixture::new();
    let journal = fixture
        .messages(&[Message::user("one"), Message::assistant("two")])
        .await;
    let first = fixture.cut().await;
    let before = fixture.latest(16).await;
    let later = fixture
        .messages(&[Message::user("three"), Message::assistant("four")])
        .await;
    let pinned = fixture
        .page(&first, api::EntryAnchor::Latest, 16, 4096)
        .await
        .unwrap();
    assert_eq!(ids(&pinned), ids(&before), "a pinned cut never grows");
    let second = fixture.cut().await;
    let added = fixture
        .page(
            &second,
            api::EntryAnchor::After(journal[1].clone()),
            16,
            4096,
        )
        .await
        .unwrap();
    assert_eq!(ids(&added), later, "a newer cut reads only what it added");

    fixture
        .controller
        .memory
        .move_active_leaf(
            &fixture.controller.session_id,
            SessionLeafTarget::entry(&journal[0]),
            None,
        )
        .await
        .unwrap();
    let sibling = fixture.messages(&[Message::assistant("sibling")]).await;
    let branch = fixture.cut().await;
    assert_eq!(
        ids(&fixture
            .page(&branch, api::EntryAnchor::Latest, 16, 4096)
            .await
            .unwrap()),
        [journal[0].clone(), sibling[0].clone()]
    );
    assert!(
        matches!(
            fixture
                .page(&branch, api::EntryAnchor::After(later[1].clone()), 16, 4096)
                .await,
            Err(SessionError::NotFound(_))
        ),
        "an anchor from another branch is not on this cut"
    );
    assert_eq!(
        ids(&fixture
            .page(&second, api::EntryAnchor::Latest, 16, 4096)
            .await
            .unwrap()),
        [journal.clone(), later].concat(),
        "the abandoned branch's cut is still readable"
    );
    fixture.close().await;
}

#[tokio::test]
async fn entry_reads_never_write_or_publish_and_reject_a_closed_session() {
    let fixture = Fixture::new();
    fixture.messages(&[Message::user("history")]).await;
    let controller = &fixture.controller;
    for id in ["pending", "cancelled"] {
        controller
            .follow_ups
            .push(crate::session::QueuedFollowUp::new(
                id.into(),
                mimir_agent::RunInput::new(id).with_prompt_command_id(id),
            ));
        controller.follow_ups.mark_persisted(id);
    }
    assert!(controller.follow_ups.cancel_request("cancelled"));
    let path = controller.memory.session_path(&controller.session_id);
    let before = tokio::fs::read(&path).await.unwrap();
    let head = controller.updates.view_head();
    // The model/guidance path requires this lock. A provider-free read completes
    // while it is held, and must not flush the late cancellation to storage.
    let host = controller.host.lock().await;
    let page = tokio::time::timeout(std::time::Duration::from_secs(2), fixture.latest(2))
        .await
        .unwrap();
    drop(host);
    assert_eq!(page.entries.len(), 1);
    assert_eq!(tokio::fs::read(&path).await.unwrap(), before);
    assert_eq!(controller.follow_ups.ids(), ["pending"]);
    assert_eq!(controller.follow_ups.late_cancelled_count(), 1);
    assert_eq!(
        controller.updates.view_head(),
        head,
        "reads publish nothing"
    );
    let cut = fixture.cut().await;
    controller.retire();
    assert!(matches!(
        fixture.page(&cut, api::EntryAnchor::Latest, 1, 4096).await,
        Err(SessionError::Closed)
    ));
    let stale = fixture.access();
    fixture.close().await;
    assert!(matches!(
        stale
            .read_entries(api::EntrySelection {
                cut,
                anchor: api::EntryAnchor::Latest,
                max_entries: 1,
                max_bytes: 4096
            })
            .await,
        Err(SessionError::Closed)
    ));
}

#[tokio::test]
async fn child_history_is_read_under_its_parent_only() {
    let fixture = Fixture::new();
    fixture.controller.subagents().restore(vec![
        crate::subagents::test_support::delegation_record(
            "agent-child",
            mimir_types::SubagentRunStatus::Completed,
        ),
    ]);
    let journal = fixture
        .controller
        .child_journals()
        .append_entries(
            "agent-child",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(Message::user("child brief")),
                SessionAppendItem::Message(Message::assistant("child answer")),
            ],
        )
        .await
        .unwrap()
        .entry_ids;
    let children = fixture.controller.view_children().await.unwrap();
    assert_eq!(children.len(), 1);
    let cut = children[0].cut.clone().expect("a direct read has a cut");
    assert!(matches!(&cut.journal, api::JournalRef::Child(handle) if handle == "agent-child"));
    assert_eq!(cut.leaf.as_deref(), Some(journal[1].as_str()));
    let page = fixture
        .page(&cut, api::EntryAnchor::Latest, 16, 4096)
        .await
        .unwrap();
    assert_eq!(ids(&page), journal);
    assert!(texts(&page)[1].contains("child answer"));
    assert!(
        fixture.latest(16).await.entries.is_empty(),
        "child history never enters the parent transcript"
    );
    for handle in ["agent-unknown", "../visible-entries"] {
        assert!(matches!(
            fixture
                .page(
                    &api::JournalCut {
                        journal: api::JournalRef::Child(handle.into()),
                        leaf: None,
                    },
                    api::EntryAnchor::Latest,
                    1,
                    4096
                )
                .await,
            Err(SessionError::NotFound(_))
        ));
    }
    fixture.close().await;
}

#[tokio::test]
async fn a_page_never_exceeds_its_byte_budget() {
    let fixture = Fixture::new();
    fixture
        .append(&[SessionAppendItem::Message(Message::user(
            "x".repeat(64 * 1024),
        ))])
        .await;
    let cut = fixture.cut().await;
    for max_bytes in [1, 32, 1023] {
        assert!(
            matches!(
                fixture.page(&cut, api::EntryAnchor::Latest, 1, max_bytes).await,
                Err(SessionError::Invalid(message)) if message.contains("1 KiB")
            ),
            "a {max_bytes}-byte budget is below the documented minimum"
        );
    }
    let page = fixture
        .page(&cut, api::EntryAnchor::Latest, 1, 1024)
        .await
        .unwrap();
    assert!(
        page.bytes <= 1024,
        "a 1 KiB page reported {} bytes",
        page.bytes
    );
    assert!(
        matches!(page.entries.as_slice(), [api::PageEntry::Oversized(_)]),
        "the large entry stays reachable at the minimum budget"
    );
    fixture.close().await;
}
