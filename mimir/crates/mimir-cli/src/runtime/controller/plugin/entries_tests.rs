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

    async fn chunk(
        &self,
        cut: &api::JournalCut,
        id: &str,
        offset: u64,
        max_bytes: u32,
    ) -> Result<api::EntryChunk, SessionError> {
        self.access()
            .read_entry_chunk(api::ChunkSelection {
                cut: cut.clone(),
                id: id.into(),
                offset,
                max_bytes,
            })
            .await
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
    let chunk = fixture.chunk(&cut, &journal[128], 0, 1024).await.unwrap();
    assert_eq!(chunk.id, journal[128]);
    assert_eq!(chunk.bytes.len(), 1024);
    assert!(chunk.total > 1024);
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
async fn oversized_entries_page_as_headers_and_chunks_rebuild_their_exact_bytes() {
    let fixture = Fixture::new();
    let large = "x".repeat(10 * 1024 * 1024);
    let journal = fixture
        .append(&[
            SessionAppendItem::Message(Message::user("before")),
            SessionAppendItem::Message(Message::user(large.clone())),
            SessionAppendItem::Message(Message::user("after")),
        ])
        .await;
    let cut = fixture.cut().await;
    let page = fixture
        .page(&cut, api::EntryAnchor::Latest, 3, 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(ids(&page), journal);
    let api::PageEntry::Oversized(header) = &page.entries[1] else {
        panic!("a 10 MiB entry is not clipped into a page");
    };
    assert!(matches!(page.entries[0], api::PageEntry::Entry(_)));
    assert!(matches!(page.entries[2], api::PageEntry::Entry(_)));

    let mut rebuilt = Vec::new();
    while (rebuilt.len() as u64) < header.bytes {
        let chunk = fixture
            .access()
            .read_entry_chunk(api::ChunkSelection {
                cut: cut.clone(),
                id: header.id.clone(),
                offset: rebuilt.len() as u64,
                max_bytes: 256 * 1024,
            })
            .await
            .unwrap();
        assert_eq!(chunk.total, header.bytes);
        assert_eq!(chunk.offset, rebuilt.len() as u64);
        assert!(!chunk.bytes.is_empty() && chunk.bytes.len() <= 256 * 1024);
        rebuilt.extend(chunk.bytes);
    }
    let native = fixture
        .controller
        .memory
        .resume_session(&fixture.controller.session_id)
        .await
        .unwrap();
    let expected = serde_json::to_vec(
        &super::display_entry(
            &native.display_items[1],
            fixture.controller.tool_output_artifact_dir.as_deref(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(rebuilt, expected, "chunks rebuild the exact entry bytes");
    let value: serde_json::Value = serde_json::from_slice(&rebuilt).unwrap();
    assert_eq!(value["id"], journal[1]);
    assert!(value["item"]["message"].to_string().contains(&large));
    assert!(matches!(
        fixture
            .access()
            .read_entry_chunk(api::ChunkSelection {
                cut: cut.clone(),
                id: header.id.clone(),
                offset: header.bytes + 1,
                max_bytes: 1,
            })
            .await,
        Err(SessionError::Invalid(_))
    ));
    fixture.close().await;
}

/// `cargo test -p mimir-cli --lib ten_mebibyte_chunk_scan_timing -- --ignored --nocapture`
#[tokio::test]
#[ignore = "timing harness"]
async fn ten_mebibyte_chunk_scan_timing() {
    let fixture = Fixture::new();
    let large = "x".repeat(10 * 1024 * 1024);
    let journal = fixture
        .append(&[SessionAppendItem::Message(Message::user(large))])
        .await;
    let cut = fixture.cut().await;
    let started = std::time::Instant::now();
    let mut rebuilt = Vec::new();
    let mut chunks = 0;
    loop {
        let chunk = fixture
            .chunk(&cut, &journal[0], rebuilt.len() as u64, 16 * 1024)
            .await
            .unwrap();
        rebuilt.extend(chunk.bytes);
        chunks += 1;
        if rebuilt.len() as u64 == chunk.total {
            break;
        }
    }
    println!(
        "{chunks} chunks of 16 KiB, {} bytes, {:?}",
        rebuilt.len(),
        started.elapsed()
    );
    fixture.close().await;
}

fn key(cut: &api::JournalCut, id: &str) -> EntryKey {
    EntryKey::new(&api::ChunkSelection {
        cut: cut.clone(),
        id: id.into(),
        offset: 0,
        max_bytes: 1,
    })
}

impl Fixture {
    fn cached(&self, cut: &api::JournalCut, id: &str) -> Option<Arc<Vec<u8>>> {
        self.controller.entry_cache.get(&key(cut, id))
    }

    async fn rebuild(&self, cut: &api::JournalCut, id: &str, max_bytes: u32) -> Vec<u8> {
        let mut rebuilt = Vec::new();
        loop {
            let chunk = self
                .chunk(cut, id, rebuilt.len() as u64, max_bytes)
                .await
                .unwrap();
            rebuilt.extend(chunk.bytes);
            if rebuilt.len() as u64 == chunk.total {
                return rebuilt;
            }
        }
    }
}

#[tokio::test]
async fn consecutive_chunks_reuse_one_encoding_and_another_entry_replaces_it() {
    let fixture = Fixture::new();
    let messages = [
        Message::user(format!("first é🦀\n\"{}", "a".repeat(40_000))),
        Message::assistant(format!("second{}", "b".repeat(40_000))),
    ];
    let journal = fixture.messages(&messages).await;
    let cut = fixture.cut().await;
    assert!(fixture.cached(&cut, &journal[0]).is_none());

    fixture.chunk(&cut, &journal[0], 0, 1000).await.unwrap();
    let encoded = fixture
        .cached(&cut, &journal[0])
        .expect("first chunk retains it");
    let next = fixture.chunk(&cut, &journal[0], 1000, 1000).await.unwrap();
    assert!(
        Arc::ptr_eq(&encoded, &fixture.cached(&cut, &journal[0]).unwrap()),
        "the next chunk reuses the encoding"
    );
    assert_eq!(next.bytes, encoded[1000..2000]);

    let native = fixture
        .controller
        .memory
        .resume_session(&fixture.controller.session_id)
        .await
        .unwrap();
    for (index, id) in journal.iter().enumerate() {
        let expected = serde_json::to_vec(
            &super::display_entry(
                &native.display_items[index],
                fixture.controller.tool_output_artifact_dir.as_deref(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(fixture.rebuild(&cut, id, 7919).await, expected);
    }
    assert!(
        fixture.cached(&cut, &journal[0]).is_none(),
        "the controller keeps one encoded entry"
    );
    assert!(fixture.cached(&cut, &journal[1]).is_some());
    fixture.close().await;
}

#[tokio::test]
async fn cached_bytes_serve_only_their_exact_cut_and_journal() {
    let fixture = Fixture::new();
    let journal = fixture
        .messages(&[Message::user("one"), Message::assistant("two")])
        .await;
    let both = fixture.cut().await;
    let first_only = api::JournalCut {
        journal: api::JournalRef::Root,
        leaf: Some(journal[0].clone()),
    };
    fixture.chunk(&both, &journal[1], 0, 16).await.unwrap();
    assert!(
        matches!(
            fixture.chunk(&first_only, &journal[1], 0, 16).await,
            Err(SessionError::NotFound(_))
        ),
        "a shorter cut does not display the cached entry"
    );
    assert!(
        fixture.cached(&both, &journal[1]).is_some(),
        "a refused read keeps the cache"
    );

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
    let branch = fixture.cut().await;
    assert!(matches!(
        fixture.chunk(&branch, &journal[1], 0, 16).await,
        Err(SessionError::NotFound(_))
    ));

    fixture.chunk(&both, &journal[0], 0, 16).await.unwrap();
    assert!(fixture.cached(&first_only, &journal[0]).is_none());
    fixture
        .chunk(&first_only, &journal[0], 0, 16)
        .await
        .unwrap();
    assert!(fixture.cached(&both, &journal[0]).is_none());
    assert!(fixture.cached(&first_only, &journal[0]).is_some());
    fixture.close().await;
}

#[tokio::test]
async fn cached_bytes_never_bypass_the_parent_child_check() {
    let fixture = Fixture::new();
    fixture.controller.subagents().restore(vec![
        crate::subagents::test_support::delegation_record(
            "agent-child",
            mimir_types::SubagentRunStatus::Completed,
        ),
    ]);
    let root = fixture.messages(&[Message::user("root entry")]).await;
    let root_cut = fixture.cut().await;
    let child = fixture
        .controller
        .child_journals()
        .append_entries(
            "agent-child",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::user("child entry"))],
        )
        .await
        .unwrap()
        .entry_ids;
    let child_cut = api::JournalCut {
        journal: api::JournalRef::Child("agent-child".into()),
        leaf: Some(child[0].clone()),
    };

    fixture.chunk(&root_cut, &root[0], 0, 16).await.unwrap();
    let foreign = api::JournalCut {
        journal: api::JournalRef::Child("agent-child".into()),
        leaf: root_cut.leaf.clone(),
    };
    assert!(matches!(
        fixture.chunk(&foreign, &root[0], 0, 16).await,
        Err(SessionError::NotFound(_))
    ));
    let bytes = fixture.rebuild(&child_cut, &child[0], 64).await;
    assert!(String::from_utf8(bytes).unwrap().contains("child entry"));

    let gone = api::JournalCut {
        journal: api::JournalRef::Child("agent-gone".into()),
        leaf: child_cut.leaf.clone(),
    };
    fixture
        .controller
        .entry_cache
        .store(key(&gone, &child[0]), Arc::new(b"stale".to_vec()));
    assert!(matches!(
        fixture.chunk(&gone, &child[0], 0, 16).await,
        Err(SessionError::NotFound(_))
    ));
    fixture.close().await;
}

#[tokio::test]
async fn a_retired_controller_drops_and_refuses_cached_bytes() {
    let fixture = Fixture::new();
    let journal = fixture.messages(&[Message::user("retiring")]).await;
    let cut = fixture.cut().await;
    fixture.chunk(&cut, &journal[0], 0, 16).await.unwrap();
    assert!(fixture.cached(&cut, &journal[0]).is_some());
    fixture.controller.retire();
    assert!(fixture.cached(&cut, &journal[0]).is_none());
    assert!(matches!(
        fixture.chunk(&cut, &journal[0], 0, 16).await,
        Err(SessionError::Closed)
    ));
    fixture
        .controller
        .entry_cache
        .store(key(&cut, &journal[0]), Arc::new(b"stale".to_vec()));
    assert!(
        matches!(
            fixture.chunk(&cut, &journal[0], 0, 16).await,
            Err(SessionError::Closed)
        ),
        "retirement refuses a read before the cache is consulted"
    );
    fixture.close().await;
}

#[tokio::test]
async fn entries_retain_up_to_the_cache_budget_and_larger_ones_stay_exact() {
    let fixture = Fixture::new();
    let probe = fixture.messages(&[Message::user("x")]).await;
    let cut = fixture.cut().await;
    let total = fixture.chunk(&cut, &probe[0], 0, 1).await.unwrap().total;
    let overhead = usize::try_from(total).unwrap() - 1;
    let at_budget = MAX_CACHED_ENTRY_BYTES - overhead;
    let ids = fixture
        .messages(&[
            Message::user("x".repeat(at_budget)),
            Message::user("x".repeat(at_budget + 1)),
        ])
        .await;
    let cut = fixture.cut().await;

    let exact = fixture.chunk(&cut, &ids[0], 0, 1).await.unwrap();
    assert_eq!(exact.total, MAX_CACHED_ENTRY_BYTES as u64);
    assert!(fixture.cached(&cut, &ids[0]).is_some());

    let over = fixture.chunk(&cut, &ids[1], 0, 1).await.unwrap();
    assert_eq!(over.total, MAX_CACHED_ENTRY_BYTES as u64 + 1);
    assert!(
        fixture.cached(&cut, &ids[1]).is_none(),
        "an entry above the budget is never retained"
    );
    let tail = fixture
        .chunk(&cut, &ids[1], over.total - 4, 4 * 1024 * 1024)
        .await
        .unwrap();
    // Encode the public entry contract, including its optional answer field,
    // rather than assuming that the nested message ends the JSON object.
    let expected = serde_json::to_vec(&api::DisplayEntry {
        id: ids[1].clone(),
        item: api::DisplayItem::Message(
            crate::agent::guest_interception_codec::message_to_wit(&Message::user(
                "x".repeat(at_budget + 1),
            ))
            .unwrap(),
        ),
        answer: None,
    })
    .unwrap();
    assert_eq!(tail.offset, over.total - 4);
    assert_eq!(tail.total, expected.len() as u64);
    assert_eq!(tail.bytes, expected[expected.len() - 4..]);
    assert_eq!(
        fixture.rebuild(&cut, &ids[1], 4 * 1024 * 1024).await,
        expected,
        "uncached chunks rebuild every byte of the public entry"
    );
    assert!(fixture.cached(&cut, &ids[1]).is_none());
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
