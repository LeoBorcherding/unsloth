//! Cold reads restore public tool output the way the host's own transcript
//! does, without touching saved model content.
use std::path::{Path, PathBuf};

use super::*;
use mimir_types::{DisplayContent, ImageSource, ToolResultContent};

const MODEL: &str = "bounded head …[truncated]\n[full output saved as a raw artifact]";

fn artifact_root(fixture: &Fixture) -> PathBuf {
    fixture.controller.tool_output_artifact_dir.clone().unwrap()
}

fn projection(
    raw_len: usize,
    artifact: Option<mimir_agent::RawOutputArtifact>,
) -> mimir_agent::ToolOutputProjection {
    mimir_agent::ToolOutputProjection {
        display: mimir_agent::ToolDisplayProjection {
            text: String::new(),
            availability: if artifact.is_some() {
                mimir_agent::ToolDisplayAvailability::RawArtifactPreferred
            } else {
                mimir_agent::ToolDisplayAvailability::CanonicalMessage
            },
        },
        model_text: MODEL.into(),
        raw_artifact: artifact,
        reductions: vec![mimir_agent::OutputReduction::new(
            mimir_agent::OutputReductionKind::GenericExcerpt,
            "hard-excerpt",
            "hard per-result safety bound",
            raw_len,
            MODEL.len(),
            true,
        )],
        retention: mimir_agent::ToolRetentionFacts {
            shell: None,
            source_reads: Vec::new(),
            file_changes: Vec::new(),
            retrieval: None,
            failure: mimir_agent::ToolFailureFacts {
                is_error: false,
                retry_policy: "none".into(),
                critical_lines: Vec::new(),
            },
        },
    }
}

/// Saves `raw` as a verified raw artifact under `root`; returns the tool
/// result details that reference it and the artifact's path.
fn artifact_details(root: &Path, raw: &str) -> (serde_json::Value, PathBuf) {
    let digest = mimir_tools::file_context::sha256_hex(raw.as_bytes());
    let relative = format!("artifacts/tool-output/{}/{}.txt", &digest[..2], digest);
    let full = root.join(&relative);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(&full, raw).unwrap();
    let artifact = mimir_agent::RawOutputArtifact {
        path: relative,
        sha256: digest,
        bytes: raw.len() as u64,
        publication_id: String::new(),
    };
    let mut details = serde_json::Value::Null;
    projection(raw.len(), Some(artifact)).write_to_details(&mut details);
    (details, full)
}

fn tool_result(details: serde_json::Value, display: Vec<DisplayContent>) -> Message {
    let mut message = Message::tool_result_with_details(
        "call-1",
        "shell",
        ToolResultContent::Text(MODEL.into()),
        false,
        details,
    );
    let Message::ToolResult(result) = &mut message else {
        unreachable!()
    };
    result.display_content = display;
    message
}

fn raw_output(bytes: usize) -> String {
    use std::fmt::Write as _;
    let mut raw = String::new();
    let mut line = 0;
    while raw.len() < bytes {
        writeln!(raw, "output line {line:07} ünïcödé").unwrap();
        line += 1;
    }
    raw
}

/// Every public display list under an encoded entry, in order.
fn displays(value: &serde_json::Value) -> Vec<serde_json::Value> {
    let mut found = Vec::new();
    match value {
        serde_json::Value::Object(map) => {
            for (key, inner) in map {
                if key == "display_content" {
                    found.push(inner.clone());
                } else {
                    found.extend(displays(inner));
                }
            }
        }
        serde_json::Value::Array(items) => items.iter().for_each(|i| found.extend(displays(i))),
        _ => {}
    }
    found
}

fn wit_display(blocks: Vec<DisplayContent>) -> serde_json::Value {
    let message = crate::agent::guest_interception_codec::message_to_wit(&tool_result(
        serde_json::Value::Null,
        blocks,
    ))
    .unwrap();
    displays(&serde_json::to_value(message).unwrap()).remove(0)
}

/// The encoded entry `id` on `cut`, read through pages and, when oversized,
/// rebuilt from bounded chunks.
async fn entry(fixture: &Fixture, cut: &api::JournalCut, id: &str) -> serde_json::Value {
    let page = fixture
        .page(cut, api::EntryAnchor::Latest, 64, 1024 * 1024)
        .await
        .unwrap();
    for entry in &page.entries {
        match entry {
            api::PageEntry::Entry(entry) if entry.id == id => {
                return serde_json::to_value(entry).unwrap();
            }
            api::PageEntry::Oversized(header) if header.id == id => {
                let rows: serde_json::Value =
                    serde_json::from_slice(&fixture.content(cut, id).await.unwrap()).unwrap();
                let raw = read_cut(&fixture.controller, cut, |snapshot| {
                    let saved = snapshot
                        .entries
                        .iter()
                        .find(|entry| entry.entry_id == id)
                        .unwrap()
                        .materialize();
                    display_entry(
                        &saved,
                        super::super::artifact_root(&fixture.controller, &cut.journal).as_deref(),
                    )
                })
                .await
                .unwrap();
                assert_eq!(rows[0]["kind"], "tool");
                assert!(!rows[0]["tool"]["output"].as_str().unwrap().is_empty());
                return serde_json::to_value(raw).unwrap();
            }
            _ => {}
        }
    }
    panic!("{id} is not on the cut");
}

#[tokio::test]
async fn cold_reads_restore_artifact_backed_output_whole_for_the_root_and_owned_children() {
    let fixture = Fixture::new();
    let root = artifact_root(&fixture);
    let large = raw_output(10 * 1024 * 1024 + 4096);
    let (details, _) = artifact_details(&root, &large);
    let journal = fixture
        .messages(&[Message::user("run it"), tool_result(details, Vec::new())])
        .await;
    let cut = fixture.cut().await;
    let page = fixture
        .page(&cut, api::EntryAnchor::Latest, 8, 1024 * 1024)
        .await
        .unwrap();
    assert!(
        matches!(&page.entries[1], api::PageEntry::Oversized(h) if h.bytes > large.len() as u64),
        "the restored entry is sized with its full output"
    );
    let restored = entry(&fixture, &cut, &journal[1]).await;
    assert_eq!(
        displays(&restored),
        vec![wit_display(vec![DisplayContent::text(large.clone())])],
        "the exact artifact, with no display bound applied again"
    );
    assert!(
        restored
            .to_string()
            .contains("[full output saved as a raw artifact]")
    );
    let public: serde_json::Value =
        serde_json::from_slice(&fixture.content(&cut, &journal[1]).await.unwrap()).unwrap();
    assert_eq!(public[0]["tool"]["output"], large);
    assert!(!public.to_string().contains("model_text"));
    let saved = fixture
        .controller
        .memory
        .resume_session(&fixture.controller.session_id)
        .await
        .unwrap();
    let mimir_memory::SessionDisplayItem::Message(Message::ToolResult(saved)) =
        &saved.display_items[1].item
    else {
        panic!()
    };
    assert!(saved.display_content.is_empty(), "the journal is unchanged");

    fixture.controller.subagents().restore(vec![
        crate::subagents::test_support::delegation_record(
            "agent-child",
            mimir_types::SubagentRunStatus::Completed,
        ),
    ]);
    let child_raw = raw_output(300 * 1024);
    let child_root =
        crate::session::subagent_tool_output_artifact_dir(&root, "agent-child").unwrap();
    let (child_details, _) = artifact_details(&child_root, &child_raw);
    let child_journal = fixture
        .controller
        .child_journals()
        .append_entries(
            "agent-child",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(Message::user("child brief")),
                SessionAppendItem::Message(tool_result(child_details, Vec::new())),
            ],
        )
        .await
        .unwrap()
        .entry_ids;
    let child_cut = fixture.controller.view_children().await.unwrap()[0]
        .cut
        .clone()
        .unwrap();
    let child = entry(&fixture, &child_cut, &child_journal[1]).await;
    assert_eq!(
        displays(&child),
        vec![wit_display(vec![DisplayContent::text(child_raw)])],
        "a child's output restores from its own artifact subtree"
    );
    fixture.close().await;
}

#[tokio::test]
async fn a_nonempty_public_display_list_stays_as_it_is() {
    let fixture = Fixture::new();
    let root = artifact_root(&fixture);
    let raw = raw_output(64 * 1024);
    let lists = [
        vec![DisplayContent::Image {
            source: ImageSource::base64("image/png", "aGk=", None),
        }],
        vec![DisplayContent::ResourceText {
            uri: "file:///report.txt".into(),
            mime_type: Some("text/plain".into()),
            text: "public report".into(),
        }],
        vec![DisplayContent::Audio {
            data: "AAAA".into(),
            mime_type: "audio/wav".into(),
        }],
    ];
    let mut messages = Vec::new();
    for list in &lists {
        let (details, _) = artifact_details(&root, &raw);
        messages.push(tool_result(details, list.clone()));
    }
    let journal = fixture.messages(&messages).await;
    let cut = fixture.cut().await;
    for (id, list) in journal.iter().zip(lists) {
        let read = entry(&fixture, &cut, id).await;
        assert_eq!(displays(&read), vec![wit_display(list)]);
        assert!(
            !read.to_string().contains("output line"),
            "no artifact text"
        );
    }
    fixture.close().await;
}

#[tokio::test]
async fn a_lost_or_corrupt_artifact_shows_the_bounded_projection_with_an_explicit_notice() {
    let fixture = Fixture::new();
    let root = artifact_root(&fixture);
    let (missing, missing_path) = artifact_details(&root, &raw_output(300 * 1024));
    let (corrupt, corrupt_path) = artifact_details(&root, &raw_output(310 * 1024));
    std::fs::remove_file(missing_path).unwrap();
    std::fs::write(corrupt_path, "corrupt").unwrap();
    let journal = fixture
        .messages(&[
            tool_result(missing, Vec::new()),
            tool_result(corrupt, Vec::new()),
        ])
        .await;
    let cut = fixture.cut().await;
    let expected = wit_display(vec![
        DisplayContent::text(MODEL),
        DisplayContent::text(super::super::ARTIFACT_UNAVAILABLE),
    ]);
    for id in &journal {
        assert_eq!(
            displays(&entry(&fixture, &cut, id).await),
            vec![expected.clone()]
        );
    }
    fixture.close().await;
}

#[tokio::test]
async fn compaction_messages_restore_their_tool_output_too() {
    let fixture = Fixture::new();
    let root = artifact_root(&fixture);
    let first = fixture.messages(&[Message::user("before")]).await.remove(0);
    let source_revision = fixture
        .controller
        .memory
        .session_revision(&fixture.controller.session_id)
        .await
        .unwrap();
    let raw = raw_output(280 * 1024);
    let (details, _) = artifact_details(&root, &raw);
    let journal = fixture
        .append(&[SessionAppendItem::Compaction(SessionCompaction {
            trigger: SessionCompactionTrigger::Manual,
            source_revision,
            source_boundary: first,
            usage: mimir_types::Usage::default(),
            messages: vec![Message::user("summary"), tool_result(details, Vec::new())],
        })])
        .await;
    let cut = fixture.cut().await;
    let compaction = entry(&fixture, &cut, &journal[0]).await;
    assert_eq!(
        displays(&compaction),
        vec![wit_display(vec![DisplayContent::text(raw)])]
    );
    fixture.close().await;
}

#[tokio::test]
async fn results_whose_content_is_their_display_are_unchanged() {
    let fixture = Fixture::new();
    let mut canonical = serde_json::Value::Null;
    projection(MODEL.len(), None).write_to_details(&mut canonical);
    let journal = fixture
        .messages(&[
            tool_result(serde_json::Value::Null, Vec::new()),
            tool_result(canonical, Vec::new()),
        ])
        .await;
    let cut = fixture.cut().await;
    let empty = wit_display(Vec::new());
    for id in &journal {
        assert_eq!(
            displays(&entry(&fixture, &cut, id).await),
            vec![empty.clone()]
        );
    }
    fixture.close().await;
}

/// `cargo test -p mimir-cli --bin mimir artifact_backed_chunk_scan_timing -- --ignored --nocapture`
#[tokio::test]
#[ignore = "timing harness"]
async fn artifact_backed_chunk_scan_timing() {
    let fixture = Fixture::new();
    let (details, _) = artifact_details(&artifact_root(&fixture), &raw_output(10 * 1024 * 1024));
    let journal = fixture.messages(&[tool_result(details, Vec::new())]).await;
    let cut = fixture.cut().await;
    let started = std::time::Instant::now();
    let rebuilt = fixture.content(&cut, &journal[0]).await.unwrap();
    println!(
        "{} public bytes restored from the artifact, {:?}",
        rebuilt.len(),
        started.elapsed()
    );
    fixture.close().await;
}
