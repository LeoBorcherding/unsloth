use mimir_types::{PlanArtifactIdentity, PlanDeliveryStage, PlanProposal, PlanTab};

use super::frontmatter::{normalize_markdown, slug_for_prompt};
use super::markdown::submitted_plan_markdown;
use super::{PlanArtifactSnapshot, PlanDocument, PlanStore};

pub(crate) fn proposal(name: &str) -> PlanProposal {
    PlanProposal {
        name: name.into(),
        tabs: vec![PlanTab {
            title: "Requirements".into(),
            body: "Ship the requested behavior.".into(),
        }],
        delivery_steps: vec![PlanDeliveryStage {
            title: "Verify".into(),
            body: "Implement and run focused tests.".into(),
        }],
    }
}

fn reload(document: &PlanDocument) -> PlanDocument {
    PlanStore::load_artifact(&PlanArtifactSnapshot::from_document(document))
        .unwrap()
        .unwrap()
}

#[test]
fn normalize_replaces_frontmatter_with_session_id() {
    let normalized = normalize_markdown(
        "session-new",
        "---\nsessionId: old\n---\n\n# Requirements\nBody",
    );
    assert!(normalized.starts_with("---\nsessionId: session-new\n---"));
    assert!(normalized.contains("# Requirements\nBody"));
    assert!(!normalized.contains("sessionId: old"));
    assert!(!normalize_markdown("session-a", "").contains("# Requirements"));
}

#[test]
fn slug_uses_prompt_words() {
    assert_eq!(
        slug_for_prompt("Build Plan Mode + Shell Mode!"),
        "build-plan-mode-shell-mode"
    );
    assert_eq!(slug_for_prompt("!!!"), "plan");
}

#[test]
fn submitted_plan_markdown_uses_tabs_and_delivery_stages() {
    let plan = proposal("Structured plan");
    let markdown = submitted_plan_markdown(&plan);
    assert!(markdown.contains("# Requirements\n\nShip the requested behavior."));
    assert!(markdown.contains("# Delivery Plan\n1. Verify\n   Implement and run focused tests."));
}

#[test]
fn repeated_tab_headings_normalize_without_rewriting_fenced_examples() {
    let mut plan = proposal("Structured plan");
    plan.tabs = vec![
        PlanTab {
            title: "Requirements".into(),
            body: "# Feature Requirements\nShip it.\n\n```md\n# Example heading\n```".into(),
        },
        PlanTab {
            title: "Technical Design".into(),
            body: "Technical Design\nUpdate the renderer.".into(),
        },
        PlanTab {
            title: "Testing".into(),
            body: "Feature Testing\nRun focused tests.".into(),
        },
    ];
    let markdown = submitted_plan_markdown(&plan);
    assert!(markdown.contains("# Feature Requirements\n\nShip it."));
    assert!(markdown.contains("```md\n# Example heading\n```"));
    assert!(markdown.contains("# Technical Design\n\nUpdate the renderer."));
    assert!(markdown.contains("# Feature Testing\n\nRun focused tests."));
    let parsed = mimir_tools::submit::proposal_from_markdown(&markdown, &plan.name).unwrap();
    assert_eq!(parsed.tabs.len(), 3);
    assert_eq!(
        parsed.tabs[0].body,
        "Ship it.\n\n```md\n# Example heading\n```"
    );
}

#[test]
fn canonical_codec_preserves_nested_stage_bodies_and_display_titles() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let body = "Implement the change.\n\n1. Nested task\n   Continuation\n\n```markdown\n1. Not a stage\n# Not a section\n```\n\n# Stage heading\n[Verify](https://example.com)";
    let plan = PlanProposal {
        name: "Long Exact Display Name".into(),
        tabs: vec![PlanTab {
            title: "Technical\nDesign".into(),
            body: "Keep this example.\n\n```md\n# Not a section\n```".into(),
        }],
        delivery_steps: (1..=12)
            .map(|index| PlanDeliveryStage {
                title: format!("Build {index}\nand verify"),
                body: body.into(),
            })
            .collect(),
    };
    let original = plan.clone();
    let fresh = store.save_submitted("session-a", &plan).unwrap();
    let loaded = reload(&fresh);
    let copied = store.copy_for_session("session-b", &loaded).unwrap();
    let cold_copy = reload(&copied);
    assert_eq!(
        plan, original,
        "serialization must not mutate structured values"
    );
    assert_eq!(
        fresh.proposal, original,
        "fresh/headless values must stay structured"
    );
    for document in [&loaded, &copied, &cold_copy] {
        assert!(document.proposal.is_reviewable());
        assert_eq!(document.proposal.tabs.len(), 1);
        assert_eq!(document.proposal.tabs[0].title, "Technical Design");
        assert_eq!(document.proposal.tabs[0].body, plan.tabs[0].body);
        assert_eq!(document.proposal.delivery_steps.len(), 12);
        for (index, stage) in document.proposal.delivery_steps.iter().enumerate() {
            assert_eq!(stage.title, format!("Build {} and verify", index + 1));
            assert_eq!(stage.body, body);
        }
        assert_eq!(
            crate::state::PlanReadyPreview::from_document(
                document,
                mimir_memory::PlanNoticeKind::Submitted
            ),
            crate::state::PlanReadyPreview::from_document(
                &fresh,
                mimir_memory::PlanNoticeKind::Submitted
            )
        );
    }
}

#[test]
fn canonical_codec_keeps_delivery_named_ordinary_tabs() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    for titles in [
        vec!["Delivery Plan"],
        vec!["Requirements", "Delivery Steps", "Delivery Plan"],
    ] {
        let mut plan = proposal("Display name");
        plan.tabs = titles
            .iter()
            .map(|title| PlanTab {
                title: (*title).into(),
                body: "Ordinary proposal content.".into(),
            })
            .collect();
        let fresh = store.save_submitted("session-a", &plan).unwrap();
        let loaded = reload(&fresh);
        assert_eq!(loaded.proposal, plan);
    }
}

#[test]
fn save_submitted_writes_session_scoped_plan_file() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let plan = proposal("Structured plan");
    let document = store.save_submitted("session-a", &plan).unwrap();
    let other = store.save_submitted("session-b", &plan).unwrap();
    assert!(document.slug.ends_with("-structured-plan"));
    assert_eq!(other.slug, format!("{}-2", document.slug));
    assert_eq!(
        document.path,
        temp.path()
            .join(".mimir/plans")
            .join(format!("{}.md", document.slug))
    );
    assert!(
        document
            .markdown
            .starts_with("---\nsessionId: session-a\n---\n")
    );
    assert!(!document.markdown.contains("status:"));
    assert_eq!(document.proposal, plan);
    assert_eq!(document.sections.len(), 2);
    assert_eq!(document.sections[1].title, "Delivery Plan");
    assert_eq!(reload(&document).identity(), document.identity());
    assert!(other.path.exists());
}

#[test]
fn save_submitted_document_preserves_known_identity_and_rename() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let name = "Exact display name with Capitals and spaces, well beyond the sixty-four character filename limit";
    let original = store.save_submitted("session-a", &proposal(name)).unwrap();
    let collision = store.save_submitted("session-a", &proposal(name)).unwrap();
    assert_eq!(collision.display_name(), name);
    let identity = PlanArtifactIdentity::new("stable-id-not-the-slug", &original.slug, name);
    let snapshot = store.artifact_snapshot("session-a", &identity);
    let loaded = PlanStore::load_artifact(&snapshot).unwrap().unwrap();
    assert_eq!(loaded.identity(), identity);
    assert_eq!(PlanArtifactSnapshot::from_document(&loaded), snapshot);
    assert_eq!(reload(&collision).display_name(), name);
    let updated = store
        .save_submitted_document(&loaded, &proposal("Renamed Exact Display Name"))
        .unwrap();
    assert_eq!(updated.path, loaded.path);
    assert_eq!(updated.slug, loaded.slug);
    assert_eq!(updated.identity().plan_id, identity.plan_id);
    assert_eq!(
        reload(&updated).display_name(),
        "Renamed Exact Display Name"
    );
    let mut no_mtime = updated.clone();
    no_mtime.modified_at = None;
    assert_eq!(
        PlanArtifactSnapshot::from_document(&no_mtime),
        PlanArtifactSnapshot::from_document(&updated)
    );
}

#[test]
fn fork_preserves_edited_raw_body_and_source_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let document = store
        .save_submitted("session-a", &proposal("Exact Display Name"))
        .unwrap();
    let edited = "---\nsessionId: session-a\n---\n\n# Requirements\n\nHand-edited  spacing.\n\n# Delivery Plan\n\n1. Build\n   Body with  spaces.\n\n   - nested\n     text\n";
    std::fs::write(&document.path, edited).unwrap();
    let copied = store.copy_for_session("session-b", &document).unwrap();
    assert_eq!(std::fs::read_to_string(&document.path).unwrap(), edited);
    assert_eq!(
        copied.markdown,
        edited.replacen("sessionId: session-a", "sessionId: session-b", 1)
    );
    assert_ne!(copied.identity().plan_id, document.identity().plan_id);
    assert_eq!(copied.display_name(), document.display_name());
    assert_eq!(reload(&copied).proposal, copied.proposal);
    assert!(
        mimir_tools::submit::proposal_from_markdown(&copied.markdown, &copied.display_name())
            .unwrap()
            .is_reviewable()
    );
}

#[test]
fn load_is_read_only_and_distinguishes_availability_and_ownership() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let document = store
        .save_submitted("session-a", &proposal("Exact name"))
        .unwrap();
    let snapshot = PlanArtifactSnapshot::from_document(&document);
    for body in [
        "",
        "headingless text",
        "# Requirements\n\n# Delivery Plan\n1. Build\n   Body",
        "# Delivery Plan\n1. Build\n   Body",
        "# Requirements\nText\n# Delivery Plan\n1. Build",
    ] {
        let markdown = normalize_markdown("session-a", body);
        std::fs::write(&document.path, &markdown).unwrap();
        let error = PlanStore::load_artifact(&snapshot).unwrap_err();
        assert!(error.is_invalid_body(), "{body}: {error}");
        assert!(error.to_string().contains(document.path.to_str().unwrap()));
        assert_eq!(std::fs::read_to_string(&document.path).unwrap(), markdown);
    }
    for metadata in [
        "sessionId: other",
        "sessionId: session-a\nstatus: review_pending",
        "sessionId:",
    ] {
        std::fs::write(
            &document.path,
            format!("---\n{metadata}\n---\ninvalid body"),
        )
        .unwrap();
        let error = PlanStore::load_artifact(&snapshot).unwrap_err();
        assert!(!error.is_invalid_body());
        assert!(
            error
                .to_string()
                .contains("invalid session identity metadata")
        );
    }
    std::fs::remove_file(&document.path).unwrap();
    assert!(PlanStore::load_artifact(&snapshot).unwrap().is_none());
    std::fs::create_dir(&document.path).unwrap();
    let error = PlanStore::load_artifact(&snapshot).unwrap_err();
    assert!(!error.is_invalid_body());
    assert!(error.to_string().contains("could not read file"));
}

#[test]
fn current_authoring_repair_does_not_require_literal_delivery_heading() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let document = store
        .save_submitted("session-a", &proposal("Exact name"))
        .unwrap();
    std::fs::write(
        &document.path,
        normalize_markdown(
            "session-a",
            "# Requirements\nNeed it.\n# Implementation\n## Build\nImplement and verify.",
        ),
    )
    .unwrap();
    let loaded = reload(&document);
    assert!(loaded.proposal.is_reviewable());
    assert_eq!(loaded.proposal.delivery_steps[0].title, "Build");
}

#[test]
fn invalid_structured_proposal_is_rejected_before_writing() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let mut plan = proposal("Invalid plan");
    plan.delivery_steps[0].body.clear();
    assert!(store.save_submitted("session-a", &plan).is_err());
    assert!(!temp.path().join(".mimir/plans").exists());
}

#[test]
fn delete_for_session_removes_only_owned_plan_files() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let owned = store
        .save_submitted("session-a", &proposal("Owned"))
        .unwrap();
    let sibling = store
        .save_submitted("session-b", &proposal("Sibling"))
        .unwrap();
    assert_eq!(store.delete_for_session("session-a").unwrap(), 1);
    assert!(!owned.path.exists());
    assert!(sibling.path.exists());
    assert_eq!(store.delete_for_session("session-a").unwrap(), 0);
}

/// A document for session `session-a` at `plan.md` with an identity of
/// (id, slug, title).
pub(crate) fn document(
    (id, slug, title): (&str, &str, &str),
    proposal: PlanProposal,
) -> super::PlanDocument {
    super::PlanDocument::from_proposal(
        "session-a".into(),
        mimir_types::PlanArtifactIdentity::new(id, slug, title),
        "plan.md".into(),
        None,
        String::new(),
        proposal,
    )
    .unwrap()
}
