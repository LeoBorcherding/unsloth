use std::fmt::Write as _;

use mimir_types::{PlanArtifactIdentity, PlanProposal};

use super::frontmatter::{normalize_markdown, slug_for_prompt};
use super::{PlanArtifactSnapshot, PlanDocument, PlanStore};

/// The Markdown of a minimal proposed plan titled `name`.
pub(crate) fn plan_markdown(name: &str) -> String {
    format!(
        "# {name}\n\n## Requirements\n\nShip the requested behavior.\n\n## Delivery Plan\n\n### 1. Verify\n\nImplement and run focused tests.\n"
    )
}

pub(crate) fn proposal(name: &str) -> PlanProposal {
    PlanProposal::from_markdown(&plan_markdown(name)).unwrap()
}

/// Renders a structured plan as the Markdown a model would propose.
pub(crate) fn markdown_for(plan: &PlanProposal) -> String {
    let mut markdown = format!("# {}\n", plan.name);
    for tab in &plan.tabs {
        let _ = write!(markdown, "\n## {}\n\n{}\n", tab.title, tab.body);
    }
    if !plan.delivery_steps.is_empty() {
        markdown.push_str("\n## Delivery Plan\n");
        for (index, stage) in plan.delivery_steps.iter().enumerate() {
            let _ = write!(
                markdown,
                "\n### {}. {}\n\n{}\n",
                index + 1,
                stage.title,
                stage.body
            );
        }
    }
    markdown
}

/// The event the agent emits for a proposed plan.
pub(crate) fn proposed(
    id: impl Into<String>,
    session_id: impl Into<String>,
    plan: &PlanProposal,
) -> mimir_agent::events::PlanEvent {
    mimir_agent::events::PlanEvent::Proposed {
        id: id.into(),
        session_id: session_id.into(),
        markdown: markdown_for(plan),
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
fn proposed_markdown_round_trips_through_save_load_and_copy() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let body = "Implement the change.\n\n1. Nested task\n   Continuation\n\n```markdown\n### Not a stage\n## Not a section\n```\n\n[Verify](https://example.com)";
    let stages = (1..=12)
        .map(|index| format!("### {index}. Build {index}\n\n{body}"))
        .collect::<Vec<_>>()
        .join("\n\n");
    let markdown = format!(
        "# Long Exact Display Name\n\n## Technical Design\n\nKeep this example.\n\n```md\n## Not a section\n```\n\n## Delivery Plan\n\n{stages}\n"
    );
    let fresh = store.save_proposed("session-a", &markdown).unwrap();
    let loaded = reload(&fresh);
    let copied = store.copy_for_session("session-b", &loaded).unwrap();
    let cold_copy = reload(&copied);
    assert_eq!(fresh.proposal, loaded.proposal);
    for document in [&fresh, &loaded, &copied, &cold_copy] {
        let plan = &document.proposal;
        assert_eq!(plan.name, "Long Exact Display Name");
        assert_eq!(plan.tabs.len(), 1);
        assert_eq!(plan.tabs[0].title, "Technical Design");
        assert_eq!(
            plan.tabs[0].body,
            "Keep this example.\n\n```md\n## Not a section\n```"
        );
        assert_eq!(plan.delivery_steps.len(), 12);
        for (index, stage) in plan.delivery_steps.iter().enumerate() {
            assert_eq!(stage.title, format!("Build {}", index + 1));
            assert_eq!(stage.body, body);
        }
        let titles = document
            .sections
            .iter()
            .map(|section| section.title.as_str())
            .collect::<Vec<_>>();
        assert_eq!(titles, ["Technical Design", "Delivery Plan"]);
    }
}

#[test]
fn save_proposed_writes_session_scoped_plan_file() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let markdown = plan_markdown("Structured plan");
    let document = store.save_proposed("session-a", &markdown).unwrap();
    let other = store.save_proposed("session-b", &markdown).unwrap();
    assert!(document.slug.ends_with("-structured-plan"));
    assert_eq!(other.slug, format!("{}-2", document.slug));
    assert_eq!(
        document.path,
        temp.path()
            .join(".mimir/plans")
            .join(format!("{}.md", document.slug))
    );
    assert_eq!(
        document.markdown,
        format!("---\nsessionId: session-a\n---\n\n{markdown}")
    );
    assert_eq!(document.proposal, proposal("Structured plan"));
    assert_eq!(document.sections.len(), 2);
    assert_eq!(document.sections[1].title, "Delivery Plan");
    assert_eq!(reload(&document).identity(), document.identity());
    assert!(other.path.exists());
}

#[test]
fn save_revision_keeps_identity_and_path_and_adopts_the_new_title() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let name = "Exact display name with Capitals and spaces, well beyond the sixty-four character filename limit";
    let original = store
        .save_proposed("session-a", &plan_markdown(name))
        .unwrap();
    let collision = store
        .save_proposed("session-a", &plan_markdown(name))
        .unwrap();
    assert_eq!(collision.display_name(), name);
    let identity = PlanArtifactIdentity::new("stable-id-not-the-slug", &original.slug, name);
    let snapshot = store.artifact_snapshot("session-a", &identity);
    let loaded = PlanStore::load_artifact(&snapshot).unwrap().unwrap();
    assert_eq!(loaded.identity(), identity);
    assert_eq!(PlanArtifactSnapshot::from_document(&loaded), snapshot);
    assert_eq!(reload(&collision).display_name(), name);
    let updated = store
        .save_revision(&loaded, &plan_markdown("Renamed Exact Display Name"))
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
        .save_proposed("session-a", &plan_markdown("Exact Display Name"))
        .unwrap();
    let edited = "---\nsessionId: session-a\n---\n\n# Exact Display Name\n\n## Requirements\n\nHand-edited  spacing.\n\n## Delivery Plan\n\n1. Build\n   Body with  spaces.\n\n   - nested\n     text\n";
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
    assert_eq!(copied.proposal.delivery_steps[0].title, "Build");
}

#[test]
fn load_is_read_only_and_distinguishes_availability_and_ownership() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let document = store
        .save_proposed("session-a", &plan_markdown("Exact name"))
        .unwrap();
    let snapshot = PlanArtifactSnapshot::from_document(&document);
    for body in ["", "## Summary\n---"] {
        let markdown = normalize_markdown("session-a", body);
        std::fs::write(&document.path, &markdown).unwrap();
        let error = PlanStore::load_artifact(&snapshot).unwrap_err();
        assert!(
            error.to_string().contains("invalid body"),
            "{body}: {error}"
        );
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
    assert!(error.to_string().contains("could not read file"));
}

#[test]
fn empty_proposal_is_rejected_before_writing() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    assert!(store.save_proposed("session-a", "## Summary\n---").is_err());
    assert!(!temp.path().join(".mimir/plans").exists());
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
