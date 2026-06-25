use std::path::Path;

use cersei_types::{PlanDeliveryStage, PlanProposal, PlanTab};

use super::frontmatter::{normalize_markdown, slug_for_prompt};
use super::markdown::{parse_sections, submitted_plan_markdown};
use super::{PlanStatus, PlanStore};

#[test]
fn normalize_replaces_frontmatter_with_session_id() {
    let markdown = "---\nsessionId: old\n---\n\n# Requirements\nBody";

    let normalized = normalize_markdown("session-new", PlanStatus::Pending, markdown);

    assert!(normalized.starts_with("---\nsessionId: session-new\nstatus: pending\n---"));
    assert!(normalized.contains("# Requirements\nBody"));
    assert!(!normalized.contains("sessionId: old"));
}

#[test]
fn parses_top_level_headings_into_sections() {
    let sections = parse_sections("# Requirements\nA\n## Detail\nB\n# Testing\nC");

    assert_eq!(sections.len(), 2);
    assert_eq!(sections[0].title, "Requirements");
    assert!(sections[0].body.contains("## Detail"));
    assert_eq!(sections[1].title, "Testing");
}

#[test]
fn parses_saved_submitted_plan_without_duplicate_section_tabs() {
    let markdown = r"# Requirements

# Auto-Dream Feature Requirements
Ship the requested behavior.

# Technical Design

# Auto-Dream Feature Technical Design
Update the plan pipeline.

# Testing and Validation

## Auto-Dream Feature Testing
Run focused tests.

# Delivery Plan
1. Implement parser fix
Keep submitted-plan sections stable after reload.";

    let sections = parse_sections(markdown);

    assert_eq!(
        sections
            .iter()
            .map(|section| section.title.as_str())
            .collect::<Vec<_>>(),
        vec![
            "Auto-Dream Feature Requirements",
            "Auto-Dream Feature Technical Design",
            "Auto-Dream Feature Testing",
            "Delivery Plan"
        ]
    );
    assert!(!sections[0].body.contains("Auto-Dream Feature Requirements"));
    assert!(
        !sections[1]
            .body
            .contains("Auto-Dream Feature Technical Design")
    );
    assert!(!sections[2].body.contains("Auto-Dream Feature Testing"));
    assert!(sections[0].body.contains("Ship the requested behavior."));
    assert!(sections[1].body.contains("Update the plan pipeline."));
    assert!(sections[2].body.contains("Run focused tests."));
}

#[test]
fn normalize_keeps_proposed_plan_text_literal() {
    let normalized = normalize_markdown(
        "session-a",
        PlanStatus::Pending,
        "Intro\n<proposed_plan>\n# Requirements\nShip it\n</proposed_plan>\nOutro",
    );

    assert!(normalized.contains("Intro"));
    assert!(normalized.contains("<proposed_plan>"));
    assert!(normalized.contains("# Requirements\nShip it"));
    assert!(normalized.contains("Outro"));
}

#[test]
fn plain_section_labels_remain_one_plan_body() {
    let plan = r"• Prior answer

Requirements
• Add configurable formatting.

Technical Design
Update FormatterOptions

Integration Steps
1. Register the tool.

Testing
• Schema test.

Delivery Steps
1. Verify compilation.";

    let sections = parse_sections(plan);

    assert_eq!(sections.len(), 1);
    assert_eq!(sections[0].title, "Plan");
    assert!(sections[0].body.contains("Technical Design"));
    assert!(sections[0].body.contains("FormatterOptions"));
}

#[test]
fn supports_headingless_plan_body() {
    let sections = parse_sections("Do this first.");

    assert_eq!(sections.len(), 1);
    assert_eq!(sections[0].title, "Plan");
    assert_eq!(sections[0].body, "Do this first.");
}

#[test]
fn slug_uses_prompt_words() {
    assert_eq!(
        slug_for_prompt("Build Plan Mode + Bash Mode!"),
        "build-plan-mode-bash-mode"
    );
    assert_eq!(slug_for_prompt("!!!"), "plan");
}

#[test]
fn submitted_plan_markdown_uses_tabs_and_delivery_stages() {
    let plan = PlanProposal {
        name: "Structured plan".to_string(),
        tabs: vec![
            PlanTab {
                title: "Requirements".to_string(),
                body: "Need it.".to_string(),
            },
            PlanTab {
                title: "Technical Design".to_string(),
                body: "Update `App.handle_agent_event()`.".to_string(),
            },
            PlanTab {
                title: "Testing".to_string(),
                body: "Run focused tests.".to_string(),
            },
        ],
        delivery_steps: vec![
            PlanDeliveryStage {
                title: "Wire tool".to_string(),
                body: "Add the structured event path.".to_string(),
            },
            PlanDeliveryStage {
                title: "Verify".to_string(),
                body: "Run focused tests.".to_string(),
            },
        ],
    };

    let markdown = submitted_plan_markdown(&plan);

    assert!(markdown.contains("# Requirements\n\nNeed it."));
    assert!(markdown.contains("# Technical Design\n\nUpdate"));
    assert!(markdown.contains("# Testing\n\nRun focused tests."));
    assert!(markdown.contains("# Delivery Plan"));
    assert!(markdown.contains("1. Wire tool\nAdd the structured event path."));
    assert!(markdown.contains("2. Verify\nRun focused tests."));
}

#[test]
fn submitted_plan_markdown_demotes_nested_top_level_headings() {
    let plan = PlanProposal {
        name: "Structured plan".to_string(),
        tabs: vec![PlanTab {
            title: "Requirements".to_string(),
            body: "# Auto-Dream Feature Requirements\nShip it.".to_string(),
        }],
        delivery_steps: vec![PlanDeliveryStage {
            title: "Verify".to_string(),
            body: "# Test Notes\nRun focused tests.".to_string(),
        }],
    };

    let markdown = submitted_plan_markdown(&plan);

    assert!(markdown.contains("# Auto-Dream Feature Requirements\n\nShip it."));
    assert!(markdown.contains("1. Verify\n## Test Notes"));
    assert!(!markdown.contains("\n# Auto-Dream Feature Requirements"));
    assert!(!markdown.contains("\n# Test Notes"));
}

#[test]
fn submitted_plan_markdown_strips_plain_repeated_heading() {
    let plan = PlanProposal {
        name: "Structured plan".to_string(),
        tabs: vec![
            PlanTab {
                title: "Technical Design".to_string(),
                body: "Technical Design\nUpdate the plan renderer.".to_string(),
            },
            PlanTab {
                title: "Testing".to_string(),
                body: "Auto-Dream Feature Testing\nRun focused tests.".to_string(),
            },
        ],
        delivery_steps: vec![PlanDeliveryStage {
            title: "Verify".to_string(),
            body: "Run focused tests.".to_string(),
        }],
    };

    let markdown = submitted_plan_markdown(&plan);

    assert!(markdown.contains("# Technical Design\n\nUpdate the plan renderer."));
    assert!(markdown.contains("# Auto-Dream Feature Testing\n\nRun focused tests."));
    assert!(!markdown.contains("# Technical Design\n\nTechnical Design"));
    assert!(!markdown.contains("# Auto-Dream Feature Testing\n\nAuto-Dream Feature Testing"));
}

#[test]
fn save_writes_under_mimir_plans() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = PlanStore::for_cwd(tempdir.path());

    let document = store
        .save("session-a", "my-plan", "# Requirements\nShip it.")
        .expect("plan should save");

    assert!(
        document
            .path
            .ends_with(Path::new(".mimir/plans/my-plan.md"))
    );
    assert!(document.markdown.contains("sessionId: session-a"));
    assert!(document.markdown.contains("status: pending"));
    assert!(document.path.exists());
}

#[test]
fn save_submitted_writes_session_scoped_plan_file() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = PlanStore::for_cwd(tempdir.path());
    let plan = PlanProposal {
        name: "Structured plan".to_string(),
        tabs: vec![
            PlanTab {
                title: "Requirements".to_string(),
                body: "Need it.".to_string(),
            },
            PlanTab {
                title: "Technical Design".to_string(),
                body: "Update `PlanStore::save_submitted()`.".to_string(),
            },
            PlanTab {
                title: "Testing".to_string(),
                body: "Run focused tests.".to_string(),
            },
        ],
        delivery_steps: vec![
            PlanDeliveryStage {
                title: "Save".to_string(),
                body: "Write the file.".to_string(),
            },
            PlanDeliveryStage {
                title: "Test".to_string(),
                body: "Verify the file exists.".to_string(),
            },
        ],
    };

    let document = store
        .save_submitted("session-a", &plan)
        .expect("structured plan should save");
    let other_session_document = store
        .save_submitted("session-b", &plan)
        .expect("second structured plan should save");

    assert_eq!(document.slug, "session-a-structured-plan");
    assert!(
        document
            .path
            .ends_with(Path::new(".mimir/plans/session-a-structured-plan.md"))
    );
    assert!(
        other_session_document
            .path
            .ends_with(Path::new(".mimir/plans/session-b-structured-plan.md"))
    );
    assert_ne!(document.path, other_session_document.path);
    assert!(document.markdown.contains("sessionId: session-a"));
    assert!(document.markdown.contains("status: pending"));
    assert!(document.markdown.contains("# Delivery Plan"));
    assert_eq!(document.proposal.as_ref(), Some(&plan));
    assert_eq!(document.sections[0].title, "Requirements");
    assert_eq!(document.sections[3].title, "Delivery Plan");
    assert!(document.sections[3].body.contains("1. Save"));
    assert!(document.path.exists());
    assert!(other_session_document.path.exists());
}

#[test]
fn save_submitted_document_preserves_existing_artifact_path() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = PlanStore::for_cwd(tempdir.path());
    let original = store
        .save_submitted(
            "session-a",
            &PlanProposal {
                name: "original-plan".to_string(),
                tabs: vec![PlanTab {
                    title: "Requirements".to_string(),
                    body: "Original requirements.".to_string(),
                }],
                delivery_steps: vec![
                    PlanDeliveryStage {
                        title: "First".to_string(),
                        body: "Do the first slice.".to_string(),
                    },
                    PlanDeliveryStage {
                        title: "Second".to_string(),
                        body: "Do the second slice.".to_string(),
                    },
                ],
            },
        )
        .expect("original plan should save");
    let refined = PlanProposal {
        name: "renamed-plan".to_string(),
        tabs: vec![PlanTab {
            title: "Requirements".to_string(),
            body: "Refined requirements.".to_string(),
        }],
        delivery_steps: vec![
            PlanDeliveryStage {
                title: "Patch".to_string(),
                body: "Apply the refined patch.".to_string(),
            },
            PlanDeliveryStage {
                title: "Verify".to_string(),
                body: "Run focused checks.".to_string(),
            },
        ],
    };

    let updated = store
        .save_submitted_document(&original, &refined)
        .expect("refined plan should save in place");

    assert_eq!(updated.path, original.path);
    assert_eq!(updated.slug, original.slug);
    assert!(updated.markdown.contains("Refined requirements."));
    assert!(!updated.path.ends_with("session-a-renamed-plan.md"));
}

#[test]
fn save_submitted_uses_new_artifact_when_previous_slug_exists() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = PlanStore::for_cwd(tempdir.path());
    let plan = PlanProposal {
        name: "repeat-plan".to_string(),
        tabs: vec![PlanTab {
            title: "Requirements".to_string(),
            body: "Pending requirements.".to_string(),
        }],
        delivery_steps: vec![
            PlanDeliveryStage {
                title: "Patch".to_string(),
                body: "Apply the patch.".to_string(),
            },
            PlanDeliveryStage {
                title: "Verify".to_string(),
                body: "Run focused checks.".to_string(),
            },
        ],
    };
    let original = store
        .save_submitted("session-a", &plan)
        .expect("original plan should save");
    store
        .accept(&original)
        .expect("original plan should become accepted");

    let replacement = store
        .save_submitted("session-a", &plan)
        .expect("new pending plan should save");

    assert_eq!(original.slug, "session-a-repeat-plan");
    assert_eq!(replacement.slug, "session-a-repeat-plan-2");
    assert_ne!(replacement.path, original.path);
    assert!(replacement.markdown.contains("status: pending"));
}

#[test]
fn latest_for_session_restores_newest_matching_frontmatter_plan() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = PlanStore::for_cwd(tempdir.path());

    store
        .save("session-a", "session-a-old-plan", "# Requirements\nOld")
        .expect("old plan should save");
    store
        .save(
            "session-b",
            "session-a-wrong-frontmatter",
            "# Requirements\nWrong",
        )
        .expect("wrong session plan should save");
    store
        .save("session-a", "session-a-z-new-plan", "# Requirements\nNew")
        .expect("new plan should save");
    store
        .save("session-a", "unscoped-plan", "# Requirements\nUnscoped")
        .expect("unscoped plan should save");

    let document = store
        .latest_for_session("session-a")
        .expect("plan lookup should succeed")
        .expect("matching plan should restore");

    assert_eq!(document.slug, "session-a-z-new-plan");
    assert!(document.markdown.contains("# Requirements\nNew"));
    assert_eq!(document.status, PlanStatus::Pending);
    assert!(document.proposal.is_none());
}

#[test]
fn load_restores_matching_session_slug() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = PlanStore::for_cwd(tempdir.path());

    store
        .save(
            "session-a",
            "session-a-current-plan",
            "# Requirements\nCurrent",
        )
        .expect("plan should save");

    let document = store
        .load("session-a", "session-a-current-plan")
        .expect("plan load should succeed")
        .expect("plan should load");

    assert_eq!(document.slug, "session-a-current-plan");
    assert_eq!(document.status, PlanStatus::Pending);
    assert!(document.markdown.contains("# Requirements\nCurrent"));
}

#[test]
fn accepted_plan_does_not_restore_as_pending() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = PlanStore::for_cwd(tempdir.path());
    let document = store
        .save(
            "session-a",
            "session-a-current-plan",
            "# Requirements\nCurrent",
        )
        .expect("plan should save");

    let accepted = store.accept(&document).expect("plan should be accepted");

    assert_eq!(accepted.status, PlanStatus::Accepted);
    assert!(accepted.markdown.contains("status: accepted"));
    assert!(
        store
            .load("session-a", "session-a-current-plan")
            .expect("accepted plan load should succeed")
            .is_none()
    );
    assert!(
        store
            .latest_for_session("session-a")
            .expect("latest lookup should succeed")
            .is_none()
    );

    let latest_accepted = store
        .latest_accepted_for_session("session-a")
        .expect("accepted lookup should succeed")
        .expect("accepted plan should be discoverable explicitly");
    assert_eq!(latest_accepted.status, PlanStatus::Accepted);
    assert!(latest_accepted.markdown.contains("# Requirements\nCurrent"));
}

#[test]
fn load_ignores_slug_with_wrong_session_frontmatter() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = PlanStore::for_cwd(tempdir.path());

    store
        .save(
            "session-b",
            "session-a-current-plan",
            "# Requirements\nWrong",
        )
        .expect("plan should save");

    let document = store
        .load("session-a", "session-a-current-plan")
        .expect("plan load should succeed");

    assert!(document.is_none());
}
