use std::path::Path;

use cersei_types::{PlanDeliveryStage, PlanProposal, PlanTab};

use super::PlanStore;
use super::frontmatter::{normalize_markdown, slug_for_prompt, strip_timestamp_prefix};
use super::markdown::{parse_sections, submitted_plan_markdown};

fn assert_timestamped_slug(slug: &str, plan_slug: &str) {
    assert_eq!(strip_timestamp_prefix(slug), plan_slug);
    assert_eq!(slug.len(), 20 + plan_slug.len());
}

#[test]
fn normalize_replaces_frontmatter_with_session_id() {
    let markdown = "---\nsessionId: old\n---\n\n# Requirements\nBody";

    let normalized = normalize_markdown("session-new", markdown);

    assert!(normalized.starts_with("---\nsessionId: session-new\n---"));
    assert!(normalized.contains("# Requirements\nBody"));
    assert!(!normalized.contains("sessionId: old"));
}

fn parses_top_level_headings_into_sections() {
    let sections = parse_sections("# Requirements\nA\n## Detail\nB\n# Testing\nC");

    assert_eq!(sections.len(), 2);
    assert_eq!(sections[0].title, "Requirements");
    assert!(sections[0].body.contains("## Detail"));
    assert_eq!(sections[1].title, "Testing");
}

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

fn supports_headingless_plan_body() {
    let sections = parse_sections("Do this first.");

    assert_eq!(sections.len(), 1);
    assert_eq!(sections[0].title, "Plan");
    assert_eq!(sections[0].body, "Do this first.");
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
fn plan_document_parser_fixtures() {
    let cases: [(&str, fn()); 6] = [
        (
            "parses_top_level_headings_into_sections",
            parses_top_level_headings_into_sections,
        ),
        (
            "parses_saved_submitted_plan_without_duplicate_section_tabs",
            parses_saved_submitted_plan_without_duplicate_section_tabs,
        ),
        (
            "plain_section_labels_remain_one_plan_body",
            plain_section_labels_remain_one_plan_body,
        ),
        (
            "supports_headingless_plan_body",
            supports_headingless_plan_body,
        ),
        (
            "submitted_plan_markdown_demotes_nested_top_level_headings",
            submitted_plan_markdown_demotes_nested_top_level_headings,
        ),
        (
            "submitted_plan_markdown_strips_plain_repeated_heading",
            submitted_plan_markdown_strips_plain_repeated_heading,
        ),
    ];
    for (label, run) in cases {
        assert!(
            std::panic::catch_unwind(run).is_ok(),
            "plan-document-parser-fixtures case `{label}` failed"
        );
    }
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
    assert!(!document.markdown.contains("status:"));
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

    assert_timestamped_slug(&document.slug, "structured-plan");
    assert_timestamped_slug(&other_session_document.slug, "structured-plan-2");
    assert_eq!(
        document.path.file_name().and_then(|name| name.to_str()),
        Some(format!("{}.md", document.slug).as_str())
    );
    assert_eq!(
        other_session_document
            .path
            .file_name()
            .and_then(|name| name.to_str()),
        Some(format!("{}.md", other_session_document.slug).as_str())
    );
    assert_ne!(document.path, other_session_document.path);
    assert!(document.markdown.contains("sessionId: session-a"));
    assert!(!document.markdown.contains("status:"));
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
fn save_submitted_uses_available_artifact_when_slug_exists() {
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

    let replacement = store
        .save_submitted("session-a", &plan)
        .expect("review-pending plan should use a new artifact");

    assert_timestamped_slug(&original.slug, "repeat-plan");
    assert_timestamped_slug(&replacement.slug, "repeat-plan-2");
    assert_ne!(replacement.path, original.path);
    assert!(!replacement.markdown.contains("status:"));
    let original_slug = original.slug.clone();
    let original = store
        .load("session-a", &original_slug)
        .expect("original plan should load")
        .expect("original plan should still exist");
    assert_eq!(original.slug, original_slug);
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
    assert!(document.markdown.contains("# Requirements\nCurrent"));
}

#[test]
fn plan_loads_only_by_known_artifact() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = PlanStore::for_cwd(tempdir.path());
    store
        .save(
            "session-a",
            "session-a-current-plan",
            "# Requirements\nCurrent",
        )
        .expect("plan should save");

    let loaded = store
        .load("session-a", "session-a-current-plan")
        .expect("plan load should succeed")
        .expect("known plan should load");
    assert!(loaded.markdown.contains("# Requirements\nCurrent"));
    assert!(!loaded.markdown.contains("status:"));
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

    let error = store
        .load("session-a", "session-a-current-plan")
        .expect_err("wrong-session plan should be rejected");

    assert!(
        error
            .to_string()
            .contains("invalid session identity metadata")
    );
}
#[test]
fn delete_for_session_removes_only_owned_plan_files() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = PlanStore::for_cwd(tempdir.path());
    let owned = store
        .save("session-a", "owned", "# Requirements\nOwned")
        .expect("owned plan should save");
    let sibling = store
        .save("session-b", "sibling", "# Requirements\nSibling")
        .expect("sibling plan should save");

    assert_eq!(store.delete_for_session("session-a").expect("delete"), 1);
    assert!(!owned.path.exists());
    assert!(sibling.path.exists());
    assert_eq!(
        store.delete_for_session("session-a").expect("idempotent"),
        0
    );
}
