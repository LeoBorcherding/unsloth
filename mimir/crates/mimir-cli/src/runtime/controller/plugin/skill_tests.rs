use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use mimir_tools::prompt_context::{
    PromptContextRegistry, PromptLayer, PromptOwner, SkillDescriptor,
};

use super::{api, selected_skill_from_selection, skill_descriptions};

fn selection(range: api::TextRange) -> api::SkillSelection {
    api::SkillSelection {
        name: "plugin.example:review".into(),
        path: None,
        visible_text: "$plugin.example:review".into(),
        text_range: Some(range),
    }
}

#[test]
fn selected_skill_ranges_are_utf8_bytes_and_must_match_visible_text() {
    let text = "préfix $plugin.example:review suffix";
    let start = text.find('$').unwrap();
    let end = start + "$plugin.example:review".len();
    let skill = selected_skill_from_selection(
        text,
        selection(api::TextRange {
            start: start as u64,
            end: end as u64,
        }),
    )
    .unwrap();
    assert_eq!(skill.name(), "plugin.example:review");
    assert_eq!(skill.path(), None);
    assert_eq!(skill.text_range(), Some(&(start..end)));

    assert!(
        selected_skill_from_selection(
            text,
            selection(api::TextRange {
                start: 1,
                end: end as u64,
            }),
        )
        .unwrap_err()
        .contains("does not match")
    );
    assert!(
        selected_skill_from_selection(
            text,
            selection(api::TextRange {
                start: start as u64,
                end: (text.len() + 1) as u64,
            }),
        )
        .unwrap_err()
        .contains("does not match")
    );
}

#[tokio::test]
async fn catalog_projection_preserves_effective_identity_without_loading_bodies() {
    let registry = PromptContextRegistry::new();
    let loads = Arc::new(AtomicUsize::new(0));
    for (owner, name, path, bundled) in [
        (
            PromptOwner::native("mimir.test"),
            "native",
            Some("/workspace/.mimir/skills/native/SKILL.md".to_string()),
            true,
        ),
        (
            PromptOwner::guest("dev.mimir.fixture", "activation"),
            "lazy",
            None,
            false,
        ),
    ] {
        let loads = Arc::clone(&loads);
        registry
            .add_skill(
                owner,
                SkillDescriptor {
                    local_name: name.into(),
                    description: format!("{name} description"),
                    source_path: path,
                    bundled,
                    listing: mimir_tools::prompt_context::SkillListing::Listed,
                    layer: if name == "lazy" {
                        PromptLayer::Plugin
                    } else {
                        PromptLayer::Project
                    },
                    order: 0,
                },
                Arc::new(move |_, _| {
                    loads.fetch_add(1, Ordering::SeqCst);
                    Box::pin(async { Ok("body must stay lazy".into()) })
                }),
            )
            .unwrap();
    }

    let snapshot = registry.snapshot();
    let skills = skill_descriptions(&snapshot);
    assert_eq!(loads.load(Ordering::SeqCst), 0);
    assert_eq!(skills.len(), 2);
    assert_eq!(skills[0].name, "native");
    assert_eq!(
        skills[0].path.as_deref(),
        Some("/workspace/.mimir/skills/native/SKILL.md")
    );
    assert!(skills[0].bundled);
    assert_eq!(skills[1].name, "dev.mimir.fixture:lazy");
    assert_eq!(skills[1].description, "lazy description");
    assert_eq!(skills[1].path, None);
    assert!(!skills[1].bundled);
    assert_eq!(loads.load(Ordering::SeqCst), 0);
}

#[test]
fn catalog_projection_omits_untrusted_project_skills() {
    let temp = tempfile::tempdir().unwrap();
    let skill = temp.path().join(".mimir/skills/sdk-project-trust-fixture");
    std::fs::create_dir_all(&skill).unwrap();
    std::fs::write(
        skill.join("SKILL.md"),
        "---\nname: sdk-project-trust-fixture\ndescription: trust fixture\n---\nbody",
    )
    .unwrap();

    let mut session = crate::session::SessionConfig::with_id(temp.path(), "skill-trust");
    session.project_trusted = true;
    let trusted = crate::skills::prompt_context_registry_for_session(&session).snapshot();
    assert!(
        skill_descriptions(&trusted)
            .iter()
            .any(|skill| skill.name == "sdk-project-trust-fixture")
    );

    session.project_trusted = false;
    let untrusted = crate::skills::prompt_context_registry_for_session(&session).snapshot();
    assert!(
        skill_descriptions(&untrusted)
            .iter()
            .all(|skill| skill.name != "sdk-project-trust-fixture")
    );
}
