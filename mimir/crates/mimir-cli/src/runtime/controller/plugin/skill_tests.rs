use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use mimir_tools::prompt_context::{
    PromptContextRegistry, PromptLayer, PromptOwner, SkillDescriptor,
};

use super::skill_descriptions;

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
        (
            PromptOwner::guest("dev.mimir.other", "activation"),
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
    assert_eq!(skills.len(), 3);
    assert_eq!(skills[0].name, "native");
    assert_eq!(
        skills[0].path.as_deref(),
        Some("/workspace/.mimir/skills/native/SKILL.md")
    );
    assert!(skills[0].bundled);
    for name in ["dev.mimir.fixture:lazy", "dev.mimir.other:lazy"] {
        let skill = skills.iter().find(|skill| skill.name == name).unwrap();
        assert_eq!(skill.description, "lazy description");
        assert_eq!(skill.path, None);
        assert!(!skill.bundled);
        assert!(snapshot.find_skill(&skill.name, None).is_some());
    }
    assert!(
        snapshot.find_skill("lazy", None).is_none(),
        "colliding short names are not canonical selections"
    );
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
    session.agent_dir = temp.path().join("agent");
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
