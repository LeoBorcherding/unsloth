use super::*;

fn input(name: &str, start: u64, end: u64) -> api::Input {
    api::Input {
        references: Vec::new(),
        text: "é @explore".into(),
        images: vec![],
        skills: vec![],
        subagent_mentions: vec![api::SubagentSelection {
            name: name.into(),
            text_range: api::TextRange { start, end },
        }],
    }
}

fn catalog(plan_eligible: bool) -> Vec<api::SubagentDescription> {
    vec![api::SubagentDescription {
        name: "explore".into(),
        description: "Native description".into(),
        plan_eligible,
    }]
}

#[test]
fn typed_subagent_mentions_resolve_native_context_without_launching() {
    let lowered = plugin_input(
        input("explore", 3, 11),
        &catalog(true),
        SessionMode::Plan,
        None,
    )
    .unwrap();
    assert_eq!(lowered.visible_text(), "é @explore");
    let selected = &lowered.subagent_mentions()[0];
    assert_eq!(selected.name(), "explore");
    assert_eq!(selected.description(), "Native description");
    assert_eq!(selected.visible_text(), "@explore");
    assert_eq!(selected.text_range(), Some(&(3..11)));
    let mut literal = input("explore", 3, 11);
    literal.subagent_mentions.clear();
    assert!(
        plugin_input(literal, &catalog(true), SessionMode::Build, None)
            .unwrap()
            .subagent_mentions()
            .is_empty()
    );
}

#[test]
fn unknown_and_plan_ineligible_subagents_are_rejected() {
    assert!(
        plugin_input(
            input("unknown", 3, 11),
            &catalog(true),
            SessionMode::Build,
            None
        )
        .unwrap_err()
        .contains("unknown or unavailable")
    );
    assert!(
        plugin_input(input("explore", 3, 11), &[], SessionMode::Build, None)
            .unwrap_err()
            .contains("unknown or unavailable")
    );
    assert!(
        plugin_input(
            input("explore", 3, 11),
            &catalog(false),
            SessionMode::Plan,
            None
        )
        .unwrap_err()
        .contains("not Plan-eligible")
    );
    assert!(
        plugin_input(
            input("explore", 3, 11),
            &catalog(false),
            SessionMode::Build,
            None
        )
        .is_ok()
    );
}

#[test]
fn subagent_ranges_reject_corruption_and_cross_kind_overlap() {
    for (start, end) in [
        (1, 11),
        (2, 10),
        (3, 10),
        (3, 12),
        (11, 3),
        (u64::MAX, u64::MAX),
    ] {
        assert!(
            plugin_input(
                input("explore", start, end),
                &catalog(true),
                SessionMode::Build,
                None
            )
            .unwrap_err()
            .contains("range")
        );
    }
    let mut duplicate = input("explore", 3, 11);
    duplicate.subagent_mentions.push(api::SubagentSelection {
        name: "explore".into(),
        text_range: api::TextRange { start: 3, end: 11 },
    });
    assert!(
        plugin_input(duplicate, &catalog(true), SessionMode::Build, None)
            .unwrap_err()
            .contains("overlap")
    );
    let mut both = input("explore", 3, 11);
    both.skills.push(api::SkillSelection {
        name: "explore".into(),
        path: None,
        visible_text: "@explore".into(),
        text_range: Some(api::TextRange { start: 3, end: 11 }),
    });
    assert!(
        plugin_input(both, &catalog(true), SessionMode::Build, None)
            .unwrap_err()
            .contains("overlap")
    );
}
