use super::*;
use mimir_agent::{
    LineRange, RunImage, RunReference, RunReferenceKind, RunSkill, RunSubagentMention,
};
use mimir_tools::skills::SkillMeta;
use mimir_types::ImageSource;
use std::path::{Path, PathBuf};

fn image(data: &str) -> ImageSource {
    ImageSource::base64("image/png", data, None)
}

fn select_skill(prompt: &mut PromptComposer, name: &str) {
    prompt.insert_str(" @review");
    let token = prompt.active_reference_token().unwrap();
    prompt.insert_skill_mention(
        &token,
        "review",
        &SkillMeta {
            name: name.into(),
            description: "review changes".into(),
            path: Some(format!("skills/{name}/SKILL.md")),
            bundled: false,
        },
    );
}

fn select_subagent(prompt: &mut PromptComposer, name: &str) {
    prompt.insert_str(" @worker");
    let token = prompt.active_reference_token().unwrap();
    prompt.insert_subagent_mention(
        &token,
        &crate::file_reference::SubagentMention::new(name, "inspect Unicode λ"),
    );
}

fn rich_draft(label: &str) -> PromptComposer {
    let mut prompt = PromptComposer::new();
    prompt.insert_str(&format!("前 {label}\n"));
    prompt.insert_paste(&"é".repeat(super::super::LARGE_PASTE_CHAR_THRESHOLD + 10));
    prompt.insert_str(" ");
    prompt.insert_image(image(label));
    select_skill(&mut prompt, label);
    select_subagent(&mut prompt, label);
    prompt.insert_str(" @file");
    let token = prompt.active_reference_token().unwrap();
    prompt.insert_reference(
        &token,
        PathBuf::from(format!("{label} file.rs")),
        RunReferenceKind::File,
        "2-7",
    );
    prompt.insert_str(" 終");
    prompt
}

#[test]
fn submission_without_saved_draft_retains_typed_payloads_on_restore_and_history() {
    let mut original = rich_draft("recovered");
    let mut submitted = original.submit().unwrap();
    submitted.draft = None;
    let expected = submitted.clone().into_agent_input();
    for restore_history in [false, true] {
        let mut prompt = PromptComposer::new();
        if restore_history {
            prompt.retain_submission(&submitted);
            prompt.history_previous();
        } else {
            assert!(prompt.restore_submission(&submitted));
        }
        let restored = prompt.submit().unwrap().into_agent_input();
        assert_eq!(restored.visible_text(), expected.visible_text());
        assert_eq!(restored.images(), expected.images());
        assert_eq!(restored.references(), expected.references());
        assert_eq!(restored.skills(), expected.skills());
        assert_eq!(restored.subagent_mentions(), expected.subagent_mentions());
    }
}

#[test]
fn prepend_run_input_roundtrips_rich_payload_and_preserves_newer_rich_draft() {
    let mut original = rich_draft("recovered");
    let input = original.submit().unwrap().into_agent_input();
    let mut prompt = rich_draft("current");
    let current_text = prompt.text();
    let current_expanded = prompt.expanded_text();
    let current_atoms = prompt.atoms.clone();
    let selection = "前".len().."前 current".len();
    assert!(prompt.editor.select_byte_range(selection.clone(), true));
    let cursor = prompt.cursor_byte_offset().unwrap();
    let revision = prompt.revision();

    prompt.prepend_run_input(&input);

    let recovered = input.visible_text().replace("[Image #1]", "[Image #2]");
    let offset = recovered.len() + 1;
    assert_eq!(prompt.text(), format!("{recovered}\n{current_text}"));
    assert_eq!(
        prompt.expanded_text(),
        format!("{recovered}\n{current_expanded}")
    );
    assert_eq!(prompt.cursor_byte_offset(), Some(cursor + offset));
    let shifted_selection = prompt.editor.selection_bytes().unwrap();
    assert_eq!(
        shifted_selection.range,
        selection.start + offset..selection.end + offset
    );
    assert!(shifted_selection.cursor_at_start);
    assert!(prompt.revision() > revision);
    for atom in current_atoms {
        assert!(prompt.atoms.iter().any(|restored| {
            restored.kind == atom.kind
                && restored.range == (atom.range.start + offset..atom.range.end + offset)
        }));
    }
    let restored = prompt.submit().unwrap().into_agent_input();
    assert_eq!(
        restored.visible_text(),
        format!("{recovered}\n{current_expanded}")
    );
    assert_eq!(restored.images().len(), 2);
    assert_eq!(restored.images()[0].source(), &image("recovered"));
    assert_eq!(restored.images()[1].source(), &image("current"));
    assert_eq!(restored.images()[0].placeholder(), "[Image #2]");
    assert_eq!(restored.images()[1].placeholder(), "[Image #1]");
    assert_eq!(restored.references().len(), 2);
    assert_eq!(
        restored.references()[0].path(),
        Path::new("recovered file.rs")
    );
    assert_eq!(
        restored.references()[1].path(),
        Path::new("current file.rs")
    );
    assert!(
        restored
            .references()
            .iter()
            .all(|reference| reference.line_range() == Some(LineRange::new(2, 7)))
    );
    assert_eq!(restored.skills().len(), 2);
    assert_eq!(restored.skills()[0].name(), "recovered");
    assert_eq!(restored.skills()[1].name(), "current");
    assert_eq!(
        restored.skills()[0].path(),
        Some(Path::new("skills/recovered/SKILL.md"))
    );
    assert_eq!(restored.subagent_mentions().len(), 2);
    assert_eq!(restored.subagent_mentions()[0].name(), "recovered");
    assert_eq!(restored.subagent_mentions()[1].name(), "current");
    for skill in restored.skills() {
        assert_eq!(
            restored
                .visible_text()
                .get(skill.text_range().unwrap().clone()),
            Some(skill.visible_text())
        );
    }
    for subagent in restored.subagent_mentions() {
        assert_eq!(
            restored
                .visible_text()
                .get(subagent.text_range().unwrap().clone()),
            Some(subagent.visible_text())
        );
        assert_eq!(subagent.description(), "inspect Unicode λ");
    }
}

#[test]
fn prepend_run_input_renames_collisions_and_remaps_byte_ranges_across_label_growth() {
    let mut original = PromptComposer::new();
    original.insert_str("é ");
    original.insert_image(image("first"));
    original.insert_str(" ");
    original.insert_image(ImageSource::session_artifact("images/second.png", None));
    select_skill(&mut original, "canonical-review");
    select_subagent(&mut original, "explore");
    let input = original.submit().unwrap().into_agent_input();
    let mut prompt = PromptComposer::new();
    for _ in 0..9 {
        prompt.insert_image(image("current"));
        prompt.insert_str(" ");
    }
    let current_text = prompt.text();
    prompt.prepend_run_input(&input);
    assert!(prompt.text().ends_with(&current_text));
    let restored = prompt.submit().unwrap().into_agent_input();
    assert_eq!(restored.images().len(), 11);
    assert_eq!(restored.images()[0].placeholder(), "[Image #10]");
    assert_eq!(restored.images()[1].placeholder(), "[Image #11]");
    assert_eq!(restored.images()[1].source(), input.images()[1].source());
    let original_skill_range = input.skills()[0].text_range().unwrap();
    assert_eq!(
        restored.skills()[0].text_range().unwrap(),
        &(original_skill_range.start + 2..original_skill_range.end + 2)
    );
    let original_subagent_range = input.subagent_mentions()[0].text_range().unwrap();
    assert_eq!(
        restored.subagent_mentions()[0].text_range().unwrap(),
        &(original_subagent_range.start + 2..original_subagent_range.end + 2)
    );
    assert_eq!(
        restored
            .visible_text()
            .get(restored.skills()[0].text_range().unwrap().clone()),
        Some("@review")
    );
    assert_eq!(
        restored.visible_text().get(
            restored.subagent_mentions()[0]
                .text_range()
                .unwrap()
                .clone()
        ),
        Some("@explore")
    );
}

#[test]
fn prepend_run_input_does_not_guess_ambiguous_reference_occurrences() {
    let body = "é literal @file.rs then @file.rs and @file.rs.bak";
    let input = RunInput::new(body).with_references([RunReference::new(
        "@file.rs",
        "selected/file.rs",
        RunReferenceKind::File,
    )]);
    let mut prompt = PromptComposer::new();
    prompt.prepend_run_input(&input);
    assert_eq!(prompt.text(), format!("{body}\n@file.rs"));
    let ranges = prompt.structured_ranges();
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0], body.len() + 1..body.len() + 1 + "@file.rs".len());
    let restored = prompt.submit().unwrap().into_agent_input();
    assert_eq!(restored.references(), input.references());
}

#[test]
fn prepend_run_input_adds_missing_bindings_without_losing_original_body() {
    let body = "é @review @explore literal";
    let input = RunInput::new(body)
        .with_skills([RunSkill::new(
            "@review",
            "canonical-review",
            None,
            Some(1..2),
        )])
        .with_subagent_mentions([RunSubagentMention::new(
            "@explore",
            "explore",
            "description",
            None,
        )])
        .with_references([RunReference::new(
            "@missing",
            "missing",
            RunReferenceKind::Directory,
        )])
        .with_images([RunImage::new("[missing image]", image("missing"))]);
    let mut prompt = PromptComposer::new();
    prompt.prepend_run_input(&input);
    assert_eq!(
        prompt.text(),
        format!("{body}\n@review\n@explore\n@missing\n[Image #1]")
    );
    let restored = prompt.submit().unwrap().into_agent_input();
    assert_eq!(restored.images()[0].source(), &image("missing"));
    assert_eq!(restored.references()[0].path(), Path::new("missing"));
    assert_eq!(restored.skills()[0].name(), "canonical-review");
    assert!(
        restored
            .selected_mention_ranges()
            .all(|range| range.start > body.len())
    );
}

#[test]
fn prepend_run_input_preserves_duplicate_image_payloads_and_literal_placeholders() {
    let body = "literal [Image #1] and [Image #1]";
    let input = RunInput::new(body).with_images([
        RunImage::new("[Image #1]", image("first")),
        RunImage::new("[Image #1]", image("second")),
    ]);
    let mut prompt = PromptComposer::new();
    prompt.insert_paste(&format!("{} [Image #2]", "x".repeat(1010)));
    prompt.prepend_run_input(&input);
    assert!(
        prompt
            .text()
            .starts_with(&format!("{body}\n[Image #3]\n[Image #4]\n"))
    );
    let restored = prompt.submit().unwrap().into_agent_input();
    assert_eq!(restored.images().len(), 2);
    assert_eq!(restored.images()[0].source(), &image("first"));
    assert_eq!(restored.images()[1].source(), &image("second"));
}

#[test]
fn prepend_run_input_multiple_recoveries_preserve_order_sources_and_unicode_draft() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("最新 ");
    prompt.insert_image(image("draft"));
    let second = RunInput::new("second [Image #1]")
        .with_images([RunImage::new("[Image #1]", image("second"))]);
    let first =
        RunInput::new("最初 [Image #1]").with_images([RunImage::new("[Image #1]", image("first"))]);
    prompt.prepend_run_input(&second);
    prompt.prepend_run_input(&first);
    let restored = prompt.submit().unwrap().into_agent_input();
    assert_eq!(
        restored.visible_text(),
        "最初 [Image #3]\nsecond [Image #2]\n最新 [Image #1]"
    );
    assert_eq!(
        restored
            .images()
            .iter()
            .map(mimir_agent::RunImage::source)
            .collect::<Vec<_>>(),
        [&image("first"), &image("second"), &image("draft")]
    );
}

#[test]
fn prepend_run_input_preserves_saved_rich_draft_when_history_is_browsed() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("old history");
    prompt.submit().unwrap();
    prompt.insert_str("unsent 新 ");
    prompt.insert_image(image("unsent"));
    let unsent = prompt.text();
    prompt.history_previous();
    assert_eq!(prompt.text(), "old history");
    prompt.prepend_run_input(&RunInput::new("recovered"));
    assert_eq!(prompt.text(), format!("recovered\n{unsent}"));
    assert!(!prompt.is_browsing_history());
    let restored = prompt.submit().unwrap().into_agent_input();
    assert_eq!(restored.images()[0].source(), &image("unsent"));
}

#[test]
fn prepend_run_input_plain_text_preserves_whitespace_and_empty_input_is_noop() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("新しい draft\n");
    let text = prompt.text();
    let revision = prompt.revision();
    prompt.prepend_run_input(&RunInput::new(""));
    assert_eq!(prompt.text(), text);
    assert_eq!(prompt.revision(), revision);
    prompt.prepend_run_input(&RunInput::new("  λ\nold text  "));
    assert_eq!(prompt.text(), "  λ\nold text  \n新しい draft\n");
    assert!(prompt.atoms.is_empty());
}
