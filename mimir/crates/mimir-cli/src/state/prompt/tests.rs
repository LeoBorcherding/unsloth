use std::path::Path;

use mimir_agent::LineRange;

use mimir_tools::skills::SkillMeta;
use mimir_types::ImageSource;

use super::*;

fn large_paste(character: char) -> String {
    character
        .to_string()
        .repeat(LARGE_PASTE_CHAR_THRESHOLD + 10)
}

fn test_image_source(data: &str) -> ImageSource {
    ImageSource::base64("image/png", data, None)
}

fn move_cursor_to_byte_offset(prompt: &mut PromptComposer, offset: usize) {
    prompt.editor.move_cursor_to_byte_offset(offset);
}

fn select_byte_range(prompt: &mut PromptComposer, start: usize, end: usize, cursor_at_start: bool) {
    assert!(
        prompt.editor.select_byte_range(start..end, cursor_at_start),
        "selection should use valid byte boundaries"
    );
}

#[test]
fn mention_token_is_inactive_when_cursor_is_before_at_sign() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("@code-review");
    move_cursor_to_byte_offset(&mut prompt, 0);

    assert!(prompt.active_reference_token().is_none());
    move_cursor_to_byte_offset(&mut prompt, 1);
    assert!(prompt.active_reference_token().is_some());
}

#[test]
fn submit_trims_and_records_history() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("  hello agent  ");

    let submitted = prompt.submit();

    assert_eq!(
        submitted.as_ref().map(SubmittedPrompt::text),
        Some("hello agent")
    );
    assert!(prompt.is_empty());
    assert_eq!(prompt.history(), ["hello agent"]);
}

#[test]
fn whitespace_only_submission_returns_none_without_clearing() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str(" \t\n  ");

    assert!(prompt.prepare_submission().is_none());
    assert!(prompt.submit().is_none());
    assert_eq!(prompt.text(), " \t\n  ");
}

#[test]
fn whitespace_only_large_paste_submission_returns_none_without_clearing() {
    let mut prompt = PromptComposer::new();
    let whitespace = large_paste(' ');
    prompt.insert_paste(&whitespace);
    let placeholder = prompt.text();

    assert!(prompt.prepare_submission().is_none());
    assert!(prompt.submit().is_none());
    assert_eq!(prompt.text(), placeholder);
    assert_eq!(prompt.inline_payload_ranges().len(), 1);
}

#[test]
fn multiline_submit_preserves_internal_newline() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("first");
    prompt.insert_newline();
    prompt.insert_str("second");

    let submitted = prompt.submit();

    assert_eq!(
        submitted.as_ref().map(SubmittedPrompt::text),
        Some("first\nsecond")
    );
}

#[test]
fn large_paste_uses_placeholder_and_expands_on_submit() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');
    let placeholder = format!("[Pasted Content {} chars]", large.chars().count());

    prompt.insert_paste(&large);

    assert_eq!(prompt.text(), placeholder);
    let submitted = prompt.submit();
    assert_eq!(
        submitted.as_ref().map(SubmittedPrompt::text),
        Some(large.as_str())
    );
}

#[test]
fn duplicate_large_paste_placeholders_get_suffixes() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');
    let base = format!("[Pasted Content {} chars]", large.chars().count());

    prompt.insert_paste(&large);
    prompt.insert_str(" ");
    prompt.insert_paste(&large);

    assert_eq!(prompt.text(), format!("{base} {base} #2"));
    let submitted = prompt.submit();
    let expected = format!("{large} {large}");
    assert_eq!(
        submitted.as_ref().map(SubmittedPrompt::text),
        Some(expected.as_str())
    );
}

#[test]
fn backspace_at_end_of_large_paste_placeholder_deletes_whole_placeholder() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');

    prompt.insert_paste(&large);
    prompt.apply_edit(TextEdit::backspace());

    assert_eq!(prompt.text(), "");
    assert!(prompt.inline_payload_ranges().is_empty());
    assert!(prompt.submit().is_none());
}

#[test]
fn prepare_submission_does_not_clear_large_paste_draft() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');
    let placeholder = format!("[Pasted Content {} chars]", large.chars().count());

    prompt.insert_paste(&large);

    let submitted = prompt
        .prepare_submission()
        .expect("large paste should prepare");
    assert_eq!(submitted.text(), large);
    assert_eq!(prompt.text(), placeholder);
    assert_eq!(prompt.inline_payload_ranges().len(), 1);

    prompt.commit_submission(&submitted);
    assert!(prompt.is_empty());
    assert_eq!(prompt.history(), [large]);
}

#[test]
fn restoring_submission_restores_structured_image_draft() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("before ");
    prompt.insert_image(test_image_source("abc123"));
    prompt.insert_str(" after");
    let submitted = prompt
        .prepare_submission()
        .expect("image draft should prepare");

    prompt.commit_submission(&submitted);
    prompt.restore_submission(&submitted);

    assert_eq!(prompt.text(), "before [Image #1] after");
    assert_eq!(prompt.image_count(), 1);
    let restored = prompt
        .prepare_submission()
        .expect("restored image draft should prepare");
    assert_eq!(restored.images().len(), 1);
    assert_eq!(restored.images()[0].source, test_image_source("abc123"));
}

#[test]
fn image_insert_uses_placeholder_and_submits_attachment() {
    let mut prompt = PromptComposer::new();

    let placeholder = prompt.insert_image(test_image_source("abc123"));

    assert_eq!(placeholder, "[Image #1]");
    assert_eq!(prompt.text(), "[Image #1]");
    let submitted = prompt.submit().expect("image placeholder should submit");
    assert_eq!(submitted.text(), "[Image #1]");
    assert_eq!(submitted.images().len(), 1);
    assert_eq!(submitted.images()[0].placeholder(), "[Image #1]");
    assert_eq!(submitted.images()[0].source, test_image_source("abc123"));

    let input = submitted.into_agent_input();
    assert_eq!(input.images().len(), 1);
    assert_eq!(input.images()[0].placeholder(), "[Image #1]");
    assert_eq!(input.images()[0].source(), &test_image_source("abc123"));
    assert!(prompt.history().is_empty());
}

#[test]
fn duplicate_image_placeholder_submits_single_attachment() {
    let mut prompt = PromptComposer::new();
    let placeholder = prompt.insert_image(test_image_source("abc123"));
    prompt.insert_str(" ");
    prompt.insert_str(&placeholder);

    assert_eq!(prompt.image_count(), 1);
    let submitted = prompt.submit().expect("image placeholder should submit");
    assert_eq!(submitted.text(), "[Image #1] [Image #1]");
    assert_eq!(submitted.images().len(), 1);
    assert_eq!(submitted.images()[0].source, test_image_source("abc123"));
}

#[test]
fn duplicate_user_placeholder_does_not_move_image_identity() {
    let mut prompt = PromptComposer::new();
    let placeholder = prompt.insert_image(test_image_source("abc123"));
    move_cursor_to_byte_offset(&mut prompt, 0);

    let typed = format!("{placeholder} ");
    prompt.insert_str(&typed);

    assert_eq!(prompt.text(), "[Image #1] [Image #1]");
    let expected_range = typed.len()..typed.len() + placeholder.len();
    assert_eq!(
        prompt.inline_payload_ranges().as_slice(),
        std::slice::from_ref(&expected_range)
    );
    let submitted = prompt.submit().expect("image placeholder should submit");
    assert_eq!(submitted.images().len(), 1);
    assert_eq!(submitted.images()[0].source, test_image_source("abc123"));
}

#[test]
fn undoing_duplicate_placeholder_insertion_restores_image_range() {
    let mut prompt = PromptComposer::new();
    let placeholder = prompt.insert_image(test_image_source("abc123"));
    move_cursor_to_byte_offset(&mut prompt, 0);
    prompt.insert_str(&format!("{placeholder} "));

    prompt.apply_edit(TextEdit::ctrl_char('u'));

    assert_eq!(prompt.text(), placeholder);
    let expected_range = 0..placeholder.len();
    assert_eq!(
        prompt.inline_payload_ranges().as_slice(),
        std::slice::from_ref(&expected_range)
    );
    assert_eq!(prompt.image_count(), 1);
}

#[test]
fn redo_cannot_restore_an_image_placeholder_without_its_attachment() {
    let mut prompt = PromptComposer::new();
    prompt.insert_image(test_image_source("abc123"));

    prompt.apply_edit(TextEdit::ctrl_char('u'));
    assert!(prompt.text().is_empty());
    assert_eq!(prompt.image_count(), 0);

    prompt.apply_edit(TextEdit::ctrl_char('r'));
    assert!(prompt.text().is_empty());
    assert!(prompt.submit().is_none());
}

#[test]
fn images_submit_in_payload_range_order() {
    let mut prompt = PromptComposer::new();
    prompt.insert_image(test_image_source("first"));
    move_cursor_to_byte_offset(&mut prompt, 0);
    prompt.insert_image(test_image_source("second"));

    assert_eq!(prompt.text(), "[Image #2][Image #1]");
    let submitted = prompt.submit().expect("images should submit");
    let sources = submitted
        .images()
        .iter()
        .map(|image| image.source.clone())
        .collect::<Vec<_>>();
    assert_eq!(
        sources,
        [test_image_source("second"), test_image_source("first")]
    );
}

#[test]
fn image_placeholders_get_incrementing_numbers() {
    let mut prompt = PromptComposer::new();

    prompt.insert_image(test_image_source("first"));
    prompt.insert_str(" ");
    let second = prompt.insert_image(ImageSource::base64("image/jpeg", "second", None));

    assert_eq!(second, "[Image #2]");
    assert_eq!(prompt.text(), "[Image #1] [Image #2]");
    let submitted = prompt.submit().expect("images should submit");
    assert_eq!(submitted.images().len(), 2);
    assert_eq!(submitted.images()[0].source, test_image_source("first"));
    assert_eq!(
        submitted.images()[1].source,
        ImageSource::base64("image/jpeg", "second", None)
    );
}
#[test]
fn image_placeholder_skips_user_typed_placeholder_text() {
    let mut prompt = PromptComposer::new();

    prompt.insert_str("already [Image #1] ");
    let placeholder = prompt.insert_image(test_image_source("abc123"));

    assert_eq!(placeholder, "[Image #2]");
    assert_eq!(prompt.image_count(), 1);
    let submitted = prompt.submit().expect("image placeholder should submit");
    assert_eq!(submitted.text(), "already [Image #1] [Image #2]");
    assert_eq!(submitted.images().len(), 1);
    assert_eq!(submitted.images()[0].placeholder(), "[Image #2]");
}

#[test]
fn backspace_inside_image_placeholder_deletes_whole_attachment() {
    let mut prompt = PromptComposer::new();

    prompt.insert_image(test_image_source("abc123"));
    move_cursor_to_byte_offset(&mut prompt, "[Image".len());
    prompt.apply_edit(TextEdit::backspace());

    assert_eq!(prompt.text(), "");
    assert!(prompt.inline_payload_ranges().is_empty());
    assert!(prompt.submit().is_none());
}

#[test]
fn typing_inside_image_placeholder_moves_after_attachment() {
    let mut prompt = PromptComposer::new();

    prompt.insert_image(test_image_source("abc123"));
    move_cursor_to_byte_offset(&mut prompt, 1);
    prompt.apply_edit(TextEdit::plain_char('x'));

    assert_eq!(prompt.inline_payload_ranges().len(), 1);
    let submitted = prompt.submit().expect("image attachment should remain");
    assert_eq!(submitted.text(), "[Image #1]x");
    assert_eq!(submitted.images().len(), 1);
}

#[test]
fn empty_selection_inside_image_clamps_insertion_after_payload() {
    let mut prompt = PromptComposer::new();
    prompt.insert_image(test_image_source("abc123"));
    select_byte_range(&mut prompt, 2, 2, false);

    prompt.apply_edit(TextEdit::plain_char('x'));

    assert_eq!(prompt.text(), "[Image #1]x");
    assert_eq!(prompt.image_count(), 1);
}

#[test]
fn modified_delete_inside_image_placeholder_removes_whole_attachment() {
    let mut prompt = PromptComposer::new();

    prompt.insert_image(test_image_source("abc123"));
    move_cursor_to_byte_offset(&mut prompt, "[Image".len());
    prompt.apply_edit(TextEdit::ctrl_char('w'));

    assert_eq!(prompt.text(), "");
    assert!(prompt.inline_payload_ranges().is_empty());
    assert!(prompt.submit().is_none());
}

#[test]
fn modified_deletion_preserves_its_non_payload_extent() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("keep ");
    prompt.insert_image(test_image_source("abc123"));
    prompt.insert_str(" trailing text");
    move_cursor_to_byte_offset(&mut prompt, "keep ".len());

    prompt.apply_edit(TextEdit::ctrl_char('k'));

    assert_eq!(prompt.text(), "keep ");
    assert!(prompt.inline_payload_ranges().is_empty());
}

#[test]
fn selection_replacement_expands_across_image_in_both_directions() {
    for cursor_at_start in [false, true] {
        let mut prompt = PromptComposer::new();
        prompt.insert_str("before ");
        prompt.insert_image(test_image_source("abc123"));
        prompt.insert_str(" after");
        let payload = prompt.inline_payload_ranges()[0].clone();
        select_byte_range(&mut prompt, "bef".len(), payload.end - 2, cursor_at_start);

        prompt.apply_edit(TextEdit::plain_char('x'));

        assert_eq!(prompt.text(), "befx after");
        assert!(prompt.inline_payload_ranges().is_empty());
    }
}

#[test]
fn ctrl_y_inside_image_inserts_yank_after_payload() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("yanked");
    select_byte_range(&mut prompt, 0, "yanked".len(), false);
    prompt.apply_edit(TextEdit::ctrl_char('x'));
    prompt.insert_image(test_image_source("abc123"));
    move_cursor_to_byte_offset(&mut prompt, 2);

    prompt.apply_edit(TextEdit::ctrl_char('y'));

    assert_eq!(prompt.text(), "[Image #1]yanked");
    assert_eq!(prompt.image_count(), 1);
}

#[test]
fn pasting_inside_image_placeholder_moves_after_attachment() {
    let mut prompt = PromptComposer::new();

    prompt.insert_image(test_image_source("abc123"));
    move_cursor_to_byte_offset(&mut prompt, 1);
    prompt.insert_paste("more context");

    assert_eq!(prompt.inline_payload_ranges().len(), 1);
    let submitted = prompt.submit().expect("image attachment should remain");
    assert_eq!(submitted.text(), "[Image #1]more context");
    assert_eq!(submitted.images().len(), 1);
}

#[test]
fn backspace_inside_large_paste_placeholder_deletes_whole_placeholder() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');

    prompt.insert_paste(&large);
    let cursor = prompt
        .text()
        .find("Content")
        .expect("placeholder should contain Content");
    move_cursor_to_byte_offset(&mut prompt, cursor);
    prompt.apply_edit(TextEdit::backspace());

    assert_eq!(prompt.text(), "");
    assert!(prompt.inline_payload_ranges().is_empty());
}

#[test]
fn delete_at_start_of_large_paste_placeholder_deletes_whole_placeholder() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');

    prompt.insert_paste(&large);
    move_cursor_to_byte_offset(&mut prompt, 0);
    prompt.apply_edit(TextEdit::delete());

    assert_eq!(prompt.text(), "");
    assert!(prompt.inline_payload_ranges().is_empty());
}

#[test]
fn deleting_duplicate_large_paste_placeholder_keeps_other_payload() {
    let mut prompt = PromptComposer::new();
    let first = large_paste('x');
    let second = large_paste('y');
    let base = format!("[Pasted Content {} chars]", first.chars().count());

    prompt.insert_paste(&first);
    prompt.insert_str(" ");
    prompt.insert_paste(&second);
    move_cursor_to_byte_offset(&mut prompt, base.len());
    prompt.apply_edit(TextEdit::backspace());

    assert_eq!(prompt.text(), format!(" {base} #2"));
    assert_eq!(prompt.inline_payload_ranges().len(), 1);
    let submitted = prompt.submit().expect("second placeholder should remain");
    assert_eq!(submitted.text(), second);
}

#[test]
fn backspace_after_multibyte_text_before_placeholder_does_not_panic() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');

    prompt.insert_str("é ");
    prompt.insert_paste(&large);
    prompt.apply_edit(TextEdit::backspace());

    assert_eq!(prompt.text(), "é ");
    assert!(prompt.inline_payload_ranges().is_empty());
}

#[test]
fn typing_inside_large_paste_placeholder_moves_after_payload() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');

    prompt.insert_paste(&large);
    move_cursor_to_byte_offset(&mut prompt, 1);
    prompt.apply_edit(TextEdit::plain_char('x'));

    assert_eq!(prompt.inline_payload_ranges().len(), 1);
    let submitted = prompt.submit().expect("large paste should remain");
    assert_eq!(submitted.text(), format!("{large}x"));
}

#[test]
fn pasting_inside_large_paste_placeholder_moves_after_payload() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');
    prompt.insert_paste(&large);
    move_cursor_to_byte_offset(&mut prompt, 2);

    prompt.insert_paste("more context");

    let submitted = prompt.submit().expect("large paste should remain");
    assert_eq!(submitted.text(), format!("{large}more context"));
}

#[test]
fn user_typed_large_paste_placeholder_is_not_expanded() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');
    let placeholder = format!("[Pasted Content {} chars]", large.chars().count());
    prompt.insert_paste(&large);
    move_cursor_to_byte_offset(&mut prompt, 0);

    prompt.insert_str(&placeholder);

    let expected_range = placeholder.len()..placeholder.len() * 2;
    assert_eq!(
        prompt.inline_payload_ranges().as_slice(),
        std::slice::from_ref(&expected_range)
    );
    let submitted = prompt.submit().expect("large paste should submit");
    assert_eq!(submitted.text(), format!("{placeholder}{large}"));
}

#[test]
fn clear_resets_large_paste_placeholders() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');
    let base = format!("[Pasted Content {} chars]", large.chars().count());

    prompt.insert_paste(&large);
    prompt.clear();
    prompt.insert_paste(&large);

    assert_eq!(prompt.text(), base);
}

#[test]
fn active_reference_token_tracks_current_at_word() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("read @src/main.rs#2-8");

    let token = prompt
        .active_reference_token()
        .expect("reference token should be active");

    assert_eq!(token.raw_query, "src/main.rs#2-8");
    assert_eq!(token.search_query, "src/main.rs");
}

#[test]
fn selected_reference_submits_typed_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("read @sam#2-3");
    let token = prompt
        .active_reference_token()
        .expect("reference token should be active");
    prompt.insert_reference(
        &token,
        PathBuf::from("sample.txt"),
        RunReferenceKind::File,
        "2-3",
    );

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "read @sample.txt#2-3");
    assert_eq!(input.references().len(), 1);
    assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
    assert_eq!(
        input.references()[0].line_range(),
        Some(LineRange::new(2, 3))
    );
}

#[test]
fn raw_reference_text_does_not_submit_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("read @sample.txt");

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "read @sample.txt");
    assert!(input.references().is_empty());
}

#[test]
fn plugin_skill_display_labels_submit_canonical_metadata() {
    for display_name in ["review", "research:review"] {
        let mut prompt = PromptComposer::new();
        prompt.insert_str("use @rev");
        let token = prompt.active_reference_token().unwrap();
        prompt.insert_skill_mention(
            &token,
            display_name,
            &SkillMeta {
                name: "org.example.research:review".into(),
                description: "Inspect changes".into(),
                path: None,
                bundled: false,
            },
        );
        assert_eq!(prompt.text(), format!("use @{display_name} "));
        let input = prompt.submit().unwrap().into_agent_input();
        assert_eq!(input.visible_text(), format!("use @{display_name}"));
        assert_eq!(input.skills()[0].name(), "org.example.research:review");
        assert_eq!(input.skills()[0].visible_text(), format!("@{display_name}"));
        assert_eq!(
            input.skills()[0].text_range().cloned(),
            Some(4..4 + display_name.len() + 1)
        );
    }
}

#[test]
fn selected_skill_submits_typed_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("use @dep");
    let token = prompt
        .active_reference_token()
        .expect("mention token should be active");
    prompt.insert_skill_mention(
        &token,
        "deploy",
        &SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: Some(".mimir/skills/deploy/SKILL.md".to_string()),
            bundled: false,
        },
    );

    assert_eq!(prompt.text(), "use @deploy ");
    assert!(prompt.active_reference_token().is_none());

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "use @deploy");
    assert!(input.references().is_empty());
    assert_eq!(input.skills().len(), 1);
    assert_eq!(input.skills()[0].visible_text(), "@deploy");
    assert_eq!(input.skills()[0].name(), "deploy");
    assert_eq!(
        input.skills()[0].path(),
        Some(Path::new(".mimir/skills/deploy/SKILL.md"))
    );
}

#[test]
fn selected_subagent_submits_typed_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("ask @xpl");
    let token = prompt
        .active_reference_token()
        .expect("mention token should be active");
    prompt.insert_subagent_mention(
        &token,
        &crate::file_reference::SubagentMention::new("explore", "Search and analyze the codebase"),
    );

    assert_eq!(prompt.text(), "ask @explore ");
    assert!(prompt.active_reference_token().is_none());

    let input = prompt
        .submit()
        .expect("submitted prompt")
        .into_agent_input();
    assert_eq!(input.visible_text(), "ask @explore");
    assert_eq!(input.subagent_mentions().len(), 1);
    assert_eq!(input.subagent_mentions()[0].visible_text(), "@explore");
    assert_eq!(input.subagent_mentions()[0].name(), "explore");
    assert_eq!(
        input.subagent_mentions()[0].description(),
        "Search and analyze the codebase"
    );
}

#[test]
fn selected_subagent_range_accounts_for_multibyte_leading_trim() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("\u{2003}  @explore then @xpl");
    let token = prompt
        .active_reference_token()
        .expect("second mention token should be active");
    prompt.insert_subagent_mention(
        &token,
        &crate::file_reference::SubagentMention::new("explore", "Search the codebase"),
    );

    let input = prompt
        .submit()
        .expect("submitted prompt")
        .into_agent_input();
    let expected = "@explore then ".len().."@explore then @explore".len();

    assert_eq!(input.visible_text(), "@explore then @explore");
    assert_eq!(input.subagent_mentions().len(), 1);
    assert_eq!(input.subagent_mentions()[0].text_range(), Some(&expected));
    assert_eq!(
        input.visible_text().get(expected),
        Some(input.subagent_mentions()[0].visible_text())
    );
}

#[test]
fn selected_skill_range_accounts_for_large_paste_expansion_before_duplicate() {
    let mut prompt = PromptComposer::new();
    let large = large_paste('x');
    prompt.insert_paste(&large);
    prompt.insert_str(" @deploy then @dep");
    let token = prompt
        .active_reference_token()
        .expect("second mention token should be active");
    prompt.insert_skill_mention(
        &token,
        "deploy",
        &SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: None,
            bundled: false,
        },
    );

    let input = prompt
        .submit()
        .expect("submitted prompt")
        .into_agent_input();
    let expected_start = large.len() + " @deploy then ".len();
    let expected = expected_start..expected_start + "@deploy".len();

    assert_eq!(input.skills().len(), 1);
    assert_eq!(input.skills()[0].text_range(), Some(&expected));
    assert_eq!(
        input.visible_text().get(expected),
        Some(input.skills()[0].visible_text())
    );
}

#[test]
fn command_argument_lowering_preserves_reference_context() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("/plan inspect @sam");
    let token = prompt
        .active_reference_token()
        .expect("reference token should be active");
    prompt.insert_reference(
        &token,
        PathBuf::from("sample.txt"),
        RunReferenceKind::File,
        "",
    );

    let submitted = prompt.prepare_submission().expect("submitted prompt");
    let argument = submitted
        .lower_command_argument("inspect @sample.txt", "")
        .expect("structured command argument");
    let input = argument.into_agent_input();

    assert_eq!(input.visible_text(), "inspect @sample.txt");
    assert_eq!(input.references().len(), 1);
    assert_eq!(input.references()[0].visible_text(), "@sample.txt");
    assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
}

#[test]
fn retained_image_draft_history_restores_payloads_and_current_draft() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("/workflow inspect ");
    let original =
        ImageSource::local_path("/owned/image.png", Some(mimir_types::ImageDetail::High));
    prompt.insert_image(original.clone());
    let submitted = prompt.submit().unwrap();
    prompt.insert_str("newer draft ");
    let newer = test_image_source("newer");
    prompt.insert_image(newer.clone());
    prompt.retain_submission(&submitted);
    prompt.history_previous();
    let restored = prompt.prepare_submission().unwrap().into_agent_input();
    assert_eq!(restored.visible_text(), "/workflow inspect [Image #1]");
    assert_eq!(restored.images()[0].source(), &original);
    prompt.history_next();
    let current = prompt.prepare_submission().unwrap().into_agent_input();
    assert_eq!(current.visible_text(), "newer draft [Image #1]");
    assert_eq!(current.images()[0].source(), &newer);
}

#[test]
fn command_argument_lowering_preserves_image_source_and_detail() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("/plan inspect ");
    let source = ImageSource::local_path("/owned/image.png", Some(mimir_types::ImageDetail::High));
    prompt.insert_image(source.clone());
    let input = prompt
        .prepare_submission()
        .unwrap()
        .lower_command_argument("inspect [Image #1]", "Plan task\n")
        .unwrap()
        .into_agent_input();
    assert_eq!(input.visible_text(), "Plan task\ninspect [Image #1]");
    assert_eq!(input.images().len(), 1);
    assert_eq!(input.images()[0].placeholder(), "[Image #1]");
    assert_eq!(input.images()[0].source(), &source);
}

#[test]
fn editing_selected_subagent_drops_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("ask @xpl");
    let token = prompt
        .active_reference_token()
        .expect("mention token should be active");
    prompt.insert_subagent_mention(
        &token,
        &crate::file_reference::SubagentMention::new("explore", "Search the codebase"),
    );
    move_cursor_to_byte_offset(&mut prompt, "ask @explore".len());
    prompt.apply_edit(TextEdit::plain_char('x'));

    let input = prompt
        .submit()
        .expect("submitted prompt")
        .into_agent_input();
    assert_eq!(input.visible_text(), "ask @explorex");
    assert!(input.subagent_mentions().is_empty());
}

#[test]
fn selected_skill_reuses_following_space() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("use @dep please");
    move_cursor_to_byte_offset(&mut prompt, "use @dep".len());
    let token = prompt
        .active_reference_token()
        .expect("mention token should be active");
    prompt.insert_skill_mention(
        &token,
        "deploy",
        &SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: None,
            bundled: false,
        },
    );

    assert_eq!(prompt.text(), "use @deploy please");
    assert!(prompt.active_reference_token().is_none());

    let input = prompt
        .submit()
        .expect("submitted prompt")
        .into_agent_input();
    assert_eq!(input.visible_text(), "use @deploy please");
    assert_eq!(input.skills().len(), 1);
}

#[test]
fn raw_skill_text_does_not_submit_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("use @deploy");

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "use @deploy");
    assert!(input.skills().is_empty());
}

#[test]
fn editing_selected_skill_drops_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("use @dep");
    let token = prompt
        .active_reference_token()
        .expect("mention token should be active");
    prompt.insert_skill_mention(
        &token,
        "deploy",
        &SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: None,
            bundled: false,
        },
    );
    move_cursor_to_byte_offset(&mut prompt, "use @deploy".len());
    prompt.apply_edit(TextEdit::plain_char('x'));

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "use @deployx");
    assert!(input.skills().is_empty());
}

#[test]
fn selected_skill_survives_text_inserted_before_it() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("use @dep");
    let token = prompt
        .active_reference_token()
        .expect("mention token should be active");
    prompt.insert_skill_mention(
        &token,
        "deploy",
        &SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: None,
            bundled: false,
        },
    );
    move_cursor_to_byte_offset(&mut prompt, "use ".len());
    prompt.insert_str("please ");

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "use please @deploy");
    assert_eq!(input.skills().len(), 1);
    assert_eq!(input.skills()[0].name(), "deploy");
}

#[test]
fn selected_reference_survives_trailing_space() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("read @sam");
    let token = prompt
        .active_reference_token()
        .expect("reference token should be active");
    prompt.insert_reference(
        &token,
        PathBuf::from("sample.txt"),
        RunReferenceKind::File,
        "",
    );
    prompt.insert_str(" please");

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "read @sample.txt please");
    assert_eq!(input.references().len(), 1);
    assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
}

#[test]
fn selected_reference_survives_text_inserted_before_it() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("read @sam");
    let token = prompt
        .active_reference_token()
        .expect("reference token should be active");
    prompt.insert_reference(
        &token,
        PathBuf::from("sample.txt"),
        RunReferenceKind::File,
        "",
    );
    move_cursor_to_byte_offset(&mut prompt, "read ".len());
    prompt.insert_str("please ");

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "read please @sample.txt");
    assert_eq!(input.references().len(), 1);
    assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
}

#[test]
fn selected_reference_survives_large_paste_inserted_before_it() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("@sam");
    let token = prompt
        .active_reference_token()
        .expect("reference token should be active");
    prompt.insert_reference(
        &token,
        PathBuf::from("sample.txt"),
        RunReferenceKind::File,
        "",
    );
    move_cursor_to_byte_offset(&mut prompt, 0);
    let large = large_paste('x');
    prompt.insert_paste(&large);
    prompt.insert_str(" ");

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), format!("{large} @sample.txt"));
    assert_eq!(input.references().len(), 1);
    assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
}

#[test]
fn editing_selected_reference_path_drops_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("read @sam");
    let token = prompt
        .active_reference_token()
        .expect("reference token should be active");
    prompt.insert_reference(
        &token,
        PathBuf::from("sample.txt"),
        RunReferenceKind::File,
        "",
    );
    prompt.apply_edit(TextEdit::plain_char('x'));

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "read @sample.txtx");
    assert!(input.references().is_empty());
}

#[test]
fn editing_selected_reference_line_range_updates_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("read @sam");
    let token = prompt
        .active_reference_token()
        .expect("reference token should be active");
    prompt.insert_reference(
        &token,
        PathBuf::from("sample.txt"),
        RunReferenceKind::File,
        "",
    );
    prompt.insert_str("#4-9");

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "read @sample.txt#4-9");
    assert_eq!(
        input.references()[0].line_range(),
        Some(LineRange::new(4, 9))
    );
}

#[test]
fn quoted_reference_with_spaces_submits_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("read @\"my file");
    let token = prompt
        .active_reference_token()
        .expect("quoted reference token should be active");
    prompt.insert_reference(
        &token,
        PathBuf::from("my folder/file.txt"),
        RunReferenceKind::File,
        "",
    );

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "read @\"my folder/file.txt\"");
    assert_eq!(input.references().len(), 1);
    assert_eq!(
        input.references()[0].path(),
        Path::new("my folder/file.txt")
    );
}

#[test]
fn selected_directory_inserts_trailing_slash_reference() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("read @doc");
    let token = prompt
        .active_reference_token()
        .expect("reference token should be active");
    prompt.insert_reference(
        &token,
        PathBuf::from("docs"),
        RunReferenceKind::Directory,
        "",
    );

    let submitted = prompt.submit().expect("submitted prompt");
    let input = submitted.into_agent_input();

    assert_eq!(input.visible_text(), "read @docs/");
    assert_eq!(input.references().len(), 1);
    assert_eq!(input.references()[0].kind(), RunReferenceKind::Directory);
    assert_eq!(input.references()[0].path(), Path::new("docs"));

    let mut prompt = PromptComposer::new();
    prompt.insert_str("@doc");
    let token = prompt
        .active_reference_token()
        .expect("reference token should be active");
    prompt.insert_reference(
        &token,
        PathBuf::from("docs"),
        RunReferenceKind::Directory,
        "",
    );
    let token = prompt
        .active_reference_token()
        .expect("directory token should stay active");
    assert_eq!(token.search_query, "docs/");
}
#[test]
fn draft_edit_rejects_stale_revision_without_mutating_input() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("first");
    let stale = prompt.revision();
    prompt.insert_str(" second");

    assert_eq!(
        prompt.edit_draft(stale, 0..5, "changed", "changed".len()),
        Err(ComposerDraftEditError::StaleRevision {
            requested: stale,
            current: prompt.revision(),
        })
    );
    assert_eq!(prompt.text(), "first second");
}

#[test]
fn draft_snapshot_and_edit_are_bounded() {
    let mut prompt = PromptComposer::new();
    let oversized = "x".repeat(MAX_COMPOSER_DRAFT_BYTES + 1);
    prompt.insert_str(&oversized);
    assert_eq!(
        prompt.draft_snapshot(),
        Err(ComposerDraftEditError::DraftTooLarge {
            bytes: oversized.len(),
            max_bytes: MAX_COMPOSER_DRAFT_BYTES,
        })
    );

    let mut prompt = PromptComposer::new();
    let revision = prompt.revision();
    assert_eq!(
        prompt.edit_draft(revision, 0..0, &oversized, 0),
        Err(ComposerDraftEditError::DraftTooLarge {
            bytes: oversized.len(),
            max_bytes: MAX_COMPOSER_DRAFT_BYTES,
        })
    );
    assert!(prompt.is_empty());
    assert_eq!(prompt.revision(), revision);
}

#[test]
fn draft_edit_validates_utf8_ranges_and_preserves_revision_on_rejection() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("héllo");
    let revision = prompt.revision();

    assert_eq!(
        prompt.edit_draft(revision, 1..2, "x", 0),
        Err(ComposerDraftEditError::InvalidRange)
    );
    assert_eq!(prompt.text(), "héllo");
    assert_eq!(prompt.revision(), revision);

    assert_eq!(
        prompt.edit_draft(revision, 0..0, "", 2),
        Err(ComposerDraftEditError::InvalidCursor)
    );
    assert_eq!(prompt.text(), "héllo");
    assert_eq!(prompt.revision(), revision);
}

#[test]
fn draft_edit_rejects_structured_content_intersections() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("before ");
    prompt.insert_image(test_image_source("image-data"));
    let payload = prompt.inline_payload_ranges()[0].clone();
    let revision = prompt.revision();

    assert_eq!(
        prompt.edit_draft(
            revision,
            payload.start + 1..payload.end,
            "flattened",
            payload.start + "flattened".len(),
        ),
        Err(ComposerDraftEditError::StructuredContent)
    );
    assert_eq!(prompt.image_count(), 1);
    assert_eq!(prompt.revision(), revision);
}

#[test]
fn draft_edit_outside_structured_content_preserves_all_metadata() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("draft @sam");
    let token = prompt.active_reference_token().expect("reference token");
    prompt.insert_reference(
        &token,
        PathBuf::from("sample.txt"),
        RunReferenceKind::File,
        "",
    );
    prompt.insert_str(" use @dep");
    let token = prompt.active_reference_token().expect("skill token");
    prompt.insert_skill_mention(
        &token,
        "deploy",
        &SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: Some(".mimir/skills/deploy/SKILL.md".to_string()),
            bundled: false,
        },
    );
    prompt.insert_image(test_image_source("image-data"));
    prompt.insert_str(" ");
    let pasted = large_paste('z');
    prompt.insert_paste(&pasted);
    prompt.insert_str(" ask @xpl");
    let token = prompt.active_reference_token().expect("subagent token");
    prompt.insert_subagent_mention(
        &token,
        &crate::file_reference::SubagentMention::new("explore", "Search the codebase"),
    );

    let revision = prompt.revision();
    let snapshot = prompt
        .edit_draft(revision, 0.."draft".len(), "updated", "updated".len())
        .expect("plain-text edit should apply");
    assert_eq!(snapshot.revision, revision + 1);
    assert_eq!(snapshot.cursor, "updated".len());
    assert_eq!(snapshot.text, prompt.text());

    let input = prompt
        .prepare_submission()
        .expect("rich prompt")
        .into_agent_input();
    assert!(input.visible_text().starts_with("updated @sample.txt"));
    assert!(input.visible_text().contains(&pasted));
    assert_eq!(input.references().len(), 1);
    assert_eq!(input.references()[0].path(), Path::new("sample.txt"));
    assert_eq!(input.skills().len(), 1);
    assert_eq!(input.skills()[0].name(), "deploy");
    assert_eq!(input.subagent_mentions().len(), 1);
    assert_eq!(input.subagent_mentions()[0].name(), "explore");
    assert_eq!(input.images().len(), 1);
    assert_eq!(input.images()[0].source(), &test_image_source("image-data"));
}

#[test]
fn draft_edit_uses_native_undo_history() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("hello world");
    let revision = prompt.revision();
    prompt
        .edit_draft(revision, 0..0, "say ", "say ".len())
        .expect("draft edit");

    prompt.apply_edit(TextEdit::ctrl_char('u'));

    assert_eq!(prompt.text(), "hello world");
}

#[test]
fn history_navigation_restores_empty_draft() {
    let mut prompt = PromptComposer::new();
    prompt.insert_str("first");
    prompt.submit();

    prompt.history_previous();
    assert_eq!(prompt.text(), "first");

    prompt.history_next();
    assert!(prompt.is_empty());
}
