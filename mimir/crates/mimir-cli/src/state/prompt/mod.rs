// Mimir adapted paste numbering under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
    path::PathBuf,
};

use cersei_agent::{RunReference, RunReferenceKind, RunSkill};

use super::text_editor::{TextEdit, TextEditor, normalize_paste_newlines};
use references::{
    PromptReference, active_reference_token, reference_text_for_path, references_for_submission,
    visible_path_for_reference,
};

mod references;
pub(crate) use references::ReferenceToken;

/// Threshold for hiding large pasted text behind a placeholder.
pub(crate) const LARGE_PASTE_CHAR_THRESHOLD: usize = 1000;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingPaste {
    placeholder: String,
    text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmittedPrompt {
    text: String,
    references: Vec<RunReference>,
    skills: Vec<RunSkill>,
}

impl SubmittedPrompt {
    pub(crate) fn new(text: String, references: Vec<RunReference>, skills: Vec<RunSkill>) -> Self {
        Self {
            text,
            references,
            skills,
        }
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn into_agent_input(self) -> cersei_agent::RunInput {
        cersei_agent::RunInput::new(self.text)
            .with_references(self.references)
            .with_skills(self.skills)
    }
}

#[derive(Debug, Clone)]
pub struct PromptComposer {
    editor: TextEditor,
    history: Vec<String>,
    history_index: Option<usize>,
    draft_before_history: Option<String>,
    pending_pastes: Vec<PendingPaste>,
    references: Vec<PromptReference>,
    skills: Vec<PromptSkillMention>,
}

impl PromptComposer {
    pub fn new() -> Self {
        Self::with_editor(TextEditor::new())
    }

    fn with_editor(editor: TextEditor) -> Self {
        Self {
            editor,
            history: Vec::new(),
            history_index: None,
            draft_before_history: None,
            pending_pastes: Vec::new(),
            references: Vec::new(),
            skills: Vec::new(),
        }
    }

    pub const fn textarea(&self) -> &ratatui_textarea::TextArea<'static> {
        self.editor.textarea()
    }

    pub fn history(&self) -> &[String] {
        &self.history
    }

    pub fn is_empty(&self) -> bool {
        self.editor.is_empty()
    }

    pub const fn is_browsing_history(&self) -> bool {
        self.history_index.is_some()
    }

    pub fn can_browse_history(&self) -> bool {
        !self.history.is_empty() && (self.is_empty() || self.is_browsing_history())
    }

    pub fn text(&self) -> String {
        self.editor.text()
    }

    pub fn visual_line_count(&self, width: u16) -> usize {
        self.editor.visual_line_count(width)
    }

    pub(crate) fn skill_mention_ranges(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.skills.iter().map(|mention| mention.range.clone())
    }

    pub(crate) fn pending_paste_ranges(&self) -> Vec<Range<usize>> {
        let text = self.text();
        pending_paste_matches(&text, &self.pending_pastes)
            .into_iter()
            .map(|found| found.range)
            .collect()
    }

    pub fn clear(&mut self) {
        self.editor.clear();
        self.history_index = None;
        self.draft_before_history = None;
        self.pending_pastes.clear();
        self.references.clear();
        self.skills.clear();
    }

    pub fn replace_text(&mut self, text: &str) {
        self.set_text(text);
        self.history_index = None;
        self.draft_before_history = None;
    }

    pub fn insert_str(&mut self, text: &str) {
        self.leave_history_browse();
        let old_text = self.text();
        self.editor.insert_str(text);
        self.sync_references_after_text_change(&old_text);
    }

    pub fn insert_paste(&mut self, text: &str) {
        let text = normalize_paste_newlines(text);
        let char_count = text.chars().count();
        if char_count > LARGE_PASTE_CHAR_THRESHOLD {
            self.leave_history_browse();
            self.prune_missing_pending_pastes();
            let placeholder = self.next_large_paste_placeholder(char_count);
            let old_text = self.text();
            self.editor.insert_str(&placeholder);
            self.pending_pastes.push(PendingPaste {
                placeholder,
                text: text.into_owned(),
            });
            self.sync_references_after_text_change(&old_text);
            return;
        }

        self.insert_str(&text);
    }

    pub fn insert_newline(&mut self) {
        self.leave_history_browse();
        let old_text = self.text();
        self.editor.insert_newline();
        self.sync_references_after_text_change(&old_text);
    }

    pub(crate) fn apply_edit(&mut self, edit: TextEdit) -> bool {
        self.leave_history_browse();
        if let Some(range) = self.pending_paste_range_for_edit(edit) {
            self.replace_range(range.start, range.end, "");
            return true;
        }
        let old_text = self.text();
        let handled = self.editor.apply_edit(edit);
        self.prune_missing_pending_pastes();
        self.sync_references_after_text_change(&old_text);
        handled
    }

    pub fn insert_reference(
        &mut self,
        token: &ReferenceToken,
        path: PathBuf,
        kind: RunReferenceKind,
        suffix: &str,
    ) {
        self.leave_history_browse();
        let visible_path = visible_path_for_reference(&path, kind);
        let line_range = suffix.parse().ok();
        let replacement = reference_text_for_path(&visible_path, token.is_quoted(), suffix);
        let reference_range = token.start..token.start + replacement.len();
        if !self.replace_range(token.start, token.end, &replacement) {
            return;
        }
        self.references.push(PromptReference {
            range: reference_range.clone(),
            visible_path,
            path,
            kind,
            line_range,
        });
        self.references
            .sort_unstable_by_key(|reference| reference.range.start);
        if matches!(kind, RunReferenceKind::Directory) && replacement.ends_with('"') {
            self.move_cursor_to_byte_offset(reference_range.end.saturating_sub(1));
        }
    }

    pub fn insert_skill_mention(
        &mut self,
        token: &ReferenceToken,
        skill: &cersei_tools::skills::SkillMeta,
    ) {
        self.leave_history_browse();
        let visible_text = format!("@{}", skill.name);
        let following_inline_space_len = self
            .text()
            .get(token.end..)
            .and_then(|tail| tail.chars().next())
            .filter(|character| matches!(character, ' ' | '\t'))
            .map(char::len_utf8);
        let replacement = if following_inline_space_len.is_some() {
            visible_text.clone()
        } else {
            format!("{visible_text} ")
        };
        let mention_range = token.start..token.start + visible_text.len();
        if !self.replace_range(token.start, token.end, &replacement) {
            return;
        }
        self.skills.push(PromptSkillMention {
            range: mention_range.clone(),
            visible_text,
            name: skill.name.clone(),
            path: skill.path.as_ref().map(PathBuf::from),
        });
        self.skills
            .sort_unstable_by_key(|mention| mention.range.start);
        self.move_cursor_to_byte_offset(
            token.start + replacement.len() + following_inline_space_len.unwrap_or_default(),
        );
    }

    pub fn active_reference_token(&self) -> Option<ReferenceToken> {
        active_reference_token(&self.text(), self.cursor_byte_offset()?)
    }

    pub fn submit(&mut self) -> Option<SubmittedPrompt> {
        let text = self.text();
        let submitted = self.expanded_text().trim().to_string();
        let references = references_for_submission(&text, &self.references);
        let skills = skills_for_submission(&text, &self.skills);
        self.clear();
        if submitted.is_empty() {
            return None;
        }

        self.history.push(submitted.clone());
        Some(SubmittedPrompt::new(submitted, references, skills))
    }

    pub fn history_previous(&mut self) {
        if self.history.is_empty() {
            return;
        }

        if self.history_index.is_none() {
            self.draft_before_history = Some(self.text());
        }

        let index = self
            .history_index
            .map_or(self.history.len() - 1, |index| index.saturating_sub(1));
        self.history_index = Some(index);
        self.set_text(&self.history[index].clone());
    }

    pub fn history_next(&mut self) {
        let Some(index) = self.history_index else {
            return;
        };

        if index + 1 < self.history.len() {
            let next = index + 1;
            self.history_index = Some(next);
            self.set_text(&self.history[next].clone());
        } else {
            let draft = self.draft_before_history.take().unwrap_or_default();
            self.history_index = None;
            self.set_text(&draft);
        }
    }

    fn set_text(&mut self, text: &str) {
        self.editor.replace_text(text);
        self.pending_pastes.clear();
        self.references.clear();
        self.skills.clear();
    }

    fn leave_history_browse(&mut self) {
        self.history_index = None;
        self.draft_before_history = None;
    }

    fn expanded_text(&self) -> String {
        expand_pending_pastes(&self.text(), &self.pending_pastes)
    }

    fn cursor_byte_offset(&self) -> Option<usize> {
        self.editor.cursor_byte_offset()
    }

    fn replace_range(&mut self, start: usize, end: usize, replacement: &str) -> bool {
        let old_text = self.text();
        if !self.editor.replace_range(start, end, replacement) {
            return false;
        }
        self.prune_missing_pending_pastes();
        self.sync_references_after_text_change(&old_text);
        true
    }

    fn move_cursor_to_byte_offset(&mut self, offset: usize) {
        self.editor.move_cursor_to_byte_offset(offset);
    }

    fn sync_references_after_text_change(&mut self, old_text: &str) {
        if self.references.is_empty() && self.skills.is_empty() {
            return;
        }
        let new_text = self.text();
        let Some(diff) = TextDiff::between(old_text, &new_text) else {
            return;
        };
        let inserted_text = new_text.get(diff.new_changed.clone()).unwrap_or("");
        for reference in &mut self.references {
            diff.apply_to_range(&mut reference.range, inserted_text);
        }
        self.references
            .retain_mut(|reference| reference.sync_from_text(&new_text));
        for skill in &mut self.skills {
            diff.apply_to_range(&mut skill.range, inserted_text);
        }
        self.skills.retain(|skill| skill.sync_from_text(&new_text));
    }

    fn pending_paste_range_for_edit(&self, edit: TextEdit) -> Option<Range<usize>> {
        let cursor = self.cursor_byte_offset()?;
        if edit.is_plain_backspace() {
            self.pending_paste_range_touching(cursor, PasteEditDirection::Backward)
        } else if edit.is_plain_delete() {
            self.pending_paste_range_touching(cursor, PasteEditDirection::Forward)
        } else {
            None
        }
    }

    fn pending_paste_range_touching(
        &self,
        cursor: usize,
        direction: PasteEditDirection,
    ) -> Option<Range<usize>> {
        if self.pending_pastes.is_empty() {
            return None;
        }

        let text = self.text();
        pending_paste_matches(&text, &self.pending_pastes)
            .into_iter()
            .find(|found| direction.touches(cursor, &found.range))
            .map(|found| found.range)
    }

    fn next_large_paste_placeholder(&self, char_count: usize) -> String {
        let base = format!("[Pasted Content {char_count} chars]");
        let prefix = format!("{base} #");
        let mut max_suffix = 0usize;

        for paste in &self.pending_pastes {
            if paste.placeholder == base {
                max_suffix = max_suffix.max(1);
                continue;
            }
            if let Some(suffix) = paste.placeholder.strip_prefix(&prefix)
                && let Ok(value) = suffix.parse::<usize>()
            {
                max_suffix = max_suffix.max(value);
            }
        }

        if max_suffix == 0 {
            base
        } else {
            format!("{base} #{}", max_suffix + 1)
        }
    }

    fn prune_missing_pending_pastes(&mut self) {
        if self.pending_pastes.is_empty() {
            return;
        }

        let text = self.text();
        let mut visible_counts = vec![0usize; self.pending_pastes.len()];
        for found in pending_paste_matches(&text, &self.pending_pastes) {
            visible_counts[found.paste_index] += 1;
        }

        let mut paste_index = 0usize;
        self.pending_pastes.retain(|_| {
            let keep = visible_counts.get_mut(paste_index).is_some_and(|count| {
                if *count == 0 {
                    return false;
                }
                *count -= 1;
                true
            });
            paste_index += 1;
            keep
        });
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingPasteMatch {
    paste_index: usize,
    range: Range<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptSkillMention {
    range: Range<usize>,
    visible_text: String,
    name: String,
    path: Option<PathBuf>,
}

impl PromptSkillMention {
    fn to_run_skill(&self, text: &str) -> Option<RunSkill> {
        let visible_text = text.get(self.range.clone())?;
        (visible_text == self.visible_text).then(|| {
            RunSkill::new(
                visible_text.to_string(),
                self.name.clone(),
                self.path.clone(),
            )
        })
    }

    fn sync_from_text(&self, text: &str) -> bool {
        text.get(self.range.clone())
            .is_some_and(|visible_text| visible_text == self.visible_text)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TextDiff {
    old_changed: Range<usize>,
    new_changed: Range<usize>,
}

impl TextDiff {
    fn between(old_text: &str, new_text: &str) -> Option<Self> {
        if old_text == new_text {
            return None;
        }

        let mut prefix = 0usize;
        for ((old_index, old_char), (new_index, new_char)) in
            old_text.char_indices().zip(new_text.char_indices())
        {
            if old_char != new_char {
                break;
            }
            prefix = old_index
                .saturating_add(old_char.len_utf8())
                .min(new_index.saturating_add(new_char.len_utf8()));
        }

        let mut old_suffix = old_text.len();
        let mut new_suffix = new_text.len();
        while old_suffix > prefix && new_suffix > prefix {
            let Some(old_char) = old_text[..old_suffix].chars().next_back() else {
                break;
            };
            let Some(new_char) = new_text[..new_suffix].chars().next_back() else {
                break;
            };
            if old_char != new_char {
                break;
            }
            old_suffix -= old_char.len_utf8();
            new_suffix -= new_char.len_utf8();
        }

        Some(Self {
            old_changed: prefix..old_suffix,
            new_changed: prefix..new_suffix,
        })
    }

    fn apply_to_range(&self, range: &mut Range<usize>, inserted_text: &str) {
        let old_len = self.old_changed.end.saturating_sub(self.old_changed.start);
        let new_len = self.new_changed.end.saturating_sub(self.new_changed.start);
        let delta = isize::try_from(new_len).unwrap_or(isize::MAX)
            - isize::try_from(old_len).unwrap_or(isize::MAX);
        let insertion = self.old_changed.is_empty();

        if insertion && self.old_changed.start == range.end {
            if inserted_text.starts_with('#') {
                range.end = shift_offset(range.end, delta);
            } else if !inserted_text
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
            {
                range.end = range.start;
            }
            return;
        }

        if self.old_changed.end <= range.start {
            range.start = shift_offset(range.start, delta);
            range.end = shift_offset(range.end, delta);
            return;
        }

        if self.old_changed.start >= range.end
            && !(insertion && self.old_changed.start == range.end)
        {
            return;
        }

        if self.old_changed.start <= range.start {
            range.start = self.new_changed.start;
        }
        range.end = shift_offset(range.end, delta).max(range.start);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PasteEditDirection {
    Backward,
    Forward,
}

impl PasteEditDirection {
    const fn touches(self, cursor: usize, range: &Range<usize>) -> bool {
        match self {
            Self::Backward => range.start < cursor && cursor <= range.end,
            Self::Forward => range.start <= cursor && cursor < range.end,
        }
    }
}

fn pending_paste_matches(text: &str, pending_pastes: &[PendingPaste]) -> Vec<PendingPasteMatch> {
    if pending_pastes.is_empty() {
        return Vec::new();
    }

    let mut placeholders = pending_pastes
        .iter()
        .enumerate()
        .map(|(index, paste)| (index, paste.placeholder.as_str()))
        .collect::<Vec<_>>();
    placeholders.sort_unstable_by_key(|(_, placeholder)| std::cmp::Reverse(placeholder.len()));

    let mut found = Vec::new();
    let mut cursor = 0usize;
    while cursor < text.len() {
        if let Some((paste_index, placeholder)) = placeholders
            .iter()
            .find(|(_, placeholder)| text[cursor..].starts_with(*placeholder))
        {
            let end = cursor + placeholder.len();
            found.push(PendingPasteMatch {
                paste_index: *paste_index,
                range: cursor..end,
            });
            cursor = end;
        } else if let Some(character) = text[cursor..].chars().next() {
            cursor += character.len_utf8();
        } else {
            break;
        }
    }

    found
}

fn skills_for_submission(text: &str, skills: &[PromptSkillMention]) -> Vec<RunSkill> {
    let mut skills = skills.iter().collect::<Vec<_>>();
    skills.sort_unstable_by_key(|skill| skill.range.start);
    skills
        .into_iter()
        .filter_map(|skill| skill.to_run_skill(text))
        .collect()
}

impl Default for PromptComposer {
    fn default() -> Self {
        Self::new()
    }
}

fn expand_pending_pastes(text: &str, pending_pastes: &[PendingPaste]) -> String {
    if pending_pastes.is_empty() {
        return text.to_string();
    }

    let mut pending_by_placeholder = HashMap::<&str, VecDeque<&str>>::new();
    for paste in pending_pastes {
        pending_by_placeholder
            .entry(&paste.placeholder)
            .or_default()
            .push_back(&paste.text);
    }

    let mut placeholders = pending_by_placeholder
        .keys()
        .map(|placeholder| (*placeholder).to_string())
        .collect::<Vec<_>>();
    placeholders.sort_unstable_by_key(|placeholder| std::cmp::Reverse(placeholder.len()));

    let mut expanded = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while cursor < text.len() {
        let replacement = placeholders.iter().find_map(|placeholder| {
            text[cursor..].starts_with(placeholder).then(|| {
                pending_by_placeholder
                    .get_mut(placeholder.as_str())
                    .and_then(VecDeque::pop_front)
                    .map(|actual| (placeholder.as_str(), actual))
            })?
        });

        if let Some((placeholder, actual)) = replacement {
            expanded.push_str(actual);
            cursor += placeholder.len();
        } else if let Some(character) = text[cursor..].chars().next() {
            expanded.push(character);
            cursor += character.len_utf8();
        } else {
            break;
        }
    }

    expanded
}

fn shift_offset(offset: usize, delta: isize) -> usize {
    if delta >= 0 {
        offset.saturating_add(delta.unsigned_abs())
    } else {
        offset.saturating_sub(delta.unsigned_abs())
    }
}

#[cfg(test)]
mod tests;
