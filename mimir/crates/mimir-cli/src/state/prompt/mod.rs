// Mimir adapted paste numbering under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    ops::Range,
    path::PathBuf,
};

use cersei_agent::{RunImage, RunReference, RunReferenceKind, RunSkill, RunSubagentMention};

use cersei_types::ImageSource;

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
enum PromptPayload {
    LargePaste { placeholder: String, text: String },
    Image(SubmittedImage),
}

impl PromptPayload {
    fn placeholder(&self) -> &str {
        match self {
            Self::LargePaste { placeholder, .. } => placeholder,
            Self::Image(image) => image.placeholder(),
        }
    }

    fn submitted_image(&self) -> Option<SubmittedImage> {
        match self {
            Self::LargePaste { .. } => None,
            Self::Image(image) => Some(image.clone()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmittedImage {
    placeholder: String,
    source: ImageSource,
}

impl SubmittedImage {
    pub(crate) fn new(placeholder: String, source: ImageSource) -> Self {
        Self {
            placeholder,
            source,
        }
    }

    pub(crate) fn placeholder(&self) -> &str {
        &self.placeholder
    }

    fn into_run_image(self) -> RunImage {
        RunImage::new(self.placeholder, self.source)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmittedPrompt {
    text: String,
    references: Vec<RunReference>,
    skills: Vec<RunSkill>,
    subagents: Vec<RunSubagentMention>,
    images: Vec<SubmittedImage>,
}

impl SubmittedPrompt {
    pub(crate) fn new(text: String, references: Vec<RunReference>, skills: Vec<RunSkill>) -> Self {
        Self::with_attachments(text, references, skills, Vec::new(), Vec::new())
    }

    fn with_attachments(
        text: String,
        references: Vec<RunReference>,
        skills: Vec<RunSkill>,
        subagents: Vec<RunSubagentMention>,
        images: Vec<SubmittedImage>,
    ) -> Self {
        Self {
            text,
            references,
            skills,
            subagents,
            images,
        }
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn images(&self) -> &[SubmittedImage] {
        &self.images
    }

    pub(crate) fn has_images(&self) -> bool {
        !self.images().is_empty()
    }

    pub(crate) fn into_agent_input(self) -> cersei_agent::RunInput {
        cersei_agent::RunInput::new(self.text)
            .with_references(self.references)
            .with_skills(self.skills)
            .with_subagent_mentions(self.subagents)
            .with_images(self.images.into_iter().map(SubmittedImage::into_run_image))
    }
}

#[derive(Debug, Clone)]
pub struct PromptComposer {
    editor: TextEditor,
    history: Vec<String>,
    history_index: Option<usize>,
    draft_before_history: Option<String>,
    payloads: Vec<PromptPayload>,
    references: Vec<PromptReference>,
    skills: Vec<PromptSkillMention>,
    subagents: Vec<PromptSubagentMention>,
    revision: u64,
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
            payloads: Vec::new(),
            references: Vec::new(),
            skills: Vec::new(),
            subagents: Vec::new(),
            revision: 0,
        }
    }

    pub const fn textarea(&self) -> &ratatui_textarea::TextArea<'static> {
        self.editor.textarea()
    }

    pub(crate) const fn revision(&self) -> u64 {
        self.revision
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

    pub(crate) fn skill_mention_ranges(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.skills.iter().map(|mention| mention.range.clone())
    }

    pub(crate) fn subagent_mention_ranges(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.subagents.iter().map(|mention| mention.range.clone())
    }

    pub(crate) fn inline_payload_ranges(&self) -> Vec<Range<usize>> {
        let text = self.text();
        inline_payload_matches(&text, &self.payloads)
            .into_iter()
            .map(|found| found.range)
            .collect()
    }

    pub fn clear(&mut self) {
        self.editor.clear();
        self.history_index = None;
        self.draft_before_history = None;
        self.payloads.clear();
        self.references.clear();
        self.skills.clear();
        self.subagents.clear();
        self.bump_revision();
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
        self.sync_mentions_after_text_change(&old_text);

        self.bump_revision();
    }

    pub fn insert_paste(&mut self, text: &str) {
        let text = normalize_paste_newlines(text);
        let char_count = text.chars().count();
        if char_count > LARGE_PASTE_CHAR_THRESHOLD {
            self.leave_history_browse();
            self.prune_missing_payloads();
            let placeholder = self.next_large_paste_placeholder(char_count);
            let old_text = self.text();
            self.editor.insert_str(&placeholder);
            self.payloads.push(PromptPayload::LargePaste {
                placeholder,
                text: text.into_owned(),
            });
            self.sync_mentions_after_text_change(&old_text);

            self.bump_revision();
            return;
        }

        self.insert_str(&text);
    }
    pub fn insert_image(&mut self, source: ImageSource) -> String {
        self.leave_history_browse();
        self.prune_missing_payloads();
        let placeholder = self.next_image_placeholder();
        let old_text = self.text();
        self.editor.insert_str(&placeholder);
        self.payloads.push(PromptPayload::Image(SubmittedImage::new(
            placeholder.clone(),
            source,
        )));
        self.sync_mentions_after_text_change(&old_text);

        self.bump_revision();
        placeholder
    }

    pub fn insert_image_at_token(
        &mut self,
        token: &ReferenceToken,
        source: ImageSource,
    ) -> Option<String> {
        self.leave_history_browse();
        self.prune_missing_payloads();
        let placeholder = self.next_image_placeholder();
        if !self.replace_range(token.start, token.end, &placeholder) {
            return None;
        }
        self.payloads.push(PromptPayload::Image(SubmittedImage::new(
            placeholder.clone(),
            source,
        )));
        self.bump_revision();
        Some(placeholder)
    }

    pub fn image_count(&self) -> usize {
        image_count_for_submission(&self.text(), &self.payloads)
    }

    pub fn insert_newline(&mut self) {
        self.leave_history_browse();
        let old_text = self.text();
        self.editor.insert_newline();
        self.sync_mentions_after_text_change(&old_text);

        self.bump_revision();
    }

    pub(crate) fn apply_edit(&mut self, edit: TextEdit) -> bool {
        self.leave_history_browse();
        if let Some(range) = self.payload_range_for_edit(edit) {
            self.replace_range(range.start, range.end, "");
            return true;
        }
        let old_text = self.text();
        let handled = self.editor.apply_edit(edit);
        if handled {
            self.prune_missing_payloads();
            self.sync_mentions_after_text_change(&old_text);
            self.bump_revision();
        }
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
        let (replacement, following_inline_space_len) =
            self.mention_replacement(token, &visible_text);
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

    pub(crate) fn insert_subagent_mention(
        &mut self,
        token: &ReferenceToken,
        subagent: &crate::file_reference::SubagentMention,
    ) {
        self.leave_history_browse();
        let visible_text = format!("@{}", subagent.name);
        let (replacement, following_inline_space_len) =
            self.mention_replacement(token, &visible_text);
        let mention_range = token.start..token.start + visible_text.len();
        if !self.replace_range(token.start, token.end, &replacement) {
            return;
        }
        self.subagents.push(PromptSubagentMention {
            range: mention_range,
            visible_text,
            name: subagent.name.clone(),
            description: subagent.description.clone(),
        });
        self.subagents
            .sort_unstable_by_key(|mention| mention.range.start);
        self.move_cursor_to_byte_offset(
            token.start + replacement.len() + following_inline_space_len.unwrap_or_default(),
        );
    }

    pub fn active_reference_token(&self) -> Option<ReferenceToken> {
        active_reference_token(&self.text(), self.cursor_byte_offset()?)
    }

    pub fn prepare_submission(&self) -> Option<SubmittedPrompt> {
        let text = self.text();
        let submitted = self.expanded_text().trim().to_string();
        if submitted.is_empty() {
            return None;
        }

        let references = references_for_submission(&text, &self.references);
        let skills = skills_for_submission(&text, &self.skills);
        let subagents = subagents_for_submission(&text, &self.subagents);
        let images = images_for_submission(&text, &self.payloads);
        Some(SubmittedPrompt::with_attachments(
            submitted, references, skills, subagents, images,
        ))
    }

    pub fn commit_submission(&mut self, submitted: &SubmittedPrompt) {
        self.clear();
        if !submitted.has_images() {
            self.history.push(submitted.text().to_string());
        }
    }

    pub fn submit(&mut self) -> Option<SubmittedPrompt> {
        let submitted = self.prepare_submission()?;
        self.commit_submission(&submitted);
        Some(submitted)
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
        self.payloads.clear();
        self.references.clear();
        self.skills.clear();
        self.subagents.clear();
        self.bump_revision();
    }

    fn leave_history_browse(&mut self) {
        self.history_index = None;
        self.draft_before_history = None;
    }

    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    pub(crate) fn expanded_text(&self) -> String {
        expand_inline_payloads(&self.text(), &self.payloads)
    }

    fn cursor_byte_offset(&self) -> Option<usize> {
        self.editor.cursor_byte_offset()
    }

    fn replace_range(&mut self, start: usize, end: usize, replacement: &str) -> bool {
        let old_text = self.text();
        if !self.editor.replace_range(start, end, replacement) {
            return false;
        }
        self.prune_missing_payloads();
        self.sync_mentions_after_text_change(&old_text);

        self.bump_revision();
        true
    }

    fn move_cursor_to_byte_offset(&mut self, offset: usize) {
        self.editor.move_cursor_to_byte_offset(offset);

        self.bump_revision();
    }

    fn sync_mentions_after_text_change(&mut self, old_text: &str) {
        if self.references.is_empty() && self.skills.is_empty() && self.subagents.is_empty() {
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
        for subagent in &mut self.subagents {
            diff.apply_to_range(&mut subagent.range, inserted_text);
        }
        self.subagents
            .retain(|subagent| subagent.sync_from_text(&new_text));
    }

    fn mention_replacement(
        &self,
        token: &ReferenceToken,
        visible_text: &str,
    ) -> (String, Option<usize>) {
        let following_inline_space_len = self
            .text()
            .get(token.end..)
            .and_then(|tail| tail.chars().next())
            .filter(|character| matches!(character, ' ' | '\t'))
            .map(char::len_utf8);
        let replacement = if following_inline_space_len.is_some() {
            visible_text.to_string()
        } else {
            format!("{visible_text} ")
        };
        (replacement, following_inline_space_len)
    }

    fn payload_range_for_edit(&self, edit: TextEdit) -> Option<Range<usize>> {
        let cursor = self.cursor_byte_offset()?;
        if edit.is_plain_backspace() {
            self.payload_range_touching(cursor, PayloadEditDirection::Backward)
        } else if edit.is_plain_delete() {
            self.payload_range_touching(cursor, PayloadEditDirection::Forward)
        } else {
            None
        }
    }

    fn payload_range_touching(
        &self,
        cursor: usize,
        direction: PayloadEditDirection,
    ) -> Option<Range<usize>> {
        if self.payloads.is_empty() {
            return None;
        }

        let text = self.text();
        inline_payload_matches(&text, &self.payloads)
            .into_iter()
            .find(|found| direction.touches(cursor, &found.range))
            .map(|found| found.range)
    }

    fn next_large_paste_placeholder(&self, char_count: usize) -> String {
        let base = format!("[Pasted Content {char_count} chars]");
        let prefix = format!("{base} #");
        let mut max_suffix = 0usize;

        for payload in &self.payloads {
            let PromptPayload::LargePaste { placeholder, .. } = payload else {
                continue;
            };
            if placeholder == &base {
                max_suffix = max_suffix.max(1);
                continue;
            }
            if let Some(suffix) = placeholder.strip_prefix(&prefix)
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

    fn next_image_placeholder(&self) -> String {
        let text = self.text();
        let mut next = 1usize;
        loop {
            let placeholder = format!("[Image #{next}]");
            let conflicts_with_payload = self
                .payloads
                .iter()
                .any(|payload| payload.placeholder() == placeholder);
            if !conflicts_with_payload && !text.contains(&placeholder) {
                return placeholder;
            }
            next = next.saturating_add(1);
        }
    }

    fn prune_missing_payloads(&mut self) {
        if self.payloads.is_empty() {
            return;
        }

        let text = self.text();
        let mut visible_counts = vec![0usize; self.payloads.len()];
        for found in inline_payload_matches(&text, &self.payloads) {
            visible_counts[found.payload_index] += 1;
        }

        let mut payload_index = 0usize;
        self.payloads.retain(|_| {
            let keep = visible_counts.get_mut(payload_index).is_some_and(|count| {
                if *count == 0 {
                    return false;
                }
                *count -= 1;
                true
            });
            payload_index += 1;
            keep
        });
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptPayloadMatch {
    payload_index: usize,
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
struct PromptSubagentMention {
    range: Range<usize>,
    visible_text: String,
    name: String,
    description: String,
}

impl PromptSubagentMention {
    fn to_run_subagent(&self, text: &str) -> Option<RunSubagentMention> {
        let visible_text = text.get(self.range.clone())?;
        (visible_text == self.visible_text).then(|| {
            RunSubagentMention::new(
                visible_text.to_string(),
                self.name.clone(),
                self.description.clone(),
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
enum PayloadEditDirection {
    Backward,
    Forward,
}

impl PayloadEditDirection {
    const fn touches(self, cursor: usize, range: &Range<usize>) -> bool {
        match self {
            Self::Backward => range.start < cursor && cursor <= range.end,
            Self::Forward => range.start <= cursor && cursor < range.end,
        }
    }
}

fn inline_payload_matches(text: &str, payloads: &[PromptPayload]) -> Vec<PromptPayloadMatch> {
    if payloads.is_empty() {
        return Vec::new();
    }

    let mut placeholders = payloads
        .iter()
        .enumerate()
        .map(|(index, payload)| (index, payload.placeholder()))
        .collect::<Vec<_>>();
    placeholders.sort_unstable_by_key(|(_, placeholder)| std::cmp::Reverse(placeholder.len()));

    let mut found = Vec::new();
    let mut cursor = 0usize;
    while cursor < text.len() {
        if let Some((payload_index, placeholder)) = placeholders
            .iter()
            .find(|(_, placeholder)| text[cursor..].starts_with(*placeholder))
        {
            let end = cursor + placeholder.len();
            found.push(PromptPayloadMatch {
                payload_index: *payload_index,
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

fn image_count_for_submission(text: &str, payloads: &[PromptPayload]) -> usize {
    let mut seen_payloads = HashSet::new();
    inline_payload_matches(text, payloads)
        .into_iter()
        .filter(|found| matches!(payloads[found.payload_index], PromptPayload::Image(_)))
        .filter(|found| seen_payloads.insert(found.payload_index))
        .count()
}

fn images_for_submission(text: &str, payloads: &[PromptPayload]) -> Vec<SubmittedImage> {
    let mut seen_payloads = HashSet::new();
    inline_payload_matches(text, payloads)
        .into_iter()
        .filter_map(|found| {
            seen_payloads
                .insert(found.payload_index)
                .then(|| payloads[found.payload_index].submitted_image())?
        })
        .collect()
}

fn skills_for_submission(text: &str, skills: &[PromptSkillMention]) -> Vec<RunSkill> {
    let mut skills = skills.iter().collect::<Vec<_>>();
    skills.sort_unstable_by_key(|skill| skill.range.start);
    skills
        .into_iter()
        .filter_map(|skill| skill.to_run_skill(text))
        .collect()
}

fn subagents_for_submission(
    text: &str,
    subagents: &[PromptSubagentMention],
) -> Vec<RunSubagentMention> {
    let mut subagents = subagents.iter().collect::<Vec<_>>();
    subagents.sort_unstable_by_key(|subagent| subagent.range.start);
    subagents
        .into_iter()
        .filter_map(|subagent| subagent.to_run_subagent(text))
        .collect()
}

impl Default for PromptComposer {
    fn default() -> Self {
        Self::new()
    }
}

fn expand_inline_payloads(text: &str, payloads: &[PromptPayload]) -> String {
    if payloads.is_empty() {
        return text.to_string();
    }

    let mut text_by_placeholder = HashMap::<&str, VecDeque<&str>>::new();
    for payload in payloads {
        let PromptPayload::LargePaste { placeholder, text } = payload else {
            continue;
        };
        text_by_placeholder
            .entry(placeholder)
            .or_default()
            .push_back(text);
    }

    let mut placeholders = text_by_placeholder
        .keys()
        .map(|placeholder| (*placeholder).to_string())
        .collect::<Vec<_>>();
    placeholders.sort_unstable_by_key(|placeholder| std::cmp::Reverse(placeholder.len()));

    let mut expanded = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while cursor < text.len() {
        let replacement = placeholders.iter().find_map(|placeholder| {
            text[cursor..].starts_with(placeholder).then(|| {
                text_by_placeholder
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
