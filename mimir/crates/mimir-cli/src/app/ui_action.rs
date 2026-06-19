use crate::state::{
    InputSurface, OverlayInputAction,
    prompt::{TextEdit, TextEditKey, TextEditModifiers},
};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UiAction {
    Global(GlobalAction),
    Overlay(OverlayInputAction),
    Permission(PermissionInputAction),
    UserRequest(UserRequestInputAction),
    PlanReview(PlanReviewInputAction),
    PlanView(PlanViewInputAction),
    TranscriptExpansion(TranscriptExpansionInputAction),
    Prompt(PromptInputAction),
    Ignore,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GlobalAction {
    TogglePlanView,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PermissionInputAction {
    Activate,
    AllowForSession,
    AllowOnce,
    Deny,
    Next,
    Previous,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UserRequestInputAction {
    AddNotes,
    Back,
    EditText(TextEdit),
    InsertNewline,
    Interrupt,
    Next,
    NextQuestion,
    Previous,
    PreviousQuestion,
    Select(usize),
    Submit,
    ToggleHighlighted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanReviewInputAction {
    Activate,
    Back,
    Next,
    Previous,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanViewInputAction {
    Back,
    End,
    Home,
    MoveLeft,
    MoveRight,
    Next,
    OpenPlanPath,
    PageDown,
    PageUp,
    Previous,
    SavePlan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TranscriptExpansionInputAction {
    Back,
    BackTab,
    End,
    Home,
    Interrupt,
    Next,
    PageDown,
    PageUp,
    Previous,
    ShowFullTranscript,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptInputAction {
    Back,
    BackTab,
    ClearInput,
    EditText(TextEdit),
    End,
    EnterBashMode,
    Home,
    InsertNewline,
    Interrupt,
    Next,
    OpenCommandMenu,
    OpenLatestTranscript,
    PageDown,
    PageUp,
    Previous,
    Submit,
}

impl UiAction {
    pub(crate) fn from_key(surface: InputSurface, key_event: KeyEvent) -> Self {
        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('p' | 'P'))
        {
            return Self::Global(GlobalAction::TogglePlanView);
        }

        match surface {
            InputSurface::Overlay => overlay_action(key_event),
            InputSurface::PermissionRequest => permission_action(key_event),
            InputSurface::UserRequest => user_request_action(key_event),
            InputSurface::PlanReview => plan_review_action(key_event),
            InputSurface::PlanView { allow_actions } => plan_view_action(key_event, allow_actions),
            InputSurface::TranscriptExpansion => transcript_expansion_action(key_event),
            InputSurface::Prompt => prompt_action(key_event),
        }
    }
}

fn permission_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Enter => PermissionInputAction::Activate,
        KeyCode::Char('y' | 'Y') => PermissionInputAction::AllowOnce,
        KeyCode::Char('a' | 'A') => PermissionInputAction::AllowForSession,
        KeyCode::Esc | KeyCode::Char('n' | 'N') => PermissionInputAction::Deny,
        KeyCode::Down | KeyCode::Right | KeyCode::Tab => PermissionInputAction::Next,
        KeyCode::Up | KeyCode::Left | KeyCode::BackTab => PermissionInputAction::Previous,
        _ => return UiAction::Ignore,
    };
    UiAction::Permission(action)
}

fn user_request_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Enter
            if key_event.modifiers.contains(KeyModifiers::ALT)
                || key_event.modifiers.contains(KeyModifiers::SHIFT) =>
        {
            UserRequestInputAction::InsertNewline
        }
        KeyCode::Enter => UserRequestInputAction::Submit,
        KeyCode::Tab => UserRequestInputAction::AddNotes,
        KeyCode::Esc => UserRequestInputAction::Back,
        KeyCode::Char('c' | 'C') if key_event.modifiers.contains(KeyModifiers::CONTROL) => {
            UserRequestInputAction::Interrupt
        }
        KeyCode::Char(' ') => UserRequestInputAction::ToggleHighlighted,
        KeyCode::Char(ch) if ch.is_ascii_digit() && ch != '0' => {
            let index =
                usize::try_from(ch.to_digit(10).unwrap_or(1).saturating_sub(1)).unwrap_or_default();
            UserRequestInputAction::Select(index)
        }
        KeyCode::Down => UserRequestInputAction::Next,
        KeyCode::Up => UserRequestInputAction::Previous,
        KeyCode::Right => UserRequestInputAction::NextQuestion,
        KeyCode::Left => UserRequestInputAction::PreviousQuestion,
        _ => UserRequestInputAction::EditText(text_edit(key_event)),
    };
    UiAction::UserRequest(action)
}

fn overlay_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Esc => OverlayInputAction::Back,
        KeyCode::Up => OverlayInputAction::Previous,
        KeyCode::Down | KeyCode::Tab => OverlayInputAction::Next,
        KeyCode::BackTab => OverlayInputAction::BackTab,
        KeyCode::Left => OverlayInputAction::MoveLeft,
        KeyCode::Right => OverlayInputAction::MoveRight,
        KeyCode::Enter => OverlayInputAction::Activate,
        _ => OverlayInputAction::EditText(text_edit(key_event)),
    };
    UiAction::Overlay(action)
}

fn plan_review_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Esc | KeyCode::Char('b' | 'B') => PlanReviewInputAction::Back,
        KeyCode::Up => PlanReviewInputAction::Previous,
        KeyCode::Down => PlanReviewInputAction::Next,
        KeyCode::Enter => PlanReviewInputAction::Activate,
        _ => return UiAction::Ignore,
    };
    UiAction::PlanReview(action)
}

fn plan_view_action(key_event: KeyEvent, allow_actions: bool) -> UiAction {
    let action = match key_event.code {
        KeyCode::Esc | KeyCode::Char('b' | 'B') if allow_actions => PlanViewInputAction::Back,
        KeyCode::Tab | KeyCode::Right => PlanViewInputAction::MoveRight,
        KeyCode::Left => PlanViewInputAction::MoveLeft,
        KeyCode::Up => PlanViewInputAction::Previous,
        KeyCode::Down => PlanViewInputAction::Next,
        KeyCode::PageUp => PlanViewInputAction::PageUp,
        KeyCode::PageDown => PlanViewInputAction::PageDown,
        KeyCode::Home => PlanViewInputAction::Home,
        KeyCode::End => PlanViewInputAction::End,
        KeyCode::Char('o' | 'O') if allow_actions => PlanViewInputAction::OpenPlanPath,
        KeyCode::Char('s' | 'S') if allow_actions => PlanViewInputAction::SavePlan,
        _ => return UiAction::Ignore,
    };
    UiAction::PlanView(action)
}

fn transcript_expansion_action(key_event: KeyEvent) -> UiAction {
    let action = match (key_event.modifiers, key_event.code) {
        (modifiers, KeyCode::Char('c' | 'C')) if modifiers.contains(KeyModifiers::CONTROL) => {
            TranscriptExpansionInputAction::Interrupt
        }
        (modifiers, KeyCode::Char('n' | 'N')) if modifiers.contains(KeyModifiers::CONTROL) => {
            TranscriptExpansionInputAction::ShowFullTranscript
        }
        (_, KeyCode::Esc) => TranscriptExpansionInputAction::Back,
        (_, KeyCode::BackTab) => TranscriptExpansionInputAction::BackTab,
        (_, KeyCode::Up) => TranscriptExpansionInputAction::Previous,
        (_, KeyCode::Down) => TranscriptExpansionInputAction::Next,
        (_, KeyCode::PageUp) => TranscriptExpansionInputAction::PageUp,
        (_, KeyCode::PageDown) => TranscriptExpansionInputAction::PageDown,
        (_, KeyCode::Home) => TranscriptExpansionInputAction::Home,
        (_, KeyCode::End) => TranscriptExpansionInputAction::End,
        _ => return UiAction::Ignore,
    };
    UiAction::TranscriptExpansion(action)
}

fn prompt_action(key_event: KeyEvent) -> UiAction {
    let action = match (key_event.modifiers, key_event.code) {
        (_, KeyCode::Char('/')) => PromptInputAction::OpenCommandMenu,
        (_, KeyCode::Char('!')) => PromptInputAction::EnterBashMode,
        (KeyModifiers::CONTROL, KeyCode::Char('c')) => PromptInputAction::Interrupt,
        (KeyModifiers::CONTROL, KeyCode::Char('u')) => PromptInputAction::ClearInput,
        (modifiers, KeyCode::Char('t' | 'T')) if modifiers.contains(KeyModifiers::CONTROL) => {
            PromptInputAction::OpenLatestTranscript
        }
        (modifiers, KeyCode::Enter)
            if modifiers.contains(KeyModifiers::ALT) || modifiers.contains(KeyModifiers::SHIFT) =>
        {
            PromptInputAction::InsertNewline
        }
        (_, KeyCode::Enter) => PromptInputAction::Submit,
        (_, KeyCode::BackTab) => PromptInputAction::BackTab,
        (_, KeyCode::Esc) => PromptInputAction::Back,
        (_, KeyCode::Up) => PromptInputAction::Previous,
        (_, KeyCode::Down) => PromptInputAction::Next,
        (_, KeyCode::PageUp) => PromptInputAction::PageUp,
        (_, KeyCode::PageDown) => PromptInputAction::PageDown,
        (_, KeyCode::Home) => PromptInputAction::Home,
        (_, KeyCode::End) => PromptInputAction::End,
        _ => PromptInputAction::EditText(text_edit(key_event)),
    };
    UiAction::Prompt(action)
}

fn text_edit(key_event: KeyEvent) -> TextEdit {
    TextEdit::new(
        text_edit_key_from_code(key_event.code),
        text_edit_modifiers(key_event.modifiers),
    )
}

const fn text_edit_modifiers(modifiers: KeyModifiers) -> TextEditModifiers {
    TextEditModifiers::new(
        modifiers.contains(KeyModifiers::CONTROL),
        modifiers.contains(KeyModifiers::ALT),
        modifiers.contains(KeyModifiers::SHIFT),
    )
}

const fn text_edit_key_from_code(code: KeyCode) -> TextEditKey {
    match code {
        KeyCode::Backspace => TextEditKey::Backspace,
        KeyCode::Enter => TextEditKey::Enter,
        KeyCode::Left => TextEditKey::Left,
        KeyCode::Right => TextEditKey::Right,
        KeyCode::Up => TextEditKey::Up,
        KeyCode::Down => TextEditKey::Down,
        KeyCode::Home => TextEditKey::Home,
        KeyCode::End => TextEditKey::End,
        KeyCode::PageUp => TextEditKey::PageUp,
        KeyCode::PageDown => TextEditKey::PageDown,
        KeyCode::Tab | KeyCode::BackTab => TextEditKey::Tab,
        KeyCode::Delete => TextEditKey::Delete,
        KeyCode::F(number) => TextEditKey::F(number),
        KeyCode::Char(character) => TextEditKey::Char(character),
        KeyCode::Null
        | KeyCode::Esc
        | KeyCode::Insert
        | KeyCode::CapsLock
        | KeyCode::ScrollLock
        | KeyCode::NumLock
        | KeyCode::PrintScreen
        | KeyCode::Pause
        | KeyCode::Menu
        | KeyCode::KeypadBegin
        | KeyCode::Media(_)
        | KeyCode::Modifier(_) => TextEditKey::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn modified_key(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, modifiers)
    }

    #[test]
    fn ctrl_p_is_global_plan_view_action() {
        let action = UiAction::from_key(
            InputSurface::Prompt,
            modified_key(KeyCode::Char('p'), KeyModifiers::CONTROL),
        );

        assert_eq!(action, UiAction::Global(GlobalAction::TogglePlanView));
    }

    #[test]
    fn permission_request_keys_are_semantic_actions() {
        assert_eq!(
            UiAction::from_key(InputSurface::PermissionRequest, key(KeyCode::Char('y'))),
            UiAction::Permission(PermissionInputAction::AllowOnce)
        );
        assert_eq!(
            UiAction::from_key(InputSurface::PermissionRequest, key(KeyCode::Esc)),
            UiAction::Permission(PermissionInputAction::Deny)
        );
        assert_eq!(
            UiAction::from_key(InputSurface::PermissionRequest, key(KeyCode::Tab)),
            UiAction::Permission(PermissionInputAction::Next)
        );
    }

    #[test]
    fn plan_view_distinguishes_tab_navigation_from_scroll() {
        let surface = InputSurface::PlanView {
            allow_actions: true,
        };

        assert_eq!(
            UiAction::from_key(surface, key(KeyCode::Right)),
            UiAction::PlanView(PlanViewInputAction::MoveRight)
        );
        assert_eq!(
            UiAction::from_key(surface, key(KeyCode::Up)),
            UiAction::PlanView(PlanViewInputAction::Previous)
        );
    }

    #[test]
    fn transcript_expansion_keeps_interrupt_and_backtab_semantic() {
        assert_eq!(
            UiAction::from_key(
                InputSurface::TranscriptExpansion,
                modified_key(KeyCode::Char('c'), KeyModifiers::CONTROL),
            ),
            UiAction::TranscriptExpansion(TranscriptExpansionInputAction::Interrupt)
        );
        assert_eq!(
            UiAction::from_key(InputSurface::TranscriptExpansion, key(KeyCode::BackTab)),
            UiAction::TranscriptExpansion(TranscriptExpansionInputAction::BackTab)
        );
    }

    #[test]
    fn overlay_backspace_is_text_edit() {
        assert_eq!(
            UiAction::from_key(InputSurface::Overlay, key(KeyCode::Backspace)),
            UiAction::Overlay(OverlayInputAction::EditText(TextEdit::new(
                TextEditKey::Backspace,
                TextEditModifiers::new(false, false, false),
            )))
        );
    }

    #[test]
    fn overlay_space_stays_text_edit_for_filter_overlays() {
        assert_eq!(
            UiAction::from_key(InputSurface::Overlay, key(KeyCode::Char(' '))),
            UiAction::Overlay(OverlayInputAction::EditText(TextEdit::plain_char(' ')))
        );
    }
}
