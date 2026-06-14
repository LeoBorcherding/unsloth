#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InputMode {
    #[default]
    Chat,
    Plan,
    Bash,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputModeState {
    mode: InputMode,
    bash_return_mode: Option<InputMode>,
}

impl InputModeState {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mode: InputMode::Chat,
            bash_return_mode: None,
        }
    }

    #[must_use]
    pub const fn mode(&self) -> InputMode {
        self.mode
    }

    #[must_use]
    pub const fn is_bash(&self) -> bool {
        matches!(self.mode, InputMode::Bash)
    }

    #[must_use]
    pub const fn is_plan(&self) -> bool {
        matches!(self.mode, InputMode::Plan)
    }

    pub fn set(&mut self, mode: InputMode) {
        self.mode = mode;
        if !matches!(mode, InputMode::Bash) {
            self.bash_return_mode = None;
        }
    }

    #[must_use]
    pub fn toggle_plan(&mut self) -> InputMode {
        let mode = if self.is_plan() {
            InputMode::Chat
        } else {
            InputMode::Plan
        };
        self.set(mode);
        mode
    }

    #[must_use]
    pub fn enter_bash(&mut self) -> bool {
        if self.is_bash() {
            return false;
        }
        self.bash_return_mode = Some(self.mode);
        self.mode = InputMode::Bash;
        true
    }

    #[must_use]
    pub fn exit_bash(&mut self) -> bool {
        if !self.is_bash() {
            return false;
        }
        self.mode = self.bash_return_mode.take().unwrap_or(InputMode::Chat);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{InputMode, InputModeState};

    #[test]
    fn toggle_plan_switches_between_chat_and_plan() {
        let mut state = InputModeState::new();

        assert_eq!(state.toggle_plan(), InputMode::Plan);
        assert_eq!(state.mode(), InputMode::Plan);
        assert_eq!(state.toggle_plan(), InputMode::Chat);
        assert_eq!(state.mode(), InputMode::Chat);
    }

    #[test]
    fn bash_mode_returns_to_previous_mode() {
        let mut state = InputModeState::new();
        state.set(InputMode::Plan);

        assert!(state.enter_bash());
        assert_eq!(state.mode(), InputMode::Bash);
        assert!(state.exit_bash());
        assert_eq!(state.mode(), InputMode::Plan);
    }

    #[test]
    fn direct_non_bash_set_clears_bash_return_mode() {
        let mut state = InputModeState::new();
        state.set(InputMode::Plan);
        assert!(state.enter_bash());

        state.set(InputMode::Chat);

        assert!(!state.exit_bash());
        assert_eq!(state.mode(), InputMode::Chat);
    }
}
