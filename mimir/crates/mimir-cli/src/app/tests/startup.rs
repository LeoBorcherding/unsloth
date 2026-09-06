use super::super::*;

use super::support::*;

#[tokio::test]
async fn startup_context_label_is_short_for_single_project_agents_md() {
    let cwd = PathBuf::from("workspace").join("project");
    let instructions = vec![instruction_file(
        cwd.join("AGENTS.md"),
        InstructionScope::Project,
    )];

    let labels = context_labels_for_instructions(&instructions, &cwd);

    assert_eq!(labels, vec!["AGENTS.md".to_string()]);
}

#[tokio::test]
async fn startup_context_labels_use_paths_when_multiple_agents_files_exist() {
    let cwd = PathBuf::from("workspace").join("project");
    let instructions = vec![
        instruction_file(
            PathBuf::from("home").join(".mimir").join("AGENTS.md"),
            InstructionScope::User,
        ),
        instruction_file(cwd.join("AGENTS.md"), InstructionScope::Project),
        instruction_file(
            cwd.join(".mimir").join("AGENTS.md"),
            InstructionScope::Local,
        ),
    ];

    let labels = context_labels_for_instructions(&instructions, &cwd);

    assert_eq!(
        labels,
        vec![
            PathBuf::from("home")
                .join(".mimir")
                .join("AGENTS.md")
                .display()
                .to_string(),
            "AGENTS.md".to_string(),
            PathBuf::from(".mimir")
                .join("AGENTS.md")
                .display()
                .to_string(),
        ]
    );
}

#[tokio::test]
async fn startup_context_label_uses_home_relative_path() {
    let cwd = PathBuf::from("workspace").join("project");
    let home = PathBuf::from("home");
    let path = home.join(".mimir").join("AGENTS.md");
    let expected = format!(
        "~{}{}",
        std::path::MAIN_SEPARATOR,
        PathBuf::from(".mimir").join("AGENTS.md").display()
    );

    let label = context_path_label(&path, &cwd, Some(&home));

    assert_eq!(label, expected);
}

#[tokio::test]
async fn git_branch_event_updates_footer_state_only_on_change() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.state.mark_clean();
    app.handle_app_event(AppEvent::GitBranchResolved {
        branch: Some("main".to_string()),
    })
    .await
    .unwrap();
    assert_eq!(app.footer_git_branch(), Some("main"));
    assert!(app.state.view.dirty);

    app.state.mark_clean();
    app.handle_app_event(AppEvent::GitBranchResolved {
        branch: Some("main".to_string()),
    })
    .await
    .unwrap();
    assert!(!app.state.view.dirty);

    app.handle_app_event(AppEvent::GitBranchResolved { branch: None })
        .await
        .unwrap();
    assert_eq!(app.footer_git_branch(), None);
    assert!(app.state.view.dirty);
}
