//! Effective project trust is a native launch input, never a durable mutation.
use std::{path::Path, process::Command, sync::Arc};

use mimir_plugin::session_control::{self as api, SessionControl};
use serde_json::json;

use crate::{
    config::ConfigStore,
    runtime::{RuntimeHost, SessionFrontend},
    session::SessionConfig,
};

const CHILD: &str = "MIMIR_EFFECTIVE_TRUST_TEST_CHILD";
const TEST: &str =
    "runtime::controller::plugin::trust_tests::native_effective_trust_access_and_ownership";

#[test]
fn native_effective_trust_access_and_ownership() {
    if std::env::var_os(CHILD).is_none() {
        // Saved sessions and trust are real, but HOME/auth/config never touch the
        // parallel test process or the user's installation.
        let temp = tempfile::tempdir().unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture"])
            .env_clear()
            .env("HOME", temp.path())
            .env("USERPROFILE", temp.path())
            .env("MIMIR_CODING_AGENT_DIR", temp.path().join("agent"))
            .env("MIMIR_MODELS_PATH", temp.path().join("catalog.json"))
            .env("MIMIR_DISABLE_MODELS_FETCH", "1")
            .env(CHILD, "1")
            .current_dir(temp.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        tokio::time::timeout(std::time::Duration::from_secs(90), exercise())
            .await
            .unwrap();
    });
}

struct Offline;
#[async_trait::async_trait]
impl mimir_provider::catalog::ProviderFactory for Offline {
    async fn discover(&self) -> mimir_types::Result<Vec<mimir_provider::catalog::ModelDescriptor>> {
        Ok(["visible", "hidden"]
            .into_iter()
            .map(|id| mimir_provider::catalog::ModelDescriptor {
                id: id.into(),
                name: Some(id.into()),
                context_window: Some(16_384),
                max_output_tokens: Some(512),
                capabilities: mimir_provider::ProviderCapabilities::default(),
                thinking_level_map: None,
                thinking_toggle: false,
                cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            })
            .collect())
    }
    async fn start(
        &self,
        _: mimir_provider::CompletionRequest,
        _: mimir_provider::catalog::InvocationContext,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        panic!("opening a conversation must never invoke a model")
    }
}

fn change() -> api::ConfigurationChange {
    api::ConfigurationChange {
        preserve_thinking: None,
        provider: Some("trust-fixture".into()),
        model: Some("visible".into()),
        reasoning: None,
        mode: None,
    }
}

async fn has_hidden(runtime: &RuntimeHost, cwd: &Path, trust: Option<bool>) -> bool {
    runtime
        .catalog(cwd.display().to_string(), trust)
        .await
        .unwrap()
        .iter()
        .find(|provider| provider.id == "trust-fixture")
        .unwrap()
        .models
        .iter()
        .any(|model| model.id == "hidden")
}

async fn exercise() {
    let root = std::env::current_dir().unwrap();
    let store = ConfigStore::from_agent_dir(root.join("agent"));
    std::fs::create_dir_all(store.agent_dir()).unwrap();
    // Even global "always" must lose to saved distrust unless explicitly overridden.
    let global = json!({"defaultProjectTrust":"always"}).to_string();
    std::fs::write(store.agent_dir().join("settings.json"), &global).unwrap();
    let project = root.join("projects/repo");
    let skill = project.join(".mimir/skills/trust-inherited");
    std::fs::create_dir_all(&skill).unwrap();
    std::fs::write(
        skill.join("SKILL.md"),
        "---\nname: trust-inherited\ndescription: trust inheritance fixture\n---\nbody",
    )
    .unwrap();
    let settings = json!({"hiddenModels":{"trust-fixture":["hidden"]}}).to_string();
    std::fs::write(project.join(".mimir/settings.json"), &settings).unwrap();
    let trust_store = crate::trust::ProjectTrustStore::new(store.agent_dir());
    trust_store.set(&root.join("projects"), false).unwrap();
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let registration = runtime
        .model_catalog()
        .register("trust-test", "trust-fixture", Arc::new(Offline))
        .await
        .unwrap();

    assert!(
        has_hidden(&runtime, &project, None).await,
        "ancestor distrust excludes project settings"
    );
    assert!(
        !has_hidden(&runtime, &project, Some(true)).await,
        "explicit trust overrides ancestor distrust"
    );
    assert!(has_hidden(&runtime, &project, Some(false)).await);
    trust_store.set(&project, false).unwrap();
    let saved_trust = std::fs::read(trust_store.path()).unwrap();
    assert!(
        !has_hidden(&runtime, &project, Some(true)).await,
        "explicit trust overrides exact-path distrust"
    );

    for (input, trusted) in [(None, false), (Some(false), false), (Some(true), true)] {
        assert_session_trust(&runtime, &project, input, trusted).await;
    }

    let session = runtime
        .create(project.display().to_string(), change(), Some(true))
        .await
        .unwrap();
    let id = session.state().await.unwrap().info.id;
    let another = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let other_registration = another
        .model_catalog()
        .register("trust-test", "trust-fixture", Arc::new(Offline))
        .await
        .unwrap();
    for trust in [None, Some(false), Some(true)] {
        assert!(
            matches!(
                another.open(id.clone(), trust).await,
                Err(api::SessionError::Busy(_))
            ),
            "trust must never bypass the execution lease"
        );
    }
    assert_native_access(&runtime, &project, &id).await;
    session.release().await.unwrap();
    let handed_off = another.open(id, Some(true)).await.unwrap();
    handed_off.release().await.unwrap();
    another.shutdown().await.unwrap();
    other_registration.retire().await.unwrap();
    #[cfg(unix)]
    assert_saved_cwd_identity(&runtime, &root).await;

    let removed = root.join("removed-project");
    std::fs::create_dir(&removed).unwrap();
    let session = runtime
        .create(removed.display().to_string(), change(), Some(true))
        .await
        .unwrap();
    let id = session.state().await.unwrap().info.id;
    session.release().await.unwrap();
    std::fs::remove_dir(&removed).unwrap();
    assert!(matches!(
        runtime.open(id, Some(true)).await,
        Err(api::SessionError::Invalid(_))
    ));
    assert_eq!(std::fs::read(trust_store.path()).unwrap(), saved_trust);
    assert_eq!(
        std::fs::read_to_string(store.agent_dir().join("settings.json")).unwrap(),
        global
    );
    assert_eq!(
        std::fs::read_to_string(project.join(".mimir/settings.json")).unwrap(),
        settings
    );
    runtime.shutdown().await.unwrap();
    registration.retire().await.unwrap();
}

#[cfg(unix)]
async fn assert_saved_cwd_identity(runtime: &RuntimeHost, root: &Path) {
    use std::os::unix::fs::symlink;
    let original = root.join("saved-canonical-project");
    let moved = root.join("saved-canonical-moved");
    let replacement = root.join("replacement-project");
    std::fs::create_dir(&original).unwrap();
    std::fs::create_dir(&replacement).unwrap();
    let session = runtime
        .create(original.display().to_string(), change(), Some(true))
        .await
        .unwrap();
    let id = session.state().await.unwrap().info.id;
    std::fs::rename(&original, &moved).unwrap();
    symlink(&replacement, &original).unwrap();
    let live_open = runtime.open(id.clone(), Some(true)).await;
    session.release().await.unwrap();
    let disk_open = runtime.open(id.clone(), Some(true)).await;
    // Restore our own directory before making assertions, so failures leave no
    // inaccessible fixture or misleading live directory behind.
    std::fs::remove_file(&original).unwrap();
    std::fs::rename(&moved, &original).unwrap();
    for result in [live_open, disk_open] {
        assert!(
            matches!(result, Err(api::SessionError::Invalid(message)) if message.contains("different folder")),
            "saved canonical cwd cannot silently change"
        );
    }
    let restored = runtime.open(id, Some(true)).await.unwrap();
    assert_eq!(
        restored.state().await.unwrap().info.cwd,
        original.display().to_string()
    );
    restored.release().await.unwrap();
}

async fn assert_session_trust(
    runtime: &RuntimeHost,
    project: &Path,
    input: Option<bool>,
    trusted: bool,
) {
    let session = runtime
        .create(project.join(".").display().to_string(), change(), input)
        .await
        .unwrap();
    let state = session.state().await.unwrap();
    assert_eq!(
        state.info.cwd,
        mimir_memory::session_cwd(project).display().to_string()
    );
    let controller = runtime
        .sessions
        .get(&state.info.id)
        .unwrap()
        .controller
        .clone();
    let config = controller.configuration().settings;
    assert_eq!(config.project_trusted, trusted);
    assert_eq!(
        config.hidden_models.contains_key("trust-fixture"),
        trusted,
        "catalog and execution must share trust"
    );
    assert_eq!(
        session
            .skills()
            .unwrap()
            .iter()
            .any(|skill| skill.name == "trust-inherited"),
        trusted
    );
    assert_child_inherits(runtime, &config, trusted);
    let journal = config.file_path();
    let before = std::fs::read(&journal).unwrap();
    let reused = runtime.open(state.info.id.clone(), input).await.unwrap();
    assert!(matches!(
        runtime.open(state.info.id.clone(), Some(!trusted)).await,
        Err(api::SessionError::Invalid(_))
    ));
    if trusted {
        assert!(
            matches!(
                runtime.open(state.info.id.clone(), None).await,
                Err(api::SessionError::Invalid(_))
            ),
            "absent input resolves policy, not the live controller's trust"
        );
    }
    assert_eq!(
        std::fs::read(&journal).unwrap(),
        before,
        "refused/reused opens must not write history"
    );
    session.release().await.unwrap();
    assert!(
        reused.state().await.is_ok(),
        "a second owner keeps the controller alive"
    );
    assert_eq!(controller.configuration().settings.project_trusted, trusted);
    reused.release().await.unwrap();
    assert!(runtime.sessions.get(&state.info.id).is_none());
    let restored = runtime
        .open(state.info.id.clone(), Some(!trusted))
        .await
        .unwrap();
    assert_eq!(
        runtime
            .sessions
            .get(&state.info.id)
            .unwrap()
            .controller
            .configuration()
            .settings
            .project_trusted,
        !trusted,
        "reopened trust is a new launch input, never a saved field"
    );
    restored.release().await.unwrap();
}

async fn assert_native_access(runtime: &RuntimeHost, project: &Path, live_id: &str) {
    #[cfg(not(unix))]
    let _ = live_id;
    let file = project.join("ordinary-file");
    std::fs::write(&file, "fixture").unwrap();
    for path in [
        String::new(),
        project.join("missing").display().to_string(),
        file.display().to_string(),
    ] {
        for trust in [None, Some(false), Some(true)] {
            assert!(matches!(
                runtime.catalog(path.clone(), trust).await,
                Err(api::SessionError::Invalid(_))
            ));
            assert!(matches!(
                runtime.create(path.clone(), change(), trust).await,
                Err(api::SessionError::Invalid(_))
            ));
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let alias = project.parent().unwrap().join("repo-alias");
        symlink(project, &alias).unwrap();
        assert_eq!(
            super::session_directory(alias).await.unwrap(),
            project.canonicalize().unwrap()
        );
        let moved = project.parent().unwrap().join("repo-unavailable");
        std::fs::rename(project, &moved).unwrap();
        let missing_open = runtime.open(live_id.into(), Some(true)).await;
        std::fs::rename(&moved, project).unwrap();
        assert!(
            matches!(missing_open, Err(api::SessionError::Invalid(message))
                if message.starts_with("session directory must be an existing readable/searchable folder:")
                    && message.contains("(os error 2)")),
            "a retained compatible owner cannot bypass missing-folder validation"
        );
        assert!(
            runtime.sessions.get(live_id).is_some(),
            "a refused deliberate reopen must preserve the existing owner"
        );
        let original = std::fs::metadata(project).unwrap().permissions();
        // Read-only (no search) and search-only (no read) must both fail. The
        // access operations inspect real OS policy, not a permission-bit guess.
        for mode in [0o000, 0o400, 0o100] {
            std::fs::set_permissions(project, std::fs::Permissions::from_mode(mode)).unwrap();
            let catalog = runtime
                .catalog(project.display().to_string(), Some(true))
                .await;
            let create = runtime
                .create(project.display().to_string(), change(), Some(true))
                .await;
            let open = runtime.open(live_id.into(), Some(true)).await;
            std::fs::set_permissions(project, original.clone()).unwrap();
            assert!(
                matches!(catalog, Err(api::SessionError::Invalid(_))),
                "OS-denied catalog for mode {mode:o}"
            );
            assert!(
                matches!(create, Err(api::SessionError::Invalid(_))),
                "OS-denied create for mode {mode:o}"
            );
            assert!(
                matches!(open, Err(api::SessionError::Invalid(_))),
                "even live open revalidates OS access for mode {mode:o}"
            );
        }
    }
}

fn assert_child_inherits(runtime: &RuntimeHost, session: &SessionConfig, trusted: bool) {
    use crate::subagents::runs::{SubagentAttemptInput, SubagentBuildRequest, SubagentLaunch};
    let credentials = std::collections::HashMap::new();
    let connection = crate::llm::connection::connection_for_saved_model(
        "trust-fixture",
        "visible",
        session,
        &credentials,
    )
    .unwrap();
    let mcp = crate::mcp::McpRuntime::empty();
    let runs = crate::subagents::runs::SubagentRuns::new(
        session.id.clone(),
        session.subagents.max_concurrent,
        |_| {},
    );
    let tools = crate::agent::tools::session_tool_catalog(session, runs, mcp.clone());
    let (builder, warning) = crate::agent::MimirAgentBuilder::for_session(
        session.clone(),
        mcp,
        tools.catalog,
        crate::skills::prompt_context_registry_for_session(session),
        runtime.config_store(),
        &credentials,
    );
    assert!(warning.is_none());
    assert_eq!(builder.session().project_trusted, trusted);
    let child = builder
        .build_subagent(SubagentBuildRequest {
            run_id: "trust-child".into(),
            attempt: std::sync::Arc::new(|| 1),
            launch: SubagentLaunch {
                agent: "general".into(),
                role: None,
                _profile: None,
                attempt: SubagentAttemptInput {
                    brief: mimir_types::SubagentBrief {
                        objective: "Inspect only".into(),
                        scope: None,
                        known_findings: Vec::new(),
                        constraints: Vec::new(),
                        acceptance_criteria: Vec::new(),
                        verification: Vec::new(),
                    },
                    parent_context: mimir_agent::DelegationContextSnapshot {
                        current_request: "Inspect only".into(),
                        references: Vec::new(),
                        skills: Vec::new(),
                        task_intent: mimir_types::TaskIntent::Task,
                        plan_markdown: None,
                        plan_artifact: None,
                        issue_updates: Vec::new(),
                        parent_mode: mimir_types::SessionMode::Build,
                    },
                    description: "trust inheritance".into(),
                    operation: crate::subagents::assignment::DelegationOperation::Launch,
                    relations: crate::subagents::assignment::DelegationRelations::default(),
                    handoff: None,
                    execution_window: None,
                    run_in_background: false,
                    parent_invocation_id: None,
                },
                role_context: None,
                working_dir: session.cwd.clone(),
                role_prompt: "Inspect only".into(),
                mode: mimir_types::SessionMode::Build,
                plan_eligible: false,
                connection,
                effective_tools: Vec::new(),
                can_modify_workspace: false,
                mcp_servers: mimir_agent::profiles::AgentMcpScope::None,
                preloaded_skills: Vec::new(),
                reasoning_level: None,
                definition_timeout: None,
            },
        })
        .unwrap();
    assert_eq!(
        child
            .prompt_context_snapshot()
            .skills()
            .any(|skill| skill.name() == "trust-inherited"),
        trusted,
        "native child shares effective trust, not saved distrust"
    );
}
