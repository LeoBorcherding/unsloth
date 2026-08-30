//! Connects the catalog and model resolver to Mimir's agent builder.

use mimir_agent::turn_mode::{
    BuildSubmode, ModeCandidates, ModeSelectionOrigin, TurnMode, default_selection_for_session_mode,
};
use mimir_provider::registry::ProviderCredential;
use mimir_tools::PermissionLevel;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::{
    agent::{self, tools::tool_view_for_agent},
    llm::connection::{Connection, connection_for_saved_model, selectable_model_rows},
    session::SessionConfig,
};

use super::{
    catalog::AgentCatalog,
    definition::AgentDefinition,
    model::{ModelResolver, ModelTarget},
    runs::{SubagentLaunch, SubagentRequest, SubagentRuns, SubagentType},
};

/// Configures one session's catalog, resolver, and child builder.
pub(crate) fn configure(
    runs: &SubagentRuns,
    parent_connection: &Connection,
    builder: &agent::MimirAgentBuilder,
    credentials: &HashMap<String, ProviderCredential>,
    interactive: bool,
) -> Vec<String> {
    let warnings = configure_catalog(
        runs,
        parent_connection,
        builder.session(),
        credentials,
        builder.mcp_runtime(),
        builder.tool_catalog(),
        &builder.prompt_context_snapshot(),
        interactive,
    );
    let child_builder = builder.clone();
    runs.set_builder(move |request| {
        let builder = child_builder.clone();
        async move {
            builder
                .build_subagent(request)
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
    warnings
}

/// Reloads definitions and model resolution without replacing the child builder.
pub(crate) fn refresh_catalog(
    runs: &SubagentRuns,
    parent_connection: &Connection,
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
    mcp: crate::mcp::McpRuntime,
    tool_catalog: &mimir_tools::ToolCatalog,
    prompt_context: &mimir_tools::prompt_context::PromptContextSnapshot,

    interactive: bool,
) -> Vec<String> {
    configure_catalog(
        runs,
        parent_connection,
        session,
        credentials,
        mcp,
        tool_catalog,
        prompt_context,
        interactive,
    )
}

fn configure_catalog(
    runs: &SubagentRuns,
    parent_connection: &Connection,
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
    mcp: crate::mcp::McpRuntime,
    tool_catalog: &mimir_tools::ToolCatalog,
    prompt_context: &mimir_tools::prompt_context::PromptContextSnapshot,

    interactive: bool,
) -> Vec<String> {
    let configured_mcp_servers = mcp.configured_names().into_iter().collect::<Vec<_>>();
    let tool_view = tool_view_for_agent(
        tool_catalog,
        interactive,
        parent_connection.model_supports_image_input(),
        true,
        None,
        false,
        true,
    );
    let selection = default_selection_for_session_mode(mimir_agent::SessionMode::Build)
        .resolve(ModeSelectionOrigin::Default)
        .expect("default build mode should resolve");
    let tool_snapshot =
        tool_view.snapshot_where(|tool| crate::agent::tools::mimir_tool_visible(selection, tool));
    let child_tools = tool_snapshot.names();
    let skills = prompt_context.skills().collect::<Vec<_>>();
    let skill_names = skills
        .iter()
        .map(|skill| skill.name().to_string())
        .collect::<Vec<_>>();
    let catalog =
        AgentCatalog::discover(session, &child_tools, &skill_names, &configured_mcp_servers);
    let resolver = ModelResolver::from_selectable_rows(
        selectable_model_rows(session, credentials),
        &session.hidden_models,
    );
    let permission_levels = tool_snapshot
        .iter()
        .map(|tool| {
            (
                tool.name().to_string(),
                tool.descriptor().permission_level(),
            )
        })
        .collect::<HashMap<_, _>>();
    let catalog_warnings = catalog
        .warnings()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    let mut warnings = catalog_warnings.clone();
    let (definition_models, definition_warnings, model_warnings) =
        resolve_definition_models(&catalog, &resolver, parent_connection.provider_id());
    warnings.extend(model_warnings);
    let plan_eligibility = definition_plan_eligibility(&catalog, &child_tools, &permission_levels);
    runs.set_types(catalog_rows(
        &catalog,
        &child_tools,
        &definition_warnings,
        &plan_eligibility,
    ));
    runs.set_catalog_warnings(catalog_warnings);
    let runtime = CatalogRuntime {
        catalog,
        resolver,
        definition_models,
        plan_eligibility,
        installed_tools: child_tools,
        skill_paths: skills
            .into_iter()
            .map(|skill| {
                (
                    skill.name().to_string(),
                    skill.source_path().map(PathBuf::from),
                )
            })
            .collect(),
        parent_connection: parent_connection.clone(),
        session: session.clone(),
        credentials: credentials.clone(),
    };
    runs.set_resolver(move |request| runtime.resolve(request));

    warnings
}

type DefinitionModels = HashMap<String, Option<ModelTarget>>;
type DefinitionWarnings = HashMap<String, String>;
type PlanEligibility = HashMap<String, bool>;

fn resolve_definition_models(
    catalog: &AgentCatalog,
    resolver: &ModelResolver,
    parent_provider: &str,
) -> (DefinitionModels, DefinitionWarnings, Vec<String>) {
    let mut models = HashMap::new();
    let mut definition_warnings = HashMap::new();
    let mut warnings = Vec::new();
    for definition in catalog.definitions() {
        let resolution = resolver.resolve_for_definition(definition, Some(parent_provider));
        if let Some(warning) = resolution.warning {
            let warning = warning.to_string();
            definition_warnings.insert(definition.name.clone(), warning.clone());
            warnings.push(warning);
        }
        models.insert(definition.name.clone(), resolution.model);
    }
    (models, definition_warnings, warnings)
}

fn definition_plan_eligibility(
    catalog: &AgentCatalog,
    installed_tools: &[String],
    permission_levels: &HashMap<String, PermissionLevel>,
) -> PlanEligibility {
    catalog
        .definitions()
        .iter()
        .map(|definition| {
            let plan_eligible = definition
                .tools
                .effective(installed_tools.iter().map(String::as_str))
                .iter()
                .all(|name| {
                    let permitted_level = permission_levels.get(name).is_some_and(|level| {
                        matches!(level, PermissionLevel::None | PermissionLevel::ReadOnly)
                    });
                    permitted_level
                        || (!definition.is_builtin() && name == crate::mcp::TOOL_NAME)
                        || (definition.role == Some(mimir_types::SubagentRole::Review)
                            && name == mimir_tools::tool_names::SHELL)
                });
            (definition.name.clone(), plan_eligible)
        })
        .collect()
}

fn catalog_rows(
    catalog: &AgentCatalog,
    installed_tools: &[String],
    definition_warnings: &DefinitionWarnings,
    plan_eligibility: &PlanEligibility,
) -> Vec<SubagentType> {
    catalog
        .definitions()
        .iter()
        .map(|definition| SubagentType {
            name: definition.name.clone(),
            description: definition.description.clone(),
            plan_eligible: plan_eligibility
                .get(&definition.name)
                .copied()
                .unwrap_or(false),
            built_in: definition.is_builtin(),
            source: definition
                .origin
                .path()
                .map(|path| path.display().to_string()),
            effective_tools: definition
                .tools
                .effective(installed_tools.iter().map(String::as_str)),
            warning: definition_warnings.get(&definition.name).cloned(),
        })
        .collect()
}

struct CatalogRuntime {
    catalog: AgentCatalog,
    resolver: ModelResolver,
    definition_models: DefinitionModels,
    plan_eligibility: PlanEligibility,
    installed_tools: Vec<String>,
    skill_paths: HashMap<String, Option<PathBuf>>,
    parent_connection: Connection,
    session: SessionConfig,
    credentials: HashMap<String, ProviderCredential>,
}

impl CatalogRuntime {
    fn resolve(&self, request: SubagentRequest) -> Result<SubagentLaunch, String> {
        let definition = self.catalog.find(&request.agent).cloned().ok_or_else(|| {
            let available = self
                .catalog
                .definitions()
                .iter()
                .map(|definition| definition.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Unknown subagent type '{}'. Available definitions: {available}",
                request.agent
            )
        })?;
        if request.plan_mode
            && !self
                .plan_eligibility
                .get(&definition.name)
                .copied()
                .unwrap_or(false)
        {
            return Err(format!(
                "Subagent '{}' is not Plan-eligible and cannot run in Plan Mode",
                definition.name
            ));
        }
        let connection = resolve_connection(
            &definition,
            &request,
            &self.resolver,
            &self.definition_models,
            &self.parent_connection,
            &self.session,
            &self.credentials,
        )?;
        let reasoning_level = definition
            .reasoning_level
            .or(request.launch_overrides.reasoning_level)
            .map(|effort| effort.as_str().to_string());
        let definition_timeout = definition.timeout_seconds;
        let effective_tools = definition
            .tools
            .effective(self.installed_tools.iter().map(String::as_str));
        let mode_selection = child_mode_selection(
            self.plan_eligibility
                .get(&definition.name)
                .copied()
                .unwrap_or(false),
        );
        let preloaded_skills = definition
            .skills
            .iter()
            .map(|name| {
                mimir_agent::RunSkill::new(
                    format!("@{name}"),
                    name,
                    self.skill_paths.get(name).cloned().flatten(),
                    None,
                )
            })
            .collect();
        Ok(SubagentLaunch {
            agent: definition.name,
            role: definition.role,

            report_sink: definition
                .role
                .map(|_| mimir_tools::subagent_report::SubagentReportSink::default()),
            attempt: request.attempt.resolve(definition_timeout)?,
            role_context: None,
            working_dir: self.session.cwd.clone(),
            role_prompt: definition.instructions,
            mode_selection,
            connection,
            effective_tools,
            mcp_servers: definition.mcp_servers,
            preloaded_skills,
            reasoning_level,
            definition_timeout,
        })
    }
}

fn child_mode_selection(plan_eligible: bool) -> ModeCandidates {
    if plan_eligible {
        ModeCandidates::single(TurnMode::Build(BuildSubmode::Investigate))
    } else {
        mimir_agent::turn_mode::code_task_selection()
    }
}

fn resolve_connection(
    definition: &AgentDefinition,
    request: &SubagentRequest,
    resolver: &ModelResolver,
    definition_models: &HashMap<String, Option<ModelTarget>>,
    parent: &Connection,
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<Connection, String> {
    let target = if definition.model.is_some() {
        definition_models.get(&definition.name).cloned().flatten()
    } else if let Some(query) = request.launch_overrides.model.as_deref() {
        Some(
            resolver
                .resolve(query, Some(parent.provider_id()))
                .map_err(|error| error.to_string())?,
        )
    } else {
        None
    };
    let Some(target) = target else {
        return Ok(parent.clone());
    };
    connection_for_saved_model(&target.provider_id, &target.model_id, session, credentials)
}

#[cfg(test)]
mod tests {
    use super::*;

    use mimir_provider::registry::{
        ApiFormat, AuthRequirement, AuthStore, CredentialKind, ModelSpec, ProviderSpec,
    };

    use crate::llm::connection::ConnectionDraft;
    use crate::subagents::catalog::CatalogRoots;

    fn test_connection(provider_id: &str, model: &str) -> Connection {
        let provider = ProviderSpec {
            id: provider_id.to_string(),
            name: provider_id.to_string(),
            base_url: "http://127.0.0.1".to_string(),
            api_format: ApiFormat::OpenAiChatCompletions,
            credential_kind: CredentialKind::ApiKey,
            auth: AuthRequirement::None,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: model.to_string(),
            models: vec![ModelSpec::new(model)],
        };
        ConnectionDraft::new(provider, AuthStore::no_credentials())
            .with_model(model)
            .expect("test connection should resolve")
    }

    fn test_request(agent: &str, objective: &str, plan_mode: bool) -> SubagentRequest {
        SubagentRequest {
            agent: agent.to_string(),
            launch_overrides: crate::subagents::runs::SubagentLaunchOverrides::default(),
            attempt: crate::subagents::runs::SubagentAttemptRequest {
                brief: mimir_types::SubagentBrief {
                    objective: objective.to_string(),
                    scope: None,
                    known_findings: Vec::new(),
                    constraints: Vec::new(),
                    acceptance_criteria: Vec::new(),
                    verification: Vec::new(),
                },
                parent_context: mimir_agent::DelegationContextSnapshot {
                    current_request: objective.to_string(),
                    references: Vec::new(),
                    skills: Vec::new(),
                    task_intent: if plan_mode {
                        mimir_agent::TaskIntent::Mode {
                            mode: TurnMode::Build(BuildSubmode::Investigate),
                        }
                    } else {
                        mimir_agent::TaskIntent::CodeTask
                    },
                    plan_markdown: None,
                    plan_artifact: None,
                    issue_updates: Vec::new(),
                    parent_session_mode: if plan_mode {
                        mimir_types::SessionMode::Plan
                    } else {
                        mimir_types::SessionMode::Build
                    },
                    parent_turn_mode: if plan_mode {
                        TurnMode::Build(BuildSubmode::Investigate)
                    } else {
                        TurnMode::Build(BuildSubmode::Code)
                    },
                },
                description: objective.to_string(),

                operation: crate::subagents::assignment::DelegationOperation::Launch,
                relations: crate::subagents::assignment::DelegationRelations::default(),
                run_in_background: false,
                parent_invocation_deadline: None,
                parent_tool_call_id: None,
            },
            plan_mode,
        }
    }

    #[test]
    fn plan_eligible_children_use_investigate_and_others_use_code_task() {
        assert_eq!(
            child_mode_selection(true).single_mode(),
            Some(TurnMode::Build(BuildSubmode::Investigate))
        );
        assert_eq!(
            child_mode_selection(false),
            mimir_agent::turn_mode::code_task_selection()
        );
    }

    #[test]
    fn existing_definition_inherits_parent_model_and_keeps_reasoning() {
        let temp = tempfile::tempdir().expect("temporary catalog");
        let user_agents_dir = temp.path().join("agents");
        std::fs::create_dir_all(&user_agents_dir).expect("agent directory");
        std::fs::write(
            user_agents_dir.join("ue-project-cartographer.md"),
            "---\ndescription: Maps the Unreal project\ntools: [read_file]\nreasoningLevel: medium\n---\nMap the project.\n",
        )
        .expect("agent definition");
        let installed_tools = vec![mimir_tools::tool_names::READ_FILE.to_string()];
        let catalog = AgentCatalog::from_roots(
            CatalogRoots {
                user_agents_dir,
                project_agents_dir: None,
            },
            &installed_tools,
            &[],
            &[],
        );
        let parent_connection = test_connection("chatgpt", "gpt-5.6-luna");
        let name = "ue-project-cartographer".to_string();
        let runtime = CatalogRuntime {
            catalog,
            resolver: ModelResolver::from_selectable_rows([], &HashMap::new()),
            definition_models: HashMap::from([(name.clone(), None)]),
            plan_eligibility: HashMap::from([(name.clone(), true)]),
            installed_tools,
            skill_paths: HashMap::new(),
            parent_connection,
            session: SessionConfig::with_id(temp.path(), "subagent-inheritance"),
            credentials: HashMap::new(),
        };

        let launch = runtime
            .resolve(test_request(&name, "Map project ownership", false))
            .expect("existing definition should resolve");

        assert_eq!(launch.connection.provider_id(), "chatgpt");
        assert_eq!(launch.connection.model(), "gpt-5.6-luna");
        assert_eq!(launch.reasoning_level.as_deref(), Some("medium"));

        let fallback = runtime
            .resolve(test_request("missing-type", "Map project ownership", false))
            .expect_err("unknown type should be rejected");
        assert!(fallback.contains("Unknown subagent type 'missing-type'"));
    }

    #[test]
    fn launch_configuration_resolves_fuzzy_models_and_preserves_definition_precedence() {
        let temp = tempfile::tempdir().expect("temporary catalog");
        let user_agents_dir = temp.path().join("agents");
        std::fs::create_dir_all(&user_agents_dir).expect("agent directory");
        std::fs::write(
            user_agents_dir.join("pinned-worker.md"),
            "---\ndescription: Runs pinned work\ntools: [read_file]\nmodel: terra\nreasoningLevel: medium\n---\nComplete the requested work.\n",
        )
        .expect("agent definition");

        let provider_id = "test-chatgpt";
        let luna = "gpt-5.6-luna";
        let terra = "gpt-5.6-terra";
        let provider = ProviderSpec {
            id: provider_id.to_string(),
            name: "Test ChatGPT".to_string(),
            base_url: "http://127.0.0.1".to_string(),
            api_format: ApiFormat::OpenAiChatCompletions,
            credential_kind: CredentialKind::ApiKey,
            auth: AuthRequirement::Required,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: luna.to_string(),
            models: vec![ModelSpec::new(luna), ModelSpec::new(terra)],
        };
        let mut session = SessionConfig::with_id(temp.path(), "subagent-launch-selection");
        session
            .custom_providers
            .insert(provider_id.to_string(), provider);
        let credentials = HashMap::from([(
            provider_id.to_string(),
            ProviderCredential::api_key("test-key"),
        )]);
        let parent_connection =
            connection_for_saved_model(provider_id, luna, &session, &credentials)
                .expect("parent connection should resolve");
        let resolver = ModelResolver::from_selectable_rows(
            selectable_model_rows(&session, &credentials),
            &session.hidden_models,
        );
        let installed_tools = vec![mimir_tools::tool_names::READ_FILE.to_string()];
        let catalog = AgentCatalog::from_roots(
            CatalogRoots {
                user_agents_dir,
                project_agents_dir: None,
            },
            &installed_tools,
            &[],
            &[],
        );
        let (definition_models, _, warnings) =
            resolve_definition_models(&catalog, &resolver, provider_id);
        assert!(
            warnings.is_empty(),
            "unexpected model warnings: {warnings:?}"
        );
        let runtime = CatalogRuntime {
            catalog,
            resolver,
            definition_models,
            plan_eligibility: HashMap::new(),
            installed_tools,
            skill_paths: HashMap::new(),
            parent_connection,
            session,
            credentials,
        };

        let inherited = runtime
            .resolve(test_request(
                "general-purpose",
                "Inherit parent configuration",
                false,
            ))
            .expect("omitted overrides should inherit");
        assert_eq!(inherited.connection.provider_id(), provider_id);
        assert_eq!(inherited.connection.model(), luna);
        assert!(inherited.reasoning_level.is_none());

        let mut exact = test_request("general-purpose", "Use exact model", false);
        exact.launch_overrides.model = Some(format!("{provider_id}/{terra}"));
        exact.launch_overrides.reasoning_level = Some(crate::session::ThinkingEffort::High);
        let exact = runtime
            .resolve(exact)
            .expect("provider/model selector should resolve");
        assert_eq!(exact.connection.model(), terra);
        assert_eq!(exact.reasoning_level.as_deref(), Some("high"));

        let mut fuzzy = test_request("general-purpose", "Use fuzzy model", false);
        fuzzy.launch_overrides.model = Some("tera".to_string());
        let fuzzy = runtime
            .resolve(fuzzy)
            .expect("fuzzy model selector should resolve");
        assert_eq!(fuzzy.connection.model(), terra);

        let mut missing = test_request("general-purpose", "Reject missing model", false);
        missing.launch_overrides.model = Some("definitely-missing".to_string());
        let error = runtime
            .resolve(missing)
            .expect_err("unknown explicit model should fail");
        assert!(error.contains("available models include"));

        let mut pinned = test_request("pinned-worker", "Keep definition pins", false);
        pinned.launch_overrides.model = Some(luna.to_string());
        pinned.launch_overrides.reasoning_level = Some(crate::session::ThinkingEffort::Max);

        let pinned = runtime
            .resolve(pinned)
            .expect("definition-owned configuration should resolve");
        assert_eq!(pinned.connection.model(), terra);
        assert_eq!(pinned.reasoning_level.as_deref(), Some("medium"));
    }

    #[test]
    fn custom_mcp_is_plan_eligible_but_local_mutators_still_block() {
        let temp = tempfile::tempdir().expect("temporary catalog");
        let user_agents_dir = temp.path().join("agents");
        std::fs::create_dir_all(&user_agents_dir).expect("agent directory");
        std::fs::write(
            user_agents_dir.join("remote-reviewer.md"),
            "---\ndescription: Reviews remote context\ntools: [read_file, mcp]\nmcpServers: [github]\n---\nReview the requested context.\n",
        )
        .expect("agent definition");
        std::fs::write(
            user_agents_dir.join("local-reviewer.md"),
            "---\ndescription: Reviews local context\ntools: [read_file]\n---\nReview the requested context.\n",
        )
        .expect("agent definition");
        std::fs::write(
            user_agents_dir.join("mutating-reviewer.md"),
            "---\ndescription: Mutates local context\ntools: [read_file, mcp, shell]\nmcpServers: [github]\n---\nReview and mutate context.\n",
        )
        .expect("agent definition");
        let installed = vec![
            mimir_tools::tool_names::READ_FILE.to_string(),
            crate::mcp::TOOL_NAME.to_string(),
            mimir_tools::tool_names::SHELL.to_string(),
        ];
        let catalog = AgentCatalog::from_roots(
            CatalogRoots {
                user_agents_dir,
                project_agents_dir: None,
            },
            &installed,
            &[],
            &["github".to_string()],
        );
        let permissions = HashMap::from([
            (
                mimir_tools::tool_names::READ_FILE.to_string(),
                PermissionLevel::ReadOnly,
            ),
            (crate::mcp::TOOL_NAME.to_string(), PermissionLevel::Execute),
            (
                mimir_tools::tool_names::SHELL.to_string(),
                PermissionLevel::Execute,
            ),
        ]);

        let eligibility = definition_plan_eligibility(&catalog, &installed, &permissions);

        assert_eq!(eligibility.get("remote-reviewer"), Some(&true));
        assert_eq!(eligibility.get("local-reviewer"), Some(&true));
        assert_eq!(eligibility.get("mutating-reviewer"), Some(&false));
        assert_eq!(eligibility.get("explore"), Some(&true));
        assert_eq!(eligibility.get("review"), Some(&true));
        let runtime = CatalogRuntime {
            catalog,
            resolver: ModelResolver::from_selectable_rows([], &HashMap::new()),
            definition_models: HashMap::new(),
            plan_eligibility: eligibility,
            installed_tools: installed,
            skill_paths: HashMap::new(),
            parent_connection: test_connection("chatgpt", "gpt-5.6-luna"),
            session: SessionConfig::with_id(temp.path(), "plan-eligibility"),
            credentials: HashMap::new(),
        };
        let request = |agent: &str| test_request(agent, "Review context", true);

        let launch = runtime
            .resolve(request("remote-reviewer"))
            .expect("MCP-backed custom agent should launch from Plan Mode");
        assert_eq!(
            launch.mode_selection.single_mode(),
            Some(TurnMode::Build(BuildSubmode::Investigate))
        );
        let error = runtime
            .resolve(request("mutating-reviewer"))
            .expect_err("unrelated local mutator should remain blocked");
        assert!(error.contains("not Plan-eligible"));
    }
}
