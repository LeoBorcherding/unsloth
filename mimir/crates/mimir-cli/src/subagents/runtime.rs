//! Connects the catalog and model resolver to Mimir's agent builder.

use cersei_agent::{
    SessionMode,
    turn_mode::{BuildSubmode, ModeSelection, TurnMode},
};
use cersei_memory::MimirMemory;
use cersei_provider::registry::ProviderCredential;
use cersei_tools::PermissionLevel;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::{
    agent::{
        self,
        tools::{mimir_toolset, model_visible_tool_names},
    },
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
        builder.mimir_memory(),
        builder.mcp_runtime(),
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
    mimir_memory: MimirMemory,
    mcp: crate::mcp::McpRuntime,
    interactive: bool,
) -> Vec<String> {
    configure_catalog(
        runs,
        parent_connection,
        session,
        credentials,
        mimir_memory,
        mcp,
        interactive,
    )
}

fn configure_catalog(
    runs: &SubagentRuns,
    parent_connection: &Connection,
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
    mimir_memory: MimirMemory,
    mcp: crate::mcp::McpRuntime,
    interactive: bool,
) -> Vec<String> {
    let configured_mcp_servers = mcp.configured_names().into_iter().collect::<Vec<_>>();
    let toolset = mimir_toolset(
        session,
        interactive,
        mimir_memory,
        parent_connection.model_supports_image_input(),
        Some(runs.clone()),
        None,
        Some(crate::mcp::McpTool::new(mcp)),
    );
    let child_tools = model_visible_tool_names(SessionMode::Build, &toolset.tools);
    let skills = crate::skills::skill_summaries_for_session(session);
    let skill_names = skills
        .iter()
        .map(|skill| skill.name.clone())
        .collect::<Vec<_>>();
    let catalog =
        AgentCatalog::discover(session, &child_tools, &skill_names, &configured_mcp_servers);
    let resolver = ModelResolver::from_selectable_rows(
        selectable_model_rows(session, credentials),
        &session.hidden_models,
    );
    let permission_levels = toolset
        .tools
        .iter()
        .map(|tool| (tool.name().to_string(), tool.permission_level()))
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
    let plan_safety = definition_plan_safety(&catalog, &child_tools, &permission_levels);
    runs.set_types(catalog_rows(
        &catalog,
        parent_connection,
        &child_tools,
        &definition_models,
        &definition_warnings,
        &plan_safety,
    ));
    runs.set_catalog_warnings(catalog_warnings);
    let runtime = CatalogRuntime {
        catalog,
        resolver,
        definition_models,
        plan_safety,
        installed_tools: child_tools,
        skill_paths: skills
            .into_iter()
            .map(|skill| (skill.name, skill.path.map(PathBuf::from)))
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
type PlanSafety = HashMap<String, bool>;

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

fn definition_plan_safety(
    catalog: &AgentCatalog,
    installed_tools: &[String],
    permission_levels: &HashMap<String, PermissionLevel>,
) -> PlanSafety {
    catalog
        .definitions()
        .iter()
        .map(|definition| {
            let read_only = definition
                .tools
                .effective(installed_tools.iter().map(String::as_str))
                .iter()
                .all(|name| {
                    let read_permission = permission_levels.get(name).is_some_and(|level| {
                        matches!(level, PermissionLevel::None | PermissionLevel::ReadOnly)
                    });
                    read_permission
                        || (definition.is_builtin()
                            && definition.name == "explore"
                            && name == cersei_tools::tool_names::SHELL)
                });
            (definition.name.clone(), read_only)
        })
        .collect()
}

fn catalog_rows(
    catalog: &AgentCatalog,
    parent_connection: &Connection,
    installed_tools: &[String],
    definition_models: &DefinitionModels,
    definition_warnings: &DefinitionWarnings,
    plan_safety: &PlanSafety,
) -> Vec<SubagentType> {
    let inherited_model = format!(
        "{}/{} (inherited)",
        parent_connection.provider_id(),
        parent_connection.model()
    );
    catalog
        .definitions()
        .iter()
        .map(|definition| SubagentType {
            name: definition.name.clone(),
            description: definition.description.clone(),
            plan_safe: plan_safety.get(&definition.name).copied().unwrap_or(false),
            built_in: definition.is_builtin(),
            source: definition
                .origin
                .path()
                .map(|path| path.display().to_string()),
            effective_model: definition_models
                .get(&definition.name)
                .and_then(Option::as_ref)
                .map_or_else(|| inherited_model.clone(), ToString::to_string),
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
    plan_safety: PlanSafety,
    installed_tools: Vec<String>,
    skill_paths: HashMap<String, Option<PathBuf>>,
    parent_connection: Connection,
    session: SessionConfig,
    credentials: HashMap<String, ProviderCredential>,
}

impl CatalogRuntime {
    fn resolve(&self, request: SubagentRequest) -> Result<SubagentLaunch, String> {
        let definition = self
            .catalog
            .find(&request.agent)
            .cloned()
            .ok_or_else(|| unknown_agent_message(&self.catalog, &request.agent))?;
        if request.plan_mode
            && !self
                .plan_safety
                .get(&definition.name)
                .copied()
                .unwrap_or(false)
        {
            return Err(format!(
                "Subagent '{}' is not read-only and cannot run in Plan Mode",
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
        let reasoning_level = match definition.reasoning_level {
            Some(effort) => Some(effort.as_str().to_string()),
            None => request
                .reasoning_level
                .as_deref()
                .map(|value| {
                    crate::session::ThinkingEffort::parse(value)
                        .map(|effort| effort.as_str().to_string())
                        .ok_or_else(|| {
                            format!(
                                "Unknown reasoning level '{value}'; expected off, minimal, low, medium, high, xhigh, or max"
                            )
                        })
                })
                .transpose()?,
        };
        let trusted_ceiling = trusted_timeout_ceiling(
            definition.timeout_seconds,
            self.session.subagents.default_timeout_seconds,
        )?;
        let allocation = super::runs::SubagentAllocation::new(
            trusted_ceiling,
            request.parent_invocation_deadline,
        )?;
        let effective_tools = definition
            .tools
            .effective(self.installed_tools.iter().map(String::as_str));
        let mode_selection = child_mode_selection(
            self.plan_safety
                .get(&definition.name)
                .copied()
                .unwrap_or(false),
        );
        let preloaded_skills = definition
            .skills
            .iter()
            .map(|name| {
                cersei_agent::RunSkill::new(
                    format!("@{name}"),
                    name,
                    self.skill_paths.get(name).cloned().flatten(),
                )
            })
            .collect();
        Ok(SubagentLaunch {
            agent: definition.name,
            task: request.task,
            description: request.description,
            role_prompt: definition.instructions,
            mode_selection,
            connection,
            effective_tools,
            mcp_servers: definition.mcp_servers,
            preloaded_skills,
            nickname_candidates: definition.nickname_candidates.clone(),
            reasoning_level,
            allocation,
            run_in_background: request.run_in_background,
            parent_tool_call_id: request.parent_tool_call_id,
        })
    }
}

fn trusted_timeout_ceiling(
    definition_timeout: Option<std::num::NonZeroU64>,
    user_default_seconds: u64,
) -> Result<std::num::NonZeroU64, String> {
    definition_timeout.map_or_else(
        || {
            std::num::NonZeroU64::new(user_default_seconds).ok_or_else(|| {
                "subagents.defaultTimeoutSeconds must be greater than zero".to_string()
            })
        },
        Ok,
    )
}

fn child_mode_selection(read_only: bool) -> ModeSelection {
    if read_only {
        ModeSelection::single(TurnMode::Build(BuildSubmode::AdvancedChat))
    } else {
        cersei_agent::turn_mode::code_task_selection()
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
    } else if let Some(query) = request.model.as_deref() {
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

fn unknown_agent_message(catalog: &AgentCatalog, name: &str) -> String {
    let available = catalog
        .definitions()
        .iter()
        .map(|definition| definition.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    format!("Unknown subagent '{name}'. Available subagents: {available}")
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::subagents::catalog::CatalogRoots;
    use crate::subagents::runs::DEFAULT_TIMEOUT_SECONDS;

    #[test]
    fn definition_timeout_precedes_the_user_default() {
        let pinned = std::num::NonZeroU64::new(120).expect("positive timeout");

        assert_eq!(
            trusted_timeout_ceiling(Some(pinned), DEFAULT_TIMEOUT_SECONDS)
                .expect("definition timeout should resolve"),
            pinned
        );
        assert_eq!(
            trusted_timeout_ceiling(None, DEFAULT_TIMEOUT_SECONDS)
                .expect("user default should resolve")
                .get(),
            DEFAULT_TIMEOUT_SECONDS
        );
    }

    #[test]
    fn read_only_children_use_advanced_chat_and_writers_use_code_task() {
        assert_eq!(
            child_mode_selection(true).single_mode(),
            Some(TurnMode::Build(BuildSubmode::AdvancedChat))
        );
        assert_eq!(
            child_mode_selection(false),
            cersei_agent::turn_mode::code_task_selection()
        );
    }

    #[test]
    fn named_mcp_scope_keeps_custom_agents_out_of_plan_mode() {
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
        let installed = vec![
            cersei_tools::tool_names::READ_FILE.to_string(),
            crate::mcp::TOOL_NAME.to_string(),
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
                cersei_tools::tool_names::READ_FILE.to_string(),
                PermissionLevel::ReadOnly,
            ),
            (crate::mcp::TOOL_NAME.to_string(), PermissionLevel::Execute),
        ]);

        let safety = definition_plan_safety(&catalog, &installed, &permissions);

        assert_eq!(safety.get("remote-reviewer"), Some(&false));
        assert_eq!(safety.get("local-reviewer"), Some(&true));
        assert_eq!(safety.get("explore"), Some(&true));
    }
}
