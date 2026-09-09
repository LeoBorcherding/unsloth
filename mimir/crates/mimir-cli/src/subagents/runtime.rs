//! Connects the catalog and model resolver to Mimir's agent builder.

use mimir_agent::{
    profiles::{
        AgentBackgroundHint, AgentIsolation, AgentMcpScope, AgentProfileCatalog,
        AgentProfileDescriptor, AgentProfileOwner, AgentProfileRequirements, AgentToolFilter,
        PinnedAgentProfile,
    },
    turn_mode::{
        BuildSubmode, ModeCandidates, ModeSelectionOrigin, TurnMode,
        default_selection_for_session_mode,
    },
};
use mimir_provider::registry::ProviderCredential;
use mimir_tools::PermissionLevel;
use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::Arc;

use crate::{
    agent::{self, tools::tool_view_for_agent},
    llm::connection::{Connection, connection_for_saved_model, selectable_model_rows},
    session::SessionConfig,
};

use super::{
    catalog::AgentDefinitionDiscovery,
    definition::{AgentDefinition, AgentOrigin, McpServerScope, ToolPolicy},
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
    runs.set_inherited_reasoning(builder.session().thinking_effort);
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
#[expect(
    clippy::too_many_arguments,
    reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
)]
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

#[expect(
    clippy::too_many_arguments,
    reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
)]
#[expect(
    clippy::needless_pass_by_value,
    reason = "the admission boundary accepts owned service and publication snapshots that are cloned into independently retained registrations"
)]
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
    let discovered = AgentDefinitionDiscovery::discover(
        session,
        &child_tools,
        &skill_names,
        &configured_mcp_servers,
    );
    let catalog = runs.profiles();
    let mut warnings = discovered
        .warnings()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    if let Err(error) = install_native_profiles(&catalog, &discovered) {
        warnings.push(error);
    }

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
    let policy = ProfilePolicy {
        installed_tools: child_tools.clone(),
        skill_names: skill_names.into_iter().collect(),
        mcp_servers: configured_mcp_servers.into_iter().collect(),
        project_trusted: session.project_trusted,
        permission_levels,
    };
    let (rows, model_warnings) = project_types(
        &catalog,
        &policy,
        &resolver,
        parent_connection.provider_id(),
    );
    warnings.extend(model_warnings);
    runs.set_types(rows);
    let projected_catalog = catalog.clone();
    let projected_policy = policy.clone();
    let projected_resolver = resolver.clone();
    let parent_provider = parent_connection.provider_id().to_string();
    runs.set_type_projector(move || {
        project_types(
            &projected_catalog,
            &projected_policy,
            &projected_resolver,
            &parent_provider,
        )
        .0
    });
    runs.set_catalog_warnings(warnings.clone());
    let runtime = CatalogRuntime {
        catalog,
        resolver,
        policy,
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
fn project_types(
    catalog: &AgentProfileCatalog,
    policy: &ProfilePolicy,
    resolver: &ModelResolver,
    parent_provider: &str,
) -> (Vec<SubagentType>, Vec<String>) {
    let mut rows = Vec::new();
    let mut warnings = Vec::new();
    for profile in catalog.snapshot().profiles() {
        let Ok(definition) = profile_to_definition(profile) else {
            continue;
        };
        if unavailable_reason(profile.descriptor(), policy).is_some() {
            continue;
        }
        let model_resolution = resolver.resolve_for_definition(&definition, Some(parent_provider));
        let warning = model_resolution.warning.map(|warning| warning.to_string());
        if definition.model.is_some() && model_resolution.model.is_none() {
            if let Some(warning) = warning {
                warnings.push(warning);
            }
            continue;
        }
        if let Some(warning) = &warning {
            warnings.push(warning.clone());
        }
        rows.push(SubagentType {
            name: definition.name.clone(),
            description: definition.description.clone(),
            plan_eligible: plan_eligible(&definition, policy),
            built_in: definition.is_builtin(),
            source: definition
                .origin
                .path()
                .map(|path| path.display().to_string()),
            effective_tools: definition
                .tools
                .effective(policy.installed_tools.iter().map(String::as_str)),
            warning,
        });
    }
    (rows, warnings)
}

fn install_native_profiles(
    catalog: &AgentProfileCatalog,
    discovered: &AgentDefinitionDiscovery,
) -> Result<(), String> {
    let snapshot = catalog.snapshot();
    for definition in discovered
        .definitions()
        .iter()
        .filter(|definition| definition.is_builtin())
    {
        let already_installed = snapshot
            .find(&definition.name)
            .is_some_and(|profile| profile.owner().is_built_in());
        if !already_installed {
            catalog
                .add(
                    AgentProfileOwner::built_in(definition.name.clone()),
                    descriptor_from_definition(definition),
                )
                .map_err(|error| error.to_string())?;
        }
    }
    let files = discovered
        .definitions()
        .iter()
        .filter(|definition| !definition.is_builtin())
        .map(|definition| {
            let owner = match &definition.origin {
                AgentOrigin::User(path) => AgentProfileOwner::user_file(path.display().to_string()),
                AgentOrigin::Project(path) => {
                    AgentProfileOwner::project_file(path.display().to_string())
                }
                AgentOrigin::BuiltIn | AgentOrigin::Guest => {
                    unreachable!("discovery has only native profiles")
                }
            };
            (owner, descriptor_from_definition(definition))
        })
        .collect();
    catalog
        .replace_file_profiles(files)
        .map(|_| ())
        .map_err(|error| error.to_string())
}

pub(crate) fn descriptor_from_definition(definition: &AgentDefinition) -> AgentProfileDescriptor {
    AgentProfileDescriptor {
        name: definition.name.clone(),
        description: definition.description.clone(),
        instructions: definition.instructions.clone(),
        tools: match definition.tools.allowed() {
            Some(allowed) => AgentToolFilter::only(
                allowed.iter().cloned(),
                definition.tools.denied().iter().cloned(),
            ),
            None => AgentToolFilter::all_except(definition.tools.denied().iter().cloned()),
        },
        mcp_servers: match &definition.mcp_servers {
            McpServerScope::None => AgentMcpScope::None,
            McpServerScope::All => AgentMcpScope::All,
            McpServerScope::Named(names) => AgentMcpScope::Named(names.clone()),
        },
        model_class: definition.model.clone(),
        reasoning_level: definition
            .reasoning_level
            .map(|effort| effort.as_str().to_string()),
        timeout_seconds: definition.timeout_seconds,
        skills: definition.skills.clone(),
        background: AgentBackgroundHint::Either,
        isolation: AgentIsolation::SharedWorkspace,
        requirements: AgentProfileRequirements::default(),
        role: definition.role,
    }
}

pub(crate) fn guest_profile_descriptor(
    profile: mimir_plugin::GuestAgentProfile,
) -> Result<AgentProfileDescriptor, String> {
    let timeout_seconds = profile
        .timeout_seconds
        .map(|seconds| {
            NonZeroU64::new(seconds)
                .ok_or_else(|| "Agent Profile timeout must be greater than zero".to_string())
        })
        .transpose()?;
    Ok(AgentProfileDescriptor {
        name: profile.name,
        description: profile.description,
        instructions: profile.instructions,
        tools: match profile.allowed_tools {
            Some(allowed) => AgentToolFilter::only(allowed, profile.denied_tools),
            None => AgentToolFilter::all_except(profile.denied_tools),
        },
        mcp_servers: if profile.mcp_servers.is_empty() {
            AgentMcpScope::None
        } else {
            AgentMcpScope::Named(profile.mcp_servers.into_iter().collect())
        },
        model_class: profile.model_class,
        reasoning_level: profile.reasoning_level,
        timeout_seconds,
        skills: profile.skills,
        background: match profile.background {
            mimir_plugin::GuestAgentBackgroundHint::Either => AgentBackgroundHint::Either,
            mimir_plugin::GuestAgentBackgroundHint::PreferForeground => {
                AgentBackgroundHint::PreferForeground
            }
            mimir_plugin::GuestAgentBackgroundHint::PreferBackground => {
                AgentBackgroundHint::PreferBackground
            }
        },
        isolation: match profile.isolation {
            mimir_plugin::GuestAgentIsolation::SharedWorkspace => AgentIsolation::SharedWorkspace,
            mimir_plugin::GuestAgentIsolation::IsolatedWorkspace => {
                AgentIsolation::IsolatedWorkspace
            }
        },
        requirements: AgentProfileRequirements {
            tools: profile.requirements.tools.into_iter().collect(),
            skills: profile.requirements.skills.into_iter().collect(),
            mcp_servers: profile.requirements.mcp_servers.into_iter().collect(),
            trusted_project: profile.requirements.trusted_project,
        },
        role: None,
    })
}

fn profile_to_definition(profile: &PinnedAgentProfile) -> Result<AgentDefinition, String> {
    let descriptor = profile.descriptor();
    let reasoning_level = descriptor
        .reasoning_level
        .as_deref()
        .map(|value| {
            crate::session::ThinkingEffort::parse(value)
                .ok_or_else(|| format!("unknown reasoning level `{value}`"))
        })
        .transpose()?;
    let origin = match profile.owner() {
        AgentProfileOwner::BuiltIn(_) => AgentOrigin::BuiltIn,
        AgentProfileOwner::UserFile(path) => AgentOrigin::User(PathBuf::from(path.as_ref())),
        AgentProfileOwner::ProjectFile(path) => AgentOrigin::Project(PathBuf::from(path.as_ref())),
        AgentProfileOwner::Guest { .. } => AgentOrigin::Guest,
    };
    Ok(AgentDefinition {
        name: descriptor.name.clone(),
        description: descriptor.description.clone(),
        instructions: descriptor.instructions.clone(),
        tools: match descriptor.tools.allowed() {
            Some(allowed) => ToolPolicy::only(
                allowed.iter().cloned(),
                descriptor.tools.denied().iter().cloned(),
            ),
            None => ToolPolicy::all_except(descriptor.tools.denied().iter().cloned()),
        },
        mcp_servers: match &descriptor.mcp_servers {
            AgentMcpScope::None => McpServerScope::None,
            AgentMcpScope::All => McpServerScope::All,
            AgentMcpScope::Named(names) => McpServerScope::Named(names.clone()),
        },
        model: descriptor.model_class.clone(),
        reasoning_level,
        timeout_seconds: descriptor.timeout_seconds,
        skills: descriptor.skills.clone(),
        role: descriptor.role,
        origin,
    })
}

#[derive(Clone)]
struct ProfilePolicy {
    installed_tools: Vec<String>,
    skill_names: BTreeSet<String>,
    mcp_servers: BTreeSet<String>,
    project_trusted: bool,
    permission_levels: HashMap<String, PermissionLevel>,
}

#[expect(
    clippy::too_many_lines,
    reason = "profile availability is an ordered policy decision table with specific diagnostics"
)]
fn unavailable_reason(
    descriptor: &AgentProfileDescriptor,
    policy: &ProfilePolicy,
) -> Option<String> {
    let installed_tools = policy.installed_tools.iter().collect::<BTreeSet<_>>();
    let missing_tools = descriptor
        .requirements
        .tools
        .iter()
        .filter(|name| !installed_tools.contains(name))
        .cloned()
        .collect::<Vec<_>>();
    let missing_skills = descriptor
        .requirements
        .skills
        .difference(&policy.skill_names)
        .cloned()
        .collect::<Vec<_>>();
    let missing_profile_skills = descriptor
        .skills
        .iter()
        .filter(|name| !policy.skill_names.contains(*name))
        .cloned()
        .collect::<Vec<_>>();
    let missing_mcp = descriptor
        .requirements
        .mcp_servers
        .difference(&policy.mcp_servers)
        .cloned()
        .collect::<Vec<_>>();

    let effective_tools = descriptor
        .tools
        .effective(policy.installed_tools.iter().map(String::as_str))
        .into_iter()
        .collect::<BTreeSet<_>>();
    let excluded_required_tools = descriptor
        .requirements
        .tools
        .difference(&effective_tools)
        .cloned()
        .collect::<Vec<_>>();
    let profile_skills = descriptor.skills.iter().cloned().collect::<BTreeSet<_>>();
    let excluded_required_skills = descriptor
        .requirements
        .skills
        .difference(&profile_skills)
        .cloned()
        .collect::<Vec<_>>();
    let excluded_required_mcp = match &descriptor.mcp_servers {
        AgentMcpScope::None => descriptor
            .requirements
            .mcp_servers
            .iter()
            .cloned()
            .collect(),
        AgentMcpScope::All => Vec::new(),
        AgentMcpScope::Named(names) => descriptor
            .requirements
            .mcp_servers
            .difference(names)
            .cloned()
            .collect(),
    };
    if descriptor.requirements.trusted_project && !policy.project_trusted {
        return Some("requires a trusted project".to_string());
    }
    if !missing_tools.is_empty() {
        return Some(format!(
            "missing required tools: {}",
            missing_tools.join(", ")
        ));
    }

    if !excluded_required_tools.is_empty() {
        return Some(format!(
            "required tools excluded by profile: {}",
            excluded_required_tools.join(", ")
        ));
    }
    if !missing_skills.is_empty() {
        return Some(format!(
            "missing required skills: {}",
            missing_skills.join(", ")
        ));
    }

    if !excluded_required_skills.is_empty() {
        return Some(format!(
            "required skills excluded by profile: {}",
            excluded_required_skills.join(", ")
        ));
    }
    if !missing_profile_skills.is_empty() {
        return Some(format!(
            "missing profile skills: {}",
            missing_profile_skills.join(", ")
        ));
    }
    if !missing_mcp.is_empty() {
        return Some(format!(
            "missing required MCP servers: {}",
            missing_mcp.join(", ")
        ));
    }

    if !excluded_required_mcp.is_empty() {
        return Some(format!(
            "required MCP servers excluded by profile: {}",
            excluded_required_mcp.join(", ")
        ));
    }
    if let AgentMcpScope::Named(names) = &descriptor.mcp_servers {
        let missing = names
            .difference(&policy.mcp_servers)
            .cloned()
            .collect::<Vec<_>>();
        if !missing.is_empty() {
            return Some(format!("missing MCP servers: {}", missing.join(", ")));
        }
    }
    if descriptor.isolation == AgentIsolation::IsolatedWorkspace {
        return Some("isolated workspace execution is unavailable".to_string());
    }

    None
}

fn plan_eligible(definition: &AgentDefinition, policy: &ProfilePolicy) -> bool {
    definition
        .tools
        .effective(policy.installed_tools.iter().map(String::as_str))
        .iter()
        .all(|name| {
            policy.permission_levels.get(name).is_some_and(|level| {
                matches!(level, PermissionLevel::None | PermissionLevel::ReadOnly)
            }) || (!definition.is_builtin() && name == crate::mcp::TOOL_NAME)
                || (definition.role == Some(mimir_types::SubagentRole::Review)
                    && name == mimir_tools::tool_names::SHELL)
        })
}

struct CatalogRuntime {
    catalog: AgentProfileCatalog,
    resolver: ModelResolver,
    policy: ProfilePolicy,
    skill_paths: HashMap<String, Option<PathBuf>>,
    parent_connection: Connection,
    session: SessionConfig,
    credentials: HashMap<String, ProviderCredential>,
}

impl CatalogRuntime {
    fn resolve(&self, request: SubagentRequest) -> Result<SubagentLaunch, String> {
        let snapshot = self.catalog.snapshot();
        let profile = snapshot.find(&request.agent).ok_or_else(|| {
            let available = snapshot
                .profiles()
                .filter(|profile| unavailable_reason(profile.descriptor(), &self.policy).is_none())
                .map(PinnedAgentProfile::name)
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Unknown subagent type '{}'. Available definitions: {available}",
                request.agent
            )
        })?;
        if let Some(reason) = unavailable_reason(profile.descriptor(), &self.policy) {
            return Err(format!(
                "Subagent '{}' is unavailable: {reason}",
                profile.name()
            ));
        }
        let definition = profile_to_definition(&profile)?;
        let eligible = plan_eligible(&definition, &self.policy);
        if request.plan_mode && !eligible {
            return Err(format!(
                "Subagent '{}' is not Plan-eligible and cannot run in Plan Mode",
                definition.name
            ));
        }
        let definition_models = if definition.model.is_some() {
            let resolution = self
                .resolver
                .resolve_for_definition(&definition, Some(self.parent_connection.provider_id()));
            let model = resolution.model.ok_or_else(|| {
                format!(
                    "Subagent '{}' is unavailable: {}",
                    definition.name,
                    resolution.warning.map_or_else(
                        || "model class is unavailable".to_string(),
                        |warning| warning.to_string(),
                    )
                )
            })?;
            HashMap::from([(definition.name.clone(), Some(model))])
        } else {
            HashMap::new()
        };
        let connection = resolve_connection(
            &definition,
            &request,
            &self.resolver,
            &definition_models,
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
            .effective(self.policy.installed_tools.iter().map(String::as_str));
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
            _profile: Some(profile),
            report_sink: definition
                .role
                .map(|_| mimir_tools::subagent_report::SubagentReportSink::default()),
            attempt: request.attempt.resolve(definition_timeout)?,
            role_context: None,
            working_dir: self.session.cwd.clone(),
            role_prompt: definition.instructions,
            mode_selection: child_mode_selection(eligible),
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
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guest_profile() -> mimir_plugin::GuestAgentProfile {
        mimir_plugin::GuestAgentProfile {
            name: "guest-reviewer".to_string(),
            description: "Reviews a project".to_string(),
            instructions: "Review the requested change.".to_string(),
            allowed_tools: Some(vec![mimir_tools::tool_names::READ_FILE.to_string()]),
            denied_tools: Vec::new(),
            mcp_servers: vec!["github".to_string()],
            model_class: Some("fast".to_string()),
            reasoning_level: Some("medium".to_string()),
            timeout_seconds: Some(30),
            skills: vec!["review".to_string()],
            background: mimir_plugin::GuestAgentBackgroundHint::PreferBackground,
            isolation: mimir_plugin::GuestAgentIsolation::IsolatedWorkspace,
            requirements: mimir_plugin::GuestAgentRequirements {
                tools: vec![mimir_tools::tool_names::READ_FILE.to_string()],
                skills: vec!["review".to_string()],
                mcp_servers: vec!["github".to_string()],
                trusted_project: true,
            },
        }
    }

    #[test]
    fn guest_profile_conversion_preserves_carrier_neutral_recipe() {
        let descriptor = guest_profile_descriptor(guest_profile()).unwrap();
        assert_eq!(descriptor.name, "guest-reviewer");
        assert_eq!(descriptor.model_class.as_deref(), Some("fast"));
        assert_eq!(descriptor.timeout_seconds.unwrap().get(), 30);
        assert_eq!(descriptor.background, AgentBackgroundHint::PreferBackground);
        assert_eq!(descriptor.isolation, AgentIsolation::IsolatedWorkspace);
        assert!(descriptor.requirements.trusted_project);
        assert!(descriptor.requirements.skills.contains("review"));
    }

    #[test]
    fn unsatisfied_profile_requirement_makes_profile_unavailable() {
        let descriptor = guest_profile_descriptor(guest_profile()).unwrap();
        let policy = ProfilePolicy {
            installed_tools: vec![mimir_tools::tool_names::READ_FILE.to_string()],
            skill_names: BTreeSet::new(),
            mcp_servers: BTreeSet::from(["github".to_string()]),
            project_trusted: true,
            permission_levels: HashMap::new(),
        };
        assert_eq!(
            unavailable_reason(&descriptor, &policy).as_deref(),
            Some("missing required skills: review")
        );
    }

    #[test]
    fn requirements_must_be_in_the_effective_profile_capabilities() {
        let mut descriptor = guest_profile_descriptor(guest_profile()).unwrap();
        descriptor.isolation = AgentIsolation::SharedWorkspace;
        let policy = ProfilePolicy {
            installed_tools: vec![mimir_tools::tool_names::READ_FILE.to_string()],
            skill_names: BTreeSet::from(["review".to_string()]),
            mcp_servers: BTreeSet::from(["github".to_string()]),
            project_trusted: true,
            permission_levels: HashMap::new(),
        };

        descriptor.tools = AgentToolFilter::only(Vec::<String>::new(), Vec::<String>::new());
        assert_eq!(
            unavailable_reason(&descriptor, &policy).as_deref(),
            Some("required tools excluded by profile: read_file")
        );

        descriptor.tools = AgentToolFilter::all_except(Vec::<String>::new());
        descriptor.skills.clear();
        assert_eq!(
            unavailable_reason(&descriptor, &policy).as_deref(),
            Some("required skills excluded by profile: review")
        );

        descriptor.skills.push("review".to_string());
        descriptor.mcp_servers = AgentMcpScope::None;
        assert_eq!(
            unavailable_reason(&descriptor, &policy).as_deref(),
            Some("required MCP servers excluded by profile: github")
        );
    }

    #[test]
    fn unsupported_profile_isolation_makes_profile_unavailable() {
        let mut descriptor = guest_profile_descriptor(guest_profile()).unwrap();
        descriptor.requirements = AgentProfileRequirements::default();
        descriptor.skills.clear();
        descriptor.mcp_servers = AgentMcpScope::None;
        let policy = ProfilePolicy {
            installed_tools: vec![mimir_tools::tool_names::READ_FILE.to_string()],
            skill_names: BTreeSet::new(),
            mcp_servers: BTreeSet::new(),
            project_trusted: true,
            permission_levels: HashMap::new(),
        };
        assert_eq!(
            unavailable_reason(&descriptor, &policy).as_deref(),
            Some("isolated workspace execution is unavailable")
        );
    }

    #[test]
    fn projected_types_track_retirement_and_reject_unavailable_models() {
        let catalog = AgentProfileCatalog::new();
        let owner = AgentProfileOwner::guest("com.example.profile", "activation-1");
        let mut descriptor = guest_profile_descriptor(guest_profile()).unwrap();
        descriptor.name = "live-profile".to_string();
        descriptor.description = "first generation".to_string();
        descriptor.tools = AgentToolFilter::all_except(Vec::<String>::new());
        descriptor.mcp_servers = AgentMcpScope::None;
        descriptor.model_class = Some("missing-model".to_string());
        descriptor.skills.clear();
        descriptor.isolation = AgentIsolation::SharedWorkspace;
        descriptor.requirements = AgentProfileRequirements::default();
        let first = catalog.add(owner.clone(), descriptor.clone()).unwrap();
        let policy = ProfilePolicy {
            installed_tools: Vec::new(),
            skill_names: BTreeSet::new(),
            mcp_servers: BTreeSet::new(),
            project_trusted: true,
            permission_levels: HashMap::new(),
        };
        let resolver = ModelResolver::from_selectable_rows([], &HashMap::new());
        let runs = SubagentRuns::new("projection", 1, |_| {});
        let projected_catalog = catalog.clone();
        let projected_policy = policy.clone();
        let projected_resolver = resolver.clone();
        runs.set_type_projector(move || {
            project_types(
                &projected_catalog,
                &projected_policy,
                &projected_resolver,
                "test-provider",
            )
            .0
        });

        assert!(
            runs.types().is_empty(),
            "unavailable model must hide profile"
        );

        descriptor.model_class = None;
        descriptor.description = "second generation".to_string();
        let second = catalog
            .replace(owner.clone(), first.generation(), descriptor)
            .unwrap();
        assert_eq!(runs.types()[0].description, "second generation");

        catalog.withdraw(&owner, second.generation()).unwrap();
        assert!(runs.types().is_empty(), "retired profile must disappear");
    }
}
