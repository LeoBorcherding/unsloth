// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Connects the catalog and model resolver to Mimir's agent builder.

use mimir_agent::profiles::{
    AgentAdapter, AgentBackgroundHint, AgentIsolation, AgentMcpScope, AgentProfileCatalog,
    AgentProfileDescriptor, AgentProfileOwner, AgentProfileRequirements, AgentToolFilter,
    PinnedAgentProfile,
};
use mimir_provider::registry::ProviderCredential;
use mimir_tools::PermissionLevel;
use mimir_types::SessionMode;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::Arc;

use crate::{
    agent::{self, tools::tool_view_for_agent},
    config::SubagentProfileOverride,
    llm::connection::{Connection, connection_for_saved_model, selectable_model_rows},
    session::SessionConfig,
};

use super::{
    catalog::NativeProfileDiscovery,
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
        false,
        interactive,
        parent_connection.model_supports_image_input(),
        true,
        session.web_tools,
        None,
        true,
    );
    let tool_snapshot = tool_view.snapshot_where(mimir_tools::Tool::is_available);
    let child_tools = tool_snapshot.names();
    let skills = prompt_context.skills().collect::<Vec<_>>();
    let skill_names = skills
        .iter()
        .map(|skill| skill.name().to_string())
        .collect::<Vec<_>>();
    let discovered = NativeProfileDiscovery::discover(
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
        project_trusted: session.project_trusted_now(),
        permission_levels,
    };
    warnings.extend(
        project_types(
            &catalog,
            &policy,
            &resolver,
            parent_connection.provider_id(),
            &session.subagents.profiles,
        )
        .1,
    );
    let runtime = Arc::new(CatalogRuntime {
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
        warnings: warnings.clone(),
    });
    runs.bind_catalog(runtime);
    warnings
}
/// The descriptor with `subagents.profiles.<name>` from settings laid over it.
pub(super) fn with_settings_override<'a>(
    descriptor: &'a AgentProfileDescriptor,
    profiles: &BTreeMap<String, SubagentProfileOverride>,
) -> Cow<'a, AgentProfileDescriptor> {
    let Some(entry) = profiles.get(&descriptor.name) else {
        return Cow::Borrowed(descriptor);
    };
    let mut descriptor = descriptor.clone();
    if let Some(model) = &entry.model {
        descriptor.model_class = Some(model.clone());
    }
    if let Some(adapters) = &entry.adapters {
        descriptor.adapters = Some(adapters.clone());
    }
    Cow::Owned(descriptor)
}

fn project_types(
    catalog: &AgentProfileCatalog,
    policy: &ProfilePolicy,
    resolver: &ModelResolver,
    parent_provider: &str,
    profiles: &BTreeMap<String, SubagentProfileOverride>,
) -> (Vec<SubagentType>, Vec<String>) {
    let mut rows = Vec::new();
    let mut warnings = Vec::new();
    for profile in catalog.snapshot().profiles() {
        let descriptor = with_settings_override(profile.descriptor(), profiles);
        let descriptor = descriptor.as_ref();
        if unavailable_reason(descriptor, policy).is_some() {
            continue;
        }
        let model_resolution = resolver.resolve_for_profile(descriptor, Some(parent_provider));
        let warning = model_resolution.warning.map(|warning| warning.to_string());
        if descriptor.model_class.is_some() && model_resolution.model.is_none() {
            if let Some(warning) = warning {
                warnings.push(warning);
            }
            continue;
        }
        if let Some(warning) = &warning {
            warnings.push(warning.clone());
        }
        rows.push(SubagentType {
            name: descriptor.name.clone(),
            description: descriptor.description.clone(),
            plan_eligible: plan_eligible(profile.owner(), descriptor, policy),
            built_in: profile.owner().is_built_in(),
            source: profile.owner().source().map(str::to_string),
            effective_tools: descriptor
                .tools
                .effective(policy.installed_tools.iter().map(String::as_str)),
            warning,
        });
    }
    (rows, warnings)
}

fn install_native_profiles(
    catalog: &AgentProfileCatalog,
    discovered: &NativeProfileDiscovery,
) -> Result<(), String> {
    let snapshot = catalog.snapshot();
    for (owner, descriptor) in discovered
        .profiles()
        .iter()
        .filter(|(owner, _)| owner.is_built_in())
    {
        let already_installed = snapshot
            .find(&descriptor.name)
            .is_some_and(|profile| profile.owner().is_built_in());
        if !already_installed {
            catalog
                .add(owner.clone(), descriptor.clone())
                .map_err(|error| error.to_string())?;
        }
    }
    catalog
        .replace_file_profiles(
            discovered
                .profiles()
                .iter()
                .filter(|(owner, _)| !owner.is_built_in())
                .cloned()
                .collect(),
        )
        .map(|_| ())
        .map_err(|error| error.to_string())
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
        adapters: None,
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

fn plan_eligible(
    owner: &AgentProfileOwner,
    descriptor: &AgentProfileDescriptor,
    policy: &ProfilePolicy,
) -> bool {
    descriptor
        .tools
        .effective(policy.installed_tools.iter().map(String::as_str))
        .iter()
        .all(|name| {
            policy.permission_levels.get(name).is_some_and(|level| {
                matches!(level, PermissionLevel::None | PermissionLevel::ReadOnly)
            }) || (!owner.is_built_in() && name == crate::mcp::TOOL_NAME)
                || (descriptor.role == Some(mimir_types::SubagentRole::Review)
                    && name == mimir_tools::tool_names::SHELL)
        })
}

/// Whether these tools can change the workspace in `mode`: a tool that runs
/// commands or of an unknown level can, and a file-writing tool can outside
/// Plan mode, which refuses it.
fn can_modify_workspace(
    tools: &[String],
    mode: SessionMode,
    levels: &HashMap<String, PermissionLevel>,
) -> bool {
    tools.iter().any(|name| match levels.get(name) {
        Some(PermissionLevel::None | PermissionLevel::ReadOnly) => false,
        Some(PermissionLevel::Write) => mode == SessionMode::Build,
        Some(PermissionLevel::Execute) | None => true,
    })
}

pub(super) struct CatalogRuntime {
    catalog: AgentProfileCatalog,
    resolver: ModelResolver,
    policy: ProfilePolicy,
    skill_paths: HashMap<String, Option<PathBuf>>,
    parent_connection: Connection,
    session: SessionConfig,
    credentials: HashMap<String, ProviderCredential>,
    warnings: Vec<String>,
}

impl CatalogRuntime {
    pub(super) fn types(&self) -> Vec<SubagentType> {
        project_types(
            &self.catalog,
            &self.policy,
            &self.resolver,
            self.parent_connection.provider_id(),
            &self.session.subagents.profiles,
        )
        .0
    }

    pub(super) fn warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }

    /// The model a definition's model class resolves to, keyed by its name;
    /// empty for a definition without a model class.
    fn definition_models(
        &self,
        descriptor: &AgentProfileDescriptor,
    ) -> Result<HashMap<String, Option<ModelTarget>>, String> {
        if descriptor.model_class.is_none() {
            return Ok(HashMap::new());
        }
        let resolution = self
            .resolver
            .resolve_for_profile(descriptor, Some(self.parent_connection.provider_id()));
        let model = resolution.model.ok_or_else(|| {
            format!(
                "Subagent '{}' is unavailable: {}",
                descriptor.name,
                resolution.warning.map_or_else(
                    || "model class is unavailable".to_string(),
                    |warning| warning.to_string(),
                )
            )
        })?;
        Ok(HashMap::from([(descriptor.name.clone(), Some(model))]))
    }

    pub(super) fn resolve(&self, request: SubagentRequest) -> Result<SubagentLaunch, String> {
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
        let descriptor =
            with_settings_override(profile.descriptor(), &self.session.subagents.profiles);
        let descriptor = descriptor.as_ref();
        let reasoning = descriptor
            .reasoning_level
            .as_deref()
            .map(|value| {
                crate::session::ThinkingEffort::parse(value)
                    .ok_or_else(|| format!("unknown reasoning level `{value}`"))
            })
            .transpose()?;
        let eligible = plan_eligible(profile.owner(), descriptor, &self.policy);
        if request.plan_mode && !eligible {
            return Err(format!(
                "Subagent '{}' is not Plan-eligible and cannot run in Plan Mode",
                descriptor.name
            ));
        }
        let definition_models = self.definition_models(descriptor)?;
        let connection = resolve_connection(
            descriptor,
            &request,
            &self.resolver,
            &definition_models,
            &self.parent_connection,
            &self.session,
            &self.credentials,
        )?;
        let lora_adapters = launch_adapters(&request.launch_overrides, descriptor);
        check_adapters_for_server(
            &descriptor.name,
            lora_adapters.as_deref(),
            connection.lora_server(&self.session),
            &connection.display_label(),
        )?;
        let definition_timeout = descriptor.timeout_seconds;
        let preloaded_skills = descriptor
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
        let mode = if request.plan_mode {
            SessionMode::Plan
        } else {
            SessionMode::Build
        };
        let effective_tools = descriptor
            .tools
            .effective(self.policy.installed_tools.iter().map(String::as_str));
        Ok(SubagentLaunch {
            can_modify_workspace: can_modify_workspace(
                &effective_tools,
                mode,
                &self.policy.permission_levels,
            ),
            agent: descriptor.name.clone(),
            role: descriptor.role,
            _profile: Some(profile.clone()),
            attempt: request.attempt.resolve(definition_timeout)?,
            role_context: None,
            working_dir: self.session.cwd.clone(),
            role_prompt: descriptor.instructions.clone(),
            mode,
            plan_eligible: eligible,
            connection,
            lora_adapters,
            effective_tools,
            mcp_servers: descriptor.mcp_servers.clone(),
            preloaded_skills,
            reasoning_level: reasoning
                .or(request.launch_overrides.reasoning_level)
                .map(|effort| effort.as_str().to_string()),
            definition_timeout,
        })
    }
}

fn resolve_connection(
    descriptor: &AgentProfileDescriptor,
    request: &SubagentRequest,
    resolver: &ModelResolver,
    definition_models: &HashMap<String, Option<ModelTarget>>,
    parent: &Connection,
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<Connection, String> {
    let target = if descriptor.model_class.is_some() {
        definition_models.get(&descriptor.name).cloned().flatten()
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
    refuse_second_studio_model(
        &descriptor.name,
        parent.provider_id(),
        parent.model(),
        &target,
    )?;
    connection_for_saved_model(&target.provider_id, &target.model_id, session, credentials)
        .map_err(|error| error.to_string())
}

/// Studio serves one local model per Coding chat and never evicts one in use, so a child
/// on another local base could only fail mid-run. Say so before launch instead.
fn refuse_second_studio_model(
    agent: &str,
    parent_provider: &str,
    parent_model: &str,
    target: &ModelTarget,
) -> Result<(), String> {
    let studio = crate::runtime::studio_local::PROVIDER;
    if parent_provider == studio && target.provider_id == studio && target.model_id != parent_model
    {
        return Err(format!(
            "Subagent '{agent}' asks for local model '{}', but this chat already runs '{parent_model}' and Studio loads one local model per chat. \
             Give the subagent LoRA adapters on '{parent_model}' instead, or pick a hosted model for it.",
            target.model_id,
        ));
    }
    Ok(())
}

/// A hosted API would reject (or ignore) llama-server's `lora` field, and running the child
/// without its adapters would silently drop the specialization. A llama-server reached
/// directly knows adapters only by id and reads `[]` as its launch scales, so names and
/// "base model only" need Studio.
fn check_adapters_for_server(
    agent: &str,
    adapters: Option<&[mimir_provider::LoraAdapter]>,
    server: Option<crate::llm::connection::LoraServer>,
    model: &str,
) -> Result<(), String> {
    use crate::llm::connection::LoraServer;
    let Some(adapters) = adapters else {
        return Ok(());
    };
    match server {
        None => Err(format!(
            "Subagent '{agent}' has LoRA adapters, but its model {model} isn't served by llama-server. \
             Run it on a Studio local model (or a llama-server provider with cacheHints.localCachePrompt), or drop its adapters."
        )),
        Some(LoraServer::Direct) if adapters.is_empty() => Err(format!(
            "Subagent '{agent}' asks for the base model with no adapters, which {model} can't do per request: \
             list each adapter id with scale 0 instead."
        )),
        Some(LoraServer::Direct)
            if adapters
                .iter()
                .any(|a| matches!(a.adapter, mimir_provider::LoraAdapterRef::Name(_))) =>
        {
            Err(format!(
                "Subagent '{agent}' names its LoRA adapters, but {model} is a llama-server reached directly, which knows them only by id \
                 (0, 1, ... in the order they were loaded). Use ids, or run it through Studio."
            ))
        }
        Some(_) => Ok(()),
    }
}

/// The task's own adapters, else the profile's (settings, then definition); `None` keeps the server's.
fn launch_adapters(
    overrides: &super::runs::SubagentLaunchOverrides,
    descriptor: &AgentProfileDescriptor,
) -> Option<Vec<mimir_provider::LoraAdapter>> {
    overrides
        .adapters
        .as_ref()
        .or(descriptor.adapters.as_ref())
        .map(|adapters| adapters.iter().map(AgentAdapter::to_request).collect())
}

#[cfg(test)]
mod adapter_tests {
    use super::*;
    use crate::subagents::runs::SubagentLaunchOverrides;

    fn adapter(name: &str, scale: f32) -> AgentAdapter {
        AgentAdapter::new(name, scale).unwrap()
    }

    fn descriptor(adapters: Option<Vec<AgentAdapter>>) -> AgentProfileDescriptor {
        let (_, mut descriptor) = super::super::definition::builtins()[1].clone();
        descriptor.adapters = adapters;
        descriptor
    }

    #[test]
    fn settings_override_any_agent_including_built_ins() {
        let base = descriptor(None);
        let profiles = BTreeMap::from([(
            base.name.clone(),
            SubagentProfileOverride {
                model: Some("qwen3-4b".into()),
                adapters: Some(vec![adapter("code-lora", 0.5)]),
            },
        )]);
        let effective = with_settings_override(&base, &profiles);
        assert_eq!(effective.model_class.as_deref(), Some("qwen3-4b"));
        assert_eq!(effective.adapters, Some(vec![adapter("code-lora", 0.5)]));
        assert!(matches!(
            with_settings_override(&base, &BTreeMap::new()),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn the_task_overrides_the_profile_and_nothing_keeps_the_server_set() {
        let profile = descriptor(Some(vec![adapter("math-lora", 1.0)]));
        let none = SubagentLaunchOverrides::default();
        let task = SubagentLaunchOverrides {
            adapters: Some(vec![adapter("0", 0.25)]),
            ..SubagentLaunchOverrides::default()
        };
        assert_eq!(
            launch_adapters(&none, &profile),
            Some(vec![mimir_provider::LoraAdapter {
                adapter: mimir_provider::LoraAdapterRef::Name("math-lora".into()),
                scale: 1.0,
            }])
        );
        assert_eq!(
            launch_adapters(&task, &profile),
            Some(vec![mimir_provider::LoraAdapter {
                adapter: mimir_provider::LoraAdapterRef::Id(0),
                scale: 0.25,
            }])
        );
        assert_eq!(launch_adapters(&none, &descriptor(None)), None);
    }

    fn connection(provider: &str, local_cache_prompt: bool) -> Connection {
        connection_with(
            provider,
            local_cache_prompt,
            mimir_provider::registry::ApiFormat::OpenAiChatCompletions,
        )
    }

    fn spec(
        provider: &str,
        local_cache_prompt: bool,
        api_format: mimir_provider::registry::ApiFormat,
    ) -> mimir_provider::registry::ProviderSpec {
        let mut cache_hints = mimir_provider::ProviderCacheHintPolicy::disabled();
        cache_hints.enabled = local_cache_prompt;
        cache_hints.local_cache_prompt = local_cache_prompt;
        mimir_provider::registry::ProviderSpec {
            id: provider.to_string(),
            name: provider.to_string(),
            base_url: "http://127.0.0.1:9/v1".to_string(),
            api_format,
            credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
            auth: mimir_provider::registry::AuthRequirement::None,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints,
            cache_hints_configured: true,
            default_model: "qwen3-4b".to_string(),
            models: vec![mimir_provider::registry::ModelSpec::new("qwen3-4b")].into(),
        }
    }

    fn connection_with(
        provider: &str,
        local_cache_prompt: bool,
        api_format: mimir_provider::registry::ApiFormat,
    ) -> Connection {
        crate::llm::connection::ConnectionDraft::new(
            spec(provider, local_cache_prompt, api_format),
            mimir_provider::registry::AuthStore::no_credentials(),
        )
        .with_model("qwen3-4b")
        .unwrap()
    }

    /// A configured provider reaches a subagent as a session-catalog registration, not a native
    /// connection.
    fn session_connection(
        owner: &str,
        local_cache_prompt: bool,
        api_format: mimir_provider::registry::ApiFormat,
    ) -> (Connection, SessionConfig) {
        let provider = spec("lab", local_cache_prompt, api_format);
        let mut session = SessionConfig::with_id(".", "subagent-lora-server");
        let connection = Connection::contributed(mimir_provider::catalog::CatalogModel {
            id: "lab/qwen3-4b".to_string(),
            provider_id: "lab".to_string(),
            provider_display_name: "lab".to_string(),
            owner: owner.to_string(),
            generation: 1,
            revision: 1,
            model: mimir_provider::catalog::ModelDescriptor {
                id: "qwen3-4b".to_string(),
                name: None,
                context_window: None,
                max_output_tokens: None,
                capabilities: mimir_provider::ProviderCapabilities::default(),
                thinking_level_map: None,
                thinking_toggle: false,
                cache_hints: provider.cache_hints,
            },
        });
        session.custom_providers.insert("lab".to_string(), provider);
        (connection, session)
    }

    #[test]
    fn a_configured_llama_server_is_found_through_the_session_catalog() {
        use crate::llm::connection::LoraServer;
        use mimir_provider::registry::ApiFormat;
        let native = "native-session:subagent-lora-server";
        let (connection, session) =
            session_connection(native, true, ApiFormat::OpenAiChatCompletions);
        assert_eq!(connection.lora_server(&session), Some(LoraServer::Direct));
        let (connection, session) = session_connection(native, true, ApiFormat::OpenAiResponses);
        assert_eq!(connection.lora_server(&session), None);
        let (connection, session) =
            session_connection(native, false, ApiFormat::OpenAiChatCompletions);
        assert_eq!(connection.lora_server(&session), None);
        // A plugin's model is served by the plugin, which never sees the field.
        let (connection, session) =
            session_connection("plugin:lab", true, ApiFormat::OpenAiChatCompletions);
        assert_eq!(connection.lora_server(&session), None);
    }

    #[test]
    fn only_llama_server_connections_take_the_lora_field() {
        use crate::llm::connection::LoraServer;
        let session = SessionConfig::with_id(".", "subagent-lora-server");
        assert_eq!(
            connection(crate::runtime::studio_local::PROVIDER, false).lora_server(&session),
            Some(LoraServer::Studio)
        );
        assert_eq!(
            connection("lab", true).lora_server(&session),
            Some(LoraServer::Direct)
        );
        assert_eq!(connection("openai", false).lora_server(&session), None);
        // The Responses builder never writes the field.
        assert_eq!(
            connection_with(
                "lab",
                true,
                mimir_provider::registry::ApiFormat::OpenAiResponses
            )
            .lora_server(&session),
            None
        );
    }

    #[test]
    fn adapters_are_checked_against_the_server_that_reads_them() {
        use crate::llm::connection::LoraServer;
        let named = [adapter("math-lora", 1.0).to_request()];
        let by_id = [adapter("0", 1.0).to_request()];
        let check = |adapters: Option<&[mimir_provider::LoraAdapter]>, server| {
            check_adapters_for_server("math", adapters, server, "lab/qwen3-4b")
        };
        assert!(
            check(Some(&named), None)
                .unwrap_err()
                .contains("isn't served by llama-server")
        );
        assert!(
            check(Some(&named), Some(LoraServer::Direct))
                .unwrap_err()
                .contains("only by id")
        );
        assert!(
            check(Some(&[]), Some(LoraServer::Direct))
                .unwrap_err()
                .contains("scale 0")
        );
        assert!(check(Some(&by_id), Some(LoraServer::Direct)).is_ok());
        assert!(check(Some(&named), Some(LoraServer::Studio)).is_ok());
        assert!(check(Some(&[]), Some(LoraServer::Studio)).is_ok());
        assert!(check(None, None).is_ok());
    }

    #[test]
    fn a_second_studio_base_is_refused_before_launch() {
        let studio = crate::runtime::studio_local::PROVIDER;
        let target = |provider: &str, model: &str| ModelTarget {
            provider_id: provider.into(),
            model_id: model.into(),
        };
        let error =
            refuse_second_studio_model("blender", studio, "qwen3-4b", &target(studio, "llama-8b"))
                .unwrap_err();
        assert!(
            error.contains("one local model per chat")
                && error.contains("LoRA adapters on 'qwen3-4b'")
        );
        assert!(
            refuse_second_studio_model("blender", studio, "qwen3-4b", &target(studio, "qwen3-4b"))
                .is_ok()
        );
        assert!(
            refuse_second_studio_model("blender", studio, "qwen3-4b", &target("openai", "gpt-5"))
                .is_ok()
        );
        assert!(
            refuse_second_studio_model("blender", "openai", "gpt-5", &target(studio, "llama-8b"))
                .is_ok()
        );
    }
}
