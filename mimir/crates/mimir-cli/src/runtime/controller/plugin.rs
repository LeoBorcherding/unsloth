//! Plugin access to the same owned sessions and prompt driver used by frontends.

#[cfg(test)]
mod access_tests;
#[cfg(test)]
mod catalog_tests;

mod context;
mod mcp;
mod messages;
#[cfg(test)]
mod skill_tests;
use api::PluginMcpAttachment as _;

use std::{path::PathBuf, sync::Arc};

use async_trait::async_trait;
use mimir_agent::{RunSkill, SessionMode};
use mimir_memory::JsonlSessionStore;
use mimir_plugin::session_control::{self as api, PluginSession, SessionControl, SessionError};
use tokio::sync::{broadcast, mpsc};

use crate::{
    runtime::{
        RuntimeHost, SessionFrontend, SessionHostOpen,
        config::{self, SessionConfigChange, SessionConfiguration},
        session_registry::SessionAttachment,
    },
    session::{SessionConfig, ThinkingEffort},
};

fn skill_descriptions(
    snapshot: &mimir_tools::prompt_context::PromptContextSnapshot,
) -> Vec<api::SkillDescription> {
    snapshot
        .skills()
        .map(|skill| api::SkillDescription {
            name: skill.name().to_string(),
            description: skill.description().to_string(),
            path: skill.source_path().map(str::to_string),
            bundled: skill.bundled(),
        })
        .collect()
}

pub(super) fn selected_skill_from_selection(
    text: &str,
    selection: api::SkillSelection,
) -> Result<RunSkill, String> {
    if selection.name.trim().is_empty()
        || selection.name.trim() != selection.name
        || selection.visible_text.is_empty()
        || selection
            .path
            .as_ref()
            .is_some_and(std::string::String::is_empty)
    {
        return Err("invalid skill selection identity".into());
    }
    let text_range = selection
        .text_range
        .map(|range| -> Result<_, String> {
            let start = usize::try_from(range.start)
                .map_err(|_| "skill selection range is outside the input")?;
            let end = usize::try_from(range.end)
                .map_err(|_| "skill selection range is outside the input")?;
            if start >= end || text.get(start..end) != Some(selection.visible_text.as_str()) {
                return Err("skill selection range does not match visible text".into());
            }
            Ok(start..end)
        })
        .transpose()?;
    Ok(RunSkill::new(
        selection.visible_text,
        selection.name,
        selection.path.map(PathBuf::from),
        text_range,
    ))
}

/// One adapter for explicitly owned and non-owning live session access.
pub(crate) enum SessionAccess {
    Owned(Arc<SessionAttachment>),
    Ambient(std::sync::Weak<super::SessionController>),
}

impl SessionAccess {
    /// Only a retired or retiring session fails here, so every failure is `Closed`.
    fn controller(&self) -> Result<Arc<super::SessionController>, SessionError> {
        let controller = match self {
            Self::Owned(attachment) => attachment.controller.clone(),
            Self::Ambient(controller) => controller.upgrade().ok_or(SessionError::Closed)?,
        };
        controller
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()
            .map_err(|_| SessionError::Closed)?;
        Ok(controller)
    }

    fn owner(&self) -> Result<Arc<SessionAttachment>, SessionError> {
        match self {
            Self::Owned(owner) => Ok(owner.clone()),
            Self::Ambient(_) => {
                let controller = self.controller()?;
                controller
                    .runtime
                    .sessions
                    .get(&controller.session_id)
                    .filter(|owner| Arc::ptr_eq(&owner.controller, &controller))
                    .ok_or(SessionError::Closed)
            }
        }
    }
}

#[async_trait]
impl PluginSession for SessionAccess {
    fn commands(&self) -> Result<Vec<mimir_plugin::human_commands::Descriptor>, SessionError> {
        use crate::commands::{CommandArgument, CommandAvailability};
        use mimir_plugin::human_commands::{Argument, Availability, Descriptor};
        Ok(self
            .controller()?
            .command_snapshot()
            .map_err(|_| SessionError::Closed)?
            .descriptors()
            .map(|d| Descriptor {
                name: d.name.clone(),
                description: d.description.clone(),
                aliases: d.aliases.clone(),
                argument: match &d.argument {
                    CommandArgument::None => Argument::None,
                    CommandArgument::Optional { hint, .. } => Argument::Optional(hint.clone()),
                },
                availability: match d.availability {
                    CommandAvailability::Any => Availability::Any,
                    CommandAvailability::IdleOnly => Availability::IdleOnly,
                },
                order: d.order,
            })
            .collect())
    }

    async fn command(
        &self,
        name: String,
        tail: String,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<api::CommandResult, SessionError> {
        Ok(self
            .controller()?
            .invoke_command(&name, &tail, &cancel)
            .await
            .map_err(SessionError::Failed)?)
    }

    async fn tools(
        self: Arc<Self>,
        call: mimir_plugin::ToolCallContext,
    ) -> Result<mimir_plugin::ToolInvocation, String> {
        let controller = self.controller().map_err(|error| error.message())?;
        controller
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        let mode = controller
            .config
            .lock()
            .expect("session config mutex poisoned")
            .selected
            .mode;
        let selected = controller
            .tool_runtime
            .selected_mode()
            .filter(|selected| selected.session_mode() == mode)
            .unwrap_or_else(|| {
                mimir_agent::turn_mode::SelectedMode::new(
                    match mode {
                        SessionMode::Build => mimir_agent::turn_mode::TurnMode::Build(
                            mimir_agent::turn_mode::BuildSubmode::Code,
                        ),
                        SessionMode::Plan => mimir_agent::turn_mode::TurnMode::Plan,
                    },
                    mimir_agent::turn_mode::ModeSelectionOrigin::Requested,
                )
            });
        let command_invocation = call.command_invocation.or_else(|| {
            call.parent
                .as_ref()
                .and_then(|parent| parent.extensions.get::<mimir_agent::SessionEventEmitter>())
                .and_then(|events| events.command_invocation())
        });
        let mut context = controller
            .tool_runtime
            .context(call.cancellation, controller.tool_extensions.fork());
        context.session_mode = mode;
        context.invocation_deadline = call.deadline.map(mimir_tools::InvocationDeadline::new);
        if let Some(parent) = call.parent {
            mimir_agent::ToolInvocationBroker::inherit_lineage(&parent, &context);
        }
        if let Some(goal) = controller
            .presentation
            .lock()
            .expect("session presentation mutex poisoned")
            .goal
            .clone()
        {
            context.extensions.insert(goal);
        }
        context
            .extensions
            .insert(crate::mcp::McpToolAccess::all(false));
        context
            .extensions
            .insert(mimir_tools::view_image::ImageInputSupport::new(
                controller
                    .supports_images
                    .load(std::sync::atomic::Ordering::Acquire),
            ));
        let broker = mimir_agent::ToolInvocationBroker::for_session(
            controller.tool_catalog.view(),
            controller.tool_interception.clone(),
            controller.tool_runtime.clone(),
            selected,
        );
        context.extensions.insert(broker);
        mimir_agent::SessionEventEmitter::activity(
            controller.observation_broker.clone(),
            controller.session_id.clone(),
            call.plugin_id,
        )
        .with_command_invocation(command_invocation)
        .attach(&context);
        crate::agent::guest_tools::invocation(context, Some(self))
    }

    async fn attach_mcp(
        self: Arc<Self>,
        servers: Vec<api::McpServer>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<Option<Arc<dyn api::PluginMcpAttachment>>, SessionError> {
        let owner = self.owner()?;
        let controller = self.controller()?;
        let servers = crate::mcp::SessionMcpServer::validate(servers.into_iter().map(|server| {
            use crate::mcp::SessionMcpTransport as Transport;
            let transport = match server.transport {
                api::McpTransport::Stdio(value) => Transport::Stdio {
                    command: value.command.into(),
                    args: value.args,
                    env: value.env,
                },
                api::McpTransport::Http(value) => Transport::Http {
                    url: value.url,
                    headers: value.headers,
                },
                api::McpTransport::Sse(value) => Transport::Sse {
                    url: value.url,
                    headers: value.headers,
                },
            };
            (server.name, transport)
        }))
        .map_err(|_| SessionError::Invalid("invalid session MCP declarations".into()))?;
        let _cancel_on_drop = cancel.clone().drop_guard();
        // Keep the admission transaction owned through rollback, even when a
        // guest callback is cancelled. Cancellation stops connection attempts;
        // the task then drains staged connections before releasing the session.
        tokio::spawn(async move {
            let grant = mcp::McpGrant::new(owner);
            match controller
                .mcp
                .attach_servers(&grant.owner, servers, &cancel)
                .await
            {
                Ok(true) => {
                    controller.refresh_capabilities();
                    Ok(Some(grant as Arc<dyn api::PluginMcpAttachment>))
                }
                result => {
                    grant.close().await?;
                    result.map(|_| None).map_err(SessionError::Failed)
                }
            }
        })
        .await
        .map_err(|_| SessionError::Failed("MCP attachment task failed".into()))?
    }

    async fn decide_plan(
        &self,
        plan_id: String,
        decision: api::PlanDecision,
    ) -> Result<Option<String>, SessionError> {
        self.controller()?
            .decide_plan(&plan_id, decision)
            .await
            .map_err(SessionError::Failed)
    }

    async fn change_goal(&self, change: api::GoalChange) -> Result<Option<String>, SessionError> {
        use super::goals::GoalCommandError;
        use crate::commands::GoalCommand;
        let duration = |seconds: Option<u64>| {
            seconds
                .map(|seconds| {
                    mimir_types::GoalDuration::from_seconds(seconds).ok_or_else(|| {
                        SessionError::Invalid("goal duration must be at least 30 minutes".into())
                    })
                })
                .transpose()
        };
        let (command, input) = match change {
            api::GoalChange::Start(api::GoalStart {
                objective,
                duration_seconds,
            }) => {
                let objective = objective.trim().to_string();
                if objective.is_empty() {
                    return Err(SessionError::Invalid(
                        "goal objective must not be empty".into(),
                    ));
                }
                (
                    GoalCommand::Start {
                        objective: objective.clone(),
                        duration: duration(duration_seconds)?,
                    },
                    Some(mimir_agent::RunInput::new(objective)),
                )
            }
            api::GoalChange::Edit(objective) => (GoalCommand::Edit { objective }, None),
            api::GoalChange::Pause => (GoalCommand::Pause, None),
            api::GoalChange::Resume(seconds) => (
                GoalCommand::Resume {
                    duration: duration(seconds)?,
                },
                None,
            ),
            api::GoalChange::Clear => (GoalCommand::Clear, None),
        };
        let controller = self.controller()?;
        if matches!(
            command,
            GoalCommand::Start { .. } | GoalCommand::Resume { .. }
        ) && !controller.has_agent().await
        {
            return Err(SessionError::Invalid(
                "connect a model before running a goal".into(),
            ));
        }
        controller
            .execute_goal(command, input)
            .await
            .map(|result| result.request_id)
            .map_err(|error| match error {
                GoalCommandError::Busy(message) => SessionError::Busy(message),
                GoalCommandError::Closed => SessionError::Closed,
                GoalCommandError::Invalid(message) => SessionError::Invalid(message.into()),
                GoalCommandError::Failed(message) => SessionError::Failed(message),
            })
    }
    async fn release(self: Arc<Self>) -> Result<(), String> {
        if let Some(Self::Owned(owner)) = Arc::into_inner(self) {
            SessionAttachment::release_plugin(owner).await?;
        }
        Ok(())
    }

    async fn read_messages(
        &self,
        selection: api::MessageSelection,
    ) -> Result<api::MessagePage, SessionError> {
        let controller = self.controller()?;
        messages::read(&controller, selection).await
    }

    async fn context_snapshot(
        &self,
        selection: api::ContextSelection,
    ) -> Result<api::ContextSnapshot, SessionError> {
        let controller = self.controller()?;
        context::snapshot(&controller, selection).await
    }

    async fn snapshot(&self) -> Result<api::Snapshot, SessionError> {
        let controller = self.controller()?;
        let projection = controller
            .projection()
            .await
            .map_err(SessionError::Failed)?;
        let plan = snapshot_plan(
            &controller.cwd,
            &controller.session_id,
            projection.latest_plan_lifecycle.as_ref(),
        )
        .map_err(SessionError::Failed)?;
        let api::SessionStatus {
            info,
            configuration,
            active_request,
            requests,
            goal,
            user_request,
        } = session_status(&controller, &projection);
        Ok(api::Snapshot {
            info,
            configuration,
            active_request,
            requests,
            goal,
            messages: projection
                .display_items
                .iter()
                .filter_map(|entry| match &entry.item {
                    mimir_memory::SessionDisplayItem::Message(message) => Some(
                        crate::agent::guest_interception_codec::message_to_wit(message),
                    ),
                    _ => None,
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(SessionError::Failed)?,

            skills: skill_descriptions(&controller.presentation().prompt_context),
            plan,
            user_request,
        })
    }

    async fn status(&self) -> Result<api::SessionStatus, SessionError> {
        let controller = self.controller()?;
        let projection = controller
            .projection()
            .await
            .map_err(SessionError::Failed)?;
        Ok(session_status(&controller, &projection))
    }

    fn subscribe(
        &self,
        detail: api::EventDetail,
    ) -> Result<mpsc::Receiver<api::Event>, SessionError> {
        let controller = self.controller()?;
        let mut updates = controller.api_updates.subscribe();
        let (sender, receiver) = mpsc::channel(64);
        tokio::spawn(async move {
            loop {
                let event = tokio::select! {
                    () = sender.closed() => return,
                    event = updates.recv() => match event {
                        Ok(event) => event,
                        Err(broadcast::error::RecvError::Lagged(_)) => api::Event::Resync,
                        Err(broadcast::error::RecvError::Closed) => return,
                    },
                };
                // Filter before queueing so skipped events never reach guest memory.
                if detail == api::EventDetail::Lifecycle && !lifecycle_event(&event) {
                    continue;
                }
                if sender.send(event).await.is_err() {
                    return;
                }
            }
        });
        Ok(receiver)
    }

    async fn prompt(
        &self,
        input: api::Input,
        delivery: api::Delivery,
    ) -> Result<String, SessionError> {
        let controller = self.controller()?;
        let (_, supports_images) = controller
            .input_context()
            .map_err(|_| SessionError::Closed)?;
        if !supports_images && !input.images.is_empty() {
            return Err(SessionError::Invalid(
                "selected model does not accept image input".into(),
            ));
        }
        let input = super::plugin_input(input).map_err(SessionError::Invalid)?;
        controller
            .submit(
                input,
                match delivery {
                    api::Delivery::Start => super::InputDelivery::Start,
                    api::Delivery::FollowUp => super::InputDelivery::FollowUp,
                },
            )
            .await
            .map(|receipt| receipt.id)
    }

    fn notify(
        &self,
        plugin: &str,
        plugin_name: &str,
        notice: api::Notice,
    ) -> Result<(), SessionError> {
        // After `controller()`, only the notice itself (its fields or its
        // plugin's undelivered-key limit) can be rejected.
        self.controller()?
            .notify(
                plugin,
                crate::runtime::notices::PluginNotice {
                    name: plugin_name.to_string(),
                    key: notice.key,
                    title: notice.title,
                    body: notice.body,
                    wake: notice.wake,
                },
            )
            .map_err(SessionError::Invalid)
    }

    fn steer(&self, text: String) -> Result<(), SessionError> {
        let controller = self.controller()?;
        if text.trim().is_empty() {
            return Err(SessionError::Invalid("steering text is empty".into()));
        }
        controller
            .stream_control
            .lock()
            .expect("session stream control mutex poisoned")
            .as_ref()
            .is_some_and(|control| control.steer(mimir_agent::RunInput::new(text)))
            .then_some(())
            .ok_or_else(|| SessionError::Busy("session has no run accepting steering".into()))
    }

    async fn configure(
        &self,
        change: api::ConfigurationChange,
    ) -> Result<api::Configuration, SessionError> {
        let selected = self
            .controller()?
            .configure(configuration_change(change).map_err(SessionError::Invalid)?)
            .await
            .map_err(configuration_error)?;
        Ok(configuration(&selected))
    }

    fn answer(&self, request_id: &str, answers: Vec<api::Answer>) -> Result<(), SessionError> {
        let controller = self.controller()?;
        let response = mimir_tools::ask_user::AskUserResponse {
            answers: answers
                .into_iter()
                .map(|answer| mimir_tools::ask_user::AskUserAnswer {
                    question_id: answer.question_id,
                    selected_options: answer.selected_options,
                    freeform_text: answer.freeform_text,
                    none_of_above: answer.none_of_above,
                })
                .collect(),
        };
        controller
            .answer_user_request(request_id, response)
            .then_some(())
            .ok_or_else(|| SessionError::NotFound("question request is no longer pending".into()))
    }

    async fn cancel_request(&self, id: &str) -> Result<bool, SessionError> {
        self.controller()?
            .cancel_request(id)
            .await
            .map_err(|_| SessionError::Closed)
    }

    fn cancel_all(&self) {
        if let Ok(controller) = self.controller() {
            controller.cancel();
        }
    }
}

/// Status shared by snapshots; it never converts conversation messages.
fn session_status(
    controller: &super::SessionController,
    projection: &mimir_memory::SessionProjectionSnapshot,
) -> api::SessionStatus {
    let lifecycle = controller
        .lifecycle
        .lock()
        .expect("session lifecycle mutex poisoned");
    let user_request = controller
        .user_requests
        .lock()
        .expect("session question state mutex poisoned")
        .as_ref()
        .and_then(mimir_tools::ToolRuntimeState::pending_user_request);
    let queued = controller.follow_ups.ids();
    api::SessionStatus {
        info: api::SessionInfo {
            id: controller.session_id.clone(),
            cwd: controller.cwd.display().to_string(),
            title: None,
            live: !lifecycle.retiring,
        },
        configuration: configuration(&controller.configuration()),
        active_request: lifecycle.active_request.clone(),
        requests: projection
            .prompt_commands
            .iter()
            .map(|command| {
                use mimir_memory::PromptCommandStatus as Status;
                let status =
                    if lifecycle.active_request.as_deref() == Some(command.command_id.as_str()) {
                        api::RequestStatus::Running
                    } else {
                        match command.status {
                            Status::Completed => api::RequestStatus::Completed,
                            Status::Cancelled => api::RequestStatus::Cancelled,
                            Status::Errored => api::RequestStatus::Failed,
                            Status::Queued if queued.contains(&command.command_id) => {
                                api::RequestStatus::Queued
                            }
                            Status::Queued | Status::Started => api::RequestStatus::Interrupted,
                        }
                    };
                api::RequestInfo {
                    id: command.command_id.clone(),
                    status,
                }
            })
            .collect(),
        goal: projection.goal.as_ref().map(goal_info),
        user_request: user_request
            .as_ref()
            .map(crate::runtime::host::observation::guest_user_request),
    }
}

const fn goal_cause(cause: mimir_types::GoalCause) -> api::GoalCause {
    use mimir_types::GoalCause as Cause;
    match cause {
        Cause::Started => api::GoalCause::Started,
        Cause::Edited => api::GoalCause::Edited,
        Cause::Resumed => api::GoalCause::Resumed,
        Cause::NaturalContinuation => api::GoalCause::NaturalContinuation,
        Cause::ReviewGap => api::GoalCause::ReviewGap,
        Cause::ReviewAccepted => api::GoalCause::ReviewAccepted,
        Cause::UserPaused => api::GoalCause::UserPaused,
        Cause::UserInput => api::GoalCause::UserInput,
        Cause::Manual => api::GoalCause::Manual,
        Cause::TimeLimit => api::GoalCause::TimeLimit,
        Cause::NoProgress => api::GoalCause::NoProgress,
        Cause::RuntimeFailure => api::GoalCause::RuntimeFailure,
        Cause::Restart => api::GoalCause::Restart,
        Cause::Blocked => api::GoalCause::Blocked,
        Cause::ReviewUnavailable => api::GoalCause::ReviewUnavailable,
        Cause::Cleared => api::GoalCause::Cleared,
    }
}

fn goal_info(record: &mimir_types::GoalRecord) -> api::GoalInfo {
    use mimir_types::GoalPhase as Phase;
    api::GoalInfo {
        id: record.id.as_str().to_string(),
        objective: record.objective.clone(),
        phase: match record.phase {
            Phase::Active => api::GoalPhase::Active,
            Phase::Paused => api::GoalPhase::Paused,
            Phase::Blocked => api::GoalPhase::Blocked,
            Phase::Complete => api::GoalPhase::Complete,
            Phase::Cleared => api::GoalPhase::Cleared,
        },
        cause: goal_cause(record.cause),
        reason: record.reason.clone(),
        review_gap: record.review_gap.clone(),
        work_turns: record.work_rounds_started,
        started_at: record.started_at.clone(),
        completion: record
            .completion
            .as_ref()
            .map(crate::runtime::host::observation::guest_goal_completion),
    }
}

/// Lifecycle subscribers observe request and tool progress, not streamed content.
fn lifecycle_event(event: &api::Event) -> bool {
    use mimir_plugin::session_observation::Event as Observed;
    match event {
        api::Event::Completed(_) | api::Event::Configured(_) | api::Event::Resync => true,
        api::Event::Display(_) => false,
        api::Event::Observation(observation) => matches!(
            observation.event,
            Observed::InputAccepted(_)
                | Observed::TurnStarted(_)
                | Observed::TurnCompleted(_)
                | Observed::ToolStarted(_)
                | Observed::ToolCompletionStatus(_)
                | Observed::UserRequestReady(_)
                | Observed::ToolApprovalRequested(_)
                | Observed::ToolApprovalSettled(_)
                | Observed::Status(_)
                | Observed::ModelRequestStarted(_)
                | Observed::TokenWarning(_)
                | Observed::ModelRetryScheduled(_)
                | Observed::RunError(_)
        ),
    }
}

pub(super) fn snapshot_plan(
    cwd: &std::path::Path,
    session_id: &str,
    lifecycle: Option<&mimir_memory::SessionPlanLifecycle>,
) -> Result<Option<api::PlanArtifact>, String> {
    use mimir_memory::PlanLifecycleStatus as Status;
    let Some(lifecycle) = lifecycle else {
        return Ok(None);
    };
    let store = crate::plan::PlanStore::for_cwd(cwd);
    let artifact = store.artifact_snapshot(session_id, &lifecycle.artifact);
    let Some(document) =
        crate::plan::PlanStore::load_artifact(&artifact).map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    let status = match lifecycle.status {
        Status::ReviewPending => api::PlanStatus::ReviewPending,
        Status::SavedStopped => api::PlanStatus::SavedStopped,
        Status::Accepted => api::PlanStatus::Accepted,
        Status::Implementing => api::PlanStatus::Implementing,
        Status::Completed => api::PlanStatus::Completed,
        Status::Abandoned => api::PlanStatus::Abandoned,
    };
    let (sections, stages) =
        crate::runtime::host::observation::guest_plan_parts(&document.proposal);
    Ok(Some(api::PlanArtifact {
        id: lifecycle.artifact.plan_id.clone(),
        name: document.display_name(),
        path: document.path.display().to_string(),
        markdown: crate::plan::strip_frontmatter(&document.markdown)
            .trim()
            .to_string(),
        sections,
        stages,
        status,
    }))
}

#[async_trait]
impl SessionControl for RuntimeHost {
    fn current(&self, id: &str) -> Result<Arc<dyn PluginSession>, SessionError> {
        Ok(Arc::new(SessionAccess::Ambient(self.sessions.current(id)?)))
    }

    fn catalog(&self) -> Vec<api::ProviderChoice> {
        let (mut config, _) = SessionConfig::for_cwd_with_launch_options(
            self.config_store(),
            std::env::current_dir().unwrap_or_default(),
            None,
            crate::trust::ProjectTrustInteraction::Headless,
        );
        config.model_catalog.0 = self.model_catalog().clone();
        // Session-control clients need the same usable choices as the native
        // picker, not the registry's complete login/configuration inventory.
        let (credentials, _) = self.config_store().load_auth();
        let selectable = crate::llm::connection::selectable_model_rows(&config, &credentials)
            .into_iter()
            .filter(|row| !row.model_id.trim().is_empty())
            .map(|row| (row.provider_id, row.model_id))
            .collect::<std::collections::HashSet<_>>();
        config::provider_choices(&config)
            .into_iter()
            .filter_map(|mut provider| {
                provider
                    .models
                    .retain(|model| selectable.contains(&(provider.id.clone(), model.id.clone())));
                (!provider.models.is_empty()).then_some(provider)
            })
            .map(|provider| api::ProviderChoice {
                id: provider.id,
                name: provider.name,
                models: provider
                    .models
                    .into_iter()
                    .map(|model| api::ModelChoice {
                        id: model.id,
                        name: model.name,
                        reasoning: if model.reasoning.is_empty() {
                            api::ReasoningControl::Unsupported
                        } else {
                            api::ReasoningControl::Levels(
                                model
                                    .reasoning
                                    .iter()
                                    .map(|reasoning| reasoning.as_str().to_string())
                                    .collect(),
                            )
                        },
                    })
                    .collect(),
            })
            .collect()
    }

    async fn list(
        &self,
        cwd: Option<String>,
        cursor: Option<String>,
    ) -> Result<api::SessionPage, SessionError> {
        let cwd = match cwd {
            Some(cwd) => {
                // Match session creation while retaining listings for removed workspaces.
                Some(
                    tokio::fs::canonicalize(&cwd)
                        .await
                        .unwrap_or_else(|_| cwd.into()),
                )
            }
            None => None,
        };
        let listing = JsonlSessionStore::discover_sessions(
            mimir_memory::sessions_root(),
            mimir_memory::SessionListRequest {
                cwd,
                cursor,
                ..Default::default()
            },
        )
        .await
        .map_err(|error| SessionError::Failed(error.to_string()))?;
        for diagnostic in listing.diagnostics {
            tracing::warn!(path = %diagnostic.path.display(), message = %diagnostic.message, "session discovery");
        }
        Ok(api::SessionPage {
            sessions: listing
                .sessions
                .into_iter()
                .map(|info| api::SessionInfo {
                    live: self.sessions.get(&info.id).is_some(),
                    id: info.id,
                    cwd: info
                        .cwd
                        .map_or_else(String::new, |cwd| cwd.display().to_string()),
                    title: (!info.title.is_empty()).then_some(info.title),
                })
                .collect(),
            next_cursor: listing.next_cursor,
        })
    }

    async fn create(
        &self,
        cwd: String,
        change: api::ConfigurationChange,
    ) -> Result<Arc<dyn PluginSession>, SessionError> {
        let change = configuration_change(change).map_err(SessionError::Invalid)?;
        self.plugin_session(None, cwd.into(), change).await
    }

    async fn open(&self, id: String) -> Result<Arc<dyn PluginSession>, SessionError> {
        if let Some(attachment) = self.sessions.get(&id) {
            return Ok(Arc::new(SessionAccess::Owned(attachment)));
        }
        let info = JsonlSessionStore::discover_session(mimir_memory::sessions_root(), &id, None)
            .await
            .map_err(|error| SessionError::Failed(error.to_string()))?
            .ok_or_else(|| SessionError::NotFound("saved session does not exist".into()))?;
        let cwd = info
            .cwd
            .ok_or_else(|| SessionError::Failed("saved session has no working directory".into()))?;
        self.plugin_session(Some(id), cwd, SessionConfigChange::default())
            .await
    }
}

impl RuntimeHost {
    fn plugin_session(
        &self,
        id: Option<String>,
        cwd: PathBuf,
        change: SessionConfigChange,
    ) -> futures::future::BoxFuture<'_, Result<Arc<dyn PluginSession>, SessionError>> {
        Box::pin(async move {
            let cwd = session_directory(cwd).await?;
            let (mut config, warnings) = SessionConfig::for_cwd_with_launch_options(
                self.config_store(),
                &cwd,
                None,
                crate::trust::ProjectTrustInteraction::Headless,
            );

            config.model_catalog.0 = self.model_catalog().clone();
            for warning in warnings {
                tracing::warn!(%warning, "plugin session configuration");
            }
            let restore = id.is_some();
            if let Some(id) = id {
                config.id = id;
            }
            if let Some(provider) = &change.provider {
                config.default_provider = Some(provider.clone());
                config.default_model.clone_from(&change.model);
            } else if let Some(model) = &change.model {
                config.default_model = Some(model.clone());
            }
            if let Some(reasoning) = change.reasoning {
                config.thinking_effort = reasoning;
            }
            let (credentials, _) = self.config_store().load_auth();
            let (connection, warnings) =
                crate::llm::connection::saved_default_connection_with_discovery(
                    self.config_store(),
                    &mut config,
                    &credentials,
                    &tokio_util::sync::CancellationToken::new(),
                )
                .await
                .map_err(|error| SessionError::Failed(error.to_string()))?;
            for warning in warnings {
                tracing::warn!(%warning, "plugin session connection");
            }
            if change.provider.as_ref().is_some_and(|id| {
                connection
                    .as_ref()
                    .is_none_or(|connection| id != connection.provider_id())
            }) || change.model.as_ref().is_some_and(|id| {
                connection
                    .as_ref()
                    .is_none_or(|connection| id != connection.model())
            }) {
                return Err(SessionError::Invalid(
                    "requested provider/model is unavailable".into(),
                ));
            }
            let mut selected = SessionConfiguration {
                settings: config.clone(),
                selected: config::EffectiveConfig {
                    provider: connection
                        .as_ref()
                        .map(|connection| connection.provider_id().into()),
                    model: connection
                        .as_ref()
                        .map(|connection| connection.model().into()),
                    reasoning: config.thinking_effort,
                    mode: change.mode.unwrap_or(SessionMode::Build),
                },
                providers: config::provider_choices(&config),
            };
            if let Some(connection) = &connection {
                selected
                    .select_model(connection.provider_id(), Some(connection.model()))
                    .map_err(SessionError::Invalid)?;
            }
            selected.apply(&change).map_err(SessionError::Invalid)?;
            config.thinking_effort = selected.selected.reasoning;
            let (attachment, warnings) = self
                .open_controller(
                    SessionHostOpen {
                        session_config: config,
                        mode: selected.selected.mode,
                        frontend: SessionFrontend::Headless,
                        interactive: true,
                        connection,
                        resolve_default: false,
                        mcp_servers: Vec::new(),
                        require_trace: false,
                        tool_extensions: mimir_tools::Extensions::default(),
                    },
                    restore,
                )
                .await
                .map_err(configuration_error)?;
            for warning in warnings {
                tracing::warn!(%warning, "plugin session initialization");
            }
            Ok(Arc::new(SessionAccess::Owned(attachment)) as Arc<dyn PluginSession>)
        })
    }
}

/// The canonical folder a plugin asked a session to run in.
async fn session_directory(cwd: PathBuf) -> Result<PathBuf, SessionError> {
    let cwd = tokio::fs::canonicalize(cwd)
        .await
        .map_err(|error| SessionError::Invalid(format!("invalid session directory: {error}")))?;
    if !cwd.is_dir() {
        return Err(SessionError::Invalid(
            "session directory is not a folder".into(),
        ));
    }
    Ok(cwd)
}

/// A closed session already failed `controller()`, so an invalid state is a
/// run or an opening that blocks the request.
fn configuration_error(error: crate::runtime::config::ConfigurationError) -> SessionError {
    use crate::runtime::config::ConfigurationError as Error;
    match error {
        Error::InvalidSelection(message) => SessionError::Invalid(message),
        Error::InvalidState(message) => SessionError::Busy(message),
        Error::Setup(report) => SessionError::Failed(report.to_string()),
    }
}

pub(super) fn configuration(selected: &SessionConfiguration) -> api::Configuration {
    let controllable = !selected.current_reasoning().is_empty();
    let selected = selected.effective();
    api::Configuration {
        provider: selected.provider,
        model: selected.model,
        reasoning: controllable.then(|| selected.reasoning.as_str().into()),
        mode: match selected.mode {
            SessionMode::Build => api::Mode::Build,
            SessionMode::Plan => api::Mode::Plan,
        },
    }
}

fn configuration_change(change: api::ConfigurationChange) -> Result<SessionConfigChange, String> {
    Ok(SessionConfigChange {
        settings: None,
        provider: change.provider,
        model: change.model,
        reasoning: change
            .reasoning
            .as_deref()
            .map(|reasoning| {
                ThinkingEffort::parse(reasoning)
                    .ok_or_else(|| "unknown reasoning level".to_string())
            })
            .transpose()?,
        mode: change.mode.map(|mode| match mode {
            api::Mode::Build => SessionMode::Build,
            api::Mode::Plan => SessionMode::Plan,
        }),
    })
}
