use std::{cell::RefCell, collections::HashMap, rc::Rc};

use mimir_plugin_sdk::{
    CallContext, Commands, Plugin,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    raw::{human_commands, session_control as api, tool_invocation},
};
use serde::Deserialize;
use serde_json::{Value, json};

struct Probe {
    _command: human_commands::Registration,
    sessions: RefCell<HashMap<String, Rc<api::Session>>>,
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum Action {
    Tools {
        name: Option<String>,
        tool: Option<String>,
        input: Value,
    },
    Catalog,
    List {
        cwd: Option<String>,
        cursor: Option<String>,
    },
    Create {
        name: String,
        cwd: String,
        configuration: api::ConfigurationChange,
    },
    Open {
        name: String,
        id: String,
    },
    Drop {
        name: String,
    },
    Snapshot {
        name: String,
    },
    ReadMessages {
        name: Option<String>,
        selection: api::MessageSelection,
    },
    /// Without a name, the callback's current session.
    Status {
        name: Option<String>,
    },
    /// Without a name, the callback's current session.
    Notify {
        name: Option<String>,
        notice: api::Notice,
    },
    Configure {
        name: String,
        configuration: api::ConfigurationChange,
    },
    Prompt {
        name: String,
        input: api::Input,
        delivery: api::Delivery,
        wait: bool,
    },
    Wait {
        name: String,
        request_id: String,
    },
    Question {
        name: String,
    },
    Steer {
        name: String,
        text: String,
    },
    Answer {
        name: String,
        request_id: String,
        answers: Vec<api::Answer>,
    },
    Cancel {
        name: String,
    },
}

impl Plugin for Probe {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT plugin ABI fixes activation as async while this fixture completes synchronously"
    )]
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let command = human_commands::add(&human_commands::Descriptor {
            name: "session-probe".into(),
            description: "Exercise owned session controls".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::Optional("JSON action".into()),
            // Session control must remain usable while a model request is in flight.
            availability: human_commands::Availability::Any,
            order: 0,
        })?;
        Ok(Self {
            _command: command,
            sessions: RefCell::new(HashMap::new()),
        })
    }
}

impl Probe {
    fn session(&self, name: &str) -> Result<Rc<api::Session>, String> {
        self.sessions
            .borrow()
            .get(name)
            .cloned()
            .ok_or_else(|| format!("unknown attachment: {name}"))
    }

    async fn attach(
        &self,
        context: &CallContext,
        name: String,
        session: api::Session,
    ) -> Result<Value, String> {
        let snapshot = session.snapshot(context).await?;
        self.sessions.borrow_mut().insert(name, Rc::new(session));
        serde_json::to_value(snapshot).map_err(|error| error.to_string())
    }
}

impl Commands for Probe {
    #[expect(
        clippy::too_many_lines,
        reason = "the fixture dispatches the session-control operations exercised by the integration test"
    )]
    async fn command(
        &self,
        context: &CallContext,
        request: CommandRequest,
    ) -> Result<CommandOutcome, String> {
        let action = serde_json::from_str(&request.tail).map_err(|error| error.to_string())?;
        let result = match action {
            Action::Tools { name, tool, input } => {
                let target = name.as_deref().map(|name| self.session(name)).transpose()?;
                let snapshot = tool_invocation::acquire(context, target.as_deref()).await?;
                if let Some(tool) = tool {
                    let result = snapshot
                        .invoke(tool, mimir_plugin_sdk::json::to_wire(&input)?)
                        .await?;
                    json!(result)
                } else {
                    json!(snapshot.list())
                }
            }
            Action::Catalog => json!(api::catalog()),
            Action::List { cwd, cursor } => json!(api::list(context, cwd, cursor).await?),
            Action::Create {
                name,
                cwd,
                configuration,
            } => {
                self.attach(
                    context,
                    name,
                    api::create(context, cwd, configuration).await?,
                )
                .await?
            }
            Action::Open { name, id } => {
                self.attach(context, name, api::open(context, id).await?)
                    .await?
            }
            Action::Drop { name } => {
                self.sessions
                    .borrow_mut()
                    .remove(&name)
                    .ok_or("unknown attachment")?;
                json!({"released": name})
            }
            Action::Snapshot { name } => json!(self.session(&name)?.snapshot(context).await?),
            Action::ReadMessages { name, selection } => {
                let session = match name {
                    Some(name) => self.session(&name)?,
                    None => Rc::new(
                        api::current(context)?.ok_or("this call has no associated session")?,
                    ),
                };
                let page = session.read_messages(context, selection).await?;
                let bytes: u64 = page
                    .messages
                    .iter()
                    .map(|message| {
                        u64::try_from(serde_json::to_vec(message).unwrap().len()).unwrap()
                    })
                    .sum();
                if bytes != page.bytes {
                    return Err(format!(
                        "host page bytes {} differ from SDK JSON {bytes}",
                        page.bytes
                    ));
                }
                json!(page)
            }
            Action::Status { name: Some(name) } => {
                json!(self.session(&name)?.status(context).await?)
            }
            Action::Status { name: None } => {
                let session =
                    api::current(context)?.ok_or("this call has no associated session")?;
                json!(session.status(context).await?)
            }
            Action::Notify {
                name: Some(name),
                notice,
            } => {
                self.session(&name)?.notify(&notice)?;
                json!({"notified": true})
            }
            Action::Notify { name: None, notice } => {
                // Report the typed kind so hosts can assert it crossed the boundary.
                match mimir_plugin_sdk::notify_current(context, &notice) {
                    Ok(notified) => json!({"notified": notified}),
                    Err(api::SessionError::Invalid(message)) => {
                        return Err(format!("invalid: {message}"));
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            Action::Configure {
                name,
                configuration,
            } => json!(
                self.session(&name)?
                    .configure(context, configuration)
                    .await?
            ),
            Action::Prompt {
                name,
                input,
                delivery,
                wait,
            } => {
                let session = self.session(&name)?;
                let mut events = session.subscribe()?;
                let id = session.prompt(context, input, delivery).await?;
                if wait {
                    loop {
                        let event = events
                            .next()
                            .await
                            .ok_or("session events ended before completion")?;
                        if let api::Event::Completed(completion) = event
                            && completion.request_id == id
                        {
                            break json!(completion);
                        }
                    }
                } else {
                    json!({"accepted": id})
                }
            }
            Action::Question { name } => {
                let session = self.session(&name)?;
                let mut events = session.subscribe()?;
                if let Some(request) = session.snapshot(context).await?.user_request {
                    json!(request)
                } else {
                    loop {
                        let event = events
                            .next()
                            .await
                            .ok_or("session ended before asking a question")?;
                        if let api::Event::Observation(observation) = event && let mimir_plugin_sdk::raw::session_observation::Event::UserRequestReady(request) = observation.event {
                            break json!(request.request);
                        }
                    }
                }
            }
            Action::Wait { name, request_id } => {
                let session = self.session(&name)?;
                let mut events = session.subscribe()?;
                let snapshot = session.snapshot(context).await?;
                if snapshot.requests.iter().any(|request| {
                    request.id == request_id
                        && matches!(
                            request.status,
                            api::RequestStatus::Completed
                                | api::RequestStatus::Cancelled
                                | api::RequestStatus::Failed
                                | api::RequestStatus::Interrupted
                        )
                }) {
                    json!(snapshot)
                } else {
                    loop {
                        let event = events
                            .next()
                            .await
                            .ok_or("session events ended before completion")?;
                        if matches!(event, api::Event::Completed(ref completion) if completion.request_id == request_id)
                            || matches!(event, api::Event::Resync)
                        {
                            let snapshot = session.snapshot(context).await?;
                            if snapshot.requests.iter().any(|request| {
                                request.id == request_id
                                    && matches!(
                                        request.status,
                                        api::RequestStatus::Completed
                                            | api::RequestStatus::Cancelled
                                            | api::RequestStatus::Failed
                                            | api::RequestStatus::Interrupted
                                    )
                            }) {
                                break json!(snapshot);
                            }
                        }
                    }
                }
            }
            Action::Steer { name, text } => {
                self.session(&name)?.steer(&text)?;
                json!({"steered": true})
            }
            Action::Answer {
                name,
                request_id,
                answers,
            } => {
                self.session(&name)?.answer(&request_id, &answers)?;
                json!({"answered": true})
            }
            Action::Cancel { name } => {
                self.session(&name)?.cancel_all();
                json!({"cancelled": true})
            }
        };
        Ok(CommandOutcome::Display(result.to_string()))
    }
}

mimir_plugin_sdk::export!(Probe, commands);
