//! Test-only protocol-neutral consumer. No host-private APIs or ACP dependency.
use futures::{
    FutureExt as _, StreamExt as _,
    stream::{FuturesUnordered, LocalBoxStream, SelectAll},
};
use mimir_plugin_sdk::{CallContext, Frontend, Plugin, raw::session_control as api};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{cell::RefCell, collections::HashMap, rc::Rc};

struct Fixture(RefCell<HashMap<String, Rc<api::Session>>>);

impl Plugin for Fixture {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        Ok(Self(RefCell::new(HashMap::new())))
    }
}

#[derive(Deserialize)]
struct Request {
    id: u64,
    #[serde(flatten)]
    action: Action,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Action {
    Create {
        handle: String,
        cwd: String,
        configuration: api::ConfigurationChange,
    },
    Open {
        handle: String,
        session: String,
    },
    List {
        cwd: Option<String>,
        cursor: Option<String>,
    },
    Snapshot {
        handle: String,
    },
    Status {
        handle: String,
    },
    Commands {
        handle: String,
    },
    Command {
        handle: String,
        name: String,
        tail: String,
    },
    Subscribe {
        handle: String,
    },
    Configure {
        handle: String,
        configuration: api::ConfigurationChange,
    },
    Prompt {
        handle: String,
        input: api::Input,
        delivery: api::Delivery,
    },
    Cancel {
        handle: String,
        request: String,
    },
    Answer {
        handle: String,
        request: String,
        answers: Vec<api::Answer>,
    },
    DecidePlan {
        handle: String,
        plan: String,
        decision: api::PlanDecision,
    },
    AttachMcp {
        handle: String,
        servers: Vec<api::McpServer>,
    },
    Release {
        handle: String,
    },
    Trap,
    Finish,
}

type Subscription = LocalBoxStream<'static, (u64, api::Event)>;

impl Fixture {
    fn session(&self, handle: &str) -> Result<Rc<api::Session>, String> {
        self.0
            .borrow()
            .get(handle)
            .cloned()
            .ok_or_else(|| "unknown attachment".into())
    }

    async fn attach(
        &self,
        context: &CallContext,
        handle: String,
        session: api::Session,
    ) -> Result<Value, String> {
        let status = session.status(context).await?;
        self.0.borrow_mut().insert(handle, Rc::new(session));
        Ok(json!(status))
    }

    async fn request(
        &self,
        context: &CallContext,
        request: Request,
    ) -> (Value, Option<Subscription>) {
        let mut subscription = None;
        let result: Result<Value, String> = async {
            Ok(match request.action {
                Action::Create {
                    handle,
                    cwd,
                    configuration,
                } => {
                    self.attach(
                        context,
                        handle,
                        api::create(context, cwd, configuration).await?,
                    )
                    .await?
                }
                Action::Open { handle, session } => {
                    self.attach(context, handle, api::open(context, session).await?)
                        .await?
                }
                Action::List { cwd, cursor } => json!(api::list(context, cwd, cursor).await?),
                Action::Snapshot { handle } => {
                    json!(self.session(&handle)?.snapshot(context).await?)
                }
                Action::Status { handle } => json!(self.session(&handle)?.status(context).await?),
                Action::Commands { handle } => json!(self.session(&handle)?.commands()?),
                Action::Command { handle, name, tail } => {
                    json!(self.session(&handle)?.command(context, name, tail).await?)
                }
                Action::Subscribe { handle } => {
                    let reader = self.session(&handle)?.subscribe()?;
                    subscription = Some(
                        futures::stream::unfold(reader, move |mut reader| async move {
                            reader
                                .next()
                                .await
                                .map(|event| ((request.id, event), reader))
                        })
                        .boxed_local(),
                    );
                    json!("subscribed")
                }
                Action::Configure {
                    handle,
                    configuration,
                } => json!(
                    self.session(&handle)?
                        .configure(context, configuration)
                        .await?
                ),
                Action::Prompt {
                    handle,
                    input,
                    delivery,
                } => json!(
                    self.session(&handle)?
                        .prompt(context, input, delivery)
                        .await?
                ),
                Action::Cancel { handle, request } => json!(
                    self.session(&handle)?
                        .cancel_request(context, request)
                        .await?
                ),
                Action::Answer {
                    handle,
                    request,
                    answers,
                } => {
                    self.session(&handle)?.answer(&request, &answers)?;
                    json!(true)
                }
                Action::DecidePlan {
                    handle,
                    plan,
                    decision,
                } => json!(
                    self.session(&handle)?
                        .decide_plan(context, plan, decision)
                        .await?
                ),
                Action::AttachMcp { handle, servers } => {
                    // This probe tests transactional attachment/setup, then explicitly
                    // awaits release; no claim that dropping a session awaits cleanup.
                    let attachment = self.session(&handle)?.attach_mcp(context, servers).await?;
                    attachment.close().await?;
                    json!("closed")
                }
                Action::Release { handle } => {
                    self.0.borrow_mut().remove(&handle);
                    json!("dropped")
                }
                Action::Trap => panic!("intentional frontend trap"),
                Action::Finish => json!("finished"),
            })
        }
        .await;
        let frame = match result {
            Ok(value) => json!({"id":request.id, "result":value}),
            Err(error) => json!({"id":request.id, "error":error}),
        };
        (frame, subscription)
    }
}

impl Frontend for Fixture {
    async fn run(&self, context: &CallContext) -> Result<(), String> {
        let (mut input, input_done) = wasip3::cli::stdin::read_via_stream();
        let (mut output, bytes) = wasip3::wit_stream::new();
        let output_done = wasip3::cli::stdout::write_via_stream(bytes);
        let mut pending = FuturesUnordered::new();
        let mut events = SelectAll::<Subscription>::new();
        let mut buffer = Vec::new();
        let mut eof = false;
        let mut finished = false;
        loop {
            if (eof || finished) && pending.is_empty() {
                break;
            }
            let frame = futures::select! {
                chunk = async {
                    if eof || finished { futures::future::pending().await } else { input.read(Vec::with_capacity(8192)).await }
                }.fuse() => {
                    let (status, chunk) = chunk;
                    eof = matches!(status, mimir_plugin_sdk::wit_bindgen::StreamResult::Dropped);
                    buffer.extend(chunk);
                    while let Some(end) = buffer.iter().position(|byte| *byte == b'\n') {
                        let line = buffer.drain(..=end).collect::<Vec<_>>();
                        let request: Request = serde_json::from_slice(&line).map_err(|error| format!("invalid fixture frame: {error}"))?;
                        finished = matches!(request.action, Action::Finish);
                        pending.push(self.request(context, request));
                        if finished { break; }
                    }
                    if buffer.len() > 1024 * 1024 { return Err("fixture frame too large".into()); }
                    if eof && !buffer.is_empty() { return Err("incomplete fixture frame at EOF".into()); }
                    continue;
                },
                response = pending.select_next_some() => {
                    let (frame, subscription) = response;
                    if let Some(subscription) = subscription { events.push(subscription); }
                    frame
                },
                event = events.select_next_some() => json!({"subscription":event.0, "event":event.1}),
            };
            let mut bytes = serde_json::to_vec(&frame).map_err(|error| error.to_string())?;
            bytes.push(b'\n');
            if !output.write_all(bytes).await.is_empty() {
                return Err("frontend output closed".into());
            }
        }
        drop(events);
        self.0.borrow_mut().clear();
        drop(output);
        output_done
            .await
            .map_err(|error| format!("stdout: {error:?}"))?;
        if eof {
            input_done
                .await
                .map_err(|error| format!("stdin: {error:?}"))?;
        }
        Ok(())
    }
}

mimir_plugin_sdk::export!(Fixture, frontend);
