use std::sync::{Arc, Mutex};

use mimir_agent::{
    AgentInterception, InterceptionFailure, InterceptionOwner, InterceptionPlacement,
    ModelRequestOutcome, ModelStreamError, ToolExecutionError, ToolPreExecutionOutcome,
    TurnInputOutcome, TurnStoppingOutcome,
};
use mimir_plugin::{
    AgentInterceptionRegistration, AgentInterceptionService, GuestAgentInterceptorCallback,
    GuestInterceptor, GuestModelStreamNext, GuestToolExecutionNext, agent_types as wit,
};

use mimir_provider::CompletionStream;
use mimir_tools::ToolResult;

use mimir_types::{ProviderFailure, StreamEvent};

pub(crate) fn service(interception: AgentInterception) -> AgentInterceptionService {
    AgentInterceptionService::new(
        move |plugin_id, activation, callback, point, placement, guest| {
            let owner = InterceptionOwner::guest(plugin_id, activation);
            let placement = match placement {
                wit::Placement::Normal => InterceptionPlacement::Normal,
                wit::Placement::Prepend => InterceptionPlacement::Prepend,
            };
            let registration = register(&interception, owner, placement, callback, point, guest);
            Ok(AgentInterceptionRegistration::new(move || async move {
                registration.retire().await;
                Ok(())
            }))
        },
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "each interception point has a distinct typed adapter in this exhaustive dispatch"
)]
#[expect(
    clippy::similar_names,
    reason = "these names distinguish established domain concepts whose spelling is naturally similar"
)]
fn register(
    interception: &AgentInterception,
    owner: InterceptionOwner,
    placement: InterceptionPlacement,
    callback: GuestAgentInterceptorCallback,
    point: wit::Point,
    guest: GuestInterceptor,
) -> mimir_agent::InterceptionRegistration {
    match point {
        wit::Point::TurnInput => {
            interception.intercept_turn_input(owner, placement, move |input| {
                let guest = guest.clone();
                let callback = callback;
                async move {
                    let visible_text = input.visible_text().to_string();
                    match guest
                        .intercept_turn_input(callback, wit::TurnInput { visible_text })
                        .await?
                    {
                        wit::TurnInputOutcome::Continue(effective) => {
                            Ok(TurnInputOutcome::Continue(
                                input.with_visible_text(effective.visible_text),
                            ))
                        }
                        wit::TurnInputOutcome::Reject(message) => {
                            Ok(TurnInputOutcome::Reject(message))
                        }
                    }
                }
            })
        }
        wit::Point::ModelRequest => {
            interception.intercept_model_request(owner, placement, move |request| {
                let guest = guest.clone();
                let callback = callback;
                async move {
                    let projected = model_request_to_wit(&request)?;
                    match guest.intercept_model_request(callback, projected).await? {
                        wit::ModelRequestOutcome::Continue(effective) => Ok(
                            ModelRequestOutcome::Continue(apply_model_request(request, effective)?),
                        ),
                        wit::ModelRequestOutcome::Reject(message) => {
                            Ok(ModelRequestOutcome::Reject(message))
                        }
                    }
                }
            })
        }
        wit::Point::ModelResponseStream => {
            interception.intercept_model_response_stream(owner, placement, move |invocation| {
                let guest = guest.clone();
                let callback = callback;
                async move {
                    let owner = invocation.owner().clone();
                    let generation = invocation.generation();
                    let downstream_failure =
                        Arc::new(Mutex::new(None::<(String, InterceptionFailure)>));
                    let poll_cancel = tokio_util::sync::CancellationToken::new();
                    let pull = guest_model_stream_next(
                        invocation,
                        poll_cancel.clone(),
                        Arc::clone(&downstream_failure),
                    );
                    let poll_guard = poll_cancel.clone().drop_guard();
                    let first = guest
                        .intercept_model_response_stream(callback, pull.clone())
                        .await
                        .map_err(|error| guest_model_stream_error(error, &downstream_failure))?;
                    let first = model_stream_poll_events(first)?;
                    let Some(first) = first else {
                        return Ok::<CompletionStream, ModelStreamError>(
                            completion_stream_from_events(Vec::new()),
                        );
                    };

                    let (sender, receiver) = tokio::sync::mpsc::channel(64);
                    tokio::spawn(async move {
                        let _poll_guard = poll_guard;
                        if !send_model_stream_events(&sender, first).await {
                            return;
                        }
                        loop {
                            let call =
                                guest.intercept_model_response_stream(callback, pull.clone());
                            tokio::pin!(call);
                            let poll = tokio::select! {
                                biased;
                                () = sender.closed() => {
                                    poll_cancel.cancel();
                                    return;
                                }
                                poll = &mut call => poll,
                            };
                            let poll = match poll {
                                Ok(poll) => poll,
                                Err(error) => {
                                    let failure =
                                        guest_model_stream_error(error, &downstream_failure);
                                    send_model_stream_error(&sender, &owner, generation, failure)
                                        .await;
                                    return;
                                }
                            };
                            let events = match model_stream_poll_events(poll) {
                                Ok(Some(events)) => events,
                                Ok(None) => return,
                                Err(error) => {
                                    send_model_stream_error(&sender, &owner, generation, error)
                                        .await;
                                    return;
                                }
                            };
                            if !send_model_stream_events(&sender, events).await {
                                return;
                            }
                        }
                    });
                    Ok(CompletionStream::new(receiver))
                }
            })
        }
        wit::Point::ToolPreExecution => {
            interception.intercept_tool_pre_execution(owner, placement, move |input| {
                let guest = guest.clone();
                let callback = callback;
                async move {
                    match guest
                        .intercept_tool_pre_execution(callback, tool_pre_to_wit(&input)?)
                        .await?
                    {
                        wit::ToolPreExecutionOutcome::Continue(effective) => Ok(
                            ToolPreExecutionOutcome::Continue(tool_pre_from_wit(effective, input)?),
                        ),
                        wit::ToolPreExecutionOutcome::Ask(decision) => {
                            let effective = tool_pre_from_wit(decision.value, input)?;
                            Ok(ToolPreExecutionOutcome::Ask(effective, decision.reason))
                        }
                        wit::ToolPreExecutionOutcome::Deny(decision) => {
                            let effective = tool_pre_from_wit(decision.value, input)?;
                            Ok(ToolPreExecutionOutcome::Deny(effective, decision.reason))
                        }
                    }
                }
            })
        }
        wit::Point::ToolExecution => {
            interception.intercept_tool_execution(owner, placement, move |input, next| {
                let guest = guest.clone();
                let callback = callback;
                async move {
                    let template = input.clone();
                    let projected = tool_execution_to_wit(&input)?;
                    let last_result = Arc::new(Mutex::new(None::<ToolResult>));
                    let next_result = Arc::clone(&last_result);
                    let downstream_failure =
                        Arc::new(Mutex::new(None::<(String, InterceptionFailure)>));
                    let next_failure = Arc::clone(&downstream_failure);
                    let handle = tokio::runtime::Handle::current();
                    let next: GuestToolExecutionNext = Arc::new(move |effective| {
                        let effective = tool_execution_from_wit(effective, &template)?;
                        let result = match handle.block_on(next.run(effective)) {
                            Ok(result) => result,
                            Err(ToolExecutionError::Downstream(failure)) => {
                                let marker = downstream_failure_marker(&failure);
                                *next_failure.lock().map_err(|_| {
                                    "guest downstream failure state is unavailable".to_string()
                                })? = Some((marker.clone(), failure));
                                return Err(marker);
                            }
                            Err(ToolExecutionError::Listener(message)) => return Err(message),
                        };
                        *next_result
                            .lock()
                            .map_err(|_| "guest tool result state is unavailable".to_string())? =
                            Some(result.clone());
                        tool_result_to_wit(&result)
                    });
                    let effective = match guest
                        .intercept_tool_execution(callback, projected, next)
                        .await
                    {
                        Ok(effective) => effective,
                        Err(error) => {
                            if let Some((marker, failure)) = downstream_failure
                                .lock()
                                .map_err(|_| {
                                    ToolExecutionError::Listener(
                                        "guest downstream failure state is unavailable".to_string(),
                                    )
                                })?
                                .take()
                                && error.contains(&marker)
                            {
                                return Err(ToolExecutionError::Downstream(failure));
                            }
                            return Err(ToolExecutionError::Listener(error));
                        }
                    };
                    let base = last_result
                        .lock()
                        .map_err(|_| {
                            ToolExecutionError::Listener(
                                "guest tool result state is unavailable".to_string(),
                            )
                        })?
                        .take()
                        .unwrap_or_else(|| {
                            if effective.is_error {
                                ToolResult::error("")
                            } else {
                                ToolResult::success("")
                            }
                        });
                    apply_tool_result(base, effective).map_err(ToolExecutionError::Listener)
                }
            })
        }
        wit::Point::ToolPostExecution => {
            interception.intercept_tool_post_execution(owner, placement, move |input| {
                let guest = guest.clone();
                let callback = callback;
                async move {
                    let effective = guest
                        .intercept_tool_post_execution(callback, tool_post_to_wit(&input)?)
                        .await?;
                    tool_post_from_wit(effective, input)
                }
            })
        }
        wit::Point::TurnStopping => {
            interception.intercept_turn_stopping(owner, placement, move |input| {
                let guest = guest.clone();
                let callback = callback;
                async move {
                    let outcome = guest
                        .intercept_turn_stopping(callback, turn_stopping_to_wit(input)?)
                        .await?;
                    Ok(match outcome {
                        wit::TurnStoppingOutcome::Continue => TurnStoppingOutcome::Continue,
                        wit::TurnStoppingOutcome::Stop => TurnStoppingOutcome::Stop,
                        wit::TurnStoppingOutcome::Steer(value) => TurnStoppingOutcome::Steer(value),
                    })
                }
            })
        }
    }
}

fn completion_stream_from_events(events: Vec<StreamEvent>) -> CompletionStream {
    let (sender, receiver) = tokio::sync::mpsc::channel(events.len().max(1));
    for event in events {
        sender
            .try_send(event)
            .expect("model stream replacement channel has exact capacity");
    }
    drop(sender);
    CompletionStream::new(receiver)
}

fn guest_model_stream_next(
    invocation: mimir_agent::ModelResponseStreamInvocation,
    cancel: tokio_util::sync::CancellationToken,
    downstream_failure: Arc<Mutex<Option<(String, InterceptionFailure)>>>,
) -> GuestModelStreamNext {
    let next = invocation.into_next();
    let source = Arc::new(Mutex::new(None::<CompletionStream>));
    let handle = tokio::runtime::Handle::current();
    Arc::new(move || {
        let mut source = source
            .lock()
            .map_err(|_| "guest model-stream source is unavailable".to_string())?;
        if source.is_none() {
            let opened = handle.block_on(async {
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => Err(ModelStreamError::Listener(
                        "model-stream interception was cancelled".to_string(),
                    )),
                    opened = next.run() => opened,
                }
            });
            match opened {
                Ok(opened) => *source = Some(opened),
                Err(ModelStreamError::Downstream(failure)) => {
                    let marker = downstream_failure_marker(&failure);
                    *downstream_failure.lock().map_err(|_| {
                        "guest model-stream downstream failure state is unavailable".to_string()
                    })? = Some((marker.clone(), failure));
                    return Err(marker);
                }
                Err(ModelStreamError::Listener(message)) => return Err(message),
            }
        }
        let event = handle.block_on(async {
            tokio::select! {
                biased;
                () = cancel.cancelled() => None,
                event = source
                    .as_mut()
                    .expect("guest model-stream source initialized above")
                    .recv() => event,
            }
        });
        match event {
            Some(event) => Ok(wit::ModelStreamPoll::Events(vec![stream_event_to_wit(
                &event,
            )?])),
            None => Ok(wit::ModelStreamPoll::End),
        }
    })
}

fn downstream_failure_marker(failure: &InterceptionFailure) -> String {
    format!(
        "mimir-downstream-failure:{}:{}",
        failure.owner.as_str(),
        failure.generation
    )
}

fn guest_model_stream_error(
    error: String,
    downstream_failure: &Arc<Mutex<Option<(String, InterceptionFailure)>>>,
) -> ModelStreamError {
    let Ok(mut downstream_failure) = downstream_failure.lock() else {
        return ModelStreamError::Listener(
            "guest model-stream downstream failure state is unavailable".to_string(),
        );
    };
    if let Some((marker, failure)) = downstream_failure.take()
        && error.contains(&marker)
    {
        return ModelStreamError::Downstream(failure);
    }
    ModelStreamError::Listener(error)
}

fn model_stream_poll_events(
    poll: wit::ModelStreamPoll,
) -> Result<Option<Vec<StreamEvent>>, ModelStreamError> {
    match poll {
        wit::ModelStreamPoll::Events(events) => events
            .into_iter()
            .map(stream_event_from_wit)
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
            .map_err(ModelStreamError::Listener),
        wit::ModelStreamPoll::End => Ok(None),
    }
}

async fn send_model_stream_events(
    sender: &tokio::sync::mpsc::Sender<StreamEvent>,
    events: Vec<StreamEvent>,
) -> bool {
    for event in events {
        if sender.send(event).await.is_err() {
            return false;
        }
    }
    true
}

async fn send_model_stream_error(
    sender: &tokio::sync::mpsc::Sender<StreamEvent>,
    owner: &InterceptionOwner,
    generation: u64,
    error: ModelStreamError,
) {
    let failure = match error {
        ModelStreamError::Listener(message) => InterceptionFailure {
            point: "model-response-stream",
            owner: owner.clone(),
            generation,
            message,
        },
        ModelStreamError::Downstream(failure) => failure,
    };
    let _ = sender
        .send(StreamEvent::Error {
            failure: ProviderFailure::fatal(failure.to_string(), None),
        })
        .await;
}

use super::guest_interception_codec::{
    apply_model_request, apply_tool_result, model_request_to_wit, stream_event_from_wit,
    stream_event_to_wit, tool_execution_from_wit, tool_execution_to_wit, tool_post_from_wit,
    tool_post_to_wit, tool_pre_from_wit, tool_pre_to_wit, tool_result_to_wit, turn_stopping_to_wit,
};
