use std::sync::{Arc, Mutex};

use mimir_agent::{
    AgentInterception, GuestInterceptionIdentity, InterceptionOwner, InterceptionPlacement,
    InterceptionRegistration, ModelRequestOutcome, ModelStreamError, TurnInput, TurnInputOutcome,
};
use mimir_provider::{CompletionRequest, CompletionStream};
use mimir_types::StreamEvent;
use tokio::sync::{Notify, mpsc};
use tokio_util::sync::CancellationToken;

fn identity(callback_id: &str) -> GuestInterceptionIdentity {
    GuestInterceptionIdentity::new("com.example.ordering", callback_id)
}

fn owner(activation: &str) -> InterceptionOwner {
    InterceptionOwner::guest("com.example.ordering", activation)
}

fn waterfall_listener(
    interception: &AgentInterception,
    callback_id: &str,
    activation: &str,
    placement: InterceptionPlacement,
    label: &'static str,
) -> InterceptionRegistration {
    interception
        .guest(identity(callback_id))
        .intercept_turn_input(owner(activation), placement, move |input| async move {
            let text = format!("{}:{label}", input.visible_text());
            Ok(TurnInputOutcome::Continue(input.with_visible_text(text)))
        })
        .unwrap()
}

fn completion_stream() -> CompletionStream {
    let (sender, receiver) = mpsc::channel(1);
    sender.try_send(StreamEvent::MessageStop).unwrap();
    drop(sender);
    CompletionStream::new(receiver)
}

fn around_listener(
    interception: &AgentInterception,
    callback_id: &str,
    activation: &str,
    placement: InterceptionPlacement,
    label: &'static str,
    order: &Arc<Mutex<Vec<String>>>,
) -> InterceptionRegistration {
    let callback_order = Arc::clone(order);
    interception
        .guest(identity(callback_id))
        .intercept_model_response_stream(owner(activation), placement, move |invocation| {
            let order = Arc::clone(&callback_order);
            async move {
                order.lock().unwrap().push(format!("{label}-before"));
                let stream = invocation.into_next().run().await?;
                order.lock().unwrap().push(format!("{label}-after"));
                Ok::<_, ModelStreamError>(stream)
            }
        })
        .unwrap()
}

#[tokio::test]
async fn stable_guest_slots_preserve_normal_and_prepend_waterfall_order() {
    let interception = AgentInterception::default();
    let normal_a = waterfall_listener(
        &interception,
        "normal-a",
        "activation-1",
        InterceptionPlacement::Normal,
        "normal-a-1",
    );
    let normal_b = waterfall_listener(
        &interception,
        "normal-b",
        "activation-1",
        InterceptionPlacement::Normal,
        "normal-b",
    );
    let prepend_a = waterfall_listener(
        &interception,
        "prepend-a",
        "activation-1",
        InterceptionPlacement::Prepend,
        "prepend-a",
    );
    let prepend_b = waterfall_listener(
        &interception,
        "prepend-b",
        "activation-1",
        InterceptionPlacement::Prepend,
        "prepend-b-1",
    );

    normal_a.retire().await;
    prepend_b.retire().await;
    let normal_a = waterfall_listener(
        &interception,
        "normal-a",
        "activation-2",
        InterceptionPlacement::Normal,
        "normal-a-2",
    );
    let prepend_b = waterfall_listener(
        &interception,
        "prepend-b",
        "activation-2",
        InterceptionPlacement::Prepend,
        "prepend-b-2",
    );

    let effective = interception
        .turn_input(TurnInput::new("start"))
        .await
        .unwrap();
    assert_eq!(
        effective.visible_text(),
        "start:prepend-b-2:prepend-a:normal-a-2:normal-b"
    );
    drop((normal_a, normal_b, prepend_a, prepend_b));
}

#[tokio::test]
async fn changing_placement_repositions_the_stable_guest_slot() {
    let interception = AgentInterception::default();
    let normal_a = waterfall_listener(
        &interception,
        "normal-a",
        "activation-1",
        InterceptionPlacement::Normal,
        "normal-a",
    );
    let normal_b = waterfall_listener(
        &interception,
        "normal-b",
        "activation-1",
        InterceptionPlacement::Normal,
        "normal-b-1",
    );

    normal_b.retire().await;
    let normal_b = waterfall_listener(
        &interception,
        "normal-b",
        "activation-2",
        InterceptionPlacement::Prepend,
        "normal-b-2",
    );
    let effective = interception
        .turn_input(TurnInput::new("start"))
        .await
        .unwrap();

    assert_eq!(effective.visible_text(), "start:normal-b-2:normal-a");
    drop((normal_a, normal_b));
}

#[tokio::test]
async fn stable_guest_slots_preserve_around_order_after_reactivation() {
    let interception = AgentInterception::default();
    let order = Arc::new(Mutex::new(Vec::new()));
    let normal_a = around_listener(
        &interception,
        "normal-a",
        "activation-1",
        InterceptionPlacement::Normal,
        "normal-a-1",
        &order,
    );
    let normal_b = around_listener(
        &interception,
        "normal-b",
        "activation-1",
        InterceptionPlacement::Normal,
        "normal-b",
        &order,
    );
    let prepend = around_listener(
        &interception,
        "prepend",
        "activation-1",
        InterceptionPlacement::Prepend,
        "prepend-1",
        &order,
    );

    normal_a.retire().await;
    prepend.retire().await;
    let normal_a = around_listener(
        &interception,
        "normal-a",
        "activation-2",
        InterceptionPlacement::Normal,
        "normal-a-2",
        &order,
    );
    let prepend = around_listener(
        &interception,
        "prepend",
        "activation-2",
        InterceptionPlacement::Prepend,
        "prepend-2",
        &order,
    );

    let mut stream = interception
        .model_response_stream(completion_stream(), CancellationToken::new())
        .await
        .unwrap();
    while stream.recv().await.is_some() {}
    assert_eq!(
        *order.lock().unwrap(),
        [
            "prepend-2-before",
            "normal-a-2-before",
            "normal-b-before",
            "normal-b-after",
            "normal-a-2-after",
            "prepend-2-after",
        ]
    );
    drop((normal_a, normal_b, prepend));
}

#[tokio::test]
async fn duplicate_live_stable_guest_identity_is_rejected_per_point() {
    let interception = AgentInterception::default();
    let registration = waterfall_listener(
        &interception,
        "duplicate",
        "activation-1",
        InterceptionPlacement::Normal,
        "first",
    );

    let duplicate = interception
        .guest(identity("duplicate"))
        .intercept_turn_input(
            owner("activation-2"),
            InterceptionPlacement::Normal,
            |input| async move { Ok(TurnInputOutcome::Continue(input)) },
        );
    let Err(duplicate) = duplicate else {
        panic!("the same stable key cannot be live twice at one point");
    };
    assert!(duplicate.contains("com.example.ordering:duplicate"));

    let other_point = interception
        .guest(identity("duplicate"))
        .intercept_model_request(
            owner("activation-2"),
            InterceptionPlacement::Normal,
            |request: CompletionRequest| async move { Ok(ModelRequestOutcome::Continue(request)) },
        )
        .expect("the point is part of the stable identity");
    drop((registration, other_point));
}

#[tokio::test]
async fn retirement_keeps_admitted_generation_separate_from_reactivation() {
    let interception = AgentInterception::default();
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let callback_entered = Arc::clone(&entered);
    let callback_release = Arc::clone(&release);
    let old = interception
        .guest(identity("generation"))
        .intercept_turn_input(
            owner("activation-1"),
            InterceptionPlacement::Normal,
            move |_| {
                let entered = Arc::clone(&callback_entered);
                let release = Arc::clone(&callback_release);
                async move {
                    entered.notify_one();
                    release.notified().await;
                    Err("old generation".to_string())
                }
            },
        )
        .unwrap();

    let old_dispatch = {
        let interception = interception.clone();
        tokio::spawn(async move { interception.turn_input(TurnInput::new("old")).await })
    };
    entered.notified().await;
    let retirement = tokio::spawn(old.retire());
    tokio::task::yield_now().await;

    let new = interception
        .guest(identity("generation"))
        .intercept_turn_input(
            owner("activation-2"),
            InterceptionPlacement::Normal,
            |_| async { Err("new generation".to_string()) },
        )
        .expect("reactivation can fill the vacant slot while an admitted call drains");
    let new_failure = interception
        .turn_input(TurnInput::new("new"))
        .await
        .unwrap_err();

    release.notify_waiters();
    let old_failure = old_dispatch.await.unwrap().unwrap_err();
    retirement.await.unwrap();
    assert_eq!(
        old_failure.owner.as_str(),
        "guest:com.example.ordering:activation-1"
    );
    assert_eq!(
        new_failure.owner.as_str(),
        "guest:com.example.ordering:activation-2"
    );
    assert_ne!(old_failure.generation, new_failure.generation);
    drop(new);
}
