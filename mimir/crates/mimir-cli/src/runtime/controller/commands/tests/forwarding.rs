use super::super::UpdateForwarder;
use crate::runtime::controller::SessionUpdate;
use tokio::sync::{broadcast, mpsc};

#[tokio::test]
async fn live_and_retained_updates_use_the_same_ownership_policy() {
    assert_policy(
        |request| request.is_none_or(|request| request == "owned"),
        &["owned-live", "ambient-live", "owned-tail", "ambient-tail"],
    )
    .await;
    assert_policy(
        |request| request == Some("owned"),
        &["owned-live", "owned-tail"],
    )
    .await;
}

async fn assert_policy(accepts: impl Fn(Option<&str>) -> bool, expected: &[&str]) {
    let source = crate::runtime::controller::delivery::SessionDelivery::default();
    let mut updates = source.subscribe();
    let (output, mut received) = mpsc::unbounded_channel();
    let mut forwarding = UpdateForwarder {
        updates: &mut updates,
        output: &output,
        accepts,
    };
    for phase in ["live", "tail"] {
        for (owner, label) in [
            (Some("owned"), "owned"),
            (Some("successor"), "successor"),
            (None, "ambient"),
        ] {
            source.send((
                owner.map(str::to_owned),
                SessionUpdate::Display(format!("{label}-{phase}")),
            ));
        }
        if phase == "live" {
            for _ in 0..3 {
                forwarding.forward_next().await.unwrap();
            }
        } else {
            forwarding.drain_retained();
        }
    }
    assert!(forwarding.updates.is_empty());
    assert_eq!(displays(&mut received), expected);
}

#[tokio::test]
async fn lag_is_nonterminal_but_channel_closure_is_reported() {
    let source = crate::runtime::controller::delivery::SessionDelivery::default();
    let mut updates = source.subscribe();
    let (output, mut received) = mpsc::unbounded_channel();
    let mut forwarding = UpdateForwarder {
        updates: &mut updates,
        output: &output,
        accepts: |_: Option<&str>| true,
    };
    let count = crate::runtime::controller::delivery::CAPACITY + 4;
    for index in 0..count {
        source.send((None, SessionUpdate::Display(index.to_string())));
    }
    forwarding.forward_next().await.unwrap(); // Lagged, not Closed.
    assert!(received.try_recv().is_err());
    forwarding.forward_next().await.unwrap();
    forwarding.drain_retained();
    assert_eq!(
        displays(&mut received),
        (4..count)
            .map(|index| index.to_string())
            .collect::<Vec<_>>()
    );

    source.send((None, SessionUpdate::Display("future".into())));
    assert!(
        received.try_recv().is_err(),
        "tail drain cannot await future work"
    );
    drop(source);
    forwarding.drain_retained();
    assert_eq!(displays(&mut received), ["future"]);
    assert_eq!(
        forwarding.forward_next().await,
        Err(broadcast::error::RecvError::Closed)
    );
}

#[tokio::test]
async fn dropped_output_does_not_take_ownership_of_accepted_work() {
    let source = crate::runtime::controller::delivery::SessionDelivery::default();
    let mut updates = source.subscribe();
    let (output, received) = mpsc::unbounded_channel();
    drop(received);
    let mut forwarding = UpdateForwarder {
        updates: &mut updates,
        output: &output,
        accepts: |_: Option<&str>| true,
    };
    source.send((None, SessionUpdate::Display("live".into())));
    forwarding.forward_next().await.unwrap();
    source.send((None, SessionUpdate::Display("tail".into())));
    forwarding.drain_retained();
    assert!(forwarding.updates.is_empty());
    drop(source);
    assert_eq!(
        forwarding.forward_next().await,
        Err(broadcast::error::RecvError::Closed)
    );
}

fn displays(receiver: &mut mpsc::UnboundedReceiver<SessionUpdate>) -> Vec<String> {
    std::iter::from_fn(|| receiver.try_recv().ok())
        .map(|update| match update {
            SessionUpdate::Display(text) => text,
            other => panic!("unexpected forwarded update: {other:?}"),
        })
        .collect()
}
