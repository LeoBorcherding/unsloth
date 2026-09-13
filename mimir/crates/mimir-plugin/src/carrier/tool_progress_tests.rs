use std::sync::{Arc, Mutex};

use super::*;

fn tool_context(
    id: &str,
    updates: Arc<Mutex<Vec<(String, mimir_tools::ToolUpdate)>>>,
) -> mimir_tools::ToolContext {
    let extensions = mimir_tools::Extensions::default();
    let id = id.to_string();
    let emitted_id = id.clone();
    extensions.insert(mimir_tools::ToolUpdateEmitter::new(move |update| {
        updates.lock().unwrap().push((emitted_id.clone(), update));
    }));
    mimir_tools::ToolContext {
        working_dir: std::path::PathBuf::from("."),
        session_id: "session".into(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        tool_call_id: Some(id.clone()),
        invocation_id: Some(format!("invocation-{id}")),
        invocation_deadline: None,
        session_mode: mimir_types::SessionMode::Build,
        tool_runtime: mimir_tools::ToolRuntimeState::default(),
        extensions,
    }
}

fn report(
    store: &mut GuestStore,
    context: &CallContext,
    update: wit::Update,
) -> Result<(), String> {
    <GuestStore as wit::Host>::report(store, Resource::new_borrow(context.rep()), update)
}

fn operation(store: &GuestStore, kind: &str, sequence: u64) -> crate::foundation::OperationContext {
    super::super::contract_tests::operation(store).call(
        kind,
        sequence,
        None,
        tokio_util::sync::CancellationToken::new(),
        None,
    )
}

#[tokio::test]
async fn reports_are_call_bound_distinct_and_expire_with_the_call() {
    let (mut store, runtime) = super::super::contract_tests::store().await;
    let updates = Arc::new(Mutex::new(Vec::new()));
    let first = store.begin_call(
        operation(&store, "contributed-tool", 1),
        Some(tool_context("first", Arc::clone(&updates))),
        None,
        None,
        None,
        None,
    );
    let second = store.begin_call(
        operation(&store, "tool-execution", 2),
        Some(tool_context("second", Arc::clone(&updates))),
        None,
        None,
        None,
        None,
    );

    report(&mut store, &first, wit::Update::Progress("one".into())).unwrap();
    report(&mut store, &second, wit::Update::Stdout(b"two".to_vec())).unwrap();
    store.finish_call(first.rep());
    let late = report(&mut store, &first, wit::Update::Progress("late".into())).unwrap_err();
    assert_eq!(late, "call context has expired");
    report(&mut store, &second, wit::Update::Stderr(b"three".to_vec())).unwrap();

    assert_eq!(
        *updates.lock().unwrap(),
        vec![
            (
                "first".into(),
                mimir_tools::ToolUpdate::Progress("one".into())
            ),
            (
                "second".into(),
                mimir_tools::ToolUpdate::Output {
                    stream: mimir_tools::ShellOutputStream::Stdout,
                    bytes: b"two".to_vec(),
                },
            ),
            (
                "second".into(),
                mimir_tools::ToolUpdate::Output {
                    stream: mimir_tools::ShellOutputStream::Stderr,
                    bytes: b"three".to_vec(),
                },
            ),
        ]
    );
    runtime.shutdown().await;
}

#[tokio::test]
async fn cancelled_and_oversized_reports_are_rejected_without_emission() {
    let (mut store, runtime) = super::super::contract_tests::store().await;
    let updates = Arc::new(Mutex::new(Vec::new()));
    let context = store.begin_call(
        operation(&store, "contributed-tool", 1),
        Some(tool_context("bounded", Arc::clone(&updates))),
        None,
        None,
        None,
        None,
    );
    assert!(
        report(
            &mut store,
            &context,
            wit::Update::Stdout(vec![0; 64 * 1024 + 1]),
        )
        .unwrap_err()
        .contains("64 KiB")
    );
    store
        .call_context(&context)
        .unwrap()
        .tool_context
        .as_ref()
        .unwrap()
        .cancel_token
        .cancel();
    assert!(
        report(
            &mut store,
            &context,
            wit::Update::Progress("cancelled".into())
        )
        .unwrap_err()
        .contains("cancelled")
    );
    assert!(updates.lock().unwrap().is_empty());
    runtime.shutdown().await;
}

#[tokio::test]
async fn non_execution_and_expired_contexts_cannot_report() {
    let (mut store, runtime) = super::super::contract_tests::store().await;
    let updates = Arc::new(Mutex::new(Vec::new()));
    for (sequence, point) in [
        (1, "activation"),
        (2, "human-command"),
        (3, "tool-pre-execution"),
        (4, "tool-post-execution"),
    ] {
        let operation = if point == "activation" {
            super::super::contract_tests::operation(&store)
        } else {
            operation(&store, point, sequence)
        };
        let context = store.begin_call(
            operation,
            Some(tool_context(point, Arc::clone(&updates))),
            None,
            None,
            None,
            None,
        );
        let error =
            report(&mut store, &context, wit::Update::Progress("denied".into())).unwrap_err();
        assert!(
            error.contains("only available during tool execution callbacks"),
            "{point} unexpectedly reported: {error}"
        );
        store.finish_call(context.rep());
    }

    let mut expired = tool_context("expired", Arc::clone(&updates));
    expired.invocation_deadline = Some(mimir_tools::InvocationDeadline::new(
        tokio::time::Instant::now() - std::time::Duration::from_millis(1),
    ));
    let context = store.begin_call(
        operation(&store, "contributed-tool", 5),
        Some(expired),
        None,
        None,
        None,
        None,
    );
    assert!(
        report(
            &mut store,
            &context,
            wit::Update::Progress("expired".into())
        )
        .unwrap_err()
        .contains("cancelled")
    );
    assert!(updates.lock().unwrap().is_empty());
    runtime.shutdown().await;
}
