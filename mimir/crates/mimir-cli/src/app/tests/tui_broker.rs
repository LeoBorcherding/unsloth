use std::time::Duration;

use mimir_plugin::{TuiBrokerService, TuiDiagnostic, TuiOwner};

use super::super::rebind_tui_changes;

#[tokio::test]
async fn redraw_receiver_rebinds_to_replacement_session_broker() {
    let retired = TuiBrokerService::new();
    let current = TuiBrokerService::new();
    let mut changes = retired.subscribe();

    rebind_tui_changes(&current, &mut changes);
    assert!(changes.same_channel(&current.subscribe()));
    assert!(!changes.same_channel(&retired.subscribe()));

    retired.note_diagnostic(TuiDiagnostic {
        owner: TuiOwner::native("retired"),
        stable_id: "retired".to_string(),
        message: "retired".to_string(),
    });
    assert!(
        tokio::time::timeout(Duration::from_millis(10), changes.changed())
            .await
            .is_err(),
        "retired broker must not wake the replacement session"
    );

    current.note_diagnostic(TuiDiagnostic {
        owner: TuiOwner::native("current"),
        stable_id: "current".to_string(),
        message: "current".to_string(),
    });
    tokio::time::timeout(Duration::from_secs(1), changes.changed())
        .await
        .expect("current broker should wake the redraw receiver")
        .expect("current broker remains open");
    assert_eq!(*changes.borrow_and_update(), current.revision());
}
