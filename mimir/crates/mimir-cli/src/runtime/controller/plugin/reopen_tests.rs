use super::*;
use crate::runtime::studio_local::StudioLocal;

#[tokio::test]
async fn live_reopen_does_not_refresh_the_studio_catalog() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = SessionConfig::with_id(temp.path(), "live-reopen");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    config.project_trusted = true;
    let mut runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let (owner, _) = runtime
        .open_controller(
            SessionHostOpen {
                session_config: config,
                mode: mimir_agent::SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            false,
        )
        .await
        .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    runtime.studio_local = Ok(Some(
        StudioLocal::new(
            &format!("http://{}", listener.local_addr().unwrap()),
            "isolated-catalog-key".into(),
            uuid::Uuid::new_v4().to_string(),
        )
        .unwrap(),
    ));
    for _ in 0..5 {
        tokio::select! {
            result = runtime.open("live-reopen".into(), Some(true)) => {
                let session = result.unwrap();
                assert_eq!(session.state().await.unwrap().info.id, "live-reopen");
                session.release().await.unwrap();
            }
            request = listener.accept() => {
                request.unwrap();
                panic!("live reopen must not call the model catalog");
            }
        }
    }
    assert!(matches!(
        runtime.open("live-reopen".into(), Some(false)).await,
        Err(SessionError::Invalid(_))
    ));
    owner.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}
