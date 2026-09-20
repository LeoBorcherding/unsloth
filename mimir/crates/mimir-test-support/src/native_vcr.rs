//! Shared native-provider setup for live-captured, offline-replayed runtime tests.

use std::{
    collections::HashMap,
    future::Future,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use mimir_provider::{
    Provider, ProviderCacheHintPolicy, ProviderCapabilities,
    registry::{
        ApiFormat, AuthRequirement, AuthStore, CredentialKind, ModelSpec, ProviderCredential,
        ProviderRegistry, ProviderSpec, ThinkingLevelMap,
    },
};

use crate::{NormalizationRule, RecordingServer, ReplayServer, TransportOptions};

/// Pinned provider metadata, independent of local settings or live model discovery.
#[derive(Clone, Copy)]
pub struct ScenarioModel {
    pub provider: &'static str,
    pub model: &'static str,
    pub fixture_dir: &'static str,
    pub upstream: &'static str,
    pub context_window: u64,
}

pub const LUNA: ScenarioModel = ScenarioModel {
    provider: "chatgpt",
    model: "gpt-5.6-luna",
    fixture_dir: "luna-medium",
    upstream: "https://chatgpt.com/backend-api",
    context_window: 372_000,
};
pub const GLM: ScenarioModel = ScenarioModel {
    provider: "ollama-cloud",
    model: "glm-5.3-flash",
    fixture_dir: "ollama-cloud-glm-5.3-flash-medium",
    upstream: "https://ollama.com/v1",
    context_window: 372_000,
};
pub const DEEPSEEK: ScenarioModel = ScenarioModel {
    provider: "ollama-cloud",
    model: "deepseek-v4.1-flash",
    fixture_dir: "ollama-cloud-deepseek-v4.1-flash-medium",
    upstream: "https://ollama.com/v1",
    context_window: 1_048_576,
};

fn ollama_spec(endpoint: &str, scenario: ScenarioModel) -> ProviderSpec {
    let mut model = ModelSpec::new(scenario.model);
    model.context_window = Some(scenario.context_window);
    model.max_output_tokens = Some(131_072);
    model.capabilities = ProviderCapabilities {
        streaming: true,
        tool_use: true,
        vision: true,
        thinking: true,
        system_prompt: true,
        caching: false,
    };
    model.thinking_level_map = Some(ThinkingLevelMap::from_effort_values([
        "low", "medium", "high", "max",
    ]));
    ProviderSpec {
        id: scenario.provider.to_string(),
        name: "Ollama Cloud".to_string(),
        base_url: endpoint.to_string(),
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        env_keys: vec!["OLLAMA_API_KEY".to_string()],
        headers: Vec::new(),
        cache_hints: ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: scenario.model.to_string(),
        models: vec![model],
    }
}

/// Builds the real native adapter, using explicit capture credentials or dummy replay auth.
///
/// # Panics
/// Panics on missing/invalid capture credentials or invalid pinned model metadata.
#[must_use]
pub fn provider(endpoint: &str, record: bool, scenario: ScenarioModel) -> Arc<dyn Provider> {
    let credentials: HashMap<String, ProviderCredential> = if record {
        let path = std::env::var_os("MIMIR_RECORD_AUTH_FILE")
            .expect("record mode requires an explicit read-only auth.json path");
        serde_json::from_slice(&std::fs::read(path).expect("read capture credentials"))
            .expect("parse capture credentials")
    } else {
        let credential = if scenario.provider == "chatgpt" {
            ProviderCredential::oauth(
                "replay-access-token",
                "replay-refresh-token",
                u64::MAX,
                Some("replay-account".to_string()),
            )
        } else {
            ProviderCredential::api_key("replay-api-key")
        };
        HashMap::from([(scenario.provider.to_string(), credential)])
    };
    let spec = if scenario.provider == "chatgpt" {
        let mut spec = ProviderRegistry::builtin()
            .provider(scenario.provider)
            .expect("built-in ChatGPT provider")
            .clone();
        spec.base_url = endpoint.to_string();
        spec
    } else {
        ollama_spec(endpoint, scenario)
    };
    let registry = ProviderRegistry::with_configured([spec]);
    let resolved = registry
        .resolve_model(
            scenario.provider,
            scenario.model,
            &AuthStore::with_credentials(&credentials),
        )
        .expect("resolve pinned native provider");
    assert_eq!(resolved.context_window(), Some(scenario.context_window));
    Arc::from(ProviderRegistry::build_provider(&resolved))
}

/// Only the agent's elapsed wall-clock line varies in ordinary multi-request fixtures.
#[must_use]
pub fn options(elapsed_clock: bool) -> TransportOptions {
    let mut options = TransportOptions::default();
    if elapsed_clock {
        // Retained section values add a JSON escape layer. Preserve every escape
        // and normalize only the numeric elapsed seconds, not the section text.
        options.normalization_rules.push(NormalizationRule::replace(
            "agent-elapsed",
            r"(\\+n- Time: )\d+(s elapsed; unbounded run\\+n)",
            "${1}<elapsed>${2}",
        ));
    }
    options
}

/// Runs one bounded workload through the recorder or strict offline replayer.
/// Return results from `exercise` and assert their semantics after this function
/// returns, so failing live workloads still leave a finalized diagnostic candidate.
///
/// # Panics
/// Panics on invalid mode, missing fixture, reused candidate path, timeout, or any
/// transport mismatch, extra request, or unconsumed interaction.
pub async fn run<T, F, Fut>(
    model: ScenarioModel,
    name: &str,
    fixture_root: &Path,
    options: TransportOptions,
    exercise: F,
) -> T
where
    F: FnOnce(String, bool) -> Fut,
    Fut: Future<Output = T>,
{
    let mode = std::env::var("MIMIR_RECORD_MODE").unwrap_or_else(|_| "replay".to_string());
    match mode.as_str() {
        "record" => {
            let candidate = PathBuf::from(
                std::env::var_os("MIMIR_RECORD_CANDIDATE")
                    .expect("record mode requires an explicit candidate destination"),
            );
            assert!(
                !candidate.exists(),
                "preserve existing candidates; choose a new path"
            );
            let recorder = RecordingServer::start(model.upstream, &candidate, options)
                .await
                .expect("start recorder");
            let result = tokio::time::timeout(
                Duration::from_secs(300),
                exercise(recorder.endpoint(), true),
            )
            .await;
            // Give the proxy the final SSE body after the native adapter sees its terminal event.
            tokio::time::sleep(Duration::from_millis(100)).await;
            recorder.finish().await.expect("finalize recording");
            result.expect("bounded live run")
        }
        "replay" => {
            let cassette = std::env::var_os("MIMIR_REPLAY_CASSETTE").map_or_else(
                || {
                    fixture_root
                        .join(model.fixture_dir)
                        .join(format!("{name}.json"))
                },
                PathBuf::from,
            );
            assert!(
                cassette.is_file(),
                "missing required VCR fixture: {}",
                cassette.display()
            );
            let replay = ReplayServer::start(&cassette, options)
                .await
                .expect("start offline replay");
            let result =
                tokio::time::timeout(Duration::from_secs(30), exercise(replay.endpoint(), false))
                    .await;
            replay.finish().await.expect("strict replay verification");
            result.expect("bounded offline replay")
        }
        _ => panic!("MIMIR_RECORD_MODE must be record or replay"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn elapsed_clock_preserves_nested_json_and_semantic_evidence() {
        let options = super::options(true);
        let rule = options.normalization_rules.last().unwrap();
        let regex = regex::Regex::new(&rule.pattern).unwrap();
        for elapsed in [0_u64, 2, u64::MAX] {
            let source = format!(
                "<execution_state>\n- Time: {elapsed}s elapsed; unbounded run\n- Progress: 1 model call(s); 1 tool call(s)\n</execution_state>"
            );
            let expected = source.replace(&format!("{elapsed}s elapsed"), "<elapsed>s elapsed");
            let mut source = serde_json::to_string(&source).unwrap();
            let mut expected = serde_json::to_string(&expected).unwrap();
            for _ in 0..3 {
                assert_eq!(
                    regex.replace_all(&source, rule.replacement.as_deref().unwrap()),
                    expected
                );
                source = serde_json::to_string(&source).unwrap();
                expected = serde_json::to_string(&expected).unwrap();
            }
        }
        let evidence = r"tool:fixture_lookup 123ms; result: 456; Time: 9s elapsed; unbounded run";
        assert_eq!(
            regex.replace_all(evidence, rule.replacement.as_deref().unwrap()),
            evidence
        );
    }
}
