//! Login and authentication flows.
//!
//! Supports:
//!   - `abstract login`           — Auto-detect or interactive chooser
//!   - `abstract login claude`    — Prompt for Anthropic API key
//!   - `abstract login openai`    — Prompt for OpenAI API key
//!   - `abstract login key`       — Prompt for any API key (auto-detect provider)
//!   - `abstract login status`    — Show current auth status
//!   - `abstract logout`          — Remove saved credentials

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::PathBuf;

// ─── Credential storage ────────────────────────────────────────────────────

fn credentials_path() -> PathBuf {
    crate::config::global_config_dir().join("credentials.json")
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, Default)]
pub struct Credentials {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anthropic_api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openai_api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_provider: Option<String>,
    /// API keys for any registered provider, keyed by provider id
    /// (`"google"`, `"groq"`, `"deepseek"`, …). Populated by
    /// `abstract login <provider>`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider_keys: BTreeMap<String, String>,
}

impl Credentials {
    pub fn load() -> Self {
        let path = credentials_path();
        if path.exists() {
            std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        } else {
            Self::default()
        }
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let path = credentials_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let content = serde_json::to_string_pretty(self)?;
        std::fs::write(&path, content)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    }

    pub fn clear(&self) -> anyhow::Result<()> {
        let path = credentials_path();
        if path.exists() {
            std::fs::remove_file(&path)?;
        }
        Ok(())
    }

    /// Resolve the best Anthropic key (for display/non-auth purposes).
    pub fn resolve_anthropic_key(&self) -> Option<String> {
        for var in &["ANTHROPIC_API_KEY", "ANTHROPIC_KEY"] {
            if let Ok(key) = std::env::var(var) {
                if !key.is_empty() {
                    return Some(key);
                }
            }
        }
        self.anthropic_api_key.clone()
    }

    pub fn resolve_openai_key(&self) -> Option<String> {
        if let Ok(key) = std::env::var("OPENAI_API_KEY") {
            if !key.is_empty() {
                return Some(key);
            }
        }
        self.openai_api_key.clone()
    }

    pub fn has_any_auth(&self) -> bool {
        self.resolve_anthropic_key().is_some() || self.resolve_openai_key().is_some()
    }
}

// ─── Login flows ───────────────────────────────────────────────────────────

pub async fn run_login(provider: Option<&str>) -> anyhow::Result<()> {
    match provider {
        Some("claude") | Some("anthropic") => login_api_key_for("anthropic"),
        Some("key") => login_api_key(),
        Some("status") => show_status(),
        Some(other) => {
            // Any registered provider from the registry (google, groq, deepseek, …).
            if let Some(entry) = cersei_provider::registry::lookup(other) {
                if !entry.requires_key() {
                    eprintln!(
                        "\x1b[36m{}\x1b[0m is a local provider — no API key required.",
                        entry.name
                    );
                    eprintln!(
                        "\x1b[90mPoint at it with: abstract --model {}/<model>\x1b[0m",
                        entry.id
                    );
                    return Ok(());
                }
                return login_api_key_for(entry.id);
            }
            let known: Vec<&str> = cersei_provider::registry::all()
                .iter()
                .map(|e| e.id)
                .collect();
            anyhow::bail!(
                "Unknown provider: '{other}'\n\nKnown providers: {}\n\nUsage:\n  abstract login              Interactive chooser\n  abstract login claude       Enter Anthropic API key\n  abstract login <provider>   Enter API key for any registered provider\n  abstract login key          Enter any API key (auto-detects provider)\n  abstract login status       Show auth status",
                known.join(", ")
            );
        }
        None => login_interactive().await,
    }
}

/// Export saved provider keys into environment variables so the cersei-provider
/// registry's `api_key_from_env()` lookups find them during this process run.
///
/// Only sets a var if it is currently unset or empty — an explicit env var
/// always wins over a saved credential.
pub fn export_saved_keys_to_env() {
    let creds = Credentials::load();

    // Legacy fields first
    if let Some(key) = &creds.anthropic_api_key {
        set_if_empty("ANTHROPIC_API_KEY", key);
    }
    if let Some(key) = &creds.openai_api_key {
        set_if_empty("OPENAI_API_KEY", key);
    }

    // Generic map: use the provider's first env_key as the target var.
    for (provider_id, key) in &creds.provider_keys {
        if let Some(entry) = cersei_provider::registry::lookup(provider_id) {
            if let Some(env_var) = entry.env_keys.first() {
                set_if_empty(env_var, key);
            }
        }
    }
}

fn set_if_empty(var: &str, value: &str) {
    let existing = std::env::var(var).ok().filter(|v| !v.is_empty());
    if existing.is_none() {
        std::env::set_var(var, value);
    }
}

pub fn run_logout() -> anyhow::Result<()> {
    let creds = Credentials::load();
    creds.clear()?;
    eprintln!("\x1b[32mLogged out. Credentials removed.\x1b[0m");
    Ok(())
}

fn show_status() -> anyhow::Result<()> {
    eprintln!("\x1b[36;1mAuthentication Status\x1b[0m\n");

    // Show all providers from the registry
    for entry in cersei_provider::registry::all() {
        let status = if !entry.requires_key() {
            if entry.is_reachable() {
                "\x1b[32mavailable (local)\x1b[0m".to_string()
            } else {
                "\x1b[90mnot running\x1b[0m".to_string()
            }
        } else if let Some(key) = entry.api_key_from_env() {
            let env_name = entry
                .env_keys
                .iter()
                .find(|v| std::env::var(v).ok().filter(|k| !k.is_empty()).is_some())
                .unwrap_or(&"?");
            format!("\x1b[32mENV\x1b[0m ({}={})", env_name, mask_key(&key))
        } else {
            "\x1b[90mnot configured\x1b[0m".to_string()
        };

        eprintln!("  {:<14} {}", format!("{}:", entry.id), status);
    }

    eprintln!("\n  Credentials: {}", credentials_path().display());
    Ok(())
}

async fn login_interactive() -> anyhow::Result<()> {
    let creds = Credentials::load();
    if creds.has_any_auth() {
        show_status()?;
        eprintln!(
            "\n\x1b[90mAlready authenticated. Use 'abstract login <provider>' to re-auth.\x1b[0m"
        );
        return Ok(());
    }

    eprintln!("\x1b[36;1mAbstract — Login\x1b[0m\n");
    eprintln!("  1. \x1b[36mAnthropic API key\x1b[0m — enter sk-ant-... key");
    eprintln!("  2. \x1b[36mOpenAI API key\x1b[0m — enter sk-... key");
    eprintln!();
    eprint!("  Choice [1/2]: ");
    io::stderr().flush()?;

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;

    match input.trim() {
        "1" | "" => login_api_key_for("anthropic"),
        "2" => login_api_key_for("openai"),
        _ => {
            eprintln!("\x1b[33mInvalid choice.\x1b[0m");
            Ok(())
        }
    }
}

fn login_api_key() -> anyhow::Result<()> {
    eprint!("  Enter API key: ");
    io::stderr().flush()?;
    let key = read_line_trimmed()?;
    if key.is_empty() {
        anyhow::bail!("No key entered.");
    }

    let mut creds = Credentials::load();
    if key.starts_with("sk-ant-") {
        creds.anthropic_api_key = Some(key);
        creds.default_provider = Some("anthropic".into());
        creds.save()?;
        eprintln!("\n\x1b[32mAnthropic API key saved.\x1b[0m");
    } else if key.starts_with("sk-") {
        creds.openai_api_key = Some(key);
        creds.default_provider = Some("openai".into());
        creds.save()?;
        eprintln!("\n\x1b[32mOpenAI API key saved.\x1b[0m");
    } else {
        creds.anthropic_api_key = Some(key);
        creds.default_provider = Some("anthropic".into());
        creds.save()?;
        eprintln!("\n\x1b[32mAPI key saved (defaulting to Anthropic).\x1b[0m");
    }
    Ok(())
}

fn login_api_key_for(provider: &str) -> anyhow::Result<()> {
    let entry = cersei_provider::registry::lookup(provider)
        .ok_or_else(|| anyhow::anyhow!("Unknown provider: {provider}"))?;

    let hint = match provider {
        "anthropic" => "sk-ant-...".to_string(),
        "openai" => "sk-...".to_string(),
        _ => entry
            .env_keys
            .first()
            .map(|k| format!("read from ${k}"))
            .unwrap_or_else(|| "API key".into()),
    };
    eprint!("  Enter {} API key ({hint}): ", entry.name);
    io::stderr().flush()?;
    let key = read_line_trimmed()?;
    if key.is_empty() {
        anyhow::bail!("No key entered.");
    }

    let mut creds = Credentials::load();
    match provider {
        "anthropic" => {
            creds.anthropic_api_key = Some(key.clone());
        }
        "openai" => {
            creds.openai_api_key = Some(key.clone());
        }
        _ => {}
    }
    // Store in the generic map too so every provider goes through one code path
    // for env-var injection at startup.
    creds.provider_keys.insert(provider.to_string(), key);
    creds.default_provider = Some(provider.to_string());
    creds.save()?;
    eprintln!("\n\x1b[32m{} API key saved.\x1b[0m", entry.name);
    Ok(())
}

fn read_line_trimmed() -> anyhow::Result<String> {
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(line.trim().to_string())
}

fn mask_key(key: &str) -> String {
    if key.len() <= 8 {
        "****".into()
    } else {
        format!("{}...{}", &key[..4], &key[key.len() - 4..])
    }
}
