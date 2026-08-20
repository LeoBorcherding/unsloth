//! Provider-safe tool name mapping.

const ENCODED_PREFIX: &str = "tool__";

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ProviderToolNameMapper;

impl ProviderToolNameMapper {
    pub(crate) fn to_provider_name(name: &str) -> String {
        if is_provider_safe_name(name) {
            return name.to_string();
        }
        let mut encoded = String::from(ENCODED_PREFIX);
        for byte in name.as_bytes() {
            encoded.push_str(&format!("{byte:02x}"));
        }
        encoded
    }

    pub(crate) fn to_original_name(name: &str) -> String {
        let Some(hex) = name.strip_prefix(ENCODED_PREFIX) else {
            return name.to_string();
        };
        if hex.is_empty() || hex.len() % 2 != 0 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return name.to_string();
        }
        let mut bytes = Vec::with_capacity(hex.len() / 2);
        for chunk in hex.as_bytes().chunks(2) {
            let Ok(pair) = std::str::from_utf8(chunk) else {
                return name.to_string();
            };
            let Ok(byte) = u8::from_str_radix(pair, 16) else {
                return name.to_string();
            };
            bytes.push(byte);
        }
        String::from_utf8(bytes).unwrap_or_else(|_| name.to_string())
    }
}

fn is_provider_safe_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first == '_' || first.is_ascii_alphabetic()) {
        return false;
    }
    chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

#[cfg(test)]
mod tests {
    use super::ProviderToolNameMapper;
    #[test]
    fn provider_tool_names_encode_and_round_trip_matrix() {
        let cases = [
            (
                "safe_tool_names_pass_through",
                "update_status",
                "update_status",
            ),
            (
                "unsafe_tool_names_round_trip",
                "Search-Files.v2",
                "tool__5365617263682d46696c65732e7632",
            ),
        ];

        for (label, original, expected_provider) in cases {
            let provider = ProviderToolNameMapper::to_provider_name(original);
            assert_eq!(provider, expected_provider, "{label}: provider wire name");
            assert_eq!(
                ProviderToolNameMapper::to_original_name(&provider),
                original,
                "{label}: decoded original name"
            );
        }
    }
}
