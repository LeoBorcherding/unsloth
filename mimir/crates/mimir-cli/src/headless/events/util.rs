use serde_json::Value;

pub(super) fn millis_u64(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

pub(super) fn evidence_anchor_count(details: &Value) -> u64 {
    details
        .get("anchor_count")
        .and_then(Value::as_u64)
        .unwrap_or(0)
}
