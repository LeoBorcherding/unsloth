use serde_json::{Map, Value};

pub(crate) fn apply_body_params(body: &mut Value, params: &Map<String, Value>, reserved: &[&str]) {
    let Some(body) = body.as_object_mut() else {
        return;
    };
    for (key, value) in params {
        if !reserved.iter().any(|reserved| key == reserved) {
            body.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }
}
