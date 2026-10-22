use crate::protocol::{self, Error};
use serde_json::{Value, json};

pub const FRAGMENT_BYTES: usize = 64 * 1024;
const MAX_REQUEST_ID: u64 = 9_007_199_254_740_991;
const REPLY_OVERHEAD: usize = b"{\"id\":9007199254740991,\"result\":}".len();

fn string_prefix(text: &str, budget: usize) -> usize {
    let mut used = 0;
    let mut end = 0;
    for (offset, ch) in text.char_indices() {
        let bytes = match ch {
            '"' | '\\' | '\n' | '\r' | '\t' | '\u{8}' | '\u{c}' => 2,
            '\0'..='\u{1f}' => 6,
            _ => ch.len_utf8(),
        };
        if used + bytes > budget {
            break;
        }
        used += bytes;
        end = offset + ch.len_utf8();
    }
    end
}

/// `result` supplies the identity envelope, without data or continuation fields.
pub fn content_chunk(
    mut result: Value,
    encoded: &str,
    offset: u64,
    max_bytes: usize,
) -> Result<Value, Error> {
    let offset = usize::try_from(offset).map_err(|_| Error::invalid())?;
    if offset > encoded.len() || !encoded.is_char_boundary(offset) {
        return Err(Error::invalid());
    }
    result["offset"] = json!(offset);
    result["total_bytes"] = json!(encoded.len());
    result["data"] = json!("");
    result["next_offset"] = json!(encoded.len());
    let overhead = serde_json::to_vec(&json!({"id":MAX_REQUEST_ID,"result":result}))
        .unwrap()
        .len();
    let eof_extra = 4usize.saturating_sub(encoded.len().to_string().len());
    let available = max_bytes
        .checked_sub(overhead + eof_extra)
        .ok_or_else(Error::limit)?;
    let remaining = &encoded[offset..];
    let count = string_prefix(remaining, available);
    if count == 0 && !remaining.is_empty() {
        return Err(Error::limit());
    }
    result["data"] = json!(&remaining[..count]);
    result["next_offset"] = if offset + count == encoded.len() {
        Value::Null
    } else {
        json!(offset + count)
    };
    Ok(result)
}

pub struct EventFrames {
    subscription: String,
    position: u64,
    encoded: String,
    offset: usize,
    part: u64,
    whole: Option<Vec<u8>>,
}

struct EncodedSize(usize);
impl std::io::Write for EncodedSize {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 += bytes.len();
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl EventFrames {
    pub fn new(subscription: String, position: u64, event: Value) -> Self {
        let mut size = EncodedSize(0);
        serde_json::to_writer(&mut size, &event).expect("public event serializes");
        // Geometric buffer growth would double a large capture inside the guest.
        let mut encoded = Vec::with_capacity(size.0);
        serde_json::to_writer(&mut encoded, &event).expect("public event serializes");
        let encoded = String::from_utf8(encoded).expect("JSON is UTF-8");
        let prefix = format!(
            "{{\"subscription\":{},\"position\":{position},\"event\":",
            serde_json::to_string(&subscription).unwrap()
        );
        let size = prefix.len() + encoded.len() + 1;
        if size + REPLY_OVERHEAD <= FRAGMENT_BYTES {
            let mut frame = Vec::with_capacity(size + 4);
            frame.extend_from_slice(&(size as u32).to_be_bytes());
            frame.extend_from_slice(prefix.as_bytes());
            frame.extend_from_slice(encoded.as_bytes());
            frame.push(b'}');
            Self {
                subscription,
                position,
                encoded: String::new(),
                offset: 0,
                part: 0,
                whole: Some(frame),
            }
        } else {
            Self {
                subscription,
                position,
                encoded,
                offset: 0,
                part: 0,
                whole: None,
            }
        }
    }
}

impl Iterator for EventFrames {
    type Item = Vec<u8>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(frame) = self.whole.take() {
            return Some(frame);
        }
        if self.offset == self.encoded.len() {
            return None;
        }
        let mut frame = json!({"subscription":self.subscription,"position":self.position,
            "event":{"type":"fragment","part":self.part,"last":false,"data":""}});
        let overhead = serde_json::to_vec(&frame).unwrap().len();
        let remaining = &self.encoded[self.offset..];
        let count = string_prefix(remaining, FRAGMENT_BYTES - REPLY_OVERHEAD - overhead);
        assert!(
            count > 0,
            "native subscription envelope leaves space for data"
        );
        frame["event"]["data"] = json!(&remaining[..count]);
        self.offset += count;
        self.part += 1;
        frame["event"]["last"] = json!(self.offset == self.encoded.len());
        Some(protocol::encode(&frame).expect("fragment budget includes its complete envelope"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_chunks_count_double_escaping_and_exact_offsets() {
        let text = "\0🦀é\"\\\n".repeat(10000);
        let encoded = serde_json::to_string(&json!([{"id":"exact:0","text":text}])).unwrap();
        let identity = json!({"conversation_id":"conversation","cut":{"journal":{"child":"child"},"leaf":"leaf"},"entry_id":"exact"});
        let mut result = String::new();
        let mut offset = 0;
        loop {
            let chunk = content_chunk(identity.clone(), &encoded, offset, 1024).unwrap();
            assert!(
                protocol::encode(&json!({"id":MAX_REQUEST_ID,"result":chunk}))
                    .unwrap()
                    .len()
                    - 4
                    <= 1024
            );
            assert_eq!(chunk["offset"], offset);
            assert_eq!(chunk["total_bytes"], encoded.len());
            assert_eq!(chunk["conversation_id"], "conversation");
            assert_eq!(chunk["entry_id"], "exact");
            let data = chunk["data"].as_str().unwrap();
            result.push_str(data);
            offset += data.len() as u64;
            if chunk["next_offset"].is_null() {
                break;
            }
            assert_eq!(chunk["next_offset"], offset);
        }
        assert_eq!(result, encoded);
        assert_eq!(
            serde_json::from_str::<Value>(&result).unwrap()[0]["text"],
            text
        );
        let eof = content_chunk(identity.clone(), &encoded, offset, 1024).unwrap();
        assert_eq!(eof["data"], "");
        assert_eq!(eof["next_offset"], Value::Null);
        assert_eq!(
            content_chunk(identity, &encoded, offset + 1, 1024)
                .unwrap_err()
                .code,
            "invalid"
        );
        assert_eq!(
            content_chunk(json!({}), "🦀", 1, 1024).unwrap_err().code,
            "invalid"
        );
    }

    #[test]
    fn small_entry_eof_reserves_null_in_the_entire_reply_budget() {
        for encoded in ["[]", "[0]", "\"🦀\"", "\"\\n\""] {
            for max_bytes in 90..220 {
                if let Ok(chunk) = content_chunk(json!({"id":"exact"}), encoded, 0, max_bytes) {
                    assert!(
                        protocol::encode(&json!({"id":MAX_REQUEST_ID,"result":chunk}))
                            .unwrap()
                            .len()
                            - 4
                            <= max_bytes
                    );
                }
            }
        }
    }

    #[test]
    fn ordinary_events_are_single_exact_native_position_frames() {
        let event = json!({"type":"text_delta","row":{"id":"exact"},"offset":0,"delta":"🦀"});
        let frames = EventFrames::new("view".into(), 81, event.clone()).collect::<Vec<_>>();
        assert_eq!(frames.len(), 1);
        let decoded: Value = serde_json::from_slice(&frames[0][4..]).unwrap();
        assert_eq!(
            decoded,
            json!({"subscription":"view","position":81,"event":event})
        );
        assert_eq!(
            u32::from_be_bytes(frames[0][..4].try_into().unwrap()) as usize,
            frames[0].len() - 4
        );
    }
}
