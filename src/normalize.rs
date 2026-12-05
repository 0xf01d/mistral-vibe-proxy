//! Rewrites Mistral's chunked content arrays into the OpenAI-compatible
//! stream/completion shape.
//!
//! Mistral reasoning models (the GLM family, Magistral) emit
//! `delta.content` / `message.content` as an array of chunks:
//!
//! ```json
//! [{"type":"thinking","thinking":[{"type":"text","text":"..."}],"closed":true},
//!  {"type":"text","text":"Hello"}]
//! ```
//!
//! OpenAI-compatible clients (the AI SDK behind OpenCode) require string
//! content and reject the array form with "Invalid stream event". This module
//! flattens those arrays: `thinking` text becomes `reasoning_content` (the
//! DeepSeek convention the AI SDK maps to reasoning parts), `text` becomes
//! the plain string `content`. Everything else passes through untouched.

use serde_json::Value;

use std::task::Poll;

/// Rewrite one SSE `data:` payload if it is a chunk carrying array content.
/// Returns `None` when the payload should pass through unmodified.
pub fn normalize_chunk_event(payload: &str) -> Option<String> {
    let mut ev: Value = serde_json::from_str(payload).ok()?;
    let mut changed = false;
    if let Some(choices) = ev.get_mut("choices").and_then(|c| c.as_array_mut()) {
        for choice in choices {
            if let Some(delta) = choice.get_mut("delta") {
                changed |= flatten_chunks(delta);
            }
        }
    }
    if changed {
        Some(serde_json::to_string(&ev).unwrap_or_else(|_| payload.to_string()))
    } else {
        None
    }
}

/// Rewrite a non-streaming completion body in place.
pub fn normalize_completion(body: &mut Value) {
    if let Some(choices) = body.get_mut("choices").and_then(|c| c.as_array_mut()) {
        for choice in choices {
            if let Some(message) = choice.get_mut("message") {
                flatten_chunks(message);
            }
        }
    }
}

/// Strip fields from an outgoing chat request that Mistral's API rejects as
/// extra inputs. OpenCode (AI SDK) round-trips the `reasoning_content` we add
/// to streamed assistant deltas back into subsequent requests, and upstream
/// answers 422 "Extra inputs are not permitted" for it.
pub fn sanitize_request(body: &mut Value) {
    if let Some(messages) = body.get_mut("messages").and_then(|m| m.as_array_mut()) {
        for message in messages {
            if let Some(obj) = message.as_object_mut() {
                obj.remove("reasoning_content");
            }
        }
    }
}

/// Replace an object's array-shaped `content` with string `content` +
/// `reasoning_content`. Returns whether anything changed.
fn flatten_chunks(obj: &mut Value) -> bool {
    let Some(items) = obj.get("content").and_then(|c| c.as_array()).cloned() else {
        return false;
    };
    let mut text = String::new();
    let mut reasoning = String::new();
    for item in &items {
        match item.get("type").and_then(|t| t.as_str()) {
            Some("text") => text.push_str(item.get("text").and_then(|t| t.as_str()).unwrap_or("")),
            Some("thinking") => {
                if let Some(inner) = item.get("thinking").and_then(|t| t.as_array()) {
                    for chunk in inner {
                        reasoning
                            .push_str(chunk.get("text").and_then(|t| t.as_str()).unwrap_or(""));
                    }
                }
            }
            _ => {}
        }
    }
    let Some(map) = obj.as_object_mut() else {
        return false;
    };
    match text.is_empty() {
        true => {
            map.remove("content");
        }
        false => {
            map.insert("content".into(), Value::String(text));
        }
    }
    if !reasoning.is_empty() {
        map.insert("reasoning_content".into(), Value::String(reasoning));
    }
    true
}

/// Rewrite one SSE line: `data:` payloads carrying chunks get normalized,
/// every other line (comments, `[DONE]`, the trailing newline) is kept.
pub fn normalize_line(line: &str) -> String {
    let payload = match line.strip_prefix("data:") {
        Some(rest) => rest,
        None => return line.to_string(),
    };
    let trimmed = payload.trim_end_matches(['\r', '\n']);
    match normalize_chunk_event(trimmed) {
        Some(rewritten) => format!("data: {rewritten}\n"),
        None => line.to_string(),
    }
}

/// Largest single SSE line the normalizer will buffer. One event is a chunk of
/// text or one base64 image; 8 MiB is orders of magnitude above a real event
/// and still finite, so a broken upstream that never sends `\n` cannot grow
/// this buffer until the proxy is OOM-killed.
pub const MAX_EVENT_BYTES: usize = 8 * 1024 * 1024;

/// A byte-stream wrapper that rewrites complete SSE lines through
/// [`normalize_line`], buffering partial lines so chunk boundaries in the
/// underlying byte stream don't split an event.
pub struct SseNormalizer<S> {
    inner: S,
    buf: Vec<u8>,
    done: bool,
    overflowed: bool,
}

impl<S> SseNormalizer<S> {
    pub fn new(inner: S) -> Self {
        SseNormalizer {
            inner,
            buf: Vec::new(),
            done: false,
            overflowed: false,
        }
    }
}

impl<S> futures_util::Stream for SseNormalizer<S>
where
    S: futures_util::Stream<Item = Result<bytes::Bytes, std::io::Error>> + Unpin,
{
    type Item = Result<bytes::Bytes, std::io::Error>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.overflowed {
            return Poll::Ready(None);
        }
        loop {
            if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.buf.drain(..=pos).collect();
                let text = String::from_utf8_lossy(&line);
                return Poll::Ready(Some(Ok(bytes::Bytes::from(normalize_line(&text)))));
            }
            if self.buf.len() > MAX_EVENT_BYTES {
                // A line this long is not a chat chunk. Truncate the stream
                // with an error instead of buffering without bound.
                self.overflowed = true;
                self.buf.clear();
                return Poll::Ready(Some(Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("SSE event exceeded {MAX_EVENT_BYTES} bytes without a newline"),
                ))));
            }
            if self.done {
                // No trailing newline on the final line: flush it as-is.
                return if self.buf.is_empty() {
                    Poll::Ready(None)
                } else {
                    let rest = std::mem::take(&mut self.buf);
                    Poll::Ready(Some(Ok(bytes::Bytes::from(rest))))
                };
            }
            match std::pin::Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Ready(Some(Ok(bytes))) => self.buf.extend_from_slice(&bytes),
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
                Poll::Ready(None) => self.done = true,
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn thinking_and_text_chunks_flatten() {
        let payload = json!({
            "object": "chat.completion.chunk",
            "choices": [{
                "index": 0,
                "delta": {"index": 0, "content": [
                    {"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}], "closed": true},
                    {"type": "text", "text": "ok"}
                ]},
                "finish_reason": serde_json::Value::Null
            }]
        })
        .to_string();
        let out = normalize_chunk_event(&payload).unwrap();
        let ev: Value = serde_json::from_str(&out).unwrap();
        let delta = &ev["choices"][0]["delta"];
        assert_eq!(delta["content"], "ok");
        assert_eq!(delta["reasoning_content"], "hmm");
    }

    #[test]
    fn reasoning_only_chunk_drops_content() {
        let payload = json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"index": 0, "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "wait"}]}
            ]}}]
        })
        .to_string();
        let out = normalize_chunk_event(&payload).unwrap();
        let ev: Value = serde_json::from_str(&out).unwrap();
        let delta = &ev["choices"][0]["delta"];
        assert!(delta.get("content").is_none());
        assert_eq!(delta["reasoning_content"], "wait");
    }

    #[test]
    fn string_content_passes_through_unmodified() {
        let payload = json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": serde_json::Value::Null}]
        })
        .to_string();
        assert_eq!(normalize_chunk_event(&payload), None);
    }

    #[test]
    fn non_chunk_payloads_pass_through() {
        assert_eq!(normalize_chunk_event("[DONE]"), None);
        assert_eq!(normalize_chunk_event("not json"), None);
        let usage_only =
            json!({"object": "chat.completion.chunk", "choices": [], "usage": {}}).to_string();
        assert_eq!(normalize_chunk_event(&usage_only), None);
    }

    #[test]
    fn sse_lines_are_rewritten_in_place() {
        let line = "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"type\":\"text\",\"text\":\"x\"}]}}]}\n";
        let out = normalize_line(line);
        assert!(out.starts_with("data: "));
        assert!(out.contains("\"content\":\"x\""));
        assert!(out.ends_with('\n'));
        // Non-data lines survive verbatim.
        assert_eq!(normalize_line(": keep-alive\n"), ": keep-alive\n");
        assert_eq!(normalize_line("data: [DONE]\n"), "data: [DONE]\n");
    }

    #[test]
    fn completion_message_content_flattens() {
        let mut body = json!({
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "deep"}]},
                {"type": "text", "text": "answer"}
            ]}, "finish_reason": "stop"}]
        });
        normalize_completion(&mut body);
        let message = &body["choices"][0]["message"];
        assert_eq!(message["content"], "answer");
        assert_eq!(message["reasoning_content"], "deep");
    }

    #[test]
    fn request_sanitizer_strips_reasoning_content() {
        let mut body = json!({
            "model": "zai-glm-5-3-flash",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok", "reasoning_content": "hmm"},
                {"role": "user", "content": "bye"}
            ]
        });
        sanitize_request(&mut body);
        let messages = body["messages"].as_array().unwrap();
        assert!(messages
            .iter()
            .all(|m| m.get("reasoning_content").is_none()));
        assert_eq!(messages[1]["content"], "ok");
    }

    /// A stream that never emits a newline must not grow the buffer without
    /// bound: the normalizer gives up with an error instead.
    #[tokio::test]
    async fn unterminated_event_overflows_instead_of_growing() {
        use futures_util::stream;
        use futures_util::StreamExt as _;

        let chunk = bytes::Bytes::from(vec![b'x'; 1 << 20]); // 1 MiB, no newline
        let inner = stream::iter((0..32).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let mut normalizer = SseNormalizer::new(Box::pin(inner));
        let mut seen_error = false;
        let mut total = 0usize;
        while let Some(item) = normalizer.next().await {
            match item {
                Ok(b) => total += b.len(),
                Err(e) => {
                    assert_eq!(e.kind(), std::io::ErrorKind::InvalidData);
                    seen_error = true;
                    break;
                }
            }
        }
        assert!(seen_error, "unterminated 32 MiB line did not trip the cap");
        assert!(total <= MAX_EVENT_BYTES, "forwarded {total} bytes before failing");
    }

    /// Normal-sized events still flow through the capped buffer untouched.
    #[tokio::test]
    async fn normal_events_survive_the_cap() {
        use futures_util::stream;
        use futures_util::StreamExt as _;
        let inner = stream::iter(vec![Ok::<_, std::io::Error>(bytes::Bytes::from_static(
            b"data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}}]}\n\n",
        ))]);
        let mut normalizer = SseNormalizer::new(Box::pin(inner));
        let out = normalizer.next().await.unwrap().unwrap();
        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("\"content\":\"hi\""), "got {text}");
        assert!(!text.contains("\"type\":\"text\""), "array not flattened: {text}");
    }
}
