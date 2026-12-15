//! TemplateCodec on Inkling 2's chat template (tests/fixtures/chat_templates/inkling_2.jinja, as
//! shipped in basecompute/Inkling-2-Mini). It marks assistant turns with Hugging Face's
//! `{% generation %}` tag and declares tools with `tojson(sort_keys=true, separators=(",", ":"))`;
//! either alone made superfluid serve the model raw, refusing every chat route.

use std::sync::Arc;
use superfluid_daemon::template_codec::TemplateCodec;

const TEMPLATE: &str = include_str!("../../../tests/fixtures/chat_templates/inkling_2.jinja");

/// Inkling 2's added tokens with their ids in the bundle's tokenizer.
const SPECIALS: &[(&str, u32)] = &[
    ("<|endoftext|>", 199999),
    ("<|message_user|>", 200000),
    ("<|message_model|>", 200001),
    ("<|message_system|>", 200002),
    ("<|message_tool|>", 200003),
    ("<|content_text|>", 200004),
    ("<|content_image|>", 200005),
    ("<|content_model_end_sampling|>", 200006),
    ("<|content_thinking|>", 200008),
    ("<|end_message|>", 200010),
    ("<|content_tool_error|>", 200022),
    ("<|content_xml|>", 200024),
    ("<|begin_of_text|>", 200028),
    ("<|content_invoke_tool_json|>", 200049),
    ("<|content_invoke_tool_text|>", 200057),
];

/// Bytes below 256, Inkling's added tokens above.
struct InklingTok;

impl superfluid_engine::Tokenizer for InklingTok {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            match SPECIALS.iter().find(|(s, _)| rest.starts_with(s)) {
                Some((s, id)) => {
                    out.push(*id);
                    rest = &rest[s.len()..];
                }
                None => {
                    out.push(u32::from(rest.as_bytes()[0]));
                    rest = &rest[1..];
                }
            }
        }
        out
    }
    fn token_bytes(&self, token: u32) -> Vec<u8> {
        if token < 256 {
            vec![token as u8]
        } else {
            SPECIALS.iter().find(|(_, i)| *i == token).map(|(s, _)| s.as_bytes().to_vec()).unwrap_or_default()
        }
    }
    fn vocab_size(&self) -> u32 {
        200058
    }
    fn special_tokens(&self) -> Vec<(String, u32)> {
        SPECIALS.iter().map(|(s, i)| (s.to_string(), *i)).collect()
    }
    fn bos_token(&self) -> Option<u32> {
        Some(200028)
    }
    fn eos_token(&self) -> u32 {
        200006
    }
    fn chat_template_jinja(&self) -> String {
        TEMPLATE.to_string()
    }
}

fn codec() -> TemplateCodec {
    TemplateCodec::from_tokenizer(Arc::new(InklingTok)).expect("Inkling 2's template is served, not refused")
}

const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"Current weather for a city.","parameters":{"type":"object","required":["city"],"properties":{"city":{"type":"string"}}}}}"#;

#[test]
fn the_template_compiles_and_renders_a_turn() {
    let text = codec().render_conversation(&[("user", "hi")], &[], true);
    assert_eq!(
        text,
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>hi<|end_message|>"
    );
}

#[test]
fn assistant_turns_inside_generation_render_as_written() {
    let text = codec().render_conversation(&[("user", "hi"), ("assistant", "Hello."), ("user", "bye")], &[], true);
    assert!(
        text.contains(
            "<|message_user|><|content_text|>hi<|end_message|>\
             <|message_model|><|content_text|>Hello.<|end_message|><|content_model_end_sampling|>\
             <|message_user|><|content_text|>bye<|end_message|>"
        ),
        "{text}"
    );
}

#[test]
fn tools_are_declared_as_sorted_compact_json() {
    let text = codec().render_conversation(&[("user", "Weather in Paris?")], &[WEATHER.to_string()], true);
    let want = r#"<|message_system|>tool_declare<|content_xml|>[{"description":"Current weather for a city.","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"},"type":"function"}]<|end_message|>"#;
    assert!(text.starts_with(want), "{text}");
}

// What the model writes, and what comes back from the routes. Inkling frames every message of
// its turn with `<|message_model|>` (a call puts the tool's name after it), says what the
// message holds with a `<|content_*|>` token, and closes it with `<|end_message|>`; the turn
// ends with `<|content_model_end_sampling|>`, its eos.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

use superfluid_daemon::codec::{ChatMessage, TextCodec as _, ToolCallMsg};
use superfluid_daemon::{openai, Daemon, EngineHost, SessionStore};
use superfluid_engine::{EngineConfig, MockEngine};

const PARIS_CALL: &str = r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>"#;
const ROME_CALL: &str = r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Rome"}}<|end_message|>"#;
const THINKING: &str = "<|message_model|><|content_thinking|>The user wants the weather in Paris.<|end_message|>";
const EOS: &str = "<|content_model_end_sampling|>";

fn script(text: &str) -> Vec<u32> {
    superfluid_engine::Tokenizer::encode(&InklingTok, text)
}

struct Stack {
    addr: std::net::SocketAddr,
    daemon: Arc<Daemon>,
}

impl Drop for Stack {
    fn drop(&mut self) {
        self.daemon.shutdown();
    }
}

fn stack(model_writes: &str) -> Stack {
    let script = script(model_writes);
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "superfluid-inkling-{}-{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let store = SessionStore::open(&dir.join("wal.log")).unwrap();
    let host = EngineHost::spawn(move || {
        let cfg = EngineConfig { scripted: script.clone(), vocab: 200058, ..Default::default() };
        (MockEngine::new(cfg), None)
    })
    .expect("spawn");
    let daemon = Arc::new(Daemon::new(store, host, Box::new(codec()), 8));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let served = Arc::clone(&daemon);
    std::thread::spawn(move || {
        let _ = openai::serve_blocking(listener, served, "inkling".into());
    });
    Stack { addr, daemon }
}

fn post(addr: std::net::SocketAddr, path: &str, body: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST {path} HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, payload) = raw.split_once("\r\n\r\n").expect("header split");
    assert!(head.starts_with("HTTP/1.1 200"), "{raw}");
    if !head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        return payload.to_string();
    }
    let mut out = String::new();
    let mut rest = payload;
    while let Some((size, tail)) = rest.split_once("\r\n") {
        let Ok(size) = usize::from_str_radix(size.trim(), 16) else { break };
        if size == 0 {
            break;
        }
        out.push_str(&tail[..size]);
        rest = &tail[size + 2..];
    }
    out
}

fn chat(addr: std::net::SocketAddr, stream: bool) -> String {
    let body = format!(
        r#"{{"model":"inkling","max_tokens":512,"temperature":0,"stream":{stream},"tools":[{WEATHER}],
            "messages":[{{"role":"user","content":"Weather in Paris?"}}]}}"#
    );
    post(addr, "/v1/chat/completions", &body)
}

fn chat_json(addr: std::net::SocketAddr) -> serde_json::Value {
    serde_json::from_str(&chat(addr, false)).unwrap()
}

fn sse(raw: &str) -> Vec<serde_json::Value> {
    raw.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data is JSON"))
        .collect()
}

fn args_of(call: &serde_json::Value) -> serde_json::Value {
    serde_json::from_str(call["function"]["arguments"].as_str().expect("arguments is a string")).unwrap()
}

#[test]
fn the_codec_names_inklings_channels_and_turn_ends() {
    let c = codec();
    assert!(!c.channel_markers().is_empty(), "no channels: thinking and calls read as content");
    assert_eq!(
        c.tool_call_delimiters(),
        Some(("<|content_invoke_tool_json|>".to_string(), "<|end_message|>".to_string()))
    );
    let ends = c.turn_terminators();
    for role in [200000, 200002, 200003] {
        assert!(ends.contains(&role), "a {role} message after the model's is another turn: {ends:?}");
    }
    assert!(!ends.contains(&200010), "<|end_message|> closes each message, not the turn: {ends:?}");
}

#[test]
fn a_model_chosen_call_comes_back_as_a_tool_call() {
    let s = stack(&format!("{PARIS_CALL}{EOS}"));
    let v = chat_json(s.addr);
    let msg = &v["choices"][0]["message"];
    let calls = msg["tool_calls"].as_array().unwrap_or_else(|| panic!("no tool_calls: {msg}"));
    assert_eq!(calls.len(), 1, "{msg}");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(args_of(&calls[0]), serde_json::json!({"city": "Paris"}));
    assert_eq!(msg["content"].as_str().unwrap_or_default(), "", "{msg}");
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
}

#[test]
fn two_calls_in_one_turn_come_back_as_two_tool_calls() {
    let s = stack(&format!("{THINKING}{PARIS_CALL}{ROME_CALL}{EOS}"));
    let v = chat_json(s.addr);
    let msg = &v["choices"][0]["message"];
    let calls = msg["tool_calls"].as_array().unwrap_or_else(|| panic!("no tool_calls: {msg}"));
    assert_eq!(calls.len(), 2, "{msg}");
    assert_eq!(args_of(&calls[0])["city"], "Paris");
    assert_eq!(args_of(&calls[1])["city"], "Rome");
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    assert_eq!(msg["reasoning_content"], "The user wants the weather in Paris.", "{msg}");
    assert_eq!(msg["content"].as_str().unwrap_or_default(), "", "{msg}");
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
}

#[test]
fn thinking_comes_back_as_reasoning_and_the_answer_as_content() {
    let s = stack(&format!(
        "<|message_model|><|content_thinking|>Paris is in France.<|end_message|>\
         <|message_model|><|content_text|>It is sunny in Paris.<|end_message|>{EOS}"
    ));
    let v = chat_json(s.addr);
    let msg = &v["choices"][0]["message"];
    assert_eq!(msg["reasoning_content"], "Paris is in France.", "{msg}");
    assert_eq!(msg["content"], "It is sunny in Paris.", "{msg}");
    assert!(msg["tool_calls"].is_null() || msg["tool_calls"].as_array().is_some_and(|a| a.is_empty()), "{msg}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
}

#[test]
fn a_streamed_call_comes_back_as_tool_call_deltas() {
    let s = stack(&format!("{THINKING}{PARIS_CALL}{EOS}"));
    let raw = chat(s.addr, true);
    let events = sse(&raw);
    let content: String =
        events.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(content, "", "the call or its frame streamed as content: {raw}");
    let reasoning: String =
        events.iter().filter_map(|e| e["choices"][0]["delta"]["reasoning_content"].as_str()).collect();
    assert_eq!(reasoning, "The user wants the weather in Paris.", "{raw}");
    let entries: Vec<&serde_json::Value> =
        events.iter().filter_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array()).flatten().collect();
    assert!(entries.len() > 1, "the call did not stream as fragments: {raw}");
    assert_eq!(entries[0]["function"]["name"], "get_weather", "the name comes first: {raw}");
    assert!(entries[0]["id"].as_str().is_some_and(|i| !i.is_empty()), "{raw}");
    let args: String = entries.iter().filter_map(|e| e["function"]["arguments"].as_str()).collect();
    assert_eq!(serde_json::from_str::<serde_json::Value>(&args).unwrap(), serde_json::json!({"city": "Paris"}), "{raw}");
    let fin = events.iter().rev().find_map(|e| e["choices"][0]["finish_reason"].as_str());
    assert_eq!(fin, Some("tool_calls"), "{raw}");
}

#[test]
fn two_streamed_calls_keep_their_own_indexes() {
    let s = stack(&format!("{PARIS_CALL}{ROME_CALL}{EOS}"));
    let raw = chat(s.addr, true);
    let entries: Vec<serde_json::Value> = sse(&raw)
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array().cloned())
        .flatten()
        .collect();
    let args = |i: u64| -> serde_json::Value {
        let s: String = entries
            .iter()
            .filter(|e| e["index"] == i)
            .filter_map(|e| e["function"]["arguments"].as_str())
            .collect();
        serde_json::from_str(&s).unwrap_or_else(|e| panic!("call {i} arguments {s:?}: {e}: {raw}"))
    };
    assert_eq!(args(0)["city"], "Paris");
    assert_eq!(args(1)["city"], "Rome");
}

#[test]
fn anthropic_messages_returns_a_tool_use_block() {
    let s = stack(&format!("{THINKING}{PARIS_CALL}{EOS}"));
    let body = r#"{"model":"inkling","max_tokens":512,
        "tools":[{"name":"get_weather","description":"d","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],
        "messages":[{"role":"user","content":"Weather in Paris?"}]}"#;
    let v: serde_json::Value = serde_json::from_str(&post(s.addr, "/v1/messages", body)).unwrap();
    let blocks = v["content"].as_array().expect("content blocks");
    let tu = blocks.iter().find(|b| b["type"] == "tool_use").unwrap_or_else(|| panic!("no tool_use block: {v}"));
    assert_eq!(tu["name"], "get_weather");
    assert_eq!(tu["input"], serde_json::json!({"city": "Paris"}));
    assert!(
        blocks.iter().all(|b| b["type"] != "text" || !b["text"].as_str().unwrap_or_default().contains("get_weather")),
        "the call also came back as text: {v}"
    );
    assert_eq!(v["stop_reason"], "tool_use", "{v}");
}

#[test]
fn a_tool_message_the_model_starts_after_its_call_ends_the_turn() {
    // No eos: the model goes on to write the tool's answer itself.
    let s = stack(&format!(
        "{PARIS_CALL}<|message_tool|>get_weather<|content_text|>Sunny, 21 C<|end_message|>\
         <|message_model|><|content_text|>It is sunny.<|end_message|>"
    ));
    let v = chat_json(s.addr);
    let msg = &v["choices"][0]["message"];
    assert_eq!(msg["tool_calls"].as_array().map(Vec::len), Some(1), "{msg}");
    let content = msg["content"].as_str().unwrap_or_default();
    assert!(!content.contains("Sunny") && !content.contains("get_weather"), "an invented tool result came back: {msg}");
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
}

#[test]
fn a_call_round_trips_through_the_template() {
    let c = codec();
    // The model's call, split and parsed as the routes do.
    let written = script(PARIS_CALL);
    let runs = c.channelizer().split(&written);
    let tool: Vec<u32> = runs.iter().filter(|r| r.channel == superfluid_daemon::wal::channel::TOOL_CALL).flat_map(|r| r.text.clone()).collect();
    assert!(runs.iter().any(|r| r.channel == superfluid_daemon::wal::channel::TOOL_CALL && r.closes), "{runs:?}");
    let (name, arguments) = c.parse_tool_call(&c.decode(&tool)).expect("the call parses");
    assert_eq!((name.as_str(), arguments.as_str()), ("get_weather", r#"{"city":"Paris"}"#));

    // Sent back as history, it renders as the model wrote it, and the result names the tool.
    let mut asst = ChatMessage::new(superfluid_daemon::wal::role::ASSISTANT, "");
    asst.tool_calls.push(ToolCallMsg { id: "call_1".into(), name, arguments });
    let mut result = ChatMessage::new(superfluid_daemon::wal::role::TOOL, "Sunny, 21 C");
    result.tool_call_id = Some("call_1".into());
    let msgs = [ChatMessage::new(superfluid_daemon::wal::role::USER, "Weather in Paris?"), asst, result];
    let rendered = c.render_turns_structured(&msgs, &[WEATHER.to_string()]).expect("renders");
    let text = c.decode(&rendered);
    let want = format!("{PARIS_CALL}{EOS}<|message_tool|>get_weather<|content_text|>Sunny, 21 C<|end_message|>");
    assert!(text.ends_with(&want), "{text}");
}

#[test]
fn a_forced_call_still_comes_back_as_a_tool_call() {
    // Forced, the call grammar has the model write the JSON wire's body from the first token,
    // with no frame, into the call channel the lane is primed on.
    let s = stack(&format!(r#"{{"name":"get_weather","arguments":{{"city":"Paris"}}}}{EOS}"#));
    let body = format!(
        r#"{{"model":"inkling","max_tokens":512,"temperature":0,"tools":[{WEATHER}],
            "tool_choice":{{"type":"function","function":{{"name":"get_weather"}}}},
            "messages":[{{"role":"user","content":"Weather in Paris?"}}]}}"#
    );
    let v: serde_json::Value = serde_json::from_str(&post(s.addr, "/v1/chat/completions", &body)).unwrap();
    let msg = &v["choices"][0]["message"];
    let calls = msg["tool_calls"].as_array().unwrap_or_else(|| panic!("no tool_calls: {msg}"));
    assert_eq!(calls.len(), 1, "{msg}");
    assert_eq!(args_of(&calls[0]), serde_json::json!({"city": "Paris"}));
    assert_eq!(msg["content"].as_str().unwrap_or_default(), "", "{msg}");
}
