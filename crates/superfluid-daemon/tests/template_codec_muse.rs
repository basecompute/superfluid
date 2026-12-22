//! Muse Glimmer 1.0 and 1.5 through their own chat templates.
//!
//! `tests/fixtures/chat_templates/muse_glimmer{,_1_5}_goldens.json` holds what transformers renders
//! from each checkpoint's `chat_template.jinja` (beside it) for each case. The text is checked
//! always; the token ids need the real tokenizer (SUPERFLUID_TEST_MUSE_TOKENIZER = a dir with a
//! Muse Glimmer `tokenizer.json`; both releases ship the same one) and skip without it.
//!
//! The rest is what the model writes and what comes back from the routes. Every message says whom
//! it is for, and the prompt ends inside the first one's header (`<|start|>assistant`), so the
//! model's output starts with ` to=…<|message|>`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;

use superfluid_daemon::codec::{auto_codec_from_tokenizer, ChatMessage, ContentPart, TextCodec, ToolCallMsg};
use superfluid_daemon::wal::{channel, role};
use superfluid_daemon::{openai, Daemon, EngineHost, SessionStore};
use superfluid_engine::{EngineConfig, MockEngine};

const V1_0: &str = include_str!("../../../tests/fixtures/chat_templates/muse_glimmer.jinja");
const V1_5: &str = include_str!("../../../tests/fixtures/chat_templates/muse_glimmer_1_5.jinja");
const GOLDENS_1_0: &str = include_str!("../../../tests/fixtures/chat_templates/muse_glimmer_goldens.json");
const GOLDENS_1_5: &str = include_str!("../../../tests/fixtures/chat_templates/muse_glimmer_1_5_goldens.json");

/// The added tokens the format uses, with their ids in the released tokenizer.
const SPECIALS: &[(&str, u32)] = &[
    ("<|begin_of_text|>", 200000),
    ("<|end_of_text|>", 200001),
    ("<|eom|>", 200007),
    ("<|eot|>", 200008),
    ("<|start|>", 200022),
    ("<|message|>", 200023),
    ("<|image|>", 200090),
];
const EOT: u32 = 200008;
const VOCAB: u32 = 200100;

/// Bytes below 256, Muse Glimmer's added tokens above.
struct MuseTok(&'static str);

impl superfluid_engine::Tokenizer for MuseTok {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text.as_bytes();
        while let Some(b) = rest.first() {
            match SPECIALS.iter().find(|(s, _)| rest.starts_with(s.as_bytes())) {
                Some((s, id)) => {
                    out.push(*id);
                    rest = &rest[s.len()..];
                }
                None => {
                    out.push(u32::from(*b));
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
        VOCAB
    }
    fn special_tokens(&self) -> Vec<(String, u32)> {
        SPECIALS.iter().map(|(s, i)| (s.to_string(), *i)).collect()
    }
    fn bos_token(&self) -> Option<u32> {
        Some(200000)
    }
    fn eos_token(&self) -> u32 {
        200001
    }
    fn chat_template_jinja(&self) -> String {
        self.0.to_string()
    }
}

/// What `--dialect auto` serves a checkpoint with this template through.
fn auto(template: &'static str) -> Box<dyn TextCodec + Send + Sync> {
    let (codec, kind) = auto_codec_from_tokenizer(Arc::new(MuseTok(template)));
    assert_eq!(kind, "template", "the model's own template writes the prompt");
    codec
}

struct Case {
    name: String,
    messages: Vec<ChatMessage>,
    tools: Vec<String>,
    kwargs: serde_json::Map<String, serde_json::Value>,
    text: String,
    ids: Vec<u32>,
}

fn message(m: &serde_json::Value) -> ChatMessage {
    let r = match m["role"].as_str().unwrap() {
        "system" => role::SYSTEM,
        "assistant" => role::ASSISTANT,
        "tool" => role::TOOL,
        _ => role::USER,
    };
    let mut msg = ChatMessage::new(r, m["content"].as_str().unwrap_or(""));
    for p in m["content"].as_array().into_iter().flatten() {
        msg.parts.push(ContentPart::Text(p["text"].as_str().unwrap().to_string()));
    }
    msg.reasoning = m["reasoning_content"].as_str().map(str::to_string);
    msg.tool_call_id = m["tool_call_id"].as_str().map(str::to_string);
    msg.name = m["name"].as_str().map(str::to_string);
    for tc in m["tool_calls"].as_array().into_iter().flatten() {
        msg.tool_calls.push(ToolCallMsg {
            id: tc["id"].as_str().unwrap_or("").to_string(),
            name: tc["function"]["name"].as_str().unwrap().to_string(),
            arguments: tc["function"]["arguments"].to_string(),
        });
    }
    msg
}

fn cases(goldens: &str) -> Vec<Case> {
    let doc: serde_json::Value = serde_json::from_str(goldens).unwrap();
    let cases: Vec<Case> = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().unwrap().to_string(),
            messages: c["messages"].as_array().unwrap().iter().map(message).collect(),
            tools: c["tools"].as_array().unwrap().iter().map(|t| t.to_string()).collect(),
            kwargs: c["kwargs"].as_object().unwrap().clone(),
            text: c["text"].as_str().unwrap().to_string(),
            ids: c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect(),
        })
        .collect();
    assert!(!cases.is_empty());
    cases
}

#[test]
fn renders_the_reference_text_for_every_case() {
    for (template, goldens) in [(V1_0, GOLDENS_1_0), (V1_5, GOLDENS_1_5)] {
        let codec = auto(template);
        for c in cases(goldens) {
            let got = codec.render_prompt_structured_with(&c.messages, &c.tools, &c.kwargs).expect(&c.name);
            assert_eq!(codec.decode(&got), c.text, "{}", c.name);
        }
    }
}

#[test]
fn matches_the_reference_token_ids() {
    let Some(dir) = std::env::var_os("SUPERFLUID_TEST_MUSE_TOKENIZER").map(PathBuf::from) else {
        eprintln!("SKIP: no Muse Glimmer tokenizer (SUPERFLUID_TEST_MUSE_TOKENIZER)");
        return;
    };
    struct WithTemplate(superfluid_tokenizer_hf::HfTokenizer, &'static str);
    impl superfluid_engine::Tokenizer for WithTemplate {
        fn encode(&self, text: &str) -> Vec<u32> {
            self.0.encode(text)
        }
        fn token_bytes(&self, token: u32) -> Vec<u8> {
            self.0.token_bytes(token)
        }
        fn vocab_size(&self) -> u32 {
            self.0.vocab_size()
        }
        fn special_tokens(&self) -> Vec<(String, u32)> {
            self.0.special_tokens()
        }
        fn bos_token(&self) -> Option<u32> {
            self.0.bos_token()
        }
        fn eos_token(&self) -> u32 {
            self.0.eos_token()
        }
        fn chat_template_jinja(&self) -> String {
            self.1.to_string()
        }
    }
    for (template, goldens) in [(V1_0, GOLDENS_1_0), (V1_5, GOLDENS_1_5)] {
        let tok = superfluid_tokenizer_hf::HfTokenizer::load(&dir).expect("Muse Glimmer's tokenizer");
        let (codec, _) = auto_codec_from_tokenizer(Arc::new(WithTemplate(tok, template)));
        for c in cases(goldens) {
            let got = codec.render_prompt_structured_with(&c.messages, &c.tools, &c.kwargs).expect(&c.name);
            assert_eq!(got, c.ids, "{}: {:?}", c.name, codec.decode(&got));
        }
    }
}

#[test]
fn reasoning_effort_is_a_number_in_1_5s_prompt() {
    let codec = auto(V1_5);
    assert!(codec.supports_reasoning_effort());
    assert_eq!(codec.reasoning_effort_levels(), ["low", "medium", "high", "xhigh"]);
    let msgs = [ChatMessage::new(role::USER, "hi")];
    for (effort, strength) in [
        (None, 512),
        (Some("none"), 8),
        (Some("minimal"), 8),
        (Some("low"), 8),
        (Some("medium"), 32),
        (Some("high"), 256),
        (Some("xhigh"), 512),
        (Some("max"), 512),
    ] {
        let kw = effort.map(|e| ("reasoning_effort".to_string(), serde_json::Value::from(e))).into_iter().collect();
        let got = codec.render_prompt_structured_with(&msgs, &[], &kw).unwrap_or_else(|| panic!("{effort:?} renders"));
        let text = codec.decode(&got);
        assert!(text.contains(&format!("\n\nReasoning strength: {strength}.\n")), "{effort:?}: {text}");
    }
}

/// The output's text by channel, whole and token by token.
fn channels(template: &'static str, output: &str) -> Vec<(u32, String)> {
    let codec = auto(template);
    let toks = script(output);
    let join = |runs: Vec<superfluid_daemon::codec::Run>| {
        let mut out: Vec<(u32, String, bool)> = Vec::new();
        for r in runs {
            let text = codec.decode(&r.text);
            match out.last_mut() {
                Some((ch, t, closed)) if *ch == r.channel && !*closed => {
                    t.push_str(&text);
                    *closed = r.closes;
                }
                _ => out.push((r.channel, text, r.closes)),
            }
        }
        out.into_iter().filter(|(_, t, _)| !t.is_empty()).map(|(ch, t, _)| (ch, t)).collect::<Vec<_>>()
    };
    let whole = codec.channelizer().split(&toks);
    let span: Vec<u32> = whole.iter().flat_map(|r| r.span.clone()).collect();
    assert_eq!(span, toks, "every token is in a span once");
    let mut c = codec.channelizer();
    let stepped: Vec<_> = toks.iter().flat_map(|t| c.split(&[*t])).collect();
    let whole = join(whole);
    assert_eq!(join(stepped), whole, "token by token reads as the whole");
    whole
}

fn script(text: &str) -> Vec<u32> {
    superfluid_engine::Tokenizer::encode(&MuseTok(""), text)
}

const THINKING: &str = " to=self<|message|>The user wants the weather.<|eom|><|start|>assistant";
const PREAMBLE: &str = " to=commentary<|message|>Checking both.<|eom|><|start|>assistant";

fn call(city: &str) -> String {
    format!(
        " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
         <atem:parameter name=\"city\">{city}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    )
}

#[test]
fn messages_are_read_by_recipient() {
    let calls = format!("{}<|eom|><|start|>assistant{}<|eot|>", call("Paris"), call("Rome"));
    let body = |city: &str| call(city).split_once("<|message|>").unwrap().1.to_string();
    for template in [V1_0, V1_5] {
        assert_eq!(
            channels(template, &format!("{THINKING} to=user<|message|>It is sunny.<|eot|>")),
            [(channel::REASONING, "The user wants the weather.".into()), (channel::TEXT, "It is sunny.".into())]
        );
        assert_eq!(
            channels(template, &format!("{THINKING}{PREAMBLE}{calls}")),
            [
                (channel::REASONING, "The user wants the weather.".into()),
                (channel::TEXT, "Checking both.".into()),
                (channel::TOOL_CALL, body("Paris")),
                (channel::TOOL_CALL, body("Rome")),
            ]
        );
    }
    assert_eq!(
        channels(V1_5, " to=self_check.run<|message|>x<|eot|>"),
        [(channel::TOOL_CALL, "x".into())],
        "a tool whose name starts as a reserved recipient does"
    );
}

#[test]
fn a_turn_ends_at_eot_and_another_roles_message_is_not_the_models() {
    for template in [V1_0, V1_5] {
        let codec = auto(template);
        assert!(codec.turn_terminators().contains(&EOT));
        assert!(!codec.turn_terminators().contains(&200007), "<|eom|> closes a message, not the turn");
    }
    assert_eq!(
        channels(V1_5, " to=user<|message|>Hi.<|eot|><|start|>user<|message|>invented<|eot|><|start|>assistant to=user<|message|>more"),
        [(channel::TEXT, "Hi.".into())]
    );
}

#[test]
fn text_outside_any_frame_is_text() {
    // A raw completion's prompt leaves no header open.
    for text in ["Once upon a time", "to be or not to be", " to=x is an assignment", "t"] {
        let codec = auto(V1_5);
        let mut c = codec.channelizer();
        let runs = c.split(&script(&format!("{text}<|end_of_text|>")));
        assert_eq!(codec.decode(&runs[0].text), text);
        assert_eq!(runs[0].channel, channel::TEXT);
    }
    assert_eq!(channels(V1_5, "Hello there."), [(channel::TEXT, "Hello there.".into())]);
}

#[test]
fn the_atem_dialect_prompts_each_release_as_it_was_trained() {
    let (codec, kind) = superfluid_daemon::atem::atem_dialect(Arc::new(MuseTok(V1_0))).expect("1.0");
    assert_eq!(kind, "atem");
    assert!(codec.turn_terminators().contains(&EOT));
    let (codec, kind) = superfluid_daemon::atem::atem_dialect(Arc::new(MuseTok(V1_5))).expect("1.5");
    assert_eq!(kind, "template", "the ATEM codec words the prompt as 1.0 does");
    let c = &cases(GOLDENS_1_5)[0];
    let got = codec.render_prompt_structured_with(&c.messages, &c.tools, &c.kwargs).expect(&c.name);
    assert_eq!(codec.decode(&got), c.text);
}

const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"Current weather for a city.","parameters":{"type":"object","required":["city"],"properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}"#;

struct Stack {
    addr: SocketAddr,
    daemon: Arc<Daemon>,
}

impl Drop for Stack {
    fn drop(&mut self) {
        self.daemon.shutdown();
    }
}

fn stack(template: &'static str, model_writes: &str) -> Stack {
    stack_over(auto(template), model_writes)
}

fn stack_over(codec: Box<dyn TextCodec + Send + Sync>, model_writes: &str) -> Stack {
    let script = script(model_writes);
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "superfluid-muse-{}-{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let store = SessionStore::open(&dir.join("wal.log")).unwrap();
    let host = EngineHost::spawn(move || {
        let cfg = EngineConfig { scripted: script.clone(), vocab: VOCAB, ..Default::default() };
        (MockEngine::new(cfg), None)
    })
    .expect("spawn");
    let daemon = Arc::new(Daemon::new(store, host, codec, 8));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let served = Arc::clone(&daemon);
    std::thread::spawn(move || {
        let _ = openai::serve_blocking(listener, served, "muse".into());
    });
    Stack { addr, daemon }
}

fn post(addr: SocketAddr, path: &str, body: &serde_json::Value) -> String {
    let (status, payload) = post_any(addr, path, body);
    assert_eq!(status, 200, "{payload}");
    payload
}

/// The status and the body, whatever the status.
fn post_any(addr: SocketAddr, path: &str, body: &serde_json::Value) -> (u16, String) {
    let body = body.to_string();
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
    let status: u16 = head.split_whitespace().nth(1).and_then(|s| s.parse().ok()).expect("a status line");
    if !head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        return (status, payload.to_string());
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
    (status, out)
}

fn sse(raw: &str) -> Vec<serde_json::Value> {
    raw.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data is JSON"))
        .collect()
}

/// A chat reply, streamed or not as `body` asks, as a client reads it.
struct Reply {
    content: String,
    reasoning: String,
    calls: Vec<(String, serde_json::Value)>,
    finish: String,
}

fn reply(s: &Stack, body: &serde_json::Value) -> Reply {
    let raw = post(s.addr, "/v1/chat/completions", body);
    let args = |a: &str| serde_json::from_str(a).unwrap_or_else(|e| panic!("arguments {a:?}: {e}: {raw}"));
    if body["stream"] != true {
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let msg = &v["choices"][0]["message"];
        let text = |k: &str| msg[k].as_str().unwrap_or_default().to_string();
        let calls = msg["tool_calls"].as_array().into_iter().flatten();
        return Reply {
            content: text("content"),
            reasoning: text("reasoning_content"),
            calls: calls
                .map(|c| (c["function"]["name"].as_str().unwrap().to_string(), args(c["function"]["arguments"].as_str().unwrap())))
                .collect(),
            finish: v["choices"][0]["finish_reason"].as_str().unwrap_or_default().to_string(),
        };
    }
    let events = sse(&raw);
    let text = |k: &str| -> String { events.iter().filter_map(|e| e["choices"][0]["delta"][k].as_str()).collect() };
    let entries: Vec<&serde_json::Value> =
        events.iter().filter_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array()).flatten().collect();
    let mut calls = Vec::new();
    for i in 0.. {
        let of: Vec<_> = entries.iter().filter(|e| e["index"] == i).collect();
        let Some(first) = of.first() else { break };
        let written: String = of.iter().filter_map(|e| e["function"]["arguments"].as_str()).collect();
        calls.push((first["function"]["name"].as_str().unwrap_or_default().to_string(), args(&written)));
    }
    Reply {
        content: text("content"),
        reasoning: text("reasoning_content"),
        calls,
        finish: events.iter().rev().find_map(|e| e["choices"][0]["finish_reason"].as_str()).unwrap_or_default().to_string(),
    }
}

fn chat_body(stream: bool) -> serde_json::Value {
    serde_json::json!({
        "model": "muse", "max_tokens": 1024, "temperature": 0, "stream": stream,
        "tools": [serde_json::from_str::<serde_json::Value>(WEATHER).unwrap()],
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
    })
}

fn chat(s: &Stack, body: &serde_json::Value) -> serde_json::Value {
    serde_json::from_str(&post(s.addr, "/v1/chat/completions", body)).unwrap()
}

fn args_of(call: &serde_json::Value) -> serde_json::Value {
    serde_json::from_str(call["function"]["arguments"].as_str().expect("arguments is a string")).unwrap()
}

#[test]
fn an_answer_comes_back_with_its_reasoning_apart() {
    for template in [V1_0, V1_5] {
        // No eos: what follows <|eot|> is not the turn's.
        let s = stack(template, &format!("{THINKING} to=user<|message|>It is sunny.<|eot|><|start|>user<|message|>more"));
        let v = chat(&s, &chat_body(false));
        let msg = &v["choices"][0]["message"];
        assert_eq!(msg["reasoning_content"], "The user wants the weather.", "{msg}");
        assert_eq!(msg["content"], "It is sunny.", "{msg}");
        assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
    }
}

#[test]
fn calls_come_back_as_tool_calls() {
    for template in [V1_0, V1_5] {
        let s = stack(template, &format!("{THINKING}{}<|eom|><|start|>assistant{}<|eot|>", call("Paris"), call("Rome")));
        let v = chat(&s, &chat_body(false));
        let msg = &v["choices"][0]["message"];
        let calls = msg["tool_calls"].as_array().unwrap_or_else(|| panic!("no tool_calls: {msg}"));
        assert_eq!(calls.len(), 2, "{msg}");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(args_of(&calls[0]), serde_json::json!({"city": "Paris"}));
        assert_eq!(args_of(&calls[1]), serde_json::json!({"city": "Rome"}));
        assert_eq!(msg["reasoning_content"], "The user wants the weather.", "{msg}");
        assert_eq!(msg["content"].as_str().unwrap_or_default(), "", "{msg}");
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
    }
}

#[test]
fn commentary_before_a_call_is_content() {
    let s = stack(V1_5, &format!("{THINKING}{PREAMBLE}{}<|eot|>", call("Paris")));
    let v = chat(&s, &chat_body(false));
    let msg = &v["choices"][0]["message"];
    assert_eq!(msg["content"], "Checking both.", "{msg}");
    assert_eq!(msg["tool_calls"].as_array().map(Vec::len), Some(1), "{msg}");
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
}

#[test]
fn a_declared_string_stays_a_string() {
    let s = stack(V1_5, &format!("{}<|eot|>", call("90210")));
    let v = chat(&s, &chat_body(false));
    assert_eq!(args_of(&v["choices"][0]["message"]["tool_calls"][0]), serde_json::json!({"city": "90210"}), "{v}");
}

#[test]
fn a_stream_keeps_the_frame_out_of_every_field() {
    let s = stack(V1_5, &format!("{THINKING}{PREAMBLE}{}<|eom|><|start|>assistant{}<|eot|>", call("Paris"), call("Rome")));
    let raw = post(s.addr, "/v1/chat/completions", &chat_body(true));
    let events = sse(&raw);
    let field = |k: &str| -> String { events.iter().filter_map(|e| e["choices"][0]["delta"][k].as_str()).collect() };
    assert_eq!(field("reasoning_content"), "The user wants the weather.", "{raw}");
    assert_eq!(field("content"), "Checking both.", "{raw}");
    let entries: Vec<&serde_json::Value> =
        events.iter().filter_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array()).flatten().collect();
    for (i, city) in [(0, "Paris"), (1, "Rome")] {
        let of: Vec<_> = entries.iter().filter(|e| e["index"] == i).collect();
        assert_eq!(of[0]["function"]["name"], "get_weather", "{raw}");
        let args: String = of.iter().filter_map(|e| e["function"]["arguments"].as_str()).collect();
        assert_eq!(serde_json::from_str::<serde_json::Value>(&args).unwrap(), serde_json::json!({"city": city}), "{raw}");
    }
    let fin = events.iter().rev().find_map(|e| e["choices"][0]["finish_reason"].as_str());
    assert_eq!(fin, Some("tool_calls"), "{raw}");
}

#[test]
fn a_forced_call_comes_back_as_a_tool_call() {
    for template in [V1_0, V1_5] {
        for before in ["", THINKING] {
            let s = stack(template, &format!("{before}{}<|eot|>", call("Paris")));
            let mut body = chat_body(false);
            body["tool_choice"] = serde_json::json!({"type": "function", "function": {"name": "get_weather"}});
            let v = chat(&s, &body);
            let msg = &v["choices"][0]["message"];
            let calls = msg["tool_calls"].as_array().unwrap_or_else(|| panic!("no tool_calls: {msg}"));
            assert_eq!(calls.len(), 1, "{msg}");
            assert_eq!(args_of(&calls[0]), serde_json::json!({"city": "Paris"}));
            assert_eq!(msg["content"].as_str().unwrap_or_default(), "", "{msg}");
        }
    }
}

#[test]
fn anthropic_messages_returns_thinking_text_and_tool_use() {
    let s = stack(V1_5, &format!("{THINKING}{PREAMBLE}{}<|eot|>", call("Paris")));
    let body = serde_json::json!({
        "model": "muse", "max_tokens": 1024,
        "tools": [{"name": "get_weather", "description": "d", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
    });
    let v: serde_json::Value = serde_json::from_str(&post(s.addr, "/v1/messages", &body)).unwrap();
    let blocks = v["content"].as_array().expect("content blocks");
    let of = |t: &str| blocks.iter().find(|b| b["type"] == t).unwrap_or_else(|| panic!("no {t} block: {v}"));
    assert_eq!(of("text")["text"], "Checking both.");
    assert_eq!(of("tool_use")["name"], "get_weather");
    assert_eq!(of("tool_use")["input"], serde_json::json!({"city": "Paris"}));
    assert_eq!(v["stop_reason"], "tool_use", "{v}");
}

#[test]
fn a_call_round_trips_through_the_template() {
    for template in [V1_0, V1_5] {
        let codec = auto(template);
        let calls = channels(template, &format!("{}<|eot|>", call("Paris")));
        let (name, arguments) = codec.parse_tool_call(&calls[0].1).expect("the call parses");
        assert_eq!((name.as_str(), arguments.as_str()), ("get_weather", r#"{"city":"Paris"}"#));
        let mut asst = ChatMessage::new(role::ASSISTANT, "");
        asst.tool_calls.push(ToolCallMsg { id: "call_1".into(), name, arguments });
        let msgs = [ChatMessage::new(role::USER, "Weather in Paris?"), asst];
        let got = codec
            .render_prompt_structured_with(&msgs, &[WEATHER.to_string()], &serde_json::Map::new())
            .expect("renders");
        let text = codec.decode(&got);
        let want = format!("<|start|>assistant{}<|eot|><|start|>assistant", call("Paris"));
        assert!(text.ends_with(&want), "{text}");
    }
}

// What a review of this found.

const NOW: &str = r#"{"type":"function","function":{"name":"now","description":"The time.","parameters":{"type":"object","properties":{}}}}"#;
const WRITE: &str = r#"{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}"#;

fn with_tools(stream: bool, tools: &[&str]) -> serde_json::Value {
    let mut body = chat_body(stream);
    body["tools"] = tools.iter().map(|t| serde_json::from_str::<serde_json::Value>(t).unwrap()).collect();
    body
}

#[test]
fn a_call_the_model_did_not_close_is_not_a_tool_call() {
    let opener = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">";
    let one_of_two = format!("{opener}\n<atem:parameter name=\"city\">Paris</atem:parameter>\n");
    for template in [V1_0, V1_5] {
        for written in [opener, &one_of_two] {
            for stream in [false, true] {
                let s = stack(template, &format!("{written}<|eot|>"));
                let r = reply(&s, &chat_body(stream));
                assert_eq!(r.calls, [], "a call cut short is not one to run: {written:?}, stream {stream}");
                assert_eq!(r.finish, "stop", "{written:?}, stream {stream}");
                assert!(r.content.contains("<atem:invoke name=\"get_weather\">"), "what was written is not lost: {:?}", r.content);
            }
        }
        for stream in [false, true] {
            let closed = " to=now<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls><|eot|>";
            let r = reply(&stack(template, closed), &with_tools(stream, &[WEATHER, NOW]));
            assert_eq!(r.calls, [("now".to_string(), serde_json::json!({}))], "a closed call with no arguments, stream {stream}");
            assert_eq!(r.finish, "tool_calls");
        }
    }
}

#[test]
fn a_space_after_the_recipient_is_still_its_header() {
    for template in [V1_0, V1_5] {
        let written = " to=self <|message|>Notes.<|eom|><|start|>assistant to=user <|message|>Hi<|eot|>";
        assert_eq!(channels(template, written), [(channel::REASONING, "Notes.".into()), (channel::TEXT, "Hi".into())]);
        for stream in [false, true] {
            let r = reply(&stack(template, written), &chat_body(stream));
            assert_eq!((r.reasoning.as_str(), r.content.as_str()), ("Notes.", "Hi"), "stream {stream}");
        }
        // Text that only starts like a recipient is text once a second word follows it.
        for text in ["to=x is an assignment", " to=x  is", "to= x", " to=\nx"] {
            assert_eq!(channels(template, &format!("{text}<|end_of_text|>")), [(channel::TEXT, text.into())]);
        }
    }
}

#[test]
fn raw_text_cut_at_the_token_limit_is_kept() {
    // The script goes on past the limit: no end token flushes what is held.
    for (written, limit) in [("tomorrow", 1), ("tomorrow", 2), (" to=value and more", 9)] {
        for stream in [false, true] {
            let s = stack(V1_5, written);
            let body = serde_json::json!({"model": "muse", "prompt": "Once", "max_tokens": limit, "temperature": 0, "stream": stream});
            let raw = post(s.addr, "/v1/completions", &body);
            let chunks = if stream { sse(&raw) } else { vec![serde_json::from_str(&raw).unwrap()] };
            let text: String = chunks.iter().filter_map(|c| c["choices"][0]["text"].as_str()).collect();
            assert_eq!(text, &written[..limit], "stream {stream}: {raw}");
            let finish = chunks.iter().rev().find_map(|c| c["choices"][0]["finish_reason"].as_str());
            assert_eq!(finish, Some("length"), "{raw}");
        }
    }
}

fn calls_message(to: &str, invocations: &str) -> String {
    format!(" to={to}<|message|><atem:function_calls>\n{invocations}</atem:function_calls><|eot|>")
}

#[test]
fn a_space_before_a_line_break_does_not_merge_what_follows() {
    let params = "<atem:parameter name=\"days\">3</atem:parameter> \n<atem:parameter name=\"city\">Paris</atem:parameter>\n";
    let one = calls_message("get_weather", &format!("<atem:invoke name=\"get_weather\">\n{params}</atem:invoke>\n"));
    let two = calls_message(
        "get_weather",
        "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter> \n</atem:invoke>\n\
         <atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Rome</atem:parameter>\n</atem:invoke>\n",
    );
    for template in [V1_0, V1_5] {
        for stream in [false, true] {
            let r = reply(&stack(template, &one), &chat_body(stream));
            assert_eq!(r.calls, [("get_weather".to_string(), serde_json::json!({"days": 3, "city": "Paris"}))], "stream {stream}");
            let r = reply(&stack(template, &two), &chat_body(stream));
            assert_eq!(r.calls, [], "two invocations in a message are not one call: stream {stream}");
            assert!(r.content.contains("Rome") && r.finish == "stop", "{:?}, {}", r.content, r.finish);
        }
    }
}

#[test]
fn a_value_that_holds_the_close_tag_is_not_a_call_with_a_cut_value() {
    // A value ends at its first close tag, as the checkpoint's own response template reads it and
    // as the forced call's grammar holds it (tests/atem_grammar.rs). What goes on after it is no
    // parameter, so the message is not a call.
    let written = calls_message(
        "write",
        "<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">a.md</atem:parameter>\n\
         <atem:parameter name=\"content\">Use </atem:parameter> as a close tag</atem:parameter>\n</atem:invoke>\n",
    );
    for template in [V1_0, V1_5] {
        for stream in [false, true] {
            let r = reply(&stack(template, &written), &with_tools(stream, &[WRITE]));
            assert_eq!(r.calls, [], "stream {stream}");
            assert!(r.content.contains("as a close tag"), "what was written is not lost: {:?}", r.content);
        }
    }
}

#[test]
fn a_namespace_is_refused_and_its_functions_are_called_by_their_dotted_names() {
    type Codec = fn() -> Box<dyn TextCodec + Send + Sync>;
    let codecs: [(&str, Codec); 3] = [
        ("1.0", || auto(V1_0)),
        ("1.5", || auto(V1_5)),
        ("1.0 as --dialect atem", || superfluid_daemon::atem::atem_dialect(Arc::new(MuseTok(V1_0))).unwrap().0),
    ];
    let send = serde_json::json!({"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]});
    let namespace = serde_json::json!({"type": "namespace", "name": "mail", "description": "Mail.",
        "tools": [{"type": "function", "name": "send", "description": "Send.", "parameters": send}]});
    let function = serde_json::json!({"type": "function", "function": {"name": "mail.send", "description": "Send.", "parameters": send}});
    let written = calls_message("mail.send", "<atem:invoke name=\"mail.send\">\n<atem:parameter name=\"zip\">90210</atem:parameter>\n</atem:invoke>\n");
    for (which, codec) in codecs {
        // The chat routes take function tools. As a function named `mail`, the namespace would be
        // declared to the model as `mail.send` and held, typed and chosen as `mail`.
        for choice in [serde_json::json!("auto"), serde_json::json!("required"), serde_json::json!({"type": "function", "function": {"name": "mail.send"}})] {
            let s = stack_over(codec(), &written);
            let mut body = chat_body(false);
            body["tools"] = serde_json::json!([namespace]);
            body["tool_choice"] = choice.clone();
            let (status, payload) = post_any(s.addr, "/v1/chat/completions", &body);
            assert_eq!(status, 400, "{which}, {choice}: {payload}");
            if choice != serde_json::json!({"type": "function", "function": {"name": "mail.send"}}) {
                assert!(payload.contains("namespace") && payload.contains("mail.send"), "{which}, {choice}: {payload}");
            }
        }
        for choice in [serde_json::json!("auto"), serde_json::json!({"type": "function", "function": {"name": "mail.send"}})] {
            for stream in [false, true] {
                let mut body = chat_body(stream);
                body["tools"] = serde_json::json!([function]);
                body["tool_choice"] = choice.clone();
                let r = reply(&stack_over(codec(), &written), &body);
                assert_eq!(r.calls, [("mail.send".to_string(), serde_json::json!({"zip": "90210"}))], "{which}, {choice}, stream {stream}");
            }
        }
    }
}

#[test]
fn a_tool_named_as_a_recipient_is_refused_by_name() {
    let tool = |name: &str| format!(r#"{{"type":"function","function":{{"name":"{name}","parameters":{{"type":"object","properties":{{}}}}}}}}"#);
    type Codec = fn() -> Box<dyn TextCodec + Send + Sync>;
    let codecs: [(&str, Codec); 3] = [
        ("1.0", || auto(V1_0)),
        ("1.5", || auto(V1_5)),
        ("1.0 as --dialect atem", || superfluid_daemon::atem::atem_dialect(Arc::new(MuseTok(V1_0))).unwrap().0),
    ];
    for (which, codec) in codecs {
        for name in ["self", "user", "commentary"] {
            for choice in ["auto", "required"] {
                let s = stack_over(codec(), " to=user<|message|>Hi<|eot|>");
                let mut body = with_tools(false, &[WEATHER, &tool(name)]);
                body["tool_choice"] = choice.into();
                let (status, payload) = post_any(s.addr, "/v1/chat/completions", &body);
                assert_eq!(status, 400, "{which}, a tool named {name}, {choice}: {payload}");
                assert!(payload.contains(&format!("\\\"{name}\\\"")) && payload.contains("recipient"), "{which}: {payload}");
            }
        }
        // A name that only starts as one is a tool's.
        let s = stack_over(codec(), " to=user<|message|>Hi<|eot|>");
        let (status, payload) = post_any(s.addr, "/v1/chat/completions", &with_tools(false, &[&tool("self_check"), &tool("user.lookup")]));
        assert_eq!(status, 200, "{which}: {payload}");
    }
}
