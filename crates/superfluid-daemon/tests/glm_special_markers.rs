//! GLM's tool wire on a tokenizer that has `<arg_key>`, `</arg_key>`, `<arg_value>` and
//! `</arg_value>` as special tokens of no text, the way a GLM checkpoint's `tokenizer.json` flags
//! them. The MLX runtime is served with that tokenizer, so a call's markers reach the daemon as
//! tokens that decode to nothing.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;

use superfluid_abi::*;
use superfluid_daemon::codec::{ChatMessage, ToolCallMsg};
use superfluid_daemon::template_codec::TemplateCodec;
use superfluid_daemon::wal::role;
use superfluid_daemon::{openai, Daemon, EngineHost, SessionStore, TextCodec};
use superfluid_engine::testing::Harness;
use superfluid_engine::{Engine, EngineConfig, MockEngine, Tokenizer};
use superfluid_executor::fake::FakeConfig;
use superfluid_executor::{Executor, ExecutorConfig, FakePrimitives, Vocabulary};
use superfluid_tokenizer_hf::HfTokenizer;

const TEMPLATE: &str = include_str!("../../../tests/fixtures/chat_templates/glm_5_2.jinja");

const MARKERS: [&str; 4] = ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"];

/// Every marker GLM's vocabulary adds; all of them flagged special.
const SPECIALS: [&str; 17] = [
    "<|endoftext|>",
    "[gMASK]",
    "<sop>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<tool_response>",
    "</tool_response>",
];

/// The call of issue #231, as the model wrote it.
const BODY: &str = "read<arg_key>i</arg_key><arg_value>read</arg_value>\
                    <arg_key>path</arg_key><arg_value>deploy/sunshine.py:300-320</arg_value>";
/// The same call with its markers gone: the tool name the reporter was told does not exist.
const RUN_TOGETHER: &str = "readireadpathdeploy/sunshine.py:300-320";

fn unique() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos();
    format!("{}-{t}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
}

/// A checkpoint directory: a byte-level vocabulary of the 256 bytes, then [`SPECIALS`].
fn checkpoint() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("superfluid-glm-markers-{}", unique()));
    std::fs::create_dir_all(&dir).unwrap();
    let vocab: serde_json::Map<String, serde_json::Value> = superfluid_tokenizer_hf::byte_to_unicode()
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), serde_json::json!(i)))
        .collect();
    let added: Vec<serde_json::Value> = SPECIALS
        .iter()
        .enumerate()
        .map(|(i, s)| {
            serde_json::json!({"id": 256 + i, "content": s, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    let byte_level = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false});
    let tok = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": byte_level,
        "post_processor": null,
        "decoder": byte_level,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": [],
        },
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({"eos_token": "<|endoftext|>", "chat_template": TEMPLATE}).to_string(),
    )
    .unwrap();
    dir
}

fn tokenizer() -> Arc<HfTokenizer> {
    Arc::new(HfTokenizer::load(&checkpoint()).expect("the checkpoint's tokenizer"))
}

fn id(tok: &HfTokenizer, marker: &str) -> u32 {
    tok.special_tokens().into_iter().find(|(s, _)| s == marker).map(|(_, id)| id).expect("a marker of the vocabulary")
}

fn http(addr: std::net::SocketAddr, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, payload) = raw.split_once("\r\n\r\n").expect("header split");
    let status: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, payload.to_string())
}

const READ_TOOL: &str = r#"{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"i":{"type":"string"},"path":{"type":"string"}},"required":["path"]}}}"#;

#[test]
fn the_vocabulary_has_the_markers_as_tokens_of_no_text() {
    let tok = tokenizer();
    let codec = TemplateCodec::from_tokenizer(tok.clone()).expect("a template codec");
    assert_eq!(codec.tool_wire_kind(), "glm");
    for m in MARKERS {
        let t = id(&tok, m);
        assert!(tok.token_bytes(t).is_empty(), "{m} is special: no text of its own");
        assert_eq!(codec.tool_token_bytes(t), m.as_bytes(), "{m} keeps its text inside a call");
        assert!(codec.token_bytes(t).is_empty(), "{m} stays silent outside one");
    }
    let think = id(&tok, "<think>");
    assert!(codec.tool_token_bytes(think).is_empty(), "a marker that is not the wire's stays silent in a call too");

    let ids = tok.encode(BODY);
    for m in MARKERS {
        assert_eq!(ids.iter().filter(|&&t| t == id(&tok, m)).count(), 2, "{m} is one token each time: {ids:?}");
    }
    let text = |bytes: &dyn Fn(u32) -> Vec<u8>| String::from_utf8(ids.iter().flat_map(|&t| bytes(t)).collect()).unwrap();
    let plain = text(&|t| codec.token_bytes(t));
    assert_eq!(plain, RUN_TOGETHER);
    assert_eq!(
        codec.parse_tool_call_with(&plain, None),
        Some((RUN_TOGETHER.to_string(), "{}".to_string())),
        "without its markers the whole body reads as a name"
    );
    let kept = text(&|t| codec.tool_token_bytes(t));
    assert_eq!(kept, BODY);
    let (name, args) = codec.parse_tool_call_with(&kept, None).expect("a call");
    assert_eq!(name, "read");
    let args: serde_json::Value = serde_json::from_str(&args).unwrap();
    assert_eq!(args, serde_json::json!({"i": "read", "path": "deploy/sunshine.py:300-320"}));
}

#[test]
fn a_call_the_model_writes_comes_back_with_its_name_and_arguments() {
    let tok = tokenizer();
    // The template opens the turn in `<think>`; the model closes it and writes the call.
    let mut script = vec![id(&tok, "</think>"), id(&tok, "<tool_call>")];
    script.extend(tok.encode(BODY));
    script.push(id(&tok, "</tool_call>"));

    let dir = std::env::temp_dir().join(format!("superfluid-glm-markers-wal-{}", unique()));
    std::fs::create_dir_all(&dir).unwrap();
    let store = SessionStore::open(&dir.join("wal.log")).unwrap();
    let host = EngineHost::spawn(move || {
        let cfg = EngineConfig { scripted: script.clone(), ..Default::default() };
        (MockEngine::new(cfg), None)
    })
    .expect("spawn");
    let codec = TemplateCodec::from_tokenizer(tok).expect("a template codec");
    let daemon = Arc::new(Daemon::new(store, host, Box::new(codec), 8));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let served = Arc::clone(&daemon);
    std::thread::spawn(move || {
        let _ = openai::serve_blocking(listener, served, "mock-model".into());
    });

    let body = format!(
        r#"{{"model":"mock-model","max_tokens":512,"temperature":0,"tools":[{READ_TOOL}],
            "messages":[{{"role":"user","content":"show me lines 300 to 320"}}]}}"#
    );
    let (status, payload) = http(addr, &body);
    daemon.shutdown();
    assert_eq!(status, 200, "{payload}");
    let v: serde_json::Value = serde_json::from_str(&payload).unwrap();
    let msg = &v["choices"][0]["message"];
    let calls = msg["tool_calls"].as_array().unwrap_or_else(|| panic!("a tool call: {msg}"));
    assert_eq!(calls.len(), 1, "{msg}");
    assert_eq!(calls[0]["function"]["name"], "read", "{msg}");
    let args: serde_json::Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().expect("arguments is a string")).unwrap();
    assert_eq!(args, serde_json::json!({"i": "read", "path": "deploy/sunshine.py:300-320"}));
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
}

#[test]
fn an_earlier_call_goes_back_to_the_model_as_the_marker_tokens() {
    let tok = tokenizer();
    let codec = TemplateCodec::from_tokenizer(tok.clone()).expect("a template codec");
    let mut call = ChatMessage::new(role::ASSISTANT, "");
    call.tool_calls.push(ToolCallMsg {
        id: "call_0".into(),
        name: "read".into(),
        arguments: r#"{"i":"read","path":"deploy/sunshine.py:300-320"}"#.into(),
    });
    let mut result = ChatMessage::new(role::TOOL, "def main(): ...");
    result.tool_call_id = Some("call_0".into());
    let messages = [ChatMessage::new(role::USER, "show me lines 300 to 320"), call, result];
    let ids = codec.render_turns_structured(&messages, &[]).expect("the conversation renders");

    let open = ids.iter().position(|&t| t == id(&tok, "<tool_call>")).expect("the call's opener, one token");
    let close = ids.iter().position(|&t| t == id(&tok, "</tool_call>")).expect("the call's closer, one token");
    assert_eq!(&ids[open + 1..close], tok.encode(BODY).as_slice(), "the call as the model wrote it, markers as their ids");
}

/// The grammar vocabulary the MLX adapter hands the executor: an added token is `0xFF` and its
/// text, any other token its bytes.
fn grammar_vocabulary(tok: &HfTokenizer) -> Vocabulary {
    let specials = tok.special_tokens();
    let mut tokens: Vec<Vec<u8>> = (0..tok.vocab_size()).map(|t| tok.token_bytes(t)).collect();
    for (text, t) in &specials {
        tokens[*t as usize] = [&[0xFF][..], text.as_bytes()].concat();
    }
    Vocabulary { tokens, specials, eos: vec![tok.eos_token()] }
}

fn admits(h: &mut Harness<Executor<FakePrimitives>>, grammar: u32, tokens: &[u32]) -> bool {
    let p = h.prompt(tokens);
    let n = tokens.len() as u32;
    let admit = move |mut a: LaneAdmit| {
        a.grammar_handle = grammar;
        a.grammar_replay = n;
        a
    };
    let (plan, arena) = h.plan().admit_with(admit, 1, p).build();
    match h.engine.tick(&plan, &arena, &mut h.rings) {
        Ok(_) => {
            h.tick_ok(h.plan().retire(1, false));
            true
        }
        Err(Status::RejectIllegalCombination) => false,
        Err(s) => panic!("admit failed otherwise: {s:?}"),
    }
}

/// A tool whose arguments are numbers: the forced-call grammar the generic executor can hold
/// today (it has no translation for a GLM string value, whatever the tokenizer).
const LINES_TOOL: &str = r#"{"type":"function","function":{"name":"lines","parameters":{"type":"object","properties":{"first":{"type":"integer"},"last":{"type":"integer"}},"required":["first","last"]}}}"#;
const LINES_BODY: &str = "lines<arg_key>first</arg_key><arg_value>300</arg_value><arg_key>last</arg_key><arg_value>320</arg_value>";

#[test]
fn a_forced_call_is_held_to_the_marker_tokens() {
    let tok = tokenizer();
    let codec = TemplateCodec::from_tokenizer(tok.clone()).expect("a template codec");
    let v = grammar_vocabulary(&tok);
    let cfg = FakeConfig { vocab: v.tokens.len() as u32, eos: v.eos[0], vocabulary: Some(v), ..Default::default() };
    let mut h = Harness::with_engine(Executor::new(FakePrimitives::new(cfg), ExecutorConfig::default()));

    assert_eq!(codec.structural_tag(&[LINES_TOOL.to_string()], false), None, "a call the model chooses goes unconstrained");
    let tag = codec.structural_tag(&[LINES_TOOL.to_string()], true).expect("a forced call has a tag");
    let g = h.engine.grammar_create_structural(&tag).expect("the tag compiles against the vocabulary");

    let framed = |body: Vec<u32>| {
        let mut ids = vec![id(&tok, "<tool_call>")];
        ids.extend(body);
        ids.push(id(&tok, "</tool_call>"));
        ids
    };
    assert!(admits(&mut h, g, &framed(tok.encode(LINES_BODY))), "the call, its markers the vocabulary's tokens");
    // The same text a byte a token: what a grammar that named the markers by their text would ask for.
    let spelled: Vec<u32> = LINES_BODY.bytes().map(u32::from).collect();
    assert!(!admits(&mut h, g, &framed(spelled)), "markers spelled out in text are not the wire");
    let wrong = LINES_BODY.replace("300", "\"three hundred\"");
    assert!(!admits(&mut h, g, &framed(tok.encode(&wrong))), "a value still has to fit its schema");
}
