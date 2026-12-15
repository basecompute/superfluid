//! A forced tool call whose arguments are free text, as the generic executor holds it for
//! llama.cpp and MLX: GLM's `<arg_value>…</arg_value>` and the learned XML wire's
//! `<parameter=…>` values, which the codec's structural tag writes as `any_text`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;

use superfluid_abi::*;
use superfluid_daemon::template_codec::TemplateCodec;
use superfluid_daemon::{openai, Daemon, EngineHost, SessionStore, TextCodec};
use superfluid_engine::testing::Harness;
use superfluid_engine::{Engine, Tokenizer};
use superfluid_executor::fake::FakeConfig;
use superfluid_executor::{Executor, ExecutorConfig, FakePrimitives, Vocabulary};
use superfluid_tokenizer_hf::HfTokenizer;

const GLM_TEMPLATE: &str = include_str!("../../../tests/fixtures/chat_templates/glm_5_2.jinja");
const QWEN_TEMPLATE: &str = include_str!("../../../tests/fixtures/chat_templates/qwen3_6.jinja");

const GLM_ARG_MARKERS: [&str; 4] = ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"];

/// The markers GLM's vocabulary adds beside its argument markers.
const GLM_SPECIALS: [&str; 13] = [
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
    "<tool_response>",
    "</tool_response>",
];

const QWEN_SPECIALS: [&str; 9] = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];

fn unique() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos();
    format!("{}-{t}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
}

/// A checkpoint's tokenizer: a byte-level vocabulary of the 256 bytes, then `specials`, each one
/// token flagged special.
fn tokenizer(template: &str, specials: &[&str]) -> Arc<HfTokenizer> {
    let dir: PathBuf = std::env::temp_dir().join(format!("superfluid-forced-text-{}", unique()));
    std::fs::create_dir_all(&dir).unwrap();
    let vocab: serde_json::Map<String, serde_json::Value> = superfluid_tokenizer_hf::byte_to_unicode()
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), serde_json::json!(i)))
        .collect();
    let added: Vec<serde_json::Value> = specials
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
        serde_json::json!({"eos_token": "<|endoftext|>", "chat_template": template}).to_string(),
    )
    .unwrap();
    Arc::new(HfTokenizer::load(&dir).expect("the checkpoint's tokenizer"))
}

/// GLM's tokenizer with its argument markers special tokens, as a GLM checkpoint's
/// `tokenizer.json` flags them, or left to be spelled in text.
fn glm_tokenizer(markers_are_tokens: bool) -> Arc<HfTokenizer> {
    let mut specials = GLM_SPECIALS.to_vec();
    if markers_are_tokens {
        specials.extend(GLM_ARG_MARKERS);
    }
    tokenizer(GLM_TEMPLATE, &specials)
}

fn id(tok: &HfTokenizer, marker: &str) -> u32 {
    tok.special_tokens().into_iter().find(|(s, _)| s == marker).map(|(_, id)| id).expect("a marker of the vocabulary")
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

fn executor(tok: &HfTokenizer) -> Executor<FakePrimitives> {
    let v = grammar_vocabulary(tok);
    let cfg = FakeConfig { vocab: v.tokens.len() as u32, eos: v.eos[0], vocabulary: Some(v), ..Default::default() };
    Executor::new(FakePrimitives::new(cfg), ExecutorConfig::default())
}

/// Whether the grammar takes `tokens` as the start of an output.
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

/// A codec's forced-call grammar in the executor, and what it says of a call body between the
/// vocabulary's `<tool_call>` and `</tool_call>`.
struct Forced {
    tok: Arc<HfTokenizer>,
    h: Harness<Executor<FakePrimitives>>,
    grammar: u32,
}

impl Forced {
    fn new(tok: Arc<HfTokenizer>, wire: &str, tool: &str) -> Forced {
        let codec = TemplateCodec::from_tokenizer(tok.clone()).expect("a template codec");
        assert_eq!(codec.tool_wire_kind(), wire);
        let tag = codec.structural_tag(&[tool.to_string()], true).expect("a forced call has a tag");
        assert!(tag.contains(r#""any_text""#), "the tag writes a string argument as free text: {tag}");
        let mut h = Harness::with_engine(executor(&tok));
        let grammar = h.engine.grammar_create_structural(&tag).expect("the tag compiles against the vocabulary");
        Forced { tok, h, grammar }
    }

    fn open(&mut self, body: &[u32]) -> bool {
        let mut ids = vec![id(&self.tok, "<tool_call>")];
        ids.extend(body);
        admits(&mut self.h, self.grammar, &ids)
    }

    /// The body is admitted and closes: `</tool_call>` may follow it.
    fn whole(&mut self, body: &str) -> bool {
        let mut ids = self.tok.encode(body);
        ids.push(id(&self.tok, "</tool_call>"));
        self.open(&ids)
    }

    /// The body is admitted as far as it goes.
    fn prefix(&mut self, body: &str) -> bool {
        let ids = self.tok.encode(body);
        self.open(&ids)
    }
}

const READ_TOOL: &str = r#"{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"i":{"type":"string"},"path":{"type":"string"}},"required":["path"]}}}"#;

/// The call of issue #231, as the model wrote it.
const READ_BODY: &str = "read<arg_key>i</arg_key><arg_value>read</arg_value>\
                         <arg_key>path</arg_key><arg_value>deploy/sunshine.py:300-320</arg_value>";

fn read_path(value: &str) -> String {
    format!("read<arg_key>path</arg_key><arg_value>{value}</arg_value>")
}

#[test]
fn a_glm_string_argument_runs_to_its_closing_marker_token() {
    let tok = glm_tokenizer(true);
    let mut f = Forced::new(tok.clone(), "glm", READ_TOOL);
    let ids = tok.encode(READ_BODY);
    for m in GLM_ARG_MARKERS {
        assert_eq!(ids.iter().filter(|&&t| t == id(&tok, m)).count(), 2, "{m} is one token each time: {ids:?}");
    }

    assert!(f.whole(READ_BODY), "the call, its markers the vocabulary's tokens");
    assert!(f.whole(&read_path("")), "an empty value");
    assert!(f.whole(&read_path("a\n  \"b\" <c> {d} caf\u{e9} </arg_valu </arg_key")), "a value is any text");

    // The same text a byte a token: what a grammar that named the markers by their text would ask for.
    let spelled: Vec<u32> = READ_BODY.bytes().map(u32::from).collect();
    assert!(!f.open(&spelled), "markers spelled out in text are not the wire");
    let close: Vec<u32> = "</arg_value>".bytes().map(u32::from).collect();
    let mut value = tok.encode("read<arg_key>path</arg_key><arg_value>a");
    assert!(f.open(&value));
    value.extend(&close[..close.len() - 1]);
    assert!(f.open(&value), "a value may come one byte short of spelling its closing marker");
    value.push(*close.last().unwrap());
    assert!(!f.open(&value), "and may not spell it: the call's parser would end the value there");

    assert!(!f.prefix(&(read_path("a") + "b")), "nothing but a key or the call's end follows a closed value");
    assert!(!f.prefix(&(read_path("a") + "</arg_value>")), "a value closes once");
    assert!(!f.prefix("read<arg_key>path</arg_key><arg_value>a<arg_key>"), "another marker does not belong in a value");
    assert!(!f.prefix("read<arg_key>path</arg_key><arg_value>a</tool_call>"), "the call cannot end inside a value");
    assert!(!f.prefix("read<arg_key>path</arg_key><arg_value>a<|endoftext|>"), "nor the output");
    assert!(!f.whole("read<arg_key>i</arg_key><arg_value>read</arg_value>"), "a required argument is still required");
    assert!(!f.prefix(&(read_path("a") + "</tool_call>x")), "the output ends with the call");
}

#[test]
fn a_glm_string_argument_runs_to_its_closing_text_where_the_markers_are_text() {
    let tok = glm_tokenizer(false);
    let mut f = Forced::new(tok.clone(), "glm", READ_TOOL);
    assert!(tok.encode(READ_BODY).iter().all(|&t| t < 256), "the argument markers are spelled in bytes");

    assert!(f.whole(READ_BODY));
    assert!(f.whole(&read_path("")), "an empty value");
    assert!(f.whole(&read_path("a\n  \"b\" <c> {d} caf\u{e9} </arg_valu </arg_key")), "a value is any text");

    assert!(!f.prefix(&(read_path("a") + "b")), "the value ended at its first closing marker");
    assert!(!f.prefix(&(read_path("a") + "</arg_value>")), "a value closes once");
    assert!(!f.prefix("read<arg_key>path</arg_key><arg_value>a</tool_call>"), "the call cannot end inside a value");
    assert!(!f.prefix("read<arg_key>path</arg_key><arg_value>a<|endoftext|>"), "nor the output");
    assert!(!f.whole("read<arg_key>i</arg_key><arg_value>read</arg_value>"), "a required argument is still required");
}

const WRITE_TOOL: &str = r#"{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"content":{"type":"string"},"mode":{"type":"integer"}},"required":["content"]}}}"#;

fn write_call(content: &str, rest: &str) -> String {
    format!("\n<function=write>\n<parameter=content>\n{content}\n</parameter>\n{rest}</function>\n")
}

#[test]
fn a_learned_xml_string_argument_runs_to_its_closing_text() {
    let mut f = Forced::new(tokenizer(QWEN_TEMPLATE, &QWEN_SPECIALS), "delimited", WRITE_TOOL);

    assert!(f.whole(&write_call("def main():\n    pass", "")), "a value holds newlines");
    assert!(f.whole(&write_call("a </parameter <function=x> b", "")), "and text that only looks like the wire");
    assert!(f.whole(&write_call("x", "<parameter=mode>\n420\n</parameter>\n")), "with the argument after it");
    assert!(f.whole(&write_call("", "")), "an empty value");

    assert!(!f.whole("\n<function=write>\n<parameter=content>\nx\n</function>\n"), "a value that is never closed");
    assert!(!f.whole("\n<function=write>\n</function>\n"), "a required argument is still required");
    assert!(!f.prefix("\n<function=write>\n<parameter=content>\nx</tool_call>"), "the call cannot end inside a value");
    assert!(!f.prefix(&(write_call("x", "") + "</tool_call>x")), "the output ends with the call");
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

#[test]
fn a_forced_call_with_a_string_argument_is_served() {
    let cases: [(Arc<HfTokenizer>, &str); 3] = [
        (glm_tokenizer(true), READ_TOOL),
        (glm_tokenizer(false), READ_TOOL),
        (tokenizer(QWEN_TEMPLATE, &QWEN_SPECIALS), WRITE_TOOL),
    ];
    for (tok, tool) in cases {
        let dir = std::env::temp_dir().join(format!("superfluid-forced-text-wal-{}", unique()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = SessionStore::open(&dir.join("wal.log")).unwrap();
        let engine_tok = tok.clone();
        let host = EngineHost::spawn(move || (executor(&engine_tok), None)).expect("spawn");
        let codec = TemplateCodec::from_tokenizer(tok).expect("a template codec");
        let wire = codec.tool_wire_kind();
        let daemon = Arc::new(Daemon::new(store, host, Box::new(codec), 8));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let served = Arc::clone(&daemon);
        std::thread::spawn(move || {
            let _ = openai::serve_blocking(listener, served, "mock-model".into());
        });
        let name = if tool == READ_TOOL { "read" } else { "write" };
        for choice in [r#""required""#.to_string(), format!(r#"{{"type":"function","function":{{"name":"{name}"}}}}"#)] {
            let body = format!(
                r#"{{"model":"mock-model","max_tokens":8,"temperature":0,"tools":[{tool}],"tool_choice":{choice},
                    "messages":[{{"role":"user","content":"go"}}]}}"#
            );
            let (status, payload) = http(addr, &body);
            assert_eq!(status, 200, "{wire}, tool_choice {choice}: {payload}");
        }
        daemon.shutdown();
    }
}
