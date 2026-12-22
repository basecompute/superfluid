//! ATEM's constrained outputs (`atem.rs`) as the generic executor holds them for llama.cpp and
//! MLX: the xgrammar structural tag translated to llguidance.

use superfluid_abi::*;
use superfluid_daemon::atem::{final_json_tag, forced_call_tag, AtemIds};
use superfluid_engine::testing::Harness;
use superfluid_engine::Engine;
use superfluid_executor::fake::FakeConfig;
use superfluid_executor::{Executor, ExecutorConfig, FakePrimitives, Vocabulary};

const MARKERS: [&str; 5] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"];
const THINKING: &str = " to=self<|message|>Write it, then answer.<|eom|><|start|>assistant";

fn byte_vocabulary() -> (Vocabulary, AtemIds) {
    let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut specials = Vec::new();
    for m in MARKERS {
        specials.push((m.to_string(), tokens.len() as u32));
        tokens.push([&[0xFF][..], m.as_bytes()].concat());
    }
    let eos = specials[4].1;
    let ids = AtemIds::discover(&specials, eos, "to=self <atem:function_calls>").expect("the markers");
    (Vocabulary { tokens, specials, eos: vec![ids.eot, eos] }, ids)
}

fn byte_encode(v: &Vocabulary, text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let mut rest = text.as_bytes();
    while let Some(b) = rest.first() {
        if let Some((m, id)) = v.specials.iter().find(|(m, _)| rest.starts_with(m.as_bytes())) {
            out.push(*id);
            rest = &rest[m.len()..];
        } else {
            out.push(u32::from(*b));
            rest = &rest[1..];
        }
    }
    out
}

/// Holds each text to `tag`: a turn up to the token that ends it, which a finished grammar leaves
/// to the lane and a replay does not take.
fn check(tag: impl Fn(AtemIds) -> Option<String>, admitted: &[String], refused: &[String]) {
    let (v, ids) = byte_vocabulary();
    let tag = tag(ids).expect("a tag");
    let cfg = FakeConfig { vocab: v.tokens.len() as u32, eos: v.eos[0], vocabulary: Some(v.clone()), ..Default::default() };
    let mut h = Harness::with_engine(Executor::new(FakePrimitives::new(cfg), ExecutorConfig::default()));
    let g = h.engine.grammar_create_structural(&tag).expect("the tag compiles");
    let mut admits = |text: &str| {
        let tokens = byte_encode(&v, text);
        let p = h.prompt(&tokens);
        let n = tokens.len() as u32;
        let admit = move |mut a: LaneAdmit| {
            a.grammar_handle = g;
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
    };
    for text in admitted {
        assert!(admits(text), "the tag must admit:\n{text}");
    }
    for text in refused {
        assert!(!admits(text), "the tag must refuse:\n{text}");
    }
}

fn call(to: &str, name: &str, params: &str) -> String {
    format!(" to={to}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n{params}</atem:invoke>\n</atem:function_calls>")
}

fn param(key: &str, value: &str) -> String {
    format!("<atem:parameter name=\"{key}\">{value}</atem:parameter>\n")
}

#[test]
fn a_forced_call_is_written_in_the_models_frame() {
    let tools = [
        r##"{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"mode":{"enum":["a","w"]},"lines":{"$ref":"#/$defs/lines"}},"required":["path","content"],"$defs":{"lines":{"type":"array","items":{"type":"integer"}}}}}}"##,
        r#"{"type":"function","function":{"name":"clock.now"}}"#,
    ]
    .map(String::from);
    let write = format!("{}{}", param("path", "a.md"), param("content", "# \"Hi\" & <b>é</b>\n\n{x: [1]}\n"));
    check(
        |ids| forced_call_tag(ids, &tools),
        &[
            call("write", "write", &write),
            format!("{THINKING}{}", call("write", "write", &write)),
            call("write", "write", &format!("{write}{}{}", param("mode", "w"), param("lines", "[1, 2]"))),
            call("clock.now", "clock.now", ""),
        ],
        &[
            " to=user<|message|>It is done.".into(),
            call("read", "read", &param("path", "a.md")),
            call("clock.now", "write", &write),
            call("write", "write", &param("path", "a.md")),
            call("write", "write", &format!("{write}{}", param("mode", "x"))),
            call("write", "write", &format!("{write}{}", param("lines", "one"))),
            format!("{THINKING}{THINKING}{}", call("write", "write", &write)),
            format!("{}<|eom|><|start|>assistant{}", call("clock.now", "clock.now", ""), call("clock.now", "clock.now", "")),
            write,
        ],
    );
}

#[test]
fn a_string_ends_at_its_first_close_tag_in_the_grammar_as_in_the_parser() {
    let tools = [r#"{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}"#.to_string()];
    let schemas = superfluid_daemon::codec::ToolSchemas::from_jsons(&tools);
    let write = |content: &str| call("write", "write", &format!("{}{}", param("path", "a.md"), param("content", content)));
    // What the grammar admits, the parser reads back as written.
    let held = ["", "a\n\n  b\n", "</atem:paramete", "a </atem:invoke> b", "<atem:parameter name=\"path\">x", "</atem:function_calls>\n"];
    check(|ids| forced_call_tag(ids, &tools), &held.map(write), &[]);
    for content in held {
        let written = write(content);
        let body = written.split_once("<|message|>").unwrap().1;
        let (name, args) = superfluid_daemon::codec::ToolEnvelope::Atem.parse_call(body, Some(&schemas)).expect("the call parses");
        let args: serde_json::Value = serde_json::from_str(&args).unwrap();
        assert_eq!((name.as_str(), args), ("write", serde_json::json!({"path": "a.md", "content": content})));
    }
    // A value cannot go on past a close tag: the parser would end it there.
    let cut = ["Use </atem:parameter> as a close tag", "x</atem:parameter>\ny", "</atem:parameter></atem:invoke>"];
    check(|ids| forced_call_tag(ids, &tools), &[], &cut.map(write));
}

#[test]
fn a_response_format_binds_the_answer_after_the_reasoning() {
    let schema = r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#;
    check(
        |ids| final_json_tag(ids, schema),
        &[" to=user<|message|>{\"a\": 1}".into(), format!("{THINKING} to=user<|message|>{{\"a\": 1}}")],
        &[
            "{\"a\": 1}".into(),
            " to=user<|message|>one".into(),
            " to=commentary<|message|>{\"a\": 1}".into(),
            format!("{THINKING} to=user<|message|>{{\"a\": \"x\"}}"),
        ],
    );
}
