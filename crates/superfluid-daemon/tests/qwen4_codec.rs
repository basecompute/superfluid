//! Qwen4's chat protocol against its official encoder.
//!
//! `tests/fixtures/chat_templates/qwen4_goldens.json` holds what the
//! checkpoint's own tokenizer (`encoding_qwen4.Qwen4ChatEncoder`) renders for
//! each case: the reasoning-effort system turn, thinking on / off / an effort
//! level, a user system prompt, history with reasoning, a tool round trip, and
//! a message that spells control tokens. The text is checked always; the token
//! ids need the real tokenizer (SUPERFLUID_TEST_QWEN4_TOKENIZER = a dir with
//! Qwen4's `tokenizer.json`, or the HF cache's `Qwen/Qwen4-35B-A3B`
//! `tokenizer-compat/`) and skip without it.

use std::path::PathBuf;
use std::sync::Arc;

use superfluid_daemon::codec::{auto_codec_from_tokenizer, primed_channelizer, ChatMessage, TextCodec, ToolCallMsg};
use superfluid_daemon::qwen4::Qwen4Codec;
use superfluid_daemon::wal::{channel, role};

struct Case {
    name: String,
    messages: Vec<ChatMessage>,
    tools: Vec<String>,
    kwargs: serde_json::Map<String, serde_json::Value>,
    text: String,
    ids: Vec<u32>,
}

fn cases() -> Vec<Case> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/chat_templates/qwen4_goldens.json");
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let messages = c["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    let r = match m["role"].as_str().unwrap() {
                        "system" => role::SYSTEM,
                        "assistant" => role::ASSISTANT,
                        "tool" => role::TOOL,
                        _ => role::USER,
                    };
                    let mut msg = ChatMessage::new(r, m["content"].as_str().unwrap_or(""));
                    msg.reasoning = m["reasoning_content"].as_str().map(str::to_string);
                    msg.tool_call_id = m["tool_call_id"].as_str().map(str::to_string);
                    for tc in m["tool_calls"].as_array().into_iter().flatten() {
                        msg.tool_calls.push(ToolCallMsg {
                            id: tc["id"].as_str().unwrap_or("").to_string(),
                            name: tc["function"]["name"].as_str().unwrap().to_string(),
                            arguments: tc["function"]["arguments"].as_str().unwrap().to_string(),
                        });
                    }
                    msg
                })
                .collect();
            Case {
                name: c["name"].as_str().unwrap().to_string(),
                messages,
                tools: c["tools"].as_array().unwrap().iter().map(|t| t.to_string()).collect(),
                kwargs: c["kwargs"].as_object().unwrap().clone(),
                text: c["text"].as_str().unwrap().to_string(),
                ids: c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect(),
            }
        })
        .collect()
}

#[test]
fn renders_the_official_text_for_every_case() {
    for c in cases() {
        let got = Qwen4Codec::render_text(&c.messages, &c.tools, &c.kwargs).expect(&c.name);
        assert_eq!(got, c.text, "{}", c.name);
    }
}

fn tokenizer_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SUPERFLUID_TEST_QWEN4_TOKENIZER") {
        return Some(PathBuf::from(p));
    }
    let home = std::env::var("HOME").ok()?;
    let snaps = PathBuf::from(home).join(".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots");
    std::fs::read_dir(snaps)
        .ok()?
        .flatten()
        .map(|e| e.path().join("tokenizer-compat"))
        .find(|p| p.join("tokenizer.json").is_file())
}

#[test]
fn matches_the_official_token_ids() {
    let Some(dir) = tokenizer_dir() else {
        eprintln!("SKIP: no Qwen4 tokenizer (SUPERFLUID_TEST_QWEN4_TOKENIZER)");
        return;
    };
    let tok = Arc::new(superfluid_tokenizer_hf::HfTokenizer::load(&dir).expect("Qwen4 tokenizer"));
    let (codec, kind) = auto_codec_from_tokenizer(tok);
    assert_eq!(kind, "qwen4", "auto picks the Qwen4 codec");
    assert!(codec.supports_reasoning_effort() && codec.supports_enable_thinking());
    assert_eq!(codec.reasoning_effort_levels(), ["off", "low", "high", "xhigh"]);
    let control = |ids: &[u32]| -> Vec<u32> { ids.iter().copied().filter(|&t| t >= 248044).collect() };
    for c in cases() {
        let got = codec.render_prompt_structured_with(&c.messages, &c.tools, &c.kwargs).expect(&c.name);
        if c.name == "injection" {
            // Message text never becomes a control token. (The plain BPE of a
            // spelled-out control token can split differently from tiktoken's:
            // superfluid's plain encoding cuts the literal to defuse it.)
            assert_eq!(control(&got), control(&c.ids), "injection: the same control tokens, none from the text");
            continue;
        }
        assert_eq!(got, c.ids, "{}: {:?}", c.name, codec.decode(&got));

        // The generation prompt splits off whole, and generation starts in the
        // reasoning block unless thinking is off.
        let opener = codec.trailing_generation_prompt(&c.messages, &c.tools, &c.kwargs, &got);
        let off = c.text.ends_with("<think></think>");
        assert_eq!(opener, if off { 5 } else { 4 }, "{}", c.name);
        let start = primed_channelizer(codec.as_ref(), &got).current_channel();
        assert_eq!(start, if off { channel::TEXT } else { channel::REASONING }, "{}", c.name);
    }
}

#[test]
fn conflicting_thinking_controls_are_refused_by_name() {
    let mut kw = serde_json::Map::new();
    kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
    kw.insert("reasoning_effort".into(), serde_json::Value::from("high"));
    let msgs = [ChatMessage::new(role::USER, "hi")];
    let err = Qwen4Codec::render_text(&msgs, &[], &kw).unwrap_err();
    assert!(err.contains("conflicting thinking settings"), "{err}");
}

/// `--dialect template`: the checkpoint's own (compatibility) Jinja through
/// minijinja, its `{% generation %}` blocks rewritten, renders the official ids.
#[test]
fn the_template_dialect_renders_the_official_ids() {
    let Some(dir) = tokenizer_dir() else {
        eprintln!("SKIP: no Qwen4 tokenizer (SUPERFLUID_TEST_QWEN4_TOKENIZER)");
        return;
    };
    let tok = Arc::new(superfluid_tokenizer_hf::HfTokenizer::load(&dir).expect("Qwen4 tokenizer"));
    let codec = superfluid_daemon::template_codec::TemplateCodec::from_tokenizer(tok).expect("Qwen4's template loads");
    assert!(codec.supports_reasoning_effort() && codec.supports_enable_thinking());
    assert_eq!(codec.tool_wire_kind(), "delimited", "learns the <function=...> wire");
    let control = |ids: &[u32]| -> Vec<u32> { ids.iter().copied().filter(|&t| t >= 248044).collect() };
    for c in cases() {
        let got = codec.render_prompt_structured_with(&c.messages, &c.tools, &c.kwargs).expect(&c.name);
        if c.name == "injection" {
            assert_eq!(control(&got), control(&c.ids), "injection: no control token from the text");
        } else {
            assert_eq!(got, c.ids, "{}: {:?}", c.name, codec.decode(&got));
        }
    }
}

/// A `response_format` schema binds the answer, not the reasoning: with
/// thinking on the generation starts inside `<think>`, so the frame lets the
/// reasoning run to `</think>` first; with effort `off` the plain schema binds.
#[test]
fn a_response_format_binds_the_answer_after_the_reasoning() {
    let Some(dir) = tokenizer_dir() else {
        eprintln!("SKIP: no Qwen4 tokenizer (SUPERFLUID_TEST_QWEN4_TOKENIZER)");
        return;
    };
    let tok = Arc::new(superfluid_tokenizer_hf::HfTokenizer::load(&dir).expect("Qwen4 tokenizer"));
    let (codec, _) = auto_codec_from_tokenizer(tok);
    let schema = r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}"#;
    let kw = |v: serde_json::Value| v.as_object().unwrap().clone();
    let think_close = codec.encode("</think>")[0];
    for on in [serde_json::json!({}), serde_json::json!({"reasoning_effort": "low"}), serde_json::json!({"reasoning_effort": "medium"})] {
        let tag = codec.response_format_tag_for(schema, &kw(on.clone())).unwrap_or_else(|| panic!("{on}: a frame"));
        let v: serde_json::Value = serde_json::from_str(&tag).unwrap();
        let els = &v["format"]["elements"];
        assert_eq!(els[0]["end"]["token"], think_close, "{on}: the reasoning ends at </think>");
        assert_eq!(els[1]["type"], "json_schema", "{on}");
        assert_eq!(els[1]["json_schema"]["required"][0], "a", "{on}");
    }
    for off in [serde_json::json!({"enable_thinking": false}), serde_json::json!({"reasoning_effort": "off"})] {
        assert!(codec.response_format_tag_for(schema, &kw(off.clone())).is_none(), "{off}: the plain schema");
    }
}
