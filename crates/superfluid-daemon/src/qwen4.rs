//! Qwen4's chat protocol (`Qwen/Qwen4-*`), as its reference encoder
//! `encoding_qwen4.py` writes it.
//!
//! The checkpoint's Jinja template is for compatibility only (its header lists
//! what it leaves out: no anti-injection, tool-result reordering for text-only
//! runs, dict-only arguments), so this codec renders the protocol itself:
//!
//! - reasoning effort is a system turn of its own, first in the prompt
//!   (`Reasoning effort is set to high.` by default); `enable_thinking=false`
//!   means effort `off`, and the tools block joins that first system turn;
//! - every assistant turn in history is `<think>{reasoning}</think>{content}
//!   {tool calls}<|im_end|>`, tight, the reasoning and content trimmed;
//! - tool results are `tool` turns with no `<tool_response>` wrapper, reordered
//!   to the preceding assistant's call order when every id matches;
//! - the generation prompt opens the reasoning block (`<think>`), or closes it
//!   at once (`<think></think>`) with effort `off`;
//! - message text, reasoning, tool schemas and call bodies are data: their
//!   tokens never include a control token, whatever the text says.
//!
//! Each piece is tokenized on its own, as the reference encoder's segments are,
//! so the ids match the official tokenizer's `apply_chat_template` exactly.

use std::sync::Arc;

use superfluid_abi::Status;
use superfluid_engine::Tokenizer;

use crate::codec::{
    learn_delims, python_json, BundleCodec, ChatMessage, Channelizer, ContentPart, Delims, Segmenter, TextCodec,
    TurnState, S_K1, S_K2, S_NAME, S_V1, S_V2,
};
use crate::wal::{channel, role};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_O: &str = "<think>";
const THINK_C: &str = "</think>";
const TOOL_CALL_O: &str = "<tool_call>";
const TOOL_CALL_C: &str = "</tool_call>";

/// The reasoning-effort levels the protocol accepts, low to high.
pub const EFFORT_LEVELS: [&str; 4] = ["off", "low", "high", "xhigh"];

/// One rendered piece: its text and whether it is protocol framing (control
/// tokens recognized) or data (never a control token).
#[derive(Debug, Clone, PartialEq, Eq)]
struct Seg {
    text: String,
    framing: bool,
}

fn sp(segs: &mut Vec<Seg>, text: &str) {
    if !text.is_empty() {
        segs.push(Seg { text: text.to_string(), framing: true });
    }
}

fn dt(segs: &mut Vec<Seg>, text: &str) {
    if !text.is_empty() {
        segs.push(Seg { text: text.to_string(), framing: false });
    }
}

/// OpenAI's `reasoning_effort` names the protocol has no level for, as the
/// level nearest them: `none` is no reasoning, `minimal` the least, `medium`
/// rounds up as the template codec's ladders round it, `max` the most.
fn openai_effort(s: &str) -> Option<&'static str> {
    match s {
        "none" => Some("off"),
        "minimal" => Some("low"),
        "medium" => Some("high"),
        "max" => Some("xhigh"),
        _ => None,
    }
}

/// `(enable_thinking, reasoning_effort)` to the effort the prompt states, as
/// the reference encoder's `THINKING_MAPPING`; `Err` names a conflict or an
/// unknown value.
pub fn effective_effort(kwargs: &serde_json::Map<String, serde_json::Value>) -> Result<&'static str, String> {
    let thinking = match kwargs.get("enable_thinking") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Bool(b)) => Some(*b),
        Some(other) => return Err(format!("unsupported enable_thinking value: {other}, expected true, false or null")),
    };
    let effort = match kwargs.get("reasoning_effort") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => match EFFORT_LEVELS.iter().find(|l| **l == s).copied().or_else(|| openai_effort(s)) {
            Some(l) => Some(l),
            None => {
                return Err(format!(
                    "unsupported reasoning_effort value: {s:?}, expected one of {}",
                    EFFORT_LEVELS.join(", ")
                ))
            }
        },
        Some(other) => return Err(format!("unsupported reasoning_effort value: {other}")),
    };
    match (thinking, effort) {
        (None | Some(true), None) => Ok("high"),
        (None, Some(e)) => Ok(e),
        (Some(false), None | Some("off")) => Ok("off"),
        (Some(true), Some(e)) if e != "off" => Ok(e),
        (t, e) => Err(format!(
            "conflicting thinking settings: enable_thinking={} reasoning_effort={}",
            t.map_or("null".to_string(), |b| b.to_string()),
            e.unwrap_or("null")
        )),
    }
}

fn preserve_thinking(kwargs: &serde_json::Map<String, serde_json::Value>) -> Result<bool, String> {
    match kwargs.get("preserve_thinking") {
        None | Some(serde_json::Value::Null) => Ok(true),
        Some(serde_json::Value::Bool(b)) => Ok(*b),
        Some(other) => Err(format!("unsupported preserve_thinking value: {other}, expected true, false or null")),
    }
}

/// `tools` as the reference encoder normalizes them: a function tool kept, a
/// `{"function": ...}` or a bare schema wrapped as one.
fn normalize_tool(json: &str) -> Result<serde_json::Value, String> {
    let v: serde_json::Value = serde_json::from_str(json).map_err(|e| format!("tool is not JSON: {e}"))?;
    let serde_json::Value::Object(o) = &v else {
        return Err(format!("unsupported tool spec: {json}"));
    };
    if o.get("type").and_then(|t| t.as_str()) == Some("function") && o.contains_key("function") {
        return Ok(v);
    }
    let function = o.get("function").cloned().unwrap_or_else(|| v.clone());
    Ok(serde_json::json!({"type": "function", "function": function}))
}

/// A call's arguments as ordered (key, value) pairs: a JSON object, or a list
/// of objects whose items are taken in order. Anything else is refused, as the
/// reference encoder refuses it with `strict_arguments`.
fn argument_pairs(arguments: &str) -> Result<Vec<(String, serde_json::Value)>, String> {
    let s = arguments.trim();
    if s.is_empty() {
        return Ok(Vec::new());
    }
    match serde_json::from_str::<serde_json::Value>(s) {
        Ok(serde_json::Value::Object(o)) => Ok(o.into_iter().collect()),
        Ok(serde_json::Value::Array(items)) => {
            let mut pairs = Vec::new();
            for item in items {
                match item {
                    serde_json::Value::Object(o) => pairs.extend(o),
                    other => return Err(format!("list argument element must be an object, got {other}")),
                }
            }
            Ok(pairs)
        }
        Ok(other) => Err(format!("unsupported tool arguments: {other}")),
        Err(_) => Err(format!("tool arguments are not valid JSON: {arguments:?}")),
    }
}

fn value_text(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => python_json(other),
    }
}

/// The body of one `<tool_call>`: `<function=NAME>` then each argument as a
/// `<parameter=KEY>` block.
fn call_body(name: &str, pairs: &[(String, serde_json::Value)]) -> String {
    let mut body = format!("<function={name}>\n");
    for (k, v) in pairs {
        body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", value_text(v)));
    }
    body.push_str("</function>\n");
    body
}

/// Each run of `tool` messages in the order of the preceding assistant's
/// calls, matched by id; a run with an unmatched id keeps its order.
fn reorder_tool_results(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut ids: Vec<String> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let m = &messages[i];
        if m.role != role::TOOL {
            if m.role == role::ASSISTANT {
                ids = m.tool_calls.iter().map(|c| c.id.clone()).collect();
            }
            out.push(m.clone());
            i += 1;
            continue;
        }
        let start = i;
        while i < messages.len() && messages[i].role == role::TOOL {
            i += 1;
        }
        let run = &messages[start..i];
        let position = |m: &ChatMessage| -> Option<usize> {
            let id = m.tool_call_id.as_deref()?;
            ids.iter().position(|c| !c.is_empty() && c == id)
        };
        let positions: Option<Vec<usize>> = run.iter().map(position).collect();
        match positions {
            Some(pos) => {
                let mut ordered: Vec<(usize, usize, &ChatMessage)> =
                    run.iter().enumerate().map(|(off, m)| (pos[off], off, m)).collect();
                ordered.sort_by_key(|&(p, off, _)| (p, off));
                out.extend(ordered.into_iter().map(|(_, _, m)| m.clone()));
            }
            None => out.extend(run.iter().cloned()),
        }
    }
    out
}

/// The `<function=…>` / `<parameter=…>` wire, learned from this codec's own
/// rendering of a probe call as the template codec learns a template's.
fn tool_delims() -> Option<Delims> {
    let probe = |args: &[(&str, &str)]| {
        let pairs: Vec<(String, serde_json::Value)> =
            args.iter().map(|(k, v)| (k.to_string(), serde_json::Value::from(*v))).collect();
        format!("{TOOL_CALL_O}\n{}{TOOL_CALL_C}", call_body(S_NAME, &pairs))
    };
    learn_delims(&probe(&[(S_K1, S_V1), (S_K2, S_V2)]), Some(&probe(&[])), Some((TOOL_CALL_O, TOOL_CALL_C)))
}

pub struct Qwen4Codec {
    inner: BundleCodec,
    think_open: u32,
    think_close: u32,
    tool_open: u32,
    tool_close: u32,
    im_end: u32,
    delims: Delims,
}

impl Qwen4Codec {
    #[cfg(feature = "basert")]
    pub fn load(model_path: &std::path::Path) -> Result<Qwen4Codec, Status> {
        let tok = superfluid_engine_ffi::TokenizerHandle::load(model_path).map_err(|_| Status::Fatal)?;
        Self::from_tokenizer(Arc::new(tok))
    }

    /// Whether `tok` carries Qwen4's protocol: its template states the
    /// reasoning effort in a system turn and gives tool results a `tool` turn.
    pub fn detects(tok: &dyn Tokenizer) -> bool {
        let source = tok.chat_template_jinja();
        source.contains("Reasoning effort is set to ") && source.contains("<|im_start|>tool")
    }

    pub fn from_tokenizer(tok: Arc<dyn Tokenizer>) -> Result<Qwen4Codec, Status> {
        if !Self::detects(tok.as_ref()) {
            return Err(Status::Unsupported);
        }
        let inner = BundleCodec::from_tokenizer(tok);
        let one = |s: &str| -> Result<u32, Status> {
            match inner.encode(s).as_slice() {
                [t] => Ok(*t),
                _ => Err(Status::Unsupported),
            }
        };
        one(IM_START)?;
        let im_end = one(IM_END)?;
        let delims = tool_delims().ok_or(Status::Unsupported)?;
        Ok(Qwen4Codec {
            im_end,
            think_open: one(THINK_O)?,
            think_close: one(THINK_C)?,
            tool_open: one(TOOL_CALL_O)?,
            tool_close: one(TOOL_CALL_C)?,
            inner,
            delims,
        })
    }

    fn tokens(&self, segs: &[Seg]) -> Vec<u32> {
        let mut out = Vec::new();
        for s in segs {
            out.extend(if s.framing { self.inner.encode(&s.text) } else { self.inner.encode_content(&s.text) });
        }
        out
    }

    fn opener_segs(effort: &str) -> Vec<Seg> {
        let mut segs = Vec::new();
        sp(&mut segs, &format!("{IM_START}assistant\n"));
        sp(&mut segs, THINK_O);
        if effort == "off" {
            sp(&mut segs, THINK_C);
        }
        segs
    }

    fn content_segs(segs: &mut Vec<Seg>, m: &ChatMessage) {
        if m.parts.is_empty() {
            dt(segs, &m.content);
            return;
        }
        for p in &m.parts {
            match p {
                ContentPart::Text(t) => dt(segs, t),
                ContentPart::Image { .. } => sp(segs, "<|vision_start|><|image_pad|><|vision_end|>"),
                ContentPart::Audio { .. } => sp(segs, "<|audio_start|><|audio_pad|><|audio_end|>"),
            }
        }
    }

    fn tools_block(segs: &mut Vec<Seg>, tools: &[serde_json::Value]) {
        sp(
            segs,
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in tools {
            dt(segs, &python_json(t));
            sp(segs, "\n");
        }
        sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        sp(segs, &format!("{TOOL_CALL_O}\n"));
        dt(
            segs,
            "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        );
        sp(segs, TOOL_CALL_C);
    }

    fn system_segs(segs: &mut Vec<Seg>, m: &ChatMessage, tools: Option<&[serde_json::Value]>) {
        sp(segs, &format!("{IM_START}system\n"));
        let mut content = Vec::new();
        Self::content_segs(&mut content, m);
        let has_text = !content.is_empty();
        segs.extend(content);
        if let Some(tools) = tools {
            if has_text {
                sp(segs, "\n\n");
            }
            Self::tools_block(segs, tools);
        }
        sp(segs, &format!("{IM_END}\n"));
    }

    fn assistant_segs(segs: &mut Vec<Seg>, m: &ChatMessage) -> Result<(), String> {
        sp(segs, &format!("{IM_START}assistant\n"));
        let mut content = Vec::new();
        Self::content_segs(&mut content, m);
        // Trim the content's outer data text, up to the first media part.
        if let Some(first) = content.first_mut().filter(|s| !s.framing) {
            first.text = first.text.trim_start().to_string();
        }
        if let Some(last) = content.last_mut().filter(|s| !s.framing) {
            last.text = last.text.trim_end().to_string();
        }
        sp(segs, THINK_O);
        dt(segs, m.reasoning.as_deref().unwrap_or("").trim());
        sp(segs, THINK_C);
        segs.extend(content.into_iter().filter(|s| !s.text.is_empty()));
        for call in &m.tool_calls {
            let pairs = argument_pairs(&call.arguments)?;
            sp(segs, &format!("{TOOL_CALL_O}\n"));
            dt(segs, &call_body(&call.name, &pairs));
            sp(segs, TOOL_CALL_C);
        }
        sp(segs, IM_END);
        sp(segs, "\n");
        Ok(())
    }

    /// The whole conversation's pieces, the generation prompt included when
    /// `add_generation_prompt`.
    fn render_segs(
        messages: &[ChatMessage],
        tools: &[String],
        kwargs: &serde_json::Map<String, serde_json::Value>,
        add_generation_prompt: bool,
    ) -> Result<Vec<Seg>, String> {
        let effort = effective_effort(kwargs)?;
        let mut msgs = messages.to_vec();
        if !preserve_thinking(kwargs)? {
            if let Some(last_user) = msgs.iter().rposition(|m| m.role == role::USER) {
                for m in &mut msgs[..last_user] {
                    if m.role == role::ASSISTANT {
                        m.reasoning = None;
                    }
                }
            }
        }
        let mut msgs = reorder_tool_results(&msgs);
        let tools: Vec<serde_json::Value> = tools.iter().map(|t| normalize_tool(t)).collect::<Result<_, _>>()?;

        msgs.insert(0, ChatMessage::new(role::SYSTEM, format!("Reasoning effort is set to {effort}.")));

        let mut segs = Vec::new();
        for (i, m) in msgs.iter().enumerate() {
            match m.role {
                role::SYSTEM => {
                    let block = (i == 0 && !tools.is_empty()).then_some(tools.as_slice());
                    Self::system_segs(&mut segs, m, block);
                }
                role::ASSISTANT => Self::assistant_segs(&mut segs, m)?,
                role::TOOL => {
                    sp(&mut segs, &format!("{IM_START}tool\n"));
                    Self::content_segs(&mut segs, m);
                    sp(&mut segs, &format!("\n{IM_END}\n"));
                }
                _ => {
                    sp(&mut segs, &format!("{IM_START}user\n"));
                    Self::content_segs(&mut segs, m);
                    sp(&mut segs, &format!("{IM_END}\n"));
                }
            }
        }
        if add_generation_prompt {
            segs.extend(Self::opener_segs(effort));
        }
        Ok(segs)
    }

    /// The answer frame for a `response_format` schema: with reasoning on, the
    /// generation starts inside `<think>`, so the reasoning runs free up to
    /// `</think>` and the schema binds the answer after it; with effort `off`
    /// the prompt closed the block and the schema binds from the first token.
    fn answer_frame(&self, json_schema: &str, effort: &str) -> Option<String> {
        if effort == "off" {
            return None;
        }
        let schema: serde_json::Value = serde_json::from_str(json_schema).ok()?;
        let reasoning = serde_json::json!({
            "type": "tag",
            "begin": "",
            "content": { "type": "any_tokens", "exclude_tokens": [self.think_close, self.im_end] },
            "end": { "type": "token", "token": self.think_close },
        });
        let answer = serde_json::json!({ "type": "json_schema", "json_schema": schema });
        Some(
            serde_json::json!({ "type": "structural_tag", "format": { "type": "sequence", "elements": [reasoning, answer] } })
                .to_string(),
        )
    }

    fn markers(&self) -> Vec<(u32, u32, u32)> {
        vec![(self.think_open, self.think_close, channel::REASONING), (self.tool_open, self.tool_close, channel::TOOL_CALL)]
    }

    /// The text of a rendered conversation (generation prompt included), for
    /// tests and diagnostics: no tokenizer needed.
    pub fn render_text(
        messages: &[ChatMessage],
        tools: &[String],
        kwargs: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String, String> {
        Ok(Self::render_segs(messages, tools, kwargs, true)?.into_iter().map(|s| s.text).collect())
    }
}

impl TextCodec for Qwen4Codec {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }
    fn encode_content(&self, text: &str) -> Vec<u32> {
        self.inner.encode_content(text)
    }
    fn encode_pieces(&self, pieces: &[(&str, bool)]) -> Vec<u32> {
        self.inner.encode_pieces(pieces)
    }
    fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.inner.token_bytes(token)
    }
    fn marker_literal(&self, token: u32) -> String {
        self.inner.marker_literal(token)
    }
    fn chat_template_source(&self) -> Option<String> {
        self.inner.chat_template_source()
    }
    fn behavior_fingerprint(&self) -> Option<superfluid_fingerprint::BehaviorFingerprint> {
        Some(self.inner.fingerprint("qwen4", &self.markers()))
    }

    fn renders_per_message(&self) -> bool {
        false
    }

    fn render_prompt_structured(&self, messages: &[ChatMessage], tools: &[String]) -> Option<Vec<u32>> {
        self.render_prompt_structured_with(messages, tools, &serde_json::Map::new())
    }

    fn render_prompt_structured_with(
        &self,
        messages: &[ChatMessage],
        tools: &[String],
        kwargs: &serde_json::Map<String, serde_json::Value>,
    ) -> Option<Vec<u32>> {
        match Self::render_segs(messages, tools, kwargs, true) {
            Ok(segs) => Some(self.tokens(&segs)),
            Err(e) => {
                tracing::warn!("qwen4 render refused: {e}");
                None
            }
        }
    }

    fn render_prompt(&self, messages: &[(u32, String)], tools: &[String]) -> Option<Vec<u32>> {
        let msgs: Vec<ChatMessage> = messages.iter().map(|(r, t)| ChatMessage::new(*r, t.clone())).collect();
        self.render_prompt_structured(&msgs, tools)
    }

    fn template_refusal(
        &self,
        messages: &[ChatMessage],
        tools: &[String],
        kwargs: &serde_json::Map<String, serde_json::Value>,
    ) -> Option<String> {
        Self::render_segs(messages, tools, kwargs, true).err()
    }

    fn trailing_generation_prompt(
        &self,
        _messages: &[ChatMessage],
        _tools: &[String],
        kwargs: &serde_json::Map<String, serde_json::Value>,
        span: &[u32],
    ) -> usize {
        let Ok(effort) = effective_effort(kwargs) else {
            return 0;
        };
        let opener = self.tokens(&Self::opener_segs(effort));
        if span.len() > opener.len() && span.ends_with(&opener) {
            opener.len()
        } else {
            0
        }
    }

    fn generation_prefix(&self, state: TurnState) -> Option<Vec<u32>> {
        self.generation_prefix_with(state, None)
    }

    fn generation_prefix_with(&self, state: TurnState, thinking: Option<bool>) -> Option<Vec<u32>> {
        let effort = if thinking == Some(false) { "off" } else { "high" };
        let opener = self.tokens(&Self::opener_segs(effort));
        match state {
            TurnState::AfterInput => Some(opener),
            TurnState::MidTurn => None,
            TurnState::AfterFinishedTurn => {
                let mut s = self.inner.encode("\n");
                s.extend(opener);
                Some(s)
            }
        }
    }

    fn empty_think_tokens(&self) -> Option<Vec<u32>> {
        Some(vec![self.think_close])
    }

    fn supports_reasoning_effort(&self) -> bool {
        true
    }

    fn supports_enable_thinking(&self) -> bool {
        true
    }

    fn reasoning_effort_levels(&self) -> Vec<&'static str> {
        EFFORT_LEVELS.to_vec()
    }

    fn validate_template_kwargs(&self, kwargs: &serde_json::Map<String, serde_json::Value>) -> Result<(), String> {
        effective_effort(kwargs)?;
        preserve_thinking(kwargs)?;
        Ok(())
    }

    fn channel_markers(&self) -> Vec<(u32, u32, u32)> {
        self.markers()
    }

    fn channelizer(&self) -> Box<dyn Channelizer> {
        Box::new(Segmenter::new(self.markers()))
    }

    fn tool_envelope(&self) -> crate::codec::ToolEnvelope {
        crate::codec::ToolEnvelope::Json
    }

    fn tool_fragment_mode(&self) -> crate::tool_fragment::ToolFragmentMode {
        crate::tool_fragment::ToolFragmentMode::Delimited(self.delims.clone())
    }

    fn tool_call_delimiters(&self) -> Option<(String, String)> {
        Some((TOOL_CALL_O.to_string(), TOOL_CALL_C.to_string()))
    }

    fn response_format_tag(&self, json_schema: &str) -> Option<String> {
        self.answer_frame(json_schema, "high")
    }

    fn response_format_tag_for(
        &self,
        json_schema: &str,
        kwargs: &serde_json::Map<String, serde_json::Value>,
    ) -> Option<String> {
        self.answer_frame(json_schema, effective_effort(kwargs).ok()?)
    }

    fn call_grammar(&self, _tool_jsons: &[String]) -> Option<String> {
        None
    }

    fn structural_tag(&self, tool_jsons: &[String], at_least_one: bool) -> Option<String> {
        self.delims.structural_tag(tool_jsons, TOOL_CALL_O, TOOL_CALL_C, at_least_one)
    }

    fn parse_tool_call_with(&self, raw: &str, schemas: Option<&crate::codec::ToolSchemas>) -> Option<(String, String)> {
        self.delims.parse(raw, schemas).or_else(|| crate::codec::parse_json_tool_call(raw))
    }

    fn named_tool_call(&self, _raw: &str) -> Option<(String, String)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kw(v: serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn thinking_controls_follow_the_reference_mapping() {
        let ok = |v: serde_json::Value| effective_effort(&kw(v));
        assert_eq!(ok(serde_json::json!({})), Ok("high"));
        assert_eq!(ok(serde_json::json!({"enable_thinking": true})), Ok("high"));
        assert_eq!(ok(serde_json::json!({"enable_thinking": false})), Ok("off"));
        assert_eq!(ok(serde_json::json!({"reasoning_effort": "low"})), Ok("low"));
        assert_eq!(ok(serde_json::json!({"reasoning_effort": "off"})), Ok("off"));
        assert_eq!(ok(serde_json::json!({"enable_thinking": true, "reasoning_effort": "xhigh"})), Ok("xhigh"));
        assert_eq!(ok(serde_json::json!({"enable_thinking": false, "reasoning_effort": "off"})), Ok("off"));
        assert!(ok(serde_json::json!({"enable_thinking": false, "reasoning_effort": "low"})).is_err());
        assert!(ok(serde_json::json!({"enable_thinking": true, "reasoning_effort": "off"})).is_err());
        assert!(ok(serde_json::json!({"reasoning_effort": "extreme"})).is_err());
        assert!(ok(serde_json::json!({"enable_thinking": "yes"})).is_err());
    }

    #[test]
    fn openai_effort_names_take_the_nearest_level() {
        let ok = |v: serde_json::Value| effective_effort(&kw(v));
        assert_eq!(ok(serde_json::json!({"reasoning_effort": "none"})), Ok("off"));
        assert_eq!(ok(serde_json::json!({"reasoning_effort": "minimal"})), Ok("low"));
        assert_eq!(ok(serde_json::json!({"reasoning_effort": "medium"})), Ok("high"));
        assert_eq!(ok(serde_json::json!({"reasoning_effort": "max"})), Ok("xhigh"));
        assert_eq!(ok(serde_json::json!({"enable_thinking": true, "reasoning_effort": "medium"})), Ok("high"));
        assert_eq!(ok(serde_json::json!({"enable_thinking": false, "reasoning_effort": "none"})), Ok("off"));
        assert!(ok(serde_json::json!({"enable_thinking": false, "reasoning_effort": "medium"})).is_err());
    }

    #[test]
    fn arguments_take_objects_and_lists_of_objects_in_order() {
        let pairs = argument_pairs(r#"{"b": 1, "a": "x"}"#).unwrap();
        assert_eq!(pairs.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), ["b", "a"]);
        let pairs = argument_pairs(r#"[{"k": 1}, {"k": 2}]"#).unwrap();
        assert_eq!(pairs.len(), 2);
        assert!(argument_pairs("").unwrap().is_empty());
        assert!(argument_pairs("not json").is_err());
        assert!(argument_pairs("5").is_err());
    }

    #[test]
    fn call_bodies_write_non_strings_as_python_json() {
        let pairs = argument_pairs(r#"{"city": "Tokyo", "days": 2, "opts": {"k": [1, "é"]}}"#).unwrap();
        assert_eq!(
            call_body("get_weather", &pairs),
            "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n2\n</parameter>\n\
             <parameter=opts>\n{\"k\": [1, \"é\"]}\n</parameter>\n</function>\n"
        );
    }

    #[test]
    fn a_rendered_call_parses_back_through_the_learned_wire() {
        let delims = tool_delims().expect("the wire is learnable");
        let args = serde_json::json!({
            "path": "/tmp/naïve café.txt", "content": "def f():\n    return '<x>' & 1\n",
            "count": 3, "dry_run": false, "tags": ["a", "b c"], "opts": {"k": [1, 2]}
        });
        let pairs = argument_pairs(&args.to_string()).unwrap();
        let body = call_body("edit_file", &pairs);
        let (name, got) = delims.parse(&body, None).expect("parses");
        assert_eq!(name, "edit_file");
        assert_eq!(serde_json::from_str::<serde_json::Value>(&got).unwrap(), args);
    }

    #[test]
    fn a_string_argument_streams_on_the_learned_wire() {
        use crate::tool_fragment::{ToolCallStream, ToolFragmentMode};
        let delims = tool_delims().expect("the wire is learned");
        let schemas = crate::codec::ToolSchemas::of_values(&[serde_json::json!({
            "type": "function",
            "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"}
            }}}
        })]);
        let content = "#!/usr/bin/env python3\nimport tkinter as tk\n\nroot = tk.Tk()\nroot.title(\"Test </parameter> Checkers\")\n";
        let pairs = [
            ("path".to_string(), serde_json::json!("test_simple.py")),
            ("content".to_string(), serde_json::json!(content)),
            ("mode".to_string(), serde_json::json!(420)),
        ];
        // As the model writes it between the call markers.
        let body = format!("\n{}", call_body("write_file", &pairs));
        let (_, parsed) = delims.parse(&body, schemas.as_deref()).expect("the wire parses its own call");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&parsed).unwrap(),
            serde_json::json!({"path": "test_simple.py", "content": content, "mode": 420})
        );
        for step in [1, 3, 7, 16, 10_000] {
            let mut s = ToolCallStream::new(ToolFragmentMode::Delimited(delims.clone())).with_schemas(schemas.clone());
            let (mut args, mut longest, mut i) = (String::new(), 0, 0);
            while i < body.len() {
                let j = (i + step).min(body.len());
                let before = args.len();
                for d in s.feed(&body[i..j]) {
                    args.push_str(&d.arguments);
                }
                longest = longest.max(args.len() - before);
                i = j;
            }
            for d in s.finish(&parsed) {
                args.push_str(&d.arguments);
            }
            assert_eq!(args, parsed, "step {step}: the fragments are the parse's own text");
            if step <= 16 {
                assert!(longest <= 64, "step {step}: one feed sent {longest} bytes, the content was not streamed");
            }
        }
    }

    #[test]
    fn tool_results_follow_the_call_order_only_when_every_id_matches() {
        let mut asst = ChatMessage::new(role::ASSISTANT, "");
        for id in ["a", "b"] {
            asst.tool_calls.push(crate::codec::ToolCallMsg { id: id.into(), name: "f".into(), arguments: "{}".into() });
        }
        let tool = |id: Option<&str>, text: &str| {
            let mut m = ChatMessage::new(role::TOOL, text);
            m.tool_call_id = id.map(str::to_string);
            m
        };
        let msgs = vec![asst.clone(), tool(Some("b"), "B"), tool(Some("a"), "A")];
        let out = reorder_tool_results(&msgs);
        assert_eq!(out.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(), ["", "A", "B"]);
        let msgs = vec![asst, tool(Some("b"), "B"), tool(None, "?")];
        let out = reorder_tool_results(&msgs);
        assert_eq!(out.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(), ["", "B", "?"]);
    }
}
