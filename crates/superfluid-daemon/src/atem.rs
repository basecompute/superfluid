//! ATEM, Muse Glimmer's message frame. Every message of the model's turn names its recipient,
//! `<|eom|>` closes a message that another follows and `<|eot|>` closes the turn. The prompt ends
//! with `<|start|>assistant`, so what the model writes opens inside a header:
//!
//! ```text
//!  to=self<|message|>…<|eom|>
//! <|start|>assistant to=commentary<|message|>…<|eom|>
//! <|start|>assistant to=get_weather<|message|><atem:function_calls>…</atem:function_calls><|eot|>
//! ```
//!
//! `self` is the model's reasoning, `user` its answer and `commentary` (from 1.5 on) what it tells
//! the user between calls. Any other recipient is a tool.
//!
//! [`AtemIds`] and what reads it serve every release, under `--dialect template` (what `auto`
//! picks: the prompt is the model's own template). [`AtemCodec`] also writes the prompt itself, as
//! 1.0 words it; [`atem_dialect`] keeps it to models that are prompted that way.

use std::sync::Arc;

use superfluid_abi::Status;
use superfluid_engine::Tokenizer;

use crate::codec::{BundleCodec, Channelizer, Run, TextCodec, ToolSchemas, TurnState};
use crate::harmony::{declared_functions, structural, tag_text, tag_token};
use crate::wal::{channel, role};

const CALLS_OPEN: &str = "<atem:function_calls>";
const CALLS_CLOSE: &str = "</atem:function_calls>";

/// The recipients that are not tools.
const RECIPIENTS: [&str; 3] = ["self", "user", "commentary"];

/// Why a request that declares these tools cannot be served. A call is addressed to the tool by
/// name, so one named as a recipient would read as that recipient's message. And a namespace is
/// not a function: the template would declare its members to the model by their dotted names
/// while the call's grammar, its schema and the tool choice knew only the namespace's.
pub(crate) fn unservable_tool(tool_jsons: &[String]) -> Option<String> {
    tool_jsons.iter().filter_map(|t| serde_json::from_str::<serde_json::Value>(t).ok()).find_map(|tool| {
        let name = tool.get("function").unwrap_or(&tool).get("name").and_then(|n| n.as_str()).unwrap_or_default();
        if tool.get("type").and_then(|t| t.as_str()) == Some("namespace") {
            let member = tool.get("tools").and_then(|m| m.as_array()).and_then(|m| m.first());
            let member = member.map(|m| m.get("function").unwrap_or(m)).and_then(|m| m.get("name")).and_then(|n| n.as_str());
            return Some(format!(
                "tool \"{name}\" is a namespace, and this route takes function tools: declare each of its functions \
                 as a tool of its own, named as the model calls it (\"{name}.{}\"), or send the request to \
                 /v1/responses, which does so.",
                member.unwrap_or("function_name")
            ));
        }
        RECIPIENTS.contains(&name).then(|| {
            format!(
                "tool name \"{name}\" is a message recipient in this model's chat format (\"self\", \"user\" and \
                 \"commentary\" are): a call to it would read as that message. Rename the tool."
            )
        })
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtemIds {
    pub start: u32,
    pub message: u32,
    /// Closes a message; the turn goes on.
    pub eom: u32,
    /// Closes the turn.
    pub eot: u32,
    /// The tokenizer's eos, which can end the turn in place of `eot`.
    pub eos: u32,
}

impl AtemIds {
    /// The frame's tokens, where `source` (the chat template) frames messages with them.
    pub fn discover(specials: &[(String, u32)], eos: u32, source: &str) -> Option<AtemIds> {
        if !source.contains(CALLS_OPEN) || !source.contains("to=self") {
            return None;
        }
        let find = |name: &str| specials.iter().find(|(s, _)| s == name).map(|(_, i)| *i);
        Some(AtemIds {
            start: find("<|start|>")?,
            message: find("<|message|>")?,
            eom: find("<|eom|>")?,
            eot: find("<|eot|>")?,
            eos,
        })
    }

    /// The reasoning message a constrained turn may open with, up to the next message's recipient.
    fn optional_thinking(&self) -> serde_json::Value {
        let markers = [self.start, self.message, self.eom, self.eot, self.eos];
        serde_json::json!({ "type": "optional", "content": { "type": "sequence", "elements": [
            tag_text(" to=self"),
            { "type": "tag", "begin": tag_token(self.message),
              "content": { "type": "any_tokens", "exclude_tokens": markers },
              "end": tag_token(self.eom) },
            tag_token(self.start),
            tag_text("assistant"),
        ]}})
    }
}

/// One call to one of the declared tools, after the model's reasoning if it writes any.
pub fn forced_call_tag(ids: AtemIds, tool_jsons: &[String]) -> Option<String> {
    let mut calls: Vec<serde_json::Value> = declared_functions(tool_jsons)?
        .into_iter()
        .map(|(name, params)| {
            serde_json::json!({ "type": "sequence", "elements": [
                tag_text(&format!(" to={name}")),
                tag_token(ids.message),
                tag_text(CALLS_OPEN),
                crate::codec::atem_call_body_format(&name, &params),
                tag_text(CALLS_CLOSE),
            ]})
        })
        .collect();
    let call = if calls.len() == 1 { calls.remove(0) } else { serde_json::json!({ "type": "or", "elements": calls }) };
    Some(structural(vec![ids.optional_thinking(), call]))
}

/// An answer to the user held to `json_schema`, after the model's reasoning if it writes any.
pub fn final_json_tag(ids: AtemIds, json_schema: &str) -> Option<String> {
    let schema: serde_json::Value = serde_json::from_str(json_schema).ok()?;
    Some(structural(vec![
        ids.optional_thinking(),
        tag_text(" to=user"),
        tag_token(ids.message),
        serde_json::json!({ "type": "json_schema", "json_schema": schema }),
    ]))
}

/// `--dialect atem`: [`AtemCodec`] for a model prompted as Muse Glimmer 1.0 is. A later one, whose
/// template also declares the `commentary` recipient, words its system turn differently, so its
/// own template writes the prompt.
pub fn atem_dialect(
    tok: Arc<dyn Tokenizer>,
) -> Result<(Box<dyn TextCodec + Send + Sync>, &'static str), Status> {
    let atem = AtemCodec::from_tokenizer(Arc::clone(&tok))?;
    if tok.chat_template_jinja().contains("\"commentary\"") {
        let codec = crate::template_codec::TemplateCodec::from_tokenizer(tok)?;
        return Ok((Box::new(codec), "template"));
    }
    Ok((Box::new(atem), "atem"))
}

pub struct AtemCodec {
    inner: BundleCodec,
    ids: AtemIds,
    bos: Option<u32>,
}

impl AtemCodec {
    #[cfg(feature = "basert")]
    pub fn load(model_path: &std::path::Path) -> Result<AtemCodec, Status> {
        let tok = superfluid_engine_ffi::TokenizerHandle::load(model_path).map_err(|_| Status::Fatal)?;
        Self::from_tokenizer(Arc::new(tok))
    }

    pub fn from_tokenizer(tok: Arc<dyn Tokenizer>) -> Result<AtemCodec, Status> {
        let inner = BundleCodec::from_tokenizer(tok);
        let bos = inner.tokenizer().bos_token();
        let one = |s: &str| -> Result<u32, Status> {
            let mut t = inner.encode(s);
            if bos.is_some() && t.first() == bos.as_ref() {
                t.remove(0);
            }
            if t.len() == 1 {
                Ok(t[0])
            } else {
                Err(Status::Unsupported)
            }
        };
        Ok(AtemCodec {
            ids: AtemIds {
                start: one("<|start|>")?,
                message: one("<|message|>")?,
                eom: one("<|eom|>")?,
                eot: one("<|eot|>")?,
                eos: inner.tokenizer().eos_token(),
            },
            bos,
            inner,
        })
    }

    fn enc(&self, text: &str) -> Vec<u32> {
        let mut t = self.inner.encode(text);
        if self.bos.is_some() && t.first() == self.bos.as_ref() {
            t.remove(0);
        }
        t
    }

    fn enc_content(&self, text: &str) -> Vec<u32> {
        let mut t = self.inner.encode_content(text);
        if self.bos.is_some() && t.first() == self.bos.as_ref() {
            t.remove(0);
        }
        t
    }

    fn enc_pieces(&self, pieces: &[(&str, bool)]) -> Vec<u32> {
        let mut t = self.inner.encode_pieces(pieces);
        if self.bos.is_some() && t.first() == self.bos.as_ref() {
            t.remove(0);
        }
        t
    }

    fn turn(&self, header: &[(&str, bool)], body: &[(&str, bool)]) -> Vec<u32> {
        let mut span = vec![self.ids.start];
        span.extend(self.enc_pieces(header));
        span.push(self.ids.message);
        span.extend(self.enc_pieces(body));
        span.push(self.ids.eot);
        span
    }

    fn system_tail(&self, tool_jsons: &[String]) -> String {
        let mut body = String::new();
        body.push_str("\n\nReasoning strength: high.");
        let mut namespaces: Vec<String> = Vec::new();
        if !tool_jsons.is_empty() {
            body.push_str("\n\n");
            body.push_str(&render_tool_defs(tool_jsons, &mut namespaces));
        }
        body.push_str("\n\n# Valid recipients: \"self\"");
        for ns in &namespaces {
            body.push_str(&format!(", \"{ns}.*\""));
        }
        body.push_str(", \"user\".");
        body
    }
}

fn render_tool_defs(tool_jsons: &[String], namespaces: &mut Vec<String>) -> String {
    let mut s = String::new();
    s.push_str(
        "In this environment you have access to a set of tools you can use to answer \
         the user's question.\n\n",
    );
    s.push_str(
        "You can invoke a function by writing a \"<atem:function_calls>\" block like \
         the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n\
         <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n\
         </atem:invoke>\n</atem:function_calls>\n\n",
    );
    s.push_str(
        "String and scalar parameters should be specified as is, while lists and objects \
         should use JSON format. Note that spaces for string values are not stripped. The \
         output is not expected to be valid XML and is parsed with regular expressions.\n",
    );
    s.push_str("Here are the functions available in JSONSchema format:\n");
    s.push_str("// Tool metadata\n");
    let tools: Vec<serde_json::Value> = tool_jsons
        .iter()
        .filter_map(|t| serde_json::from_str::<serde_json::Value>(t).ok())
        .map(|t| t.get("function").cloned().unwrap_or(t))
        .collect();
    for t in &tools {
        if let Some(name) = t.get("name").and_then(|n| n.as_str()) {
            let ns = name.split('.').next().unwrap_or(name).to_string();
            if !namespaces.contains(&ns) {
                namespaces.push(ns);
            }
        }
    }
    for ns in namespaces.iter() {
        s.push_str(&format!(
            "{{\"name\": {}, \"description\": \"\"}}\n",
            serde_json::json!(ns)
        ));
    }
    s.push_str("// Function schemas");
    for t in &tools {
        let name = t.get("name").cloned().unwrap_or(serde_json::json!(""));
        let desc = t
            .get("description")
            .cloned()
            .unwrap_or(serde_json::json!(""));
        let params = t
            .get("parameters")
            .cloned()
            .unwrap_or(serde_json::json!({}));
        s.push_str(&format!(
            "\n{{\"name\": {name}, \"description\": {desc}, \"parameters\": {params}}}"
        ));
    }
    s.push_str("\n\nHere's an example of how to call a function in the tool set:\n");
    s.push_str(
        "(If the tool namespace is not specified, invoke the function directly as \
         `example_function_name` rather than `example_tool_name.example_function_name`)\n\n",
    );
    s.push_str("to=example_tool_name.example_function_name\n\n");
    s.push_str(
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n\
         <atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
         <atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n\
         that can span\n\"multiple\" lines\n</atem:parameter>\n\
         </atem:invoke>\n</atem:function_calls>",
    );
    s
}

pub fn render_atem_for_test(name: &str, arguments: &str) -> String {
    render_atem(name, arguments)
}

fn render_atem(name: &str, arguments: &str) -> String {
    render_atem_pieces(name, arguments).into_iter().map(|(s, _)| s).collect()
}

type Pieces<'a, const N: usize> = [(&'a str, bool); N];

fn tool_result_pieces<'a>(name: &'a str, content: &'a str) -> (Pieces<'a, 2>, Pieces<'a, 5>) {
    (
        [("tool ", false), (name, true)],
        [
            ("<tool_output name=\"", false),
            (name, true),
            ("\">\n", false),
            (content, true),
            ("\n</tool_output>", false),
        ],
    )
}

fn render_atem_pieces(name: &str, arguments: &str) -> Vec<(String, bool)> {
    let mut p: Vec<(String, bool)> = vec![
        ("<atem:function_calls>\n<atem:invoke name=\"".to_string(), false),
        (name.to_string(), true),
        ("\">\n".to_string(), false),
    ];
    if let Ok(serde_json::Value::Object(args)) = serde_json::from_str(arguments) {
        for (k, v) in args {
            p.push(("<atem:parameter name=\"".to_string(), false));
            p.push((k, true));
            p.push(("\">".to_string(), false));
            let value = match v {
                serde_json::Value::Bool(true) => "true".to_string(),
                serde_json::Value::Bool(false) => "false".to_string(),
                serde_json::Value::Null => "null".to_string(),
                serde_json::Value::String(v) => v,
                serde_json::Value::Number(n) => n.to_string(),
                other => other.to_string(),
            };
            p.push((value, true));
            p.push(("</atem:parameter>\n".to_string(), false));
        }
    }
    p.push(("</atem:invoke>\n</atem:function_calls>".to_string(), false));
    p
}

impl TextCodec for AtemCodec {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.enc(text)
    }
    fn encode_content(&self, text: &str) -> Vec<u32> {
        self.enc_content(text)
    }
    fn encode_pieces(&self, pieces: &[(&str, bool)]) -> Vec<u32> {
        self.enc_pieces(pieces)
    }
    fn chat_template_source(&self) -> Option<String> {
        self.inner.chat_template_source()
    }
    fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.inner.token_bytes(token)
    }
    fn marker_literal(&self, token: u32) -> String {
        self.inner.marker_literal(token)
    }

    fn stream_prologue(&self) -> Vec<u32> {
        self.bos.into_iter().collect()
    }

    fn render_message(&self, msg_role: u32, text: &str) -> Option<Vec<u32>> {
        match msg_role {
            role::SYSTEM => {
                let tail = self.system_tail(&[]);
                Some(self.turn(&[("system", false)], &[(text, true), (&tail, false)]))
            }
            role::USER => Some(self.turn(&[("user", false)], &[(text, true)])),
            role::ASSISTANT => Some(self.turn(&[("assistant to=user", false)], &[(text, true)])),
            _ => None,
        }
    }

    fn render_turn_with_tokens(
        &self,
        msg_role: u32,
        pre_text: &str,
        inner: &[u32],
        post_text: &str,
    ) -> Option<Vec<u32>> {
        let header = match msg_role {
            role::SYSTEM => "system",
            role::USER => "user",
            role::ASSISTANT => "assistant to=user",
            _ => return None,
        };
        let mut span = vec![self.ids.start];
        span.extend(self.enc(header));
        span.push(self.ids.message);
        if !pre_text.is_empty() {
            span.extend(self.enc_content(pre_text));
        }
        span.extend_from_slice(inner);
        if !post_text.is_empty() {
            span.extend(self.enc_content(post_text));
        }
        span.push(self.ids.eot);
        Some(span)
    }

    fn generation_prefix(&self, state: TurnState) -> Option<Vec<u32>> {
        match state {
            TurnState::AfterInput | TurnState::AfterFinishedTurn => {
                let mut s = vec![self.ids.start];
                s.extend(self.enc("assistant"));
                Some(s)
            }
            TurnState::MidTurn => None,
        }
    }

    fn channel_markers(&self) -> Vec<(u32, u32, u32)> {
        Vec::new()
    }

    fn render_system_with_tools(
        &self,
        system: Option<&str>,
        tool_jsons: &[String],
    ) -> Option<Vec<u32>> {
        if unservable_tool(tool_jsons).is_some() {
            return None;
        }
        let content = system.map(str::to_string).unwrap_or_else(|| {
            "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.".to_string()
        });
        let tail = self.system_tail(tool_jsons);
        Some(self.turn(&[("system", false)], &[(&content, true), (&tail, false)]))
    }

    fn template_refusal(
        &self,
        _messages: &[crate::codec::ChatMessage],
        tools: &[String],
        _kwargs: &serde_json::Map<String, serde_json::Value>,
    ) -> Option<String> {
        unservable_tool(tools)
    }

    fn render_tool_result(&self, name: &str, content: &str) -> Option<Vec<u32>> {
        let (header, body) = tool_result_pieces(name, content);
        Some(self.turn(&header, &body))
    }

    fn render_assistant_with_tool_calls(
        &self,
        _content: &str,
        calls: &[(String, String)],
    ) -> Option<Vec<u32>> {
        let mut span = Vec::new();
        for (i, (name, args)) in calls.iter().enumerate() {
            span.push(self.ids.start);
            span.extend(self.enc_pieces(&[("assistant to=", false), (name, true)]));
            span.push(self.ids.message);
            let body = render_atem_pieces(name, args);
            let body: Vec<(&str, bool)> = body.iter().map(|(s, c)| (s.as_str(), *c)).collect();
            span.extend(self.enc_pieces(&body));
            span.push(if i + 1 == calls.len() {
                self.ids.eot
            } else {
                self.ids.eom
            });
        }
        Some(span)
    }

    fn channelizer(&self) -> Box<dyn Channelizer> {
        Box::new(AtemChannelizer::new(self.inner.tokenizer(), self.ids))
    }

    fn tool_envelope(&self) -> crate::codec::ToolEnvelope {
        crate::codec::ToolEnvelope::Atem
    }

    fn tool_call_delimiters(&self) -> Option<(String, String)> {
        Some((CALLS_OPEN.to_string(), CALLS_CLOSE.to_string()))
    }

    fn structural_tag(&self, tool_jsons: &[String], at_least_one: bool) -> Option<String> {
        if at_least_one {
            return forced_call_tag(self.ids, tool_jsons);
        }
        self.tool_envelope().structural_tag(tool_jsons, CALLS_OPEN, CALLS_CLOSE, false)
    }

    fn response_format_tag(&self, json_schema: &str) -> Option<String> {
        final_json_tag(self.ids, json_schema)
    }

    fn turn_terminators(&self) -> Vec<u32> {
        vec![self.ids.eot]
    }

    fn behavior_fingerprint(&self) -> Option<superfluid_fingerprint::BehaviorFingerprint> {
        Some(superfluid_fingerprint::BehaviorFingerprint {
            codec_id: "atem".into(),
            codec_version: 2,
            tokenizer_hash: self.inner.fingerprint("atem", &[]).tokenizer_hash,
            marker_digest: superfluid_fingerprint::BehaviorFingerprint::marker_digest_of(&[
                (self.ids.start, self.ids.message, 0),
                (self.ids.eom, self.ids.eot, 0),
            ]),
            sampling_impl_version: 1,
            block_projection_version: crate::codec::MODEL_VISIBILITY_VERSION,
            grammar_version: 0,
            speculation: None,
        })
    }
}

/// The one call of a message, its values read as the tool declares them: a value is written bare,
/// so only the schema tells the string `90210` from the number.
///
/// A value ends at its first close tag, as the checkpoint's own response template reads one and
/// as the forced call's grammar holds one (`codec::atem_call_body_format`): one reading, so no
/// spacing after a value can fold the next parameter, or the next invocation, into it.
pub(crate) fn parse_atem_call(raw: &str, schemas: Option<&ToolSchemas>) -> Option<(String, String)> {
    const INVOKE: &str = "<atem:invoke name=\"";
    const PARAMETER: &str = "<atem:parameter name=\"";
    const PARAMETER_CLOSE: &str = "</atem:parameter>";
    let (_, body) = raw.split_once(INVOKE)?;
    let (name, mut rest) = body.split_once("\">")?;
    let root = schemas.and_then(|s| s.params(name)).unwrap_or(&serde_json::Value::Null);
    let mut args = serde_json::Map::new();
    while let Some(param) = rest.trim_start().strip_prefix(PARAMETER) {
        let (key, value) = param.split_once("\">")?;
        let (value, after) = value.split_once(PARAMETER_CLOSE)?;
        let prop = schemas.and_then(|s| s.property(name, key));
        args.insert(key.to_string(), crate::codec::glm_value(value, prop, root));
        rest = after;
    }
    // The model closed the invocation: one it stopped inside is not a call to run. Left over is
    // the frame's close and nothing else: a second call is not this call's, nor is what a value
    // went on to say after its close tag.
    let rest = rest.trim_start().strip_prefix("</atem:invoke>")?.trim_start();
    let rest = rest.strip_prefix(CALLS_CLOSE).unwrap_or(rest);
    rest.trim().is_empty().then(|| (name.to_string(), serde_json::Value::Object(args).to_string()))
}

enum State {
    /// The output's start. The prompt left a header open, but a raw completion's did not: the
    /// tokens are held until they read as a recipient or as plain text.
    Open { header: Vec<u8>, held: Vec<u32> },
    /// After `<|start|>`, up to `<|message|>`: the role and the recipient.
    Header(Vec<u8>),
    Body(u32),
    /// After a closed message, before the next `<|start|>`.
    Between,
    /// Another role's message: the model's turn is over, and nothing after is its output.
    Over,
}

pub struct AtemChannelizer {
    tok: Arc<dyn Tokenizer>,
    ids: AtemIds,
    state: State,
}

impl AtemChannelizer {
    pub fn new(tok: Arc<dyn Tokenizer>, ids: AtemIds) -> AtemChannelizer {
        AtemChannelizer { tok, ids, state: State::Open { header: Vec::new(), held: Vec::new() } }
    }

    fn body_for(header: &[u8]) -> State {
        let header = String::from_utf8_lossy(header);
        let mut words = header.split_whitespace().peekable();
        if words.peek().is_some_and(|w| *w != "assistant" && !w.starts_with("to=")) {
            return State::Over;
        }
        State::Body(match words.find_map(|w| w.strip_prefix("to=")) {
            Some("self") => channel::REASONING,
            Some("") | None => channel::TEXT,
            Some(to) if RECIPIENTS.contains(&to) => channel::TEXT,
            Some(_) => channel::TOOL_CALL,
        })
    }

    /// Whether `header` is a recipient, or may still become one: `to=` and one word, with nothing
    /// after the word but the spaces a model may leave before `<|message|>`.
    fn may_name_a_recipient(header: &[u8]) -> bool {
        let header = header.trim_ascii_start();
        match header.strip_prefix(b"to=") {
            Some(rest) => {
                let word = rest.iter().position(u8::is_ascii_whitespace).unwrap_or(rest.len());
                (word > 0 || rest.is_empty()) && rest[word..].iter().all(u8::is_ascii_whitespace)
            }
            None => b"to=".starts_with(header),
        }
    }
}

impl Channelizer for AtemChannelizer {
    fn split(&mut self, tokens: &[u32]) -> Vec<Run> {
        let mut out: Vec<Run> = Vec::new();
        let mut span: Vec<u32> = Vec::new();
        let mut text: Vec<u32> = Vec::new();
        for &t in tokens {
            if matches!(self.state, State::Over) {
                span.push(t);
                continue;
            }
            if t == self.ids.start {
                if let (State::Open { held, .. }, true) = (&mut self.state, text.is_empty()) {
                    text = std::mem::take(held);
                }
                if !span.is_empty() || !text.is_empty() {
                    let channel = self.current_channel();
                    out.push(Run { span: std::mem::take(&mut span), text: std::mem::take(&mut text), channel, closes: false });
                }
                span.push(t);
                self.state = State::Header(Vec::new());
                continue;
            }
            span.push(t);
            let ends = t == self.ids.eom || t == self.ids.eot || t == self.ids.eos;
            match &mut self.state {
                State::Open { header, .. } | State::Header(header) if t == self.ids.message => {
                    self.state = Self::body_for(header);
                }
                State::Open { held, .. } if ends => {
                    text = std::mem::take(held);
                    out.push(Run {
                        span: std::mem::take(&mut span),
                        text: std::mem::take(&mut text),
                        channel: channel::TEXT,
                        closes: true,
                    });
                    self.state = State::Between;
                }
                State::Open { header, held } => {
                    header.extend(self.tok.token_bytes(t));
                    held.push(t);
                    if !Self::may_name_a_recipient(header) {
                        text = std::mem::take(held);
                        self.state = State::Body(channel::TEXT);
                    }
                }
                State::Header(_) if ends => self.state = State::Between,
                State::Header(header) => header.extend(self.tok.token_bytes(t)),
                State::Body(ch) if ends => {
                    out.push(Run {
                        span: std::mem::take(&mut span),
                        text: std::mem::take(&mut text),
                        channel: *ch,
                        closes: true,
                    });
                    self.state = State::Between;
                }
                State::Body(_) if t != self.ids.message => text.push(t),
                State::Body(_) | State::Between | State::Over => {}
            }
        }
        if !span.is_empty() {
            out.push(Run { span, text, channel: self.current_channel(), closes: false });
        }
        out
    }

    fn current_channel(&self) -> u32 {
        match self.state {
            State::Body(ch) => ch,
            _ => channel::TEXT,
        }
    }

    /// Output that stopped while its first tokens were still held, at the token limit: text.
    fn finish(&mut self) -> Vec<u32> {
        match &mut self.state {
            State::Open { held, .. } => {
                let held = std::mem::take(held);
                self.state = State::Body(channel::TEXT);
                held
            }
            _ => Vec::new(),
        }
    }

    // `prime` stays the default no-op: a forced call opens with its header too, and the header
    // says what the message is.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atem_call_parsing_covers_the_value_forms() {
        let raw = "<atem:function_calls>\n<atem:invoke name=\"weather.get\">\n\
                   <atem:parameter name=\"city\">Paris</atem:parameter>\n\
                   <atem:parameter name=\"days\">3</atem:parameter>\n\
                   <atem:parameter name=\"detailed\">true</atem:parameter>\n\
                   <atem:parameter name=\"opts\">{\"units\":\"C\"}</atem:parameter>\n\
                   </atem:invoke>\n</atem:function_calls>";
        let (name, args) = parse_atem_call(raw, None).expect("parses");
        assert_eq!(name, "weather.get");
        let v: serde_json::Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v["city"], "Paris");
        assert_eq!(v["days"], 3);
        assert_eq!(v["detailed"], true);
        assert_eq!(v["opts"]["units"], "C");
    }

    #[test]
    fn malformed_parameter_refuses_the_whole_call() {
        let truncated = "<atem:invoke name=\"get\">\n\
                         <atem:parameter name=\"city\">Paris</atem:parameter>\n\
                         <atem:parameter name=\"days\">3";
        assert!(parse_atem_call(truncated, None).is_none());
        let bad_name = "<atem:invoke name=\"get\"><atem:parameter name=\"city>Paris";
        assert!(parse_atem_call(bad_name, None).is_none());
    }

    #[test]
    fn a_value_is_read_as_the_tool_declares_it() {
        let tool = serde_json::json!({"name": "f", "parameters": {"type": "object", "properties": {
            "zip": {"type": "string"}, "text": {"type": "string"}, "n": {"type": "integer"},
            "either": {"type": ["string", "null"]}, "tags": {"$ref": "#/$defs/tags"},
        }, "$defs": {"tags": {"type": "array", "items": {"type": "string"}}}}});
        let schemas = ToolSchemas::from_values([&tool]);
        let raw = render_atem("f", "{\"zip\":\"90210\",\"text\":\"{\\\"a\\\": 1}\\n<b>\",\"n\":3,\"either\":null,\"tags\":[\"x\"]}");
        let (_, args) = parse_atem_call(&raw, Some(&schemas)).expect("parses");
        let v: serde_json::Value = serde_json::from_str(&args).unwrap();
        let want = serde_json::json!({"zip": "90210", "text": "{\"a\": 1}\n<b>", "n": 3, "either": null, "tags": ["x"]});
        assert_eq!(v, want);
    }

    #[test]
    fn a_message_with_more_than_one_call_is_refused_not_merged() {
        let two = "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"a\">1</atem:parameter>\n\
                   </atem:invoke>\n<atem:invoke name=\"g\">\n<atem:parameter name=\"a\">2</atem:parameter>\n\
                   </atem:invoke>\n</atem:function_calls>";
        assert!(parse_atem_call(two, None).is_none());
    }

    #[test]
    fn a_value_ends_at_its_first_close_tag() {
        let tool = serde_json::json!({"name": "f", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}, "s": {"type": "string"}}}});
        let schemas = ToolSchemas::from_values([&tool]);
        let args = |raw: &str| parse_atem_call(raw, Some(&schemas)).map(|(_, a)| serde_json::from_str::<serde_json::Value>(&a).unwrap());
        let both = serde_json::json!({"n": 3, "s": "x"});
        // However the model spaced what follows a value.
        let spaced = "<atem:invoke name=\"f\">\n<atem:parameter name=\"n\">3</atem:parameter> \n<atem:parameter name=\"s\">x</atem:parameter>\n</atem:invoke>";
        assert_eq!(args(spaced), Some(both.clone()));
        let packed = "<atem:invoke name=\"f\"><atem:parameter name=\"n\">3</atem:parameter><atem:parameter name=\"s\">x</atem:parameter></atem:invoke>";
        assert_eq!(args(packed), Some(both));
        // A value that goes on after its close tag is cut there, and what is left is no parameter.
        let holds_the_close_tag = "<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">x</atem:parameter> y</atem:parameter>\n</atem:invoke>";
        assert_eq!(args(holds_the_close_tag), None, "a cut value is not passed on as the whole");
        // A second invocation is not folded into the first one's last value.
        let two = "<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">x</atem:parameter> \n</atem:invoke>\n\
                   <atem:invoke name=\"f\">\n<atem:parameter name=\"s\">y</atem:parameter>\n</atem:invoke>";
        assert_eq!(args(two), None);
    }

    #[test]
    fn an_invocation_the_model_did_not_close_is_no_call() {
        let open = "<atem:function_calls>\n<atem:invoke name=\"f\">";
        let one = format!("{open}\n<atem:parameter name=\"a\">1</atem:parameter>\n");
        for cut in [open, &format!("{open}\n"), &one, &format!("{one}</atem:function_calls>")] {
            assert!(parse_atem_call(cut, None).is_none(), "{cut:?}");
        }
        for closed in [format!("{open}</atem:invoke>"), format!("{one}</atem:invoke>"), format!("{one}</atem:invoke>\n</atem:function_calls>")] {
            assert!(parse_atem_call(&closed, None).is_some(), "{closed:?}");
        }
    }

    #[test]
    fn a_tool_that_cannot_be_served_is_named_in_the_refusal() {
        let tool = |name: &str| serde_json::json!({"type": "function", "function": {"name": name}}).to_string();
        assert_eq!(unservable_tool(&[tool("get_weather"), tool("self.check"), tool("users"), tool("mail.send")]), None);
        assert_eq!(unservable_tool(&[]), None);
        for name in RECIPIENTS {
            let why = unservable_tool(&[tool("get_weather"), tool(name)]).expect(name);
            assert!(why.starts_with(&format!("tool name \"{name}\"")), "{why}");
        }
        let namespace = serde_json::json!({"type": "namespace", "name": "mail", "tools": [{"type": "function", "name": "send"}]});
        let why = unservable_tool(&[tool("get_weather"), namespace.to_string()]).expect("a namespace");
        assert!(why.starts_with("tool \"mail\" is a namespace") && why.contains("\"mail.send\""), "{why}");
    }

    #[test]
    fn needs_a_template_that_frames_messages_this_way() {
        let specials: Vec<(String, u32)> = [("<|start|>", 1), ("<|message|>", 2), ("<|eom|>", 3), ("<|eot|>", 4)]
            .iter()
            .map(|(s, i)| (s.to_string(), *i))
            .collect();
        let source = "to=self <atem:function_calls>";
        let ids = AtemIds { start: 1, message: 2, eom: 3, eot: 4, eos: 9 };
        assert_eq!(AtemIds::discover(&specials, 9, source), Some(ids));
        assert_eq!(AtemIds::discover(&specials, 9, "<|start|>user<|message|>"), None);
        assert_eq!(AtemIds::discover(&specials[..3], 9, source), None, "every marker the format needs");
    }

    #[test]
    fn tool_defs_unwrap_the_function_wrapper() {
        let wrapped = serde_json::json!({
            "type": "function",
            "function": {"name": "weather.get", "description": "d", "parameters": {}},
        })
        .to_string();
        let mut namespaces = Vec::new();
        let defs = render_tool_defs(&[wrapped], &mut namespaces);
        assert!(defs.contains("{\"name\": \"weather.get\""));
        assert_eq!(namespaces, vec!["weather".to_string()]);
        let flat = serde_json::json!({"name": "ping", "description": "", "parameters": {}})
            .to_string();
        let mut ns2 = Vec::new();
        let defs2 = render_tool_defs(&[flat], &mut ns2);
        assert!(defs2.contains("{\"name\": \"ping\""));
    }

    #[test]
    fn atem_call_parsing_refuses_garbage() {
        assert!(parse_atem_call("not a call", None).is_none());
        let (name, args) =
            parse_atem_call("<atem:invoke name=\"ping\"></atem:invoke>", None).expect("zero-arg");
        assert_eq!(name, "ping");
        assert_eq!(args, "{}");
    }

    #[test]
    fn tool_result_pieces_mark_the_tool_name_as_content_in_header_and_body() {
        let (header, body) = tool_result_pieces("weather <|eot|>", "sunny");
        let content = |p: &[(&str, bool)]| -> Vec<String> {
            p.iter().filter(|(_, c)| *c).map(|(s, _)| s.to_string()).collect()
        };
        assert_eq!(content(&header), ["weather <|eot|>"]);
        assert_eq!(content(&body), ["weather <|eot|>", "sunny"]);
        let joined = |p: &[(&str, bool)]| -> String { p.iter().map(|(s, _)| *s).collect() };
        assert_eq!(joined(&header), "tool weather <|eot|>");
        assert_eq!(joined(&body), "<tool_output name=\"weather <|eot|>\">\nsunny\n</tool_output>");
    }

    #[test]
    fn render_atem_pieces_mark_the_clients_text_as_content() {
        let pieces = render_atem_pieces("weather.get", "{\"city\":\"Paris <|eot|>\",\"days\":3}");
        let content: Vec<&str> = pieces.iter().filter(|(_, c)| *c).map(|(s, _)| s.as_str()).collect();
        assert_eq!(content, ["weather.get", "city", "Paris <|eot|>", "days", "3"]);
        let framing: String = pieces.iter().filter(|(_, c)| !*c).map(|(s, _)| s.as_str()).collect();
        assert!(!framing.contains("Paris") && framing.contains("<atem:parameter name=\""), "{framing}");
        let joined: String = pieces.into_iter().map(|(s, _)| s).collect();
        assert_eq!(joined, render_atem("weather.get", "{\"city\":\"Paris <|eot|>\",\"days\":3}"));
    }

    #[test]
    fn render_atem_round_trips_through_the_parser() {
        let rendered = render_atem(
            "weather.get",
            "{\"city\":\"Paris\",\"days\":3,\"detailed\":true}",
        );
        let (name, args) = parse_atem_call(&rendered, None).expect("parses");
        assert_eq!(name, "weather.get");
        let v: serde_json::Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v["city"], "Paris");
        assert_eq!(v["days"], 3);
        assert_eq!(v["detailed"], true);
    }
}
