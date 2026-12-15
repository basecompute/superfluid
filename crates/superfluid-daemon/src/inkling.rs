//! Inkling 2's message frame. Each message of the model's turn opens with `<|message_model|>`
//! (a call writes the tool's name after it), says what it holds with a `<|content_*|>` token and
//! closes with `<|end_message|>`; the turn ends with `<|content_model_end_sampling|>`, its eos:
//!
//! ```text
//! <|message_model|><|content_thinking|>…<|end_message|>
//! <|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{…}}<|end_message|>
//! <|message_model|><|content_text|>…<|end_message|><|content_model_end_sampling|>
//! ```
//!
//! One close token serves every kind of message, so the frame is read by what opened it rather
//! than by marker pairs.

use crate::codec::{Channelizer, Run};
use crate::wal::channel;

const MODEL: &str = "<|message_model|>";
const END: &str = "<|end_message|>";
const THINKING: &str = "<|content_thinking|>";
const INVOKE_JSON: &str = "<|content_invoke_tool_json|>";
const END_SAMPLING: &str = "<|content_model_end_sampling|>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InklingIds {
    pub model: u32,
    pub end: u32,
    pub thinking: u32,
    pub invoke_json: u32,
    /// The other roles' message tokens (user, system, tool): the model starting one of those
    /// has ended its turn.
    pub others: Vec<u32>,
    /// Each `<|content_*|>` token with the channel its message is read on.
    pub contents: Vec<(u32, u32)>,
    pub end_sampling: Option<u32>,
}

impl InklingIds {
    /// The frame's tokens, where `source` (the chat template) writes calls in it.
    pub fn discover(specials: &[(String, u32)], source: &str) -> Option<InklingIds> {
        if !source.contains(INVOKE_JSON) || !source.contains(MODEL) {
            return None;
        }
        let find = |name: &str| specials.iter().find(|(s, _)| s == name).map(|(_, i)| *i);
        let (model, end, thinking, invoke_json) = (find(MODEL)?, find(END)?, find(THINKING)?, find(INVOKE_JSON)?);
        let end_sampling = find(END_SAMPLING);
        let others = specials
            .iter()
            .filter(|(s, i)| s.starts_with("<|message_") && *i != model)
            .map(|(_, i)| *i)
            .collect();
        let contents = specials
            .iter()
            .filter(|(s, i)| s.starts_with("<|content_") && Some(*i) != end_sampling)
            .map(|(_, i)| {
                let ch = if *i == thinking {
                    channel::REASONING
                } else if *i == invoke_json {
                    channel::TOOL_CALL
                } else {
                    channel::TEXT
                };
                (*i, ch)
            })
            .collect();
        Some(InklingIds { model, end, thinking, invoke_json, others, contents, end_sampling })
    }

    /// The pairs that open and close a reasoning or call message, for what reads markers as
    /// pairs (the call's delimiters, the channel a prompt leaves open, the fingerprint).
    pub fn markers(&self) -> Vec<(u32, u32, u32)> {
        vec![(self.thinking, self.end, channel::REASONING), (self.invoke_json, self.end, channel::TOOL_CALL)]
    }

    pub fn terminators(&self) -> Vec<u32> {
        self.others.clone()
    }

    fn content(&self, t: u32) -> Option<u32> {
        self.contents.iter().find(|(i, _)| *i == t).map(|(_, ch)| *ch)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Between messages; text the model writes outside any frame reads as text.
    Idle,
    /// After `<|message_model|>`, before the content token: a call's tool name, which the call's
    /// JSON repeats. Kept out of every channel.
    Header,
    Body(u32),
    /// Another role's message: the model's turn is over, and nothing after is its output.
    Over,
}

pub struct InklingChannelizer {
    ids: InklingIds,
    state: State,
}

impl InklingChannelizer {
    pub fn new(ids: InklingIds) -> InklingChannelizer {
        InklingChannelizer { ids, state: State::Idle }
    }

    fn channel_of(state: State) -> u32 {
        match state {
            State::Body(ch) => ch,
            State::Idle | State::Header | State::Over => channel::TEXT,
        }
    }
}

impl Channelizer for InklingChannelizer {
    fn split(&mut self, tokens: &[u32]) -> Vec<Run> {
        let mut out = Vec::new();
        let mut span: Vec<u32> = Vec::new();
        let mut text: Vec<u32> = Vec::new();
        let flush = |span: &mut Vec<u32>, text: &mut Vec<u32>, state: State, closes: bool, out: &mut Vec<Run>| {
            if !span.is_empty() {
                out.push(Run {
                    span: std::mem::take(span),
                    text: std::mem::take(text),
                    channel: Self::channel_of(state),
                    closes,
                });
            }
        };
        for &t in tokens {
            if self.state == State::Over {
                span.push(t);
            } else if t == self.ids.model {
                flush(&mut span, &mut text, self.state, false, &mut out);
                self.state = State::Header;
                span.push(t);
            } else if self.ids.others.contains(&t) {
                flush(&mut span, &mut text, self.state, false, &mut out);
                self.state = State::Over;
                span.push(t);
            } else if let Some(ch) = self.ids.content(t) {
                flush(&mut span, &mut text, self.state, false, &mut out);
                self.state = State::Body(ch);
                span.push(t);
            } else if t == self.ids.end {
                span.push(t);
                let closes = matches!(self.state, State::Body(_));
                flush(&mut span, &mut text, self.state, closes, &mut out);
                self.state = State::Idle;
            } else if Some(t) == self.ids.end_sampling {
                span.push(t);
            } else {
                span.push(t);
                if self.state != State::Header {
                    text.push(t);
                }
            }
        }
        flush(&mut span, &mut text, self.state, false, &mut out);
        out
    }

    fn current_channel(&self) -> u32 {
        Self::channel_of(self.state)
    }

    fn prime(&mut self, channel: u32) {
        self.state = State::Body(channel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids() -> InklingIds {
        let specials: Vec<(String, u32)> = [
            ("<|message_user|>", 100),
            ("<|message_model|>", 101),
            ("<|message_tool|>", 103),
            ("<|content_text|>", 104),
            ("<|content_model_end_sampling|>", 106),
            ("<|content_thinking|>", 108),
            ("<|end_message|>", 110),
            ("<|content_invoke_tool_json|>", 149),
        ]
        .iter()
        .map(|(s, i)| (s.to_string(), *i))
        .collect();
        InklingIds::discover(&specials, "<|message_model|><|content_invoke_tool_json|>").expect("ids")
    }

    fn split_whole(tokens: &[u32]) -> Vec<Run> {
        InklingChannelizer::new(ids()).split(tokens)
    }

    fn text_of(runs: &[Run], ch: u32) -> Vec<u32> {
        runs.iter().filter(|r| r.channel == ch).flat_map(|r| r.text.clone()).collect()
    }

    const TURN: [u32; 16] = [101, 108, 1, 2, 110, 101, 7, 7, 149, 3, 4, 110, 101, 104, 5, 110];

    #[test]
    fn reads_each_message_by_its_content_token() {
        let runs = split_whole(&TURN);
        assert_eq!(text_of(&runs, channel::REASONING), [1, 2]);
        assert_eq!(text_of(&runs, channel::TOOL_CALL), [3, 4], "the name after the role is not the call's text");
        assert_eq!(text_of(&runs, channel::TEXT), [5]);
        assert!(runs.iter().any(|r| r.channel == channel::TOOL_CALL && r.closes), "{runs:?}");
        let span: Vec<u32> = runs.iter().flat_map(|r| r.span.clone()).collect();
        assert_eq!(span, TURN, "every token is in a span once");
    }

    #[test]
    fn token_by_token_reads_as_the_whole() {
        let whole = split_whole(&TURN);
        let mut c = InklingChannelizer::new(ids());
        let mut runs = Vec::new();
        for t in TURN {
            runs.extend(c.split(&[t]));
        }
        for ch in [channel::TEXT, channel::REASONING, channel::TOOL_CALL] {
            assert_eq!(text_of(&runs, ch), text_of(&whole, ch), "channel {ch}");
        }
        let closes = |rs: &[Run]| rs.iter().filter(|r| r.closes && r.channel == channel::TOOL_CALL).count();
        assert_eq!(closes(&runs), closes(&whole));
    }

    #[test]
    fn another_roles_message_ends_the_models_output() {
        let runs = split_whole(&[101, 104, 5, 110, 103, 9, 104, 9, 110, 101, 104, 9, 110]);
        assert_eq!(text_of(&runs, channel::TEXT), [5]);
        assert!(runs.iter().all(|r| r.channel == channel::TEXT));
    }

    #[test]
    fn a_primed_call_reads_unframed_json_as_the_call() {
        let mut c = InklingChannelizer::new(ids());
        c.prime(channel::TOOL_CALL);
        let runs = c.split(&[3, 4, 106]);
        assert_eq!(text_of(&runs, channel::TOOL_CALL), [3, 4]);
        assert_eq!(c.current_channel(), channel::TOOL_CALL);
    }

    #[test]
    fn needs_the_template_to_write_calls_in_the_frame() {
        let specials = vec![("<|message_model|>".to_string(), 1)];
        assert!(InklingIds::discover(&specials, "<|message_model|><|content_invoke_tool_json|>").is_none());
        let ids = ids();
        assert_eq!(ids.terminators(), vec![100, 103]);
        assert!(!ids.terminators().contains(&ids.end));
    }
}
