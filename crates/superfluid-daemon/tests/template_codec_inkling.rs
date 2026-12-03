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
