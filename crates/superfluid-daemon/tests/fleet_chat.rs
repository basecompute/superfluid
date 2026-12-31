//! Fleet CHAT generation through the head codec.

use std::net::TcpListener;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use superfluid_daemon::codec::MockChatCodec;
use superfluid_daemon::fleet::FleetHead;
use superfluid_daemon::nodeagent::NodeAgent;
use superfluid_daemon::wal::role;
use superfluid_daemon::{Daemon, EngineHost, GenParams, MockCodec, SessionStore, TextCodec};
use superfluid_engine::{EngineConfig, MockEngine};
use superfluid_proto::linkf::Lease;

static DIRS: AtomicU64 = AtomicU64::new(0);

fn mock_daemon() -> Daemon {
    let dir = std::env::temp_dir().join(format!(
        "superfluid-fchat-{}-{}",
        std::process::id(),
        DIRS.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let store = SessionStore::open(&dir.join("wal.log")).unwrap();
    let host = EngineHost::spawn(|| (MockEngine::new(EngineConfig::default()), None)).unwrap();
    Daemon::new(store, host, Box::new(MockCodec), 8)
}

fn spawn_node() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    std::thread::spawn(move || {
        let daemon = Arc::new(mock_daemon());
        let mut node = NodeAgent::new(daemon, "chat-node", "mock");
        for sock in listener.incoming() {
            let Ok(sock) = sock else { break };
            let ep = superfluid_linkf::Endpoint::from_tcp(sock).unwrap();
            if node.serve(ep).is_err() {
                break;
            }
        }
    });
    addr
}

#[test]
fn fleet_chat_renders_generates_and_channelizes_via_head_codec() {
    let addr = spawn_node();
    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    let codec = MockChatCodec;
    let messages = vec![
        superfluid_daemon::codec::ChatMessage::new(role::SYSTEM, "You are helpful."),
        superfluid_daemon::codec::ChatMessage::new(role::USER, "hello there"),
    ];

    let mut head = FleetHead::connect(&addr, Vec::new()).unwrap();

    head.assign(1, GenParams::default(), 0, "chatml", lease).unwrap();
    let segs = head.generate_chat(1, &codec, &messages, &[], 12, 60_000).unwrap();
    assert!(!segs.is_empty(), "chat generation produced no segments");
    let seg_text: String = segs.iter().map(|s| s.text.as_str()).collect();

    let prompt = codec
        .render_prompt_structured(&messages, &[])
        .expect("render_prompt_structured");
    assert!(
        prompt.windows(1).count() >= messages.len(),
        "render_prompt_structured applied the chat template"
    );
    head.assign(2, GenParams::default(), 0, "chatml", lease).unwrap();
    head.append(2, &prompt).unwrap();
    let raw = head.generate(2, 12, 60_000).unwrap();
    let mut chan = codec.channelizer();
    let manual: String = chan
        .split(&raw.tokens)
        .iter()
        .map(|r| codec.decode(&r.text))
        .collect();

    assert_eq!(seg_text, manual, "generate_chat != render+generate+channelize");
}

#[test]
fn fleet_chat_keeps_glm_special_tool_markers() {
    use superfluid_daemon::codec::ToolEnvelope;
    use superfluid_daemon::wal::channel;

    const OPEN: u32 = 1000;
    const CLOSE: u32 = 1001;
    const AK_O: u32 = 1002;
    const AK_C: u32 = 1003;
    const AV_O: u32 = 1004;
    const AV_C: u32 = 1005;

    struct GlmSpecialCodec;
    impl TextCodec for GlmSpecialCodec {
        fn encode(&self, text: &str) -> Vec<u32> {
            MockCodec.encode(text)
        }
        fn token_bytes(&self, token: u32) -> Vec<u8> {
            if (OPEN..=AV_C).contains(&token) {
                Vec::new()
            } else {
                MockCodec.token_bytes(token)
            }
        }
        fn marker_literal(&self, token: u32) -> String {
            match token {
                OPEN => "<tool_call>".into(),
                CLOSE => "</tool_call>".into(),
                AK_O => "<arg_key>".into(),
                AK_C => "</arg_key>".into(),
                AV_O => "<arg_value>".into(),
                AV_C => "</arg_value>".into(),
                _ => self.decode(&[token]),
            }
        }
        fn tool_envelope(&self) -> ToolEnvelope {
            ToolEnvelope::Glm
        }
        fn channel_markers(&self) -> Vec<(u32, u32, u32)> {
            vec![(OPEN, CLOSE, channel::TOOL_CALL)]
        }
        fn render_prompt_structured(
            &self,
            messages: &[superfluid_daemon::codec::ChatMessage],
            tools: &[String],
        ) -> Option<Vec<u32>> {
            MockChatCodec.render_prompt_structured(messages, tools)
        }
    }

    let mut script = vec![OPEN];
    script.extend(MockCodec.encode("read"));
    for (k, v) in [("i", "read"), ("path", "deploy/sunshine.py:300-320")] {
        script.push(AK_O);
        script.extend(MockCodec.encode(k));
        script.extend([AK_C, AV_O]);
        script.extend(MockCodec.encode(v));
        script.push(AV_C);
    }
    script.push(CLOSE);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let sc = script.clone();
    std::thread::spawn(move || {
        let dir = std::env::temp_dir().join(format!(
            "superfluid-fchat-glm-{}-{}",
            std::process::id(),
            DIRS.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let store = SessionStore::open(&dir.join("wal.log")).unwrap();
        let host = EngineHost::spawn(move || {
            (MockEngine::new(EngineConfig { scripted: sc.clone(), ..Default::default() }), None)
        })
        .unwrap();
        let daemon = Arc::new(Daemon::new(store, host, Box::new(MockCodec), 8));
        let mut node = NodeAgent::new(daemon, "glm-node", "mock");
        for sock in listener.incoming() {
            let Ok(sock) = sock else { break };
            let ep = superfluid_linkf::Endpoint::from_tcp(sock).unwrap();
            if node.serve(ep).is_err() {
                break;
            }
        }
    });

    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    let messages = vec![superfluid_daemon::codec::ChatMessage::new(role::USER, "read it")];
    let mut head = FleetHead::connect(&addr, Vec::new()).unwrap();
    head.assign(1, GenParams::default(), 0, "glm", lease).unwrap();
    let segs = head
        .generate_chat(1, &GlmSpecialCodec, &messages, &[], script.len() as u64, 60_000)
        .unwrap();
    let tool = segs.iter().find_map(|s| s.tool.clone()).expect("parsed tool call");
    assert_eq!(tool.0, "read");
    let args: serde_json::Value = serde_json::from_str(&tool.1).unwrap();
    assert_eq!(args, serde_json::json!({"i": "read", "path": "deploy/sunshine.py:300-320"}));
}
