//! A background prompt waits while a chat's reply is being written: read
//! between the reply's tokens it slowed the reply by half or more. An agent's
//! prompt does not wait, and neither does a background one that a more urgent
//! request is queued behind.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use superfluid_daemon::{qos, Daemon, DaemonOptions, EngineHost, GenParams, MockCodec, SessionStore};
use superfluid_executor::fake::{FakeConfig, FakePrimitives};
use superfluid_executor::{Executor, ExecutorConfig};

/// The chat's reply: 60 steps of 50 ms, about 3 s, well within the 5 s a
/// background prompt waits before it gets a tick beside a reply.
const REPLY: u32 = 60;

fn daemon(max_lanes: usize) -> Arc<Daemon> {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("superfluid-background-prefill-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    let store = SessionStore::open(&dir.join("wal.log")).unwrap();
    let cfg = FakeConfig {
        prefill_step_tokens: 512,
        step_delay: Duration::from_millis(50),
        max_seq_len: 16384,
        ..FakeConfig::default()
    };
    let host = EngineHost::spawn(move || (Executor::new(FakePrimitives::new(cfg), ExecutorConfig::default()), None)).expect("spawn");
    let opts = DaemonOptions { max_lanes, prefill_budget: 4096, ..Default::default() };
    Arc::new(Daemon::with_options(store, host, Box::new(MockCodec), opts).unwrap())
}

/// Starts a request and returns when it ended.
fn start(d: &Arc<Daemon>, class: u8, prompt: u32, tokens: u32) -> JoinHandle<Instant> {
    let s = d.create(None, GenParams::default()).unwrap();
    d.set_qos(s, class, false).unwrap();
    // A prompt of its own: no other request's prefix serves it.
    d.append(s, None, (0..prompt).map(|t| (t * (class as u32 + 1) + prompt) % 900 + 50).collect()).unwrap();
    let d = Arc::clone(d);
    std::thread::spawn(move || {
        d.generate(s, tokens).unwrap();
        Instant::now()
    })
}

/// A chat whose reply is being written.
fn chat(d: &Arc<Daemon>) -> JoinHandle<Instant> {
    let chat = start(d, qos::INTERACTIVE_CHAT, 40, REPLY);
    let stats = d.sched_stats();
    while stats.lanes_active.load(Ordering::Relaxed) < 1 {
        assert!(!chat.is_finished(), "the chat was never admitted");
        std::thread::sleep(Duration::from_millis(1));
    }
    std::thread::sleep(Duration::from_millis(300)); // past its prompt
    chat
}

#[test]
fn a_background_prompt_waits_for_the_reply() {
    let d = daemon(4);
    let chat = chat(&d);
    let background = start(&d, qos::BACKGROUND_AGENT, 4000, 1);
    let (chat, background) = (chat.join().unwrap(), background.join().unwrap());
    assert!(background > chat, "the background prompt was read beside the reply, done {:?} before it", chat - background);
}

#[test]
fn an_agents_prompt_is_read_beside_the_reply() {
    let d = daemon(4);
    let chat = chat(&d);
    let agent = start(&d, qos::FOREGROUND_AGENT, 2000, 1);
    let (chat, agent) = (chat.join().unwrap(), agent.join().unwrap());
    assert!(agent < chat, "the agent waited out the reply");
}

#[test]
fn a_background_prompt_goes_on_when_an_agent_is_queued_behind_it() {
    let d = daemon(2); // the chat and the background request hold both lanes
    let chat = chat(&d);
    let background = start(&d, qos::BACKGROUND_AGENT, 2000, 1);
    let stats = d.sched_stats();
    while stats.lanes_active.load(Ordering::Relaxed) < 2 {
        assert!(!background.is_finished(), "the background request was never admitted beside the chat");
        std::thread::sleep(Duration::from_millis(1));
    }
    let agent = start(&d, qos::FOREGROUND_AGENT, 100, 1);
    let (chat, background, agent) = (chat.join().unwrap(), background.join().unwrap(), agent.join().unwrap());
    assert!(background < chat, "the background lane sat still with an agent waiting for it");
    assert!(agent < chat, "the agent waited out the reply behind a lane that did nothing");
}
