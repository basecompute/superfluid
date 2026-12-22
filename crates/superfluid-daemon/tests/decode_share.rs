//! While a chat decodes beside someone else's prompt, its reply gets twice the
//! prefill's time in every tick, whether it speculates or not. A grant counts
//! tokens, and a round of a speculating lane gives several: granted a token a
//! round, a speculating chat was done in a fraction of its time.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use superfluid_daemon::{qos, Daemon, DaemonOptions, EngineHost, GenParams, MockCodec, SessionStore};
use superfluid_engine::{EngineConfig, MockEngine, TickRecord};

/// Over a millisecond of the mock's prefill, the least the scheduler times.
const BUDGET: u32 = 1024;
const PROMPT: u32 = 20_000;
const ROUND: Duration = Duration::from_nanos(37_500);
const REPLY: u32 = 12_000;

/// The decode rounds a chat ran in each tick that also prefilled a whole
/// budget of a background prompt.
fn rounds_beside_a_prompt(speculate: Option<&str>) -> Vec<u64> {
    let dir = std::env::temp_dir().join(format!("superfluid-decode-share-{}-{}", std::process::id(), speculate.is_some()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = SessionStore::open(&dir.join("wal.log")).unwrap();
    let log: Arc<Mutex<Vec<TickRecord>>> = Arc::default();
    let mut cfg = EngineConfig {
        tick_log: Some(Arc::clone(&log)),
        tick_delay: Duration::from_millis(1),
        decode_round_time: ROUND,
        pool_bytes: 1 << 24,
        // Four tokens that repeat and one that never does: prompt lookup gives
        // five tokens in two rounds.
        scripted: (0..REPLY + 1000).map(|i| if i % 5 < 4 { 100 + i % 5 } else { 1000 + i }).collect(),
        ..EngineConfig::default()
    };
    cfg.spaces.retain(|s| s.kind == superfluid_abi::space_kind::PAGED_TOKEN_KV);
    let host = EngineHost::spawn(move || {
        // A token ring that holds the prompt.
        let rings = superfluid_daemon::runtime::ring_specs_for(1 << 16, cfg.vocab);
        (MockEngine::new(cfg), Some(rings))
    }).unwrap();
    let opts = DaemonOptions {
        max_lanes: 4,
        prefill_budget: BUDGET,
        prefill_budget_given: true,
        speculate: speculate.map(str::to_string),
        ..Default::default()
    };
    let d = Arc::new(Daemon::with_options(store, host, Box::new(MockCodec), opts).unwrap());

    let chat = d.create(None, GenParams::default()).unwrap();
    d.append(chat, None, (0..16).map(|t| 500 + t).collect()).unwrap();
    d.set_qos(chat, qos::INTERACTIVE_CHAT, false).unwrap();
    let dd = Arc::clone(&d);
    let reply = std::thread::spawn(move || dd.generate(chat, REPLY).unwrap());
    let (stats, t0) = (d.sched_stats(), Instant::now());
    while stats.decode_tokens.load(Ordering::Relaxed) == 0 {
        assert!(t0.elapsed() < Duration::from_secs(20), "the chat never decoded");
        std::thread::sleep(Duration::from_millis(1));
    }
    let other = d.create(None, GenParams::default()).unwrap();
    d.append(other, None, (0..PROMPT).map(|t| 2000 + t % 9000).collect()).unwrap();
    d.set_qos(other, qos::BACKGROUND_AGENT, false).unwrap();
    d.generate(other, 1).unwrap();
    assert!(!reply.is_finished(), "the chat's reply outlasts the prompt beside it");
    assert_eq!(reply.join().unwrap().tokens_generated, REPLY);
    assert_eq!(stats.spec_accepted.load(Ordering::Relaxed) > 0, speculate.is_some());

    let rounds = log
        .lock()
        .unwrap()
        .iter()
        .filter(|t| t.prefills.iter().map(|p| p.end - p.start).sum::<u32>() == BUDGET && t.decode_rounds > 0)
        .map(|t| t.decode_rounds)
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    rounds
}

#[test]
fn a_chat_decodes_twice_as_long_as_the_prefill_beside_it_with_or_without_speculation() {
    // The mock takes 1,563 ns a prompt token.
    let twice = 2.0 * BUDGET as f64 * 1563.0 / ROUND.as_nanos() as f64;
    for speculate in [None, Some("prompt-lookup")] {
        let rounds = rounds_beside_a_prompt(speculate);
        assert!(rounds.len() >= 12, "{speculate:?}: {rounds:?}");
        // The first ticks teach the scheduler what a prompt token and a round cost.
        for &r in &rounds[4..] {
            assert!((r as f64 / twice - 1.0).abs() < 0.1, "{speculate:?}: {twice:.0} rounds are twice the prefill's time, got {rounds:?}");
        }
    }
}
