//! A prompt with nothing running beside it takes one whole engine chunk a tick
//! on an engine that prefills more than the per-tick budget in one forward
//! (`limits.prefill_chunk`), where the budget was left at its default. A budget
//! the operator named (`--prefill-budget N`) bounds every tick, also when N is
//! the default's own 4096.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use superfluid_daemon::{Daemon, DaemonOptions, EngineHost, GenParams, MockCodec, SessionStore};
use superfluid_engine::{EngineConfig, MockEngine, TickRecord};

/// The mock's record with the chunk an engine states when it prefills 16,384
/// rows in one forward.
const CHUNK_16K: &str = r#"{"descriptor_version":1,"architecture":"mock","backend":"mock","workload":{"causal_generation":true},"limits":{"prefill_chunk":16384}}"#;

const PROMPT: usize = 35_000;

/// The prefill chunks, in tokens, a lone prompt of `PROMPT` tokens is served
/// in: `states_chunk` whether the engine states the 16,384-row chunk, `named`
/// the budget the operator gave, if any.
fn chunks(states_chunk: bool, named: Option<u32>) -> Vec<u32> {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("superfluid-lone-chunk-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = SessionStore::open(&dir.join("wal.log")).unwrap();
    let log: Arc<Mutex<Vec<TickRecord>>> = Arc::default();
    let mut cfg = EngineConfig {
        // A rate for the scheduler to learn: 2 us a token, so four seconds hold any chunk.
        prefill_token_delay: Duration::from_micros(2),
        tick_log: Some(Arc::clone(&log)),
        pool_bytes: 1 << 23,
        ..EngineConfig::default()
    };
    cfg.spaces.retain(|s| s.kind == superfluid_abi::space_kind::PAGED_TOKEN_KV);
    let host = EngineHost::spawn(move || {
        let vocab = cfg.vocab;
        let engine = MockEngine::new(cfg);
        // A token ring that holds the prompt: the default's is 4,096 tokens.
        let rings = superfluid_daemon::runtime::ring_specs_for(1 << 16, vocab);
        (if states_chunk { engine.with_capability_descriptor(CHUNK_16K) } else { engine }, Some(rings))
    })
    .unwrap();
    // Room for a second request: a tick is sized for a joiner only where one could join.
    let mut opts = DaemonOptions { max_lanes: 4, ..Default::default() };
    if let Some(budget) = named {
        opts.prefill_budget = budget;
        opts.prefill_budget_given = true;
    }
    let d = Daemon::with_options(store, host, Box::new(MockCodec), opts).unwrap();
    let s = d.create(None, GenParams::default()).unwrap();
    d.append(s, None, (0..PROMPT as u32).map(|t| t % 400 + 50).collect()).unwrap();
    let out = d.generate(s, 2).expect("served");
    assert_eq!(out.tokens_generated, 2);
    let chunks: Vec<u32> = log.lock().unwrap().iter().flat_map(|t| &t.prefills).map(|p| p.end - p.start).collect();
    assert_eq!(chunks.iter().sum::<u32>() as usize, PROMPT, "the whole prompt, once: {chunks:?}");
    let _ = std::fs::remove_dir_all(&dir);
    chunks
}

#[test]
fn a_lone_prompt_takes_a_whole_engine_chunk_under_the_default_budget() {
    let got = chunks(true, None);
    assert!(got.contains(&16_384), "one whole 16,384-row chunk once the rate is known: {got:?}");
    assert!(got.iter().all(|&c| c <= 16_384), "never more than the engine's chunk: {got:?}");
}

#[test]
fn a_named_budget_bounds_a_lone_prompts_ticks_whatever_the_engines_chunk() {
    // The default's own number, named: the operator's limit, not the default.
    let got = chunks(true, Some(4096));
    assert!(got.iter().all(|&c| c <= 4096), "--prefill-budget 4096 holds on an engine with 16,384-row chunks: {got:?}");
    assert!(got.contains(&4096), "and is used whole: {got:?}");
    let got = chunks(true, Some(2048));
    assert!(got.iter().all(|&c| c <= 2048), "--prefill-budget 2048: {got:?}");
}

#[test]
fn an_engine_that_states_no_chunk_keeps_the_per_tick_ceiling() {
    let got = chunks(false, None);
    assert!(got.iter().all(|&c| c <= 4096), "{got:?}");
}
