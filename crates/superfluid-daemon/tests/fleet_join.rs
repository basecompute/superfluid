//! A node that dials the head, over the encrypted link.
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use superfluid_daemon::fleet_join::accept_nodes;
use superfluid_daemon::fleet_models::HeadModels;
use superfluid_daemon::fleet_manager::{FleetManager, PlacementPolicy};
use superfluid_daemon::nodeagent::NodeAgent;
use superfluid_daemon::{Daemon, EngineHost, GenParams, MockCodec, SessionStore};
use superfluid_engine::{EngineConfig, MockEngine};
use superfluid_linkf::{Endpoint, Role};
use superfluid_proto::linkf::Lease;

static DIRS: AtomicU64 = AtomicU64::new(0);
const TOKEN: &[u8] = b"a fleet token";

fn mock_daemon() -> Daemon {
    mock_daemon_ticking(Duration::ZERO)
}

/// A daemon whose engine takes `tick` a step.
fn mock_daemon_ticking(tick: Duration) -> Daemon {
    let dir = std::env::temp_dir().join(format!("superfluid-join-{}-{}", std::process::id(), DIRS.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    let store = SessionStore::open(&dir.join("wal.log")).unwrap();
    let host = EngineHost::spawn(move || (MockEngine::new(EngineConfig { tick_delay: tick, ..EngineConfig::default() }), None)).unwrap();
    Daemon::new(store, host, Box::new(MockCodec), 8)
}

/// Dials `head` and serves until the link ends, then dials again.
fn keep_dialing(head: String, mut conn: NodeAgent) {
    std::thread::spawn(move || loop {
        let Ok(sock) = TcpStream::connect(&head) else { break };
        let Ok(ep) = Endpoint::from_tcp_secure(sock, TOKEN, Role::Responder, Duration::from_secs(5)) else { break };
        let _ = conn.serve(ep);
        std::thread::sleep(Duration::from_millis(50));
    });
}

/// A node with `lanes` lanes that dials `head` once per lane and serves until a link ends,
/// then dials again.
fn join(head: String, identity: &'static str, lanes: u32) {
    let node = NodeAgent::new(Arc::new(mock_daemon()), identity, "mock").with_max_lanes(lanes).with_auth(TOKEN.to_vec());
    for _ in 0..lanes {
        keep_dialing(head.clone(), node.connection());
    }
}

/// Polls until `ok`. A node counts in `load()` from the moment the head lists it, which is before
/// it is up and can be placed on: a wait for a node to use asks for `status()[i].up` too.
fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ok() {
        assert!(Instant::now() < deadline, "{what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_node_that_dials_in_is_adopted_and_serves_a_session() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let head_addr = listener.local_addr().unwrap().to_string();
    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    let manager = Arc::new(FleetManager::with_options(Vec::new(), PlacementPolicy::LoadAware, lease, 90, 1));
    let m = Arc::clone(&manager);
    let models = HeadModels::fixed(Arc::clone(&m), vec!["mock".into()]);
    std::thread::spawn(move || accept_nodes(listener, m, TOKEN.to_vec(), models));
    assert!(manager.load().is_empty(), "no node yet");

    join(head_addr.clone(), "box-a", 1);
    wait_for("the node joined", || manager.load().len() == 1 && manager.status()[0].up);
    let report = manager.probe();
    assert_eq!(report.len(), 1);
    let node = report[0].as_ref().expect("the joined node answers");
    assert_eq!(node.identity, "box-a");
    assert_eq!(node.models, vec!["mock".to_string()]);

    let prompt: Vec<u32> = (400..432).collect();
    let params = GenParams::default();
    let (local, _) = mock_daemon().generate_tokens(prompt.clone(), params, 8, 0).unwrap();
    let placed = manager.place(1, params, 0, "chatml", "mock", &prompt, 8).expect("placed on the joined node");
    assert_eq!(placed, 0);
    let gen = manager.generate(1, 8, 60_000).expect("generated on the joined node");
    assert_eq!(gen.tokens, local, "the joined node serves what a local daemon does");
    manager.finish(1);

    join(head_addr, "box-b", 1);
    wait_for("a second node joined", || manager.load().len() == 2 && manager.status().iter().all(|n| n.up));
}

#[test]
fn a_node_dials_once_per_lane_and_serves_that_many_at_once() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let head_addr = listener.local_addr().unwrap().to_string();
    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    let manager = Arc::new(FleetManager::with_options(Vec::new(), PlacementPolicy::LoadAware, lease, 90, 1));
    let m = Arc::clone(&manager);
    let models = HeadModels::fixed(Arc::clone(&m), vec!["mock".into()]);
    std::thread::spawn(move || accept_nodes(listener, m, TOKEN.to_vec(), models));
    join(head_addr, "box-c", 3);
    wait_for("three connections", || manager.load().len() == 1 && manager.status()[0].up && manager.connections(0) == 3);
    let params = GenParams::default();
    let prompts: Vec<Vec<u32>> = (0..3).map(|k| (100 * k..100 * k + 24).collect()).collect();
    for (k, p) in prompts.iter().enumerate() {
        manager.place(k as u64 + 1, params, 0, "chatml", "mock", p, 8).expect("placed");
    }
    let started = Instant::now();
    let runs: Vec<_> = (0..3)
        .map(|k| {
            let m = Arc::clone(&manager);
            std::thread::spawn(move || m.generate(k + 1, 8, 60_000).expect("generated").tokens)
        })
        .collect();
    let outs: Vec<Vec<u32>> = runs.into_iter().map(|r| r.join().unwrap()).collect();
    assert!(started.elapsed() < Duration::from_secs(30));
    for (k, p) in prompts.iter().enumerate() {
        let (local, _) = mock_daemon().generate_tokens(p.clone(), params, 8, 0).unwrap();
        assert_eq!(outs[k], local, "session {} matches a local daemon", k + 1);
        manager.finish(k as u64 + 1);
    }
}

/// One of a joined node's links is lost while the head is not reading it (the lane dials again
/// in a moment): a session placed meanwhile goes to the node's other lane. The head used to
/// find the dead link in the slot it tried first, take the whole node for gone ("left; waiting
/// for it to join again") and close the lane that was still up.
#[test]
fn a_session_is_placed_on_a_joined_nodes_other_lane_when_one_link_is_lost() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let head_addr = listener.local_addr().unwrap().to_string();
    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    let manager = Arc::new(FleetManager::with_options(Vec::new(), PlacementPolicy::LoadAware, lease, 90, 1));
    let m = Arc::clone(&manager);
    let models = HeadModels::fixed(Arc::clone(&m), vec!["mock".into()]);
    std::thread::spawn(move || accept_nodes(listener, m, TOKEN.to_vec(), models));

    let node = NodeAgent::new(Arc::new(mock_daemon()), "box-l", "mock").with_max_lanes(2).with_auth(TOKEN.to_vec());
    // One lane at a time, so the first is in the slot a placement tries first.
    let dial = |lanes: usize| {
        let link = TcpStream::connect(&head_addr).unwrap();
        let its_link = link.try_clone().unwrap();
        let mut conn = node.connection();
        let served = std::thread::spawn(move || {
            let ep = Endpoint::from_tcp_secure(link, TOKEN, Role::Responder, Duration::from_secs(5)).unwrap();
            let _ = conn.serve(ep);
        });
        wait_for("the lane joined", || manager.load().len() == 1 && manager.status()[0].up && manager.connections(0) == lanes);
        (its_link, served)
    };
    let (first, first_served) = dial(1);
    let (_second, _second_served) = dial(2);
    first.shutdown(std::net::Shutdown::Both).unwrap();
    first_served.join().unwrap();

    let params = GenParams::default();
    let prompt: Vec<u32> = (400..424).collect();
    manager.place(1, params, 0, "chatml", "mock", &prompt, 8).expect("placed on the lane still up");
    let (local, _) = mock_daemon().generate_tokens(prompt, params, 8, 0).unwrap();
    assert_eq!(manager.generate(1, 8, 60_000).expect("generated").tokens, local);
    manager.finish(1);
}

#[test]
fn a_joined_node_keeps_a_connection_for_short_calls_when_its_head_asks() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let head_addr = listener.local_addr().unwrap().to_string();
    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    let manager = Arc::new(FleetManager::with_options(Vec::new(), PlacementPolicy::LoadAware, lease, 90, 1));
    let m = Arc::clone(&manager);
    let models = HeadModels::fixed(Arc::clone(&m), vec!["mock".into()]);
    std::thread::spawn(move || accept_nodes(listener, m, TOKEN.to_vec(), models));

    // As `superfluid node join` does: one connection per lane, and one more the first time the
    // head asks.
    let (ask, asked) = std::sync::mpsc::sync_channel::<()>(1);
    let node = NodeAgent::new(Arc::new(mock_daemon_ticking(Duration::from_millis(50))), "box-d", "mock")
        .with_max_lanes(2)
        .with_auth(TOKEN.to_vec())
        .with_on_control_ask(move || {
            let _ = ask.try_send(());
        });
    for _ in 0..2 {
        keep_dialing(head_addr.clone(), node.connection());
    }
    asked.recv_timeout(Duration::from_secs(10)).expect("the head asks for a connection for short calls");
    keep_dialing(head_addr, node.connection());
    wait_for("both lanes' connections", || manager.load().len() == 1 && manager.status()[0].up && manager.connections(0) == 2);

    // Both lanes generating, a state operation does not wait for either to end.
    let params = GenParams::default();
    for k in 0..2u64 {
        let prompt: Vec<u32> = (100 * k as u32..100 * k as u32 + 24).collect();
        manager.place(k + 1, params, 0, "chatml", "mock", &prompt, 8).expect("placed");
    }
    let runs: Vec<_> = (0..2)
        .map(|k| {
            let m = Arc::clone(&manager);
            std::thread::spawn(move || {
                m.generate(k + 1, 2000, 60_000).expect("generated");
                Instant::now()
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(300));
    manager
        .state_sync("mock", superfluid_proto::linkw::StateSyncReqMsg::Capabilities, &[])
        .expect("the node's capabilities");
    let answered = Instant::now();
    for run in runs {
        assert!(answered < run.join().unwrap(), "the state operation waited for a generation to end");
    }
}

#[test]
fn a_session_goes_to_a_joined_nodes_idle_lane_rather_than_wait_behind_a_generation() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let head_addr = listener.local_addr().unwrap().to_string();
    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    let manager = Arc::new(FleetManager::with_options(Vec::new(), PlacementPolicy::LoadAware, lease, 90, 1));
    let m = Arc::clone(&manager);
    let models = HeadModels::fixed(Arc::clone(&m), vec!["mock".into()]);
    std::thread::spawn(move || accept_nodes(listener, m, TOKEN.to_vec(), models));
    // Steps slow enough that the long generation outlasts the short ones by seconds.
    let node = NodeAgent::new(Arc::new(mock_daemon_ticking(Duration::from_millis(400))), "box-e", "mock")
        .with_max_lanes(2)
        .with_auth(TOKEN.to_vec());
    for _ in 0..2 {
        keep_dialing(head_addr.clone(), node.connection());
    }
    wait_for("both lanes' connections", || manager.load().len() == 1 && manager.status()[0].up && manager.connections(0) == 2);

    // A long generation holds one lane; short ones come and go on the other. Lanes taken in
    // turn would put the second short one behind the long one.
    let params = GenParams::default();
    let prompt = |k: u32| (100 * k..100 * k + 24).collect::<Vec<u32>>();
    manager.place(1, params, 0, "chatml", "mock", &prompt(1), 8).expect("placed");
    let long = {
        let m = Arc::clone(&manager);
        std::thread::spawn(move || {
            m.generate(1, 2000, 60_000).expect("generated");
            Instant::now()
        })
    };
    std::thread::sleep(Duration::from_millis(300));
    for k in 2..5u64 {
        manager.place(k, params, 0, "chatml", "mock", &prompt(k as u32), 8).expect("placed");
        manager.generate(k, 4, 60_000).expect("generated");
        manager.finish(k);
    }
    let shorts_done = Instant::now();
    assert!(shorts_done < long.join().unwrap(), "a short session waited for the long generation to end");
}

/// A node told to leave answers nothing more on a lane with nothing running: a generation the
/// head sends it then, one already on its way included, finds the link closed unanswered, and
/// the head runs it on another node.
#[test]
fn a_generation_sent_to_a_leaving_node_runs_on_another() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let head_addr = listener.local_addr().unwrap().to_string();
    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    let manager = Arc::new(FleetManager::with_options(Vec::new(), PlacementPolicy::LoadAware, lease, 90, 1));
    let m = Arc::clone(&manager);
    let models = HeadModels::fixed(Arc::clone(&m), vec!["mock".into()]);
    std::thread::spawn(move || accept_nodes(listener, m, TOKEN.to_vec(), models));

    // One lane, served once: a node that leaves dials no more.
    let leaving = NodeAgent::new(Arc::new(mock_daemon()), "box-f", "mock").with_max_lanes(1).with_auth(TOKEN.to_vec());
    let mut conn = leaving.connection();
    let at = head_addr.clone();
    let served = std::thread::spawn(move || {
        let ep = Endpoint::from_tcp_secure(TcpStream::connect(at).unwrap(), TOKEN, Role::Responder, Duration::from_secs(5)).unwrap();
        conn.serve(ep).is_ok()
    });
    wait_for("the first node joined", || manager.status().first().is_some_and(|n| n.up));
    let prompt: Vec<u32> = (400..432).collect();
    let params = GenParams::default();
    assert_eq!(manager.place(1, params, 0, "chatml", "mock", &prompt, 8).expect("placed"), 0);
    join(head_addr, "box-g", 1);
    wait_for("the second node joined", || manager.status().len() == 2 && manager.status().iter().all(|n| n.up));

    leaving.leave();
    let gen = manager.generate(1, 8, 60_000).expect("generated on the other node");
    let (local, _) = mock_daemon().generate_tokens(prompt, params, 8, 0).unwrap();
    assert_eq!(gen.tokens, local);
    assert_eq!(manager.load(), vec![0, 1], "the session moved to the node that stayed");
    assert!(served.join().unwrap(), "the leaving node's lane ended");
}

/// The read a lane is blocked in when its node is told to leave brings a generation the head
/// sent just then: the lane closes without starting it.
#[test]
fn a_leaving_node_does_not_start_a_generation_it_read_after_it_was_told() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap().to_string();
    let leaving = NodeAgent::new(Arc::new(mock_daemon()), "box-h", "mock").with_max_lanes(1).with_auth(TOKEN.to_vec());
    let mut conn = leaving.connection();
    let served = std::thread::spawn(move || {
        let ep = Endpoint::from_tcp_secure(TcpStream::connect(at).unwrap(), TOKEN, Role::Responder, Duration::from_secs(5)).unwrap();
        conn.serve(ep).is_ok()
    });
    let mut head = superfluid_daemon::fleet::FleetHead::accept(listener.accept().unwrap().0, TOKEN.to_vec()).unwrap();
    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    head.assign(1, GenParams::default(), 0, "chatml", lease).unwrap();
    head.append(1, &(400..432).collect::<Vec<u32>>()).unwrap();
    // Long enough for the lane to take both and wait in a read again.
    std::thread::sleep(Duration::from_millis(200));
    leaving.leave();
    assert!(head.generate(1, 8, 10_000).is_err(), "the leaving lane closed rather than run it");
    assert!(served.join().unwrap(), "the lane ended");
}

/// Encodes any text as more tokens than a socket's buffers hold, so the answer to one
/// tokenize waits on the head to read it.
struct Wide;

impl superfluid_engine::Tokenizer for Wide {
    fn encode(&self, _text: &str) -> Vec<u32> {
        // Four bytes each on the wire: 14 MB, under a frame's 16 MiB.
        vec![1 << 21; 3_500_000]
    }
    fn token_bytes(&self, token: u32) -> Vec<u8> {
        vec![token as u8]
    }
    fn vocab_size(&self) -> u32 {
        4
    }
    fn special_tokens(&self) -> Vec<(String, u32)> {
        Vec::new()
    }
    fn bos_token(&self) -> Option<u32> {
        None
    }
    fn eos_token(&self) -> u32 {
        0
    }
    fn chat_template_jinja(&self) -> String {
        String::new()
    }
}

/// A lane stuck sending to a head that has stopped reading does not hold up the node's leave,
/// so a drain's deadline starts, and its links can be cut, whatever the head does.
#[test]
fn a_leave_is_not_held_up_by_a_lane_stuck_sending() {
    use std::io::{Read, Write};
    use std::sync::atomic::AtomicBool;
    let head_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let head_at = head_listener.local_addr().unwrap();
    // Between the node and its head: passes everything until `stalled`, then stops reading what
    // the node sends.
    let proxy = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_at = proxy.local_addr().unwrap().to_string();
    let stalled = Arc::new(AtomicBool::new(false));
    let node = NodeAgent::new(Arc::new(mock_daemon()), "box-w", "mock")
        .with_max_lanes(1)
        .with_auth(TOKEN.to_vec())
        .with_tokenizer_of(Arc::new(Wide));
    let mut conn = node.connection();
    // The node's own end of its link, kept to cut it as a node's drain does (`Links::stop`).
    let link = TcpStream::connect(proxy_at).unwrap();
    let its_link = link.try_clone().unwrap();
    let served = std::thread::spawn(move || {
        let ep = Endpoint::from_tcp_secure(link, TOKEN, Role::Responder, Duration::from_secs(5)).unwrap();
        let _ = conn.serve(ep);
    });
    let from_node = proxy.accept().unwrap().0;
    let to_head = TcpStream::connect(head_at).unwrap();
    let (mut down_in, mut down_out) = (to_head.try_clone().unwrap(), from_node.try_clone().unwrap());
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut down_in, &mut down_out);
    });
    let (mut up_in, mut up_out, stop) = (from_node.try_clone().unwrap(), to_head.try_clone().unwrap(), Arc::clone(&stalled));
    std::thread::spawn(move || {
        let mut buf = [0u8; 16 * 1024];
        while !stop.load(Ordering::SeqCst) {
            match up_in.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if up_out.write_all(&buf[..n]).is_err() {
                        break;
                    }
                }
            }
        }
    });
    let mut head = superfluid_daemon::fleet::FleetHead::accept(head_listener.accept().unwrap().0, TOKEN.to_vec()).unwrap();
    stalled.store(true, Ordering::SeqCst);
    // The read that is under way when it stalls passes one last piece on.
    std::thread::spawn(move || {
        let _ = head.tokenize("mock", superfluid_proto::linkf::TokenizeMsg::Encode("anything".into()));
    });
    // Long enough for the lane to take the request and fill the socket with its answer.
    std::thread::sleep(Duration::from_millis(500));

    let (left_tx, left) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        node.leave();
        let _ = left_tx.send(());
    });
    let returned = left.recv_timeout(Duration::from_secs(5)).is_ok();
    // Unstick the lane whatever happened, so the test ends: by its own end of the link, which
    // fails the send it is blocked in. Closing the far end does not on Linux, where a peer
    // that shut down resets the link only when more data reaches it, and none does while its
    // receive window is shut; the lane then stayed in its send and this test never ended.
    let _ = its_link.shutdown(std::net::Shutdown::Both);
    let _ = from_node.shutdown(std::net::Shutdown::Both);
    let _ = to_head.shutdown(std::net::Shutdown::Both);
    assert!(returned, "the leave waited on a lane stuck sending to the head");
    served.join().unwrap();
}

#[test]
fn a_node_with_another_token_does_not_join() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let head_addr = listener.local_addr().unwrap().to_string();
    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    let manager = Arc::new(FleetManager::with_options(Vec::new(), PlacementPolicy::LoadAware, lease, 90, 1));
    let m = Arc::clone(&manager);
    let models = HeadModels::fixed(Arc::clone(&m), vec!["mock".into()]);
    std::thread::spawn(move || accept_nodes(listener, m, b"the head's token".to_vec(), models));
    let sock = TcpStream::connect(&head_addr).unwrap();
    let ep = Endpoint::from_tcp_secure(sock, TOKEN, Role::Responder, Duration::from_secs(5));
    assert!(ep.is_err(), "the handshake with another token must fail");
    std::thread::sleep(Duration::from_millis(200));
    assert!(manager.load().is_empty(), "nothing joined");
}

/// A mock daemon that speculates by prompt lookup, which proposes drafts on greedy lanes.
fn speculating_daemon() -> Daemon {
    let dir = std::env::temp_dir().join(format!("superfluid-join-{}-{}", std::process::id(), DIRS.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    let store = SessionStore::open(&dir.join("wal.log")).unwrap();
    let mut cfg = EngineConfig::default();
    cfg.spaces.retain(|s| s.kind == superfluid_abi::space_kind::PAGED_TOKEN_KV);
    let host = EngineHost::spawn(move || (MockEngine::new(cfg), None)).unwrap();
    let options = superfluid_daemon::DaemonOptions { speculate: Some("prompt-lookup".into()), ..Default::default() };
    Daemon::with_options(store, host, Box::new(MockCodec), options).unwrap()
}

/// `name`'s value in `metrics`, the line that starts with it whole; 0 where there is none.
fn metric(metrics: &str, name: &str) -> u64 {
    metrics.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.trim().parse().ok()).unwrap_or(0)
}

#[test]
fn a_head_reports_what_its_nodes_schedulers_count_per_node_and_summed() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let head_addr = listener.local_addr().unwrap().to_string();
    let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
    // The head reads its idle connections on its keepalive, as `serve` starts it: a status
    // reaches the head when a call or the keepalive reads the connection it came on, and
    // reading `/metrics` reads none.
    let manager = Arc::new(
        FleetManager::with_options(Vec::new(), PlacementPolicy::LoadAware, lease, 90, 1).with_retry_every(Duration::from_millis(200)),
    );
    manager.spawn_keepalive();
    let m = Arc::clone(&manager);
    let models = HeadModels::fixed(Arc::clone(&m), vec!["mock".into()]);
    std::thread::spawn(move || accept_nodes(listener, m, TOKEN.to_vec(), models));
    let dir = std::env::temp_dir().join(format!("superfluid-join-head-{}-{}", std::process::id(), DIRS.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    let head = Daemon::over_fleet(
        SessionStore::open(&dir.join("wal.log")).unwrap(),
        Box::new(superfluid_daemon::codec::MockChatCodec),
        Arc::clone(&manager),
        "mock".into(),
        Default::default(),
    )
    .unwrap();

    let daemon = Arc::new(speculating_daemon());
    let node = NodeAgent::new(Arc::clone(&daemon), "box-s", "mock").with_max_lanes(2).with_auth(TOKEN.to_vec());
    for _ in 0..2 {
        keep_dialing(head_addr.clone(), node.connection());
    }
    wait_for("both lanes' connections", || manager.load().len() == 1 && manager.status()[0].up && manager.connections(0) == 2);

    let mut prompt = Vec::new();
    for _ in 0..8 {
        prompt.extend_from_slice(&[11, 12, 13, 14, 15, 16, 17, 18]);
    }
    for k in 1..=2u64 {
        manager.place(k, GenParams::default(), 0, "chatml", "mock", &prompt, 24).expect("placed");
        manager.generate(k, 24, 60_000).expect("generated");
        manager.finish(k);
    }
    let stats = daemon.sched_stats();
    let (proposed, accepted, prefilled) = (
        stats.spec_proposed.load(Ordering::Relaxed),
        stats.spec_accepted.load(Ordering::Relaxed),
        stats.prefill_tokens.load(Ordering::Relaxed),
    );
    assert!(proposed > 0 && prefilled > 0, "the node speculated and prefilled");

    let labels = "{node=\"box-s\",addr=\"127.0.0.1\",model=\"mock\"}";
    // The node reports every 2 s, on each of its connections.
    wait_for("the node's counters reached the head", || {
        metric(&head.metrics_text(), &format!("superfluid_fleet_node_spec_proposed_total{labels}")) == proposed
    });
    let text = head.metrics_text();
    assert_eq!(metric(&text, &format!("superfluid_fleet_node_spec_accepted_total{labels}")), accepted, "{text}");
    assert_eq!(metric(&text, &format!("superfluid_fleet_node_prefill_tokens_total{labels}")), prefilled, "{text}");
    assert_eq!(metric(&text, "superfluid_spec_proposed_total"), proposed, "the head's own series sum its nodes': {text}");
    assert_eq!(metric(&text, "superfluid_spec_accepted_total"), accepted, "{text}");
    assert_eq!(metric(&text, "superfluid_prefill_tokens_total"), prefilled, "{text}");

    // A node that leaves takes its series, but not what it counted, from the head's own.
    manager.remove("box-s").expect("removed");
    let text = head.metrics_text();
    assert!(!text.contains("superfluid_fleet_node_spec_proposed_total{node=\"box-s\""), "{text}");
    assert_eq!(metric(&text, "superfluid_spec_proposed_total"), proposed, "{text}");
    assert_eq!(metric(&text, "superfluid_prefill_tokens_total"), prefilled, "{text}");
}
