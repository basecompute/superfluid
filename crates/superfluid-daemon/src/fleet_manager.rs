//! Head-side multi-node orchestration.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use superfluid_linkf::Liveness;
use superfluid_proto::linkf::Lease;

use crate::fleet::{FleetGeneration, FleetHead};
use crate::fleet_metrics::{Counts, NodeCounts};
use crate::wal::GenParams;
use crate::DaemonError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementPolicy {
    LoadAware,
    LeastLoaded,
    RoundRobin,
}

#[derive(Clone, Copy, Default)]
struct NodeLoad {
    kv_used: u64,
    kv_total: u64,
    lanes_active: u32,
    queue_depth: u32,
    decode_tokens_per_s: u32,
    prefill_tokens_per_s: u32,
    at: Option<std::time::Instant>,
}

impl NodeLoad {
    const TTL: std::time::Duration = std::time::Duration::from_secs(10);

    fn fresh(&self) -> bool {
        self.at.is_some_and(|t| t.elapsed() < Self::TTL)
    }

    fn pool_pct(&self) -> Option<u64> {
        (self.fresh() && self.kv_total > 0).then(|| self.kv_used * 100 / self.kv_total)
    }

    /// `typical` stands in for a rate this node has not reported yet: the mean of the nodes
    /// that have, so a node that has served nothing is neither shunned nor flooded.
    fn eta_ms(&self, inflight: u32, prompt_tokens: u64, expected_out: u64, typical: (u64, u64)) -> u64 {
        let ahead = if self.fresh() {
            self.lanes_active as u64 + self.queue_depth as u64 + inflight as u64
        } else {
            inflight as u64
        };
        const NOMINAL_DECODE: u64 = 20;
        const NOMINAL_PREFILL: u64 = 200;
        // A rate is what the node does when busy, so it stays true while the node idles; only the
        // load that piles up ahead of a request goes stale.
        let or = |reported: u32, typical: u64, nominal: u64| match (reported, typical) {
            (0, 0) => nominal,
            (0, t) => t,
            (r, _) => r as u64,
        };
        let decode = or(self.decode_tokens_per_s, typical.0, NOMINAL_DECODE);
        let prefill = or(self.prefill_tokens_per_s, typical.1, NOMINAL_PREFILL);
        let queued = ahead.saturating_mul(expected_out).saturating_mul(1_000) / decode;
        let mine = prompt_tokens.saturating_mul(1_000) / prefill
            + expected_out.saturating_mul(1_000) / decode;
        queued.saturating_add(mine)
    }
}

/// Keeps `node`'s live load and counters from each status `head` reads (weak, as the node owns
/// the head), adding what the counters add to `counted`, the head's sum of every node's; and
/// ends `head`'s calls once the node is removed.
fn watch(node: &Arc<NodeConn>, head: &mut FleetHead, counted: &Arc<Mutex<Counts>>) {
    head.removed_when(Arc::clone(&node.removed));
    let weak = Arc::downgrade(node);
    head.on_status(Arc::new(move |cap| {
        if let Some(node) = weak.upgrade() {
            *node.live.lock().expect("live") = FleetManager::load_from(cap);
        }
    }));
    let (weak, counted) = (Arc::downgrade(node), Arc::clone(counted));
    head.on_stats(Arc::new(move |stats| {
        if let Some(node) = weak.upgrade() {
            // The node's lock held while the sum takes what it adds, so two of its connections
            // reporting at once add each count once.
            let mut counts = node.counts.lock().expect("counts");
            let added = counts.absorb(stats);
            crate::fleet_metrics::add(&mut counted.lock().expect("counted"), &added);
        }
    }));
}

#[derive(Debug, Clone)]
pub struct NodeSpec {
    pub addr: String,
    pub auth: Vec<u8>,
}

struct NodeConn {
    spec: NodeSpec,
    conns: Vec<Mutex<Option<FleetHead>>>,
    /// A connection no generation takes, for short calls (a prompt's encoding, a state
    /// operation) while every lane's connection is held by a generation. The head dials it for
    /// a node it lists; a joined node dials it when asked, and one that predates the ask has none.
    control: Mutex<Option<FleetHead>>,
    /// How many of `conns` are in use: the count asked for, or the node's lanes once learned.
    open: std::sync::atomic::AtomicUsize,
    cursor: std::sync::atomic::AtomicUsize,
    /// Tokens this node has generated for the head, for `/metrics`.
    decoded: std::sync::atomic::AtomicU64,
    /// The last status any of its connections read, mid-generation included, for `/metrics`;
    /// the load placement reads is synced from a connection between calls.
    live: Mutex<NodeLoad>,
    /// The scheduler counters it reports, for `/metrics`.
    counts: Mutex<NodeCounts>,
    /// Set once the node is removed ([`FleetManager::remove`]); every connection to it reads it.
    removed: Arc<AtomicBool>,
}

impl NodeMeta {
    fn new() -> NodeMeta {
        NodeMeta {
            models: Vec::new(),
            identity: String::new(),
            peer: None,
            down_since: None,
            last_retry: None,
            learned: false,
            max_context_tokens: 0,
            windows: Vec::new(),
            max_lanes: 0,
            feature_flags: 0,
            load: NodeLoad::default(),
            tokenizer_refused: Vec::new(),
            since: std::time::Instant::now(),
            removed: false,
            refusal_said: false,
        }
    }

    fn up(&self) -> bool {
        self.down_since.is_none() && !self.removed
    }
}

impl NodeConn {
    fn checkout_next(&self) -> (usize, std::sync::MutexGuard<'_, Option<FleetHead>>) {
        let open = self.open.load(std::sync::atomic::Ordering::Relaxed).clamp(1, self.conns.len());
        let i = self.cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % open;
        (i, self.conns[i].lock().expect("node conn"))
    }

    /// A lane's connection for a new session: the next in turn that no call holds (connected,
    /// or for a node the head lists, one it can dial), else the first of those to come free.
    /// Taken strictly in turn, a session would wait out a generation still running while
    /// another lane is idle. None once `deadline` passes with every one still held.
    fn checkout_free(&self, deadline: Option<std::time::Instant>) -> Option<(usize, std::sync::MutexGuard<'_, Option<FleetHead>>)> {
        let open = self.open.load(std::sync::atomic::Ordering::Relaxed).clamp(1, self.conns.len());
        let start = self.cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dials = !self.spec.addr.starts_with(JOINED);
        let mut pause = std::time::Duration::from_millis(1);
        loop {
            let mut busy = false;
            for k in 0..open {
                let i = (start + k) % open;
                match self.conns[i].try_lock() {
                    Ok(guard) if guard.is_some() || dials => return Some((i, guard)),
                    Ok(_) | Err(std::sync::TryLockError::Poisoned(_)) => {}
                    Err(std::sync::TryLockError::WouldBlock) => busy = true,
                }
            }
            // None taken and none busy: a joined node's lanes not adopted yet.
            if !busy {
                let i = start % open;
                return Some((i, self.conns[i].lock().expect("node conn")));
            }
            if deadline.is_some_and(|at| std::time::Instant::now() >= at) {
                return None;
            }
            std::thread::sleep(pause);
            pause = (pause * 2).min(std::time::Duration::from_millis(10));
        }
    }

    /// A connection no call is using, so a short operation does not wait out a generation:
    /// a lane's when one is idle, else the control connection, else (a joined node without
    /// one) the next lane's in turn.
    fn checkout_idle(&self) -> std::sync::MutexGuard<'_, Option<FleetHead>> {
        let open = self.open.load(std::sync::atomic::Ordering::Relaxed).clamp(1, self.conns.len());
        for slot in &self.conns[..open] {
            if let Ok(guard) = slot.try_lock() {
                return guard;
            }
        }
        let control = self.control.lock().expect("node conn");
        if control.is_some() || !self.spec.addr.starts_with(JOINED) {
            return control;
        }
        drop(control);
        self.checkout_next().1
    }

    /// The connection for short calls, waited for if a call holds it, and never a lane's while
    /// the node has one: for what the head asks of its own accord, which can wait. A lane's
    /// connection that is idle may be the one a session was just placed on, and holding it for
    /// a question keeps that session, or the next one placed, off the node meanwhile. A joined
    /// node that dialed no such connection has only its lanes' ([`Self::checkout_idle`]).
    fn checkout_aside(&self) -> std::sync::MutexGuard<'_, Option<FleetHead>> {
        let control = self.control.lock().expect("node conn");
        if control.is_some() || !self.spec.addr.starts_with(JOINED) {
            return control;
        }
        drop(control);
        self.checkout_idle()
    }

    fn checkout_at(&self, i: usize) -> std::sync::MutexGuard<'_, Option<FleetHead>> {
        self.conns[i.min(self.conns.len() - 1)].lock().expect("node conn")
    }

    /// As [`Self::checkout_at`], none once `deadline` passes with the slot still held.
    fn checkout_at_by(
        &self,
        i: usize,
        deadline: Option<std::time::Instant>,
    ) -> Option<std::sync::MutexGuard<'_, Option<FleetHead>>> {
        let Some(at) = deadline else { return Some(self.checkout_at(i)) };
        let slot = &self.conns[i.min(self.conns.len() - 1)];
        let mut pause = std::time::Duration::from_millis(1);
        loop {
            match slot.try_lock() {
                Ok(guard) => return Some(guard),
                Err(std::sync::TryLockError::Poisoned(_)) => return Some(self.checkout_at(i)),
                Err(std::sync::TryLockError::WouldBlock) => {}
            }
            let left = at.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return None;
            }
            std::thread::sleep(pause.min(left));
            pause = (pause * 2).min(std::time::Duration::from_millis(10));
        }
    }

    fn reset(&self) {
        for slot in self.conns.iter().chain([&self.control]) {
            if let Ok(mut g) = slot.try_lock() {
                *g = None;
            }
        }
    }
}

#[derive(Clone)]
struct NodeMeta {
    models: Vec<String>,
    identity: String,
    /// Where a joined node dialed from, so a second machine with its name is told apart.
    peer: Option<std::net::IpAddr>,
    /// Set when the node failed; requests pass it over until the background retry connects.
    down_since: Option<std::time::Instant>,
    last_retry: Option<std::time::Instant>,
    learned: bool,
    max_context_tokens: u64,
    /// Each model's window, from a node that tells each of its models' (version 4): a node
    /// serving several holds each in a window of its own. A model not here has
    /// `max_context_tokens`.
    windows: Vec<(String, u64)>,
    max_lanes: u32,
    /// What the node stated of itself at its handshake ([`HelloAckF::feature_flags`]).
    ///
    /// [`HelloAckF::feature_flags`]: superfluid_proto::handshake::HelloAckF::feature_flags
    feature_flags: u64,
    load: NodeLoad,
    /// The models the node serves with a tokenizer other than the head's.
    tokenizer_refused: Vec<String>,
    /// When the node last came up or went down, or the head learned of it.
    since: std::time::Instant,
    /// Removed by [`FleetManager::remove`]: kept in place, as sessions and counters hold nodes
    /// by index, but never placed on, listed or dialed again, and its identity refused when it
    /// dials in, until the head restarts.
    removed: bool,
    /// Whether the head said it refused the removed node dialing in again, which it says once.
    refusal_said: bool,
}

#[derive(Debug, Clone)]
struct Placed {
    node: usize,
    params: GenParams,
    qos_class: u8,
    /// What its node had to state ([`RequestShape::needs`]), and any node it moves to.
    needs: u64,
    codec: String,
    model: String,
    tokens: Vec<u32>,
    slot: usize,
    epoch: u64,
    parked: bool,
}

struct Shared {
    meta: Vec<NodeMeta>,
    /// Finished sessions to revoke on a node: (node, slot, session, epoch).
    forgets: Vec<(usize, usize, u64, u64)>,
    sessions: BTreeMap<u64, Placed>,
    rr_cursor: usize,
    cancels: BTreeMap<u64, Arc<AtomicBool>>,
    inflight: Vec<u32>,
    claims: BTreeMap<u64, usize>,
}

pub struct FleetManager {
    nodes: std::sync::RwLock<Vec<Arc<NodeConn>>>,
    conns_by_lanes: bool,
    retry_every: std::time::Duration,
    liveness: Liveness,
    /// The tokenizer digest the head serves each model with: a node whose differs is not used
    /// for that model.
    tokenizers: std::sync::RwLock<std::collections::HashMap<String, u64>>,
    shared: Mutex<Shared>,
    /// Which node last ran each prompt prefix, to place the next turn where it is warm.
    warm: Mutex<crate::fleet_warm::Warm>,
    /// How many times the nodes serving may have changed ([`FleetManager::changes`]), and what
    /// wakes whoever waits for the next.
    changes: (Mutex<u64>, std::sync::Condvar),
    policy: PlacementPolicy,
    lease: Lease,
    pool_high_pct: u32,
    /// What every node's scheduler counters added since the head started, a node removed or
    /// restarted included, which the head's own series add.
    counted: Arc<Mutex<Counts>>,
}

struct InFlight<'a> {
    shared: &'a Mutex<Shared>,
    node: usize,
    session: u64,
}

impl<'a> InFlight<'a> {
    fn claim(shared: &'a Mutex<Shared>, node: usize, session: u64) {
        let mut sh = shared.lock().expect("shared");
        if let Some(prev) = sh.claims.insert(session, node) {
            if prev != node {
                if let Some(n) = sh.inflight.get_mut(prev) {
                    *n = n.saturating_sub(1);
                }
            } else {
                return;
            }
        }
        if let Some(n) = sh.inflight.get_mut(node) {
            *n = n.saturating_add(1);
        }
    }

    fn release(shared: &Mutex<Shared>, session: u64) {
        let mut sh = shared.lock().expect("shared");
        if let Some(node) = sh.claims.remove(&session) {
            if let Some(n) = sh.inflight.get_mut(node) {
                *n = n.saturating_sub(1);
            }
        }
    }

    fn guard(shared: &'a Mutex<Shared>, node: usize, session: u64) -> InFlight<'a> {
        Self::claim(shared, node, session);
        InFlight { shared, node, session }
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        let _ = self.node;
        Self::release(self.shared, self.session);
    }
}

#[derive(Clone, Copy, Default)]
pub struct RequestShape {
    pub prompt_tokens: u64,
    pub expected_out: u64,
    /// The node holding the longest prefix of the prompt warm, tried first while it has a
    /// lane free.
    pub warm: Option<usize>,
    /// What a node must state of itself to be placed on ([`HelloAckF::feature_flags`]): 0, or
    /// [`BATCH_INVARIANT`] for a generation that runs alone.
    ///
    /// [`HelloAckF::feature_flags`]: superfluid_proto::handshake::HelloAckF::feature_flags
    /// [`BATCH_INVARIANT`]: superfluid_proto::handshake::BATCH_INVARIANT
    pub needs: u64,
}

pub const DEFAULT_POOL_HIGH_PCT: u32 = 90;

/// 0: as many connections to a node as it has lanes, so each lane can be busy at once.
pub const DEFAULT_CONNS_PER_NODE: usize = 0;

const MAX_CONNS_PER_NODE: usize = 64;

/// The address a joined node is listed under: it dialed in, so the head cannot dial it.
const JOINED: &str = "joined:";

/// How often the background retry tries a node that failed.
pub const RETRY_DOWN_AFTER: std::time::Duration = std::time::Duration::from_secs(10);

/// One node as the head sees it now, for `/metrics`.
#[derive(Debug, Clone)]
pub struct NodeStatus {
    /// The node's identity, or the address the head dials while it has not answered.
    pub name: String,
    /// The address it joined from or is dialed at.
    pub addr: String,
    pub up: bool,
    /// Connections open to it: its lanes, once it answered.
    pub lanes: usize,
    /// Generations the head has in flight there.
    pub lanes_active: u32,
    pub queue_depth: u32,
    pub kv_blocks_used: u64,
    pub kv_blocks_total: u64,
    pub decode_tokens: u64,
    /// The models the head places on it, from its report: none until it has reported.
    pub models: Vec<String>,
    /// The scheduler counters it reports ([`crate::fleet_metrics::NODE_COUNTERS`]), over each
    /// of its starts the head saw; `None` until it has, as from a node released before them.
    pub counters: Option<Counts>,
}

/// One node as the head lists it (`GET /v1/fleet/nodes`).
#[derive(Debug, Clone)]
pub struct NodeEntry {
    pub status: NodeStatus,
    /// Whether it dialed the head (`superfluid node join`), rather than the head dialing it
    /// (`--fleet`).
    pub joined: bool,
    /// The window and lanes it reported; 0 until it has.
    pub max_context_tokens: u64,
    pub max_lanes: u32,
    /// Sessions placed on it now, as [`FleetManager::load`] counts them.
    pub sessions: usize,
    /// When it last came up or went down, or the head learned of it.
    pub since: std::time::SystemTime,
}

/// Why [`FleetManager::remove`] removed nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoveError {
    /// No node the head lists goes by the name.
    Unknown,
    /// Several do, at these addresses.
    Ambiguous(Vec<String>),
}

#[derive(Debug, Clone)]
pub struct NodeReport {
    pub addr: String,
    pub identity: String,
    pub models: Vec<String>,
    pub max_context_tokens: u64,
    pub max_lanes: u32,
}

impl FleetManager {
    pub fn new(nodes: Vec<NodeSpec>, policy: PlacementPolicy, lease: Lease) -> FleetManager {
        Self::with_pool_high(nodes, policy, lease, DEFAULT_POOL_HIGH_PCT)
    }

    pub fn with_pool_high(
        nodes: Vec<NodeSpec>,
        policy: PlacementPolicy,
        lease: Lease,
        pool_high_pct: u32,
    ) -> FleetManager {
        Self::with_options(nodes, policy, lease, pool_high_pct, DEFAULT_CONNS_PER_NODE)
    }

    pub fn with_options(
        nodes: Vec<NodeSpec>,
        policy: PlacementPolicy,
        lease: Lease,
        pool_high_pct: u32,
        conns_per_node: usize,
    ) -> FleetManager {
        let meta = vec![NodeMeta::new(); nodes.len()];
        let node_count = nodes.len();
        let nodes = nodes
            .into_iter()
            .map(|spec| {
                Arc::new(NodeConn {
                    spec,
                    conns: (0..if conns_per_node == 0 { MAX_CONNS_PER_NODE } else { conns_per_node })
                        .map(|_| Mutex::new(None))
                        .collect(),
                    control: Mutex::new(None),
                    open: std::sync::atomic::AtomicUsize::new(conns_per_node.max(1)),
                    cursor: std::sync::atomic::AtomicUsize::new(0),
                    decoded: std::sync::atomic::AtomicU64::new(0),
                    live: Mutex::new(NodeLoad::default()),
                    counts: Mutex::new(NodeCounts::default()),
                    removed: Arc::new(AtomicBool::new(false)),
                })
            })
            .collect();
        FleetManager {
            nodes: std::sync::RwLock::new(nodes),
            conns_by_lanes: conns_per_node == 0,
            retry_every: RETRY_DOWN_AFTER,
            liveness: Liveness::DEFAULT,
            tokenizers: Default::default(),
            warm: Default::default(),
            changes: Default::default(),
            shared: Mutex::new(Shared {
                meta,
                sessions: BTreeMap::new(),
                forgets: Vec::new(),
                rr_cursor: 0,
            inflight: vec![0; node_count],
                claims: BTreeMap::new(),
                cancels: BTreeMap::new(),
            }),
            policy,
            lease,
            pool_high_pct: pool_high_pct.clamp(1, 100),
            counted: Default::default(),
        }
    }

    fn node(&self, i: usize) -> Arc<NodeConn> {
        Arc::clone(&self.nodes.read().expect("nodes")[i])
    }

    fn node_count(&self) -> usize {
        self.nodes.read().expect("nodes").len()
    }

    /// Takes in a node that dialed the head: one seen before, by identity, gets its slot
    /// back; a new one gets a slot of its own. `true` for a new one.
    /// Takes in a connection from a node that dialed the head. The node has a slot per lane it
    /// advertised and fills one per connection it opens, so it runs as many generations at
    /// once as it dialed; a node seen before, by identity, takes its slots back, unless it is
    /// still connected from another address, which is a second machine with the same name.
    /// Returns the node's index, whether it is new, and its open connections.
    pub fn adopt(&self, head: FleetHead, peer: std::net::IpAddr) -> Result<(usize, bool, usize), String> {
        let identity = head.node().node_identity.clone();
        let lanes = (head.node().capacity.max_lanes as usize).max(1);
        // A new node is listed with its first slot already held here, and let go only once this
        // connection is in it: a call that reaches the node meanwhile (a probe, a placement)
        // waits for the connection rather than find the slot empty and take the node for gone.
        let fresh: Arc<NodeConn>;
        let mut first = None;
        let (i, new) = {
            let mut sh = self.shared.lock().expect("shared");
            match sh.meta.iter().position(|m| m.identity == identity) {
                Some(i) if sh.meta[i].removed => {
                    drop(sh);
                    let mut head = head;
                    head.say_removed();
                    return Err(format!("'{identity}' was removed from this fleet; it is refused until this head restarts"));
                }
                Some(i) => {
                    let node = self.node(i);
                    let connected = node.conns.iter().any(in_use);
                    if connected && sh.meta[i].peer.is_some_and(|p| p != peer) {
                        return Err(format!(
                            "another node named '{identity}' is joined from {}; give this one --identity",
                            sh.meta[i].peer.expect("peer")
                        ));
                    }
                    sh.meta[i].peer = Some(peer);
                    (i, false)
                }
                None => {
                    fresh = Arc::new(NodeConn {
                        spec: NodeSpec { addr: format!("{JOINED}{identity}"), auth: Vec::new() },
                        conns: (0..lanes).map(|_| Mutex::new(None)).collect(),
                        control: Mutex::new(None),
                        open: std::sync::atomic::AtomicUsize::new(1),
                        cursor: std::sync::atomic::AtomicUsize::new(0),
                        decoded: std::sync::atomic::AtomicU64::new(0),
                        live: Mutex::new(NodeLoad::default()),
                        counts: Mutex::new(NodeCounts::default()),
                        removed: Arc::new(AtomicBool::new(false)),
                    });
                    first = Some(fresh.conns[0].lock().expect("node conn"));
                    let mut nodes = self.nodes.write().expect("nodes");
                    nodes.push(Arc::clone(&fresh));
                    // Listed as down until its connection is in place, so no request lands
                    // on an empty slot meanwhile.
                    let mut meta = NodeMeta::new();
                    meta.identity = identity.clone();
                    meta.peer = Some(peer);
                    meta.down_since = Some(std::time::Instant::now());
                    sh.meta.push(meta);
                    sh.inflight.push(0);
                    (nodes.len() - 1, true)
                }
            }
        };
        self.sync_meta(i, &head);
        let node = self.node(i);
        let mut head = head;
        head.keep_alive(self.liveness);
        watch(&node, &mut head, &self.counted);
        if let Some(mut first) = first {
            // A new node has no connection for short calls yet.
            let _ = head.ask_control();
            *first = Some(head);
        } else {
            let slot = node.conns.iter().position(|c| !in_use(c));
            let has_control = node.control.lock().expect("node conn").is_some();
            match slot {
                Some(slot) => {
                    if !has_control {
                        let _ = head.ask_control();
                    }
                    *node.checkout_at(slot) = Some(head);
                }
                // One past its lanes is the connection it dialed when asked.
                None if !has_control => *node.control.lock().expect("node conn") = Some(head),
                None => *node.checkout_at(0) = Some(head),
            }
        }
        let open = node.conns.iter().filter(|c| in_use(c)).count();
        node.open.store(open.max(1), std::sync::atomic::Ordering::Relaxed);
        if new {
            // Listed as down only until this connection was in place: not a return.
            let mut sh = self.shared.lock().expect("shared");
            sh.meta[i].down_since = None;
            sh.meta[i].since = std::time::Instant::now();
        } else {
            self.mark_up(i);
        }
        self.changed();
        Ok((i, new, open))
    }

    /// How many times the nodes serving may have changed since the head started: a connection
    /// made to a node or taken in from one (a node that started again comes back on a new one),
    /// a node found down, a node removed. What the head keeps of its nodes that a node's start
    /// decides, as its capability record is, is read again when this moves.
    pub fn changes(&self) -> u64 {
        *self.changes.0.lock().expect("changes")
    }

    /// Returns once [`Self::changes`] is no longer `seen`, or after `at_most`.
    pub fn wait_for_change(&self, seen: u64, at_most: std::time::Duration) {
        let (count, moved) = &self.changes;
        drop(moved.wait_timeout_while(count.lock().expect("changes"), at_most, |now| *now == seen).expect("changes"));
    }

    fn changed(&self) {
        let (count, moved) = &self.changes;
        *count.lock().expect("changes") += 1;
        moved.notify_all();
    }

    /// The connections a node has open.
    pub fn connections(&self, i: usize) -> usize {
        self.node(i).open.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn load(&self) -> Vec<usize> {
        let sh = self.shared.lock().expect("shared");
        let mut counts = vec![0usize; self.node_count()];
        for p in sh.sessions.values() {
            if !p.parked {
                counts[p.node] += 1;
            }
        }
        counts
    }

    /// What the scheduler counters of every node the head has had added since it started,
    /// those since removed included: the sum the head's own series add, which only grows.
    pub fn node_counts(&self) -> Counts {
        *self.counted.lock().expect("counted")
    }

    /// Every node the head knows, in the order it learned them, but those removed.
    pub fn status(&self) -> Vec<NodeStatus> {
        self.nodes().into_iter().map(|n| n.status).collect()
    }

    /// Every node the head knows, as [`Self::status`] gives it and more, for the head's list.
    pub fn nodes(&self) -> Vec<NodeEntry> {
        self.listed().into_iter().map(|(_, n)| n).collect()
    }

    /// The nodes not removed, each with its index.
    fn listed(&self) -> Vec<(usize, NodeEntry)> {
        let nodes: Vec<Arc<NodeConn>> = self.nodes.read().expect("nodes").clone();
        let sh = self.shared.lock().expect("shared");
        let mut sessions = vec![0usize; nodes.len()];
        for p in sh.sessions.values().filter(|p| !p.parked) {
            if let Some(n) = sessions.get_mut(p.node) {
                *n += 1;
            }
        }
        let now = (std::time::SystemTime::now(), std::time::Instant::now());
        nodes
            .iter()
            .zip(&sh.meta)
            .zip(&sh.inflight)
            .enumerate()
            .filter(|(_, ((_, meta), _))| !meta.removed)
            .map(|(i, ((node, meta), &inflight))| {
                let live = *node.live.lock().expect("live");
                let load = if live.at > meta.load.at { live } else { meta.load };
                let addr = match (&meta.peer, node.spec.addr.strip_prefix(JOINED)) {
                    (Some(peer), Some(_)) => peer.to_string(),
                    _ => node.spec.addr.clone(),
                };
                let status = NodeStatus {
                    name: if meta.identity.is_empty() { addr.clone() } else { meta.identity.clone() },
                    addr,
                    up: meta.up() && meta.learned,
                    lanes: node.open.load(Ordering::Relaxed),
                    lanes_active: inflight,
                    queue_depth: load.queue_depth,
                    kv_blocks_used: load.kv_used,
                    kv_blocks_total: load.kv_total,
                    decode_tokens: node.decoded.load(Ordering::Relaxed),
                    models: meta.models.clone(),
                    counters: node.counts.lock().expect("counts").total(),
                };
                let entry = NodeEntry {
                    status,
                    joined: node.spec.addr.starts_with(JOINED),
                    max_context_tokens: meta.max_context_tokens,
                    max_lanes: meta.max_lanes,
                    sessions: sessions[i],
                    since: now.0 - now.1.saturating_duration_since(meta.since),
                };
                (i, entry)
            })
            .collect()
    }

    /// Removes the node `name` names, by its identity or else the address it is listed at, until
    /// the head restarts; the node as it was listed. It is no longer placed on, listed or counted.
    /// Each of its idle connections tells it so and closes; a call holding one ends at its next
    /// read, as on a node lost, and a session there moves to another node as it does then. The
    /// head dials it no more, and refuses its identity when it dials in.
    pub fn remove(&self, name: &str) -> Result<NodeEntry, RemoveError> {
        let listed = self.listed();
        let mut named: Vec<&(usize, NodeEntry)> = listed.iter().filter(|(_, n)| n.status.name == name).collect();
        if named.is_empty() {
            named = listed.iter().filter(|(_, n)| n.status.addr == name).collect();
        }
        let (i, entry) = match named[..] {
            [] => return Err(RemoveError::Unknown),
            [(i, entry)] => (*i, entry.clone()),
            _ => return Err(RemoveError::Ambiguous(named.iter().map(|(_, n)| n.status.addr.clone()).collect())),
        };
        {
            let mut sh = self.shared.lock().expect("shared");
            if sh.meta[i].removed {
                return Err(RemoveError::Unknown);
            }
            sh.meta[i].removed = true;
            // Down, so that losing its connections says nothing more.
            sh.meta[i].down_since.get_or_insert_with(std::time::Instant::now);
            sh.forgets.retain(|&(n, ..)| n != i);
        }
        let node = self.node(i);
        node.removed.store(true, Ordering::SeqCst);
        for slot in node.conns.iter().chain([&node.control]) {
            if let Some(mut head) = slot.try_lock().ok().and_then(|mut g| g.take()) {
                std::thread::spawn(move || head.say_removed());
            }
        }
        self.changed();
        Ok(entry)
    }

    /// Whether a node dialing in from `peer` as `identity` is one the head removed, to be refused
    /// whether it comes to serve or only to ask what the head serves
    /// ([`FleetHead::accept_serving`]). Said once per node, as a node that predates being told
    /// dials again.
    pub fn refuses(&self, identity: &str, peer: std::net::IpAddr) -> bool {
        let say = {
            let mut sh = self.shared.lock().expect("shared");
            let Some(meta) = sh.meta.iter_mut().find(|m| m.identity == identity && m.removed) else {
                return false;
            };
            !std::mem::replace(&mut meta.refusal_said, true)
        };
        if say {
            eprintln!("superfluid: fleet node '{identity}' at {peer} was removed; refusing it until this head restarts");
            crate::events::emit(
                "fleet.node.refused",
                serde_json::json!({"addr": peer.to_string(), "node": identity, "reason": "it was removed; refused until this head restarts"}),
            );
        }
        true
    }

    /// The nodes up now that serve `model`, and every node the head knows.
    /// Nodes up of all the head knows, whatever each serves.
    pub fn nodes_up(&self) -> (usize, usize) {
        let sh = self.shared.lock().expect("shared");
        (sh.meta.iter().filter(|m| m.up() && m.learned).count(), Self::known(&sh))
    }

    pub fn serving(&self, model: &str) -> (usize, usize) {
        let sh = self.shared.lock().expect("shared");
        let up = (0..sh.meta.len())
            .filter(|&i| sh.meta[i].up() && sh.meta[i].learned && Self::serves(&sh, i, model))
            .count();
        (up, Self::known(&sh))
    }

    /// The nodes the head knows, but those removed.
    fn known(sh: &Shared) -> usize {
        sh.meta.iter().filter(|m| !m.removed).count()
    }

    pub fn node_of(&self, session: u64) -> Option<String> {
        let sh = self.shared.lock().expect("shared");
        let node = sh.sessions.get(&session)?.node;
        Some(sh.meta[node].identity.clone())
    }

    /// How often a node that failed is tried again in the background (default
    /// [`RETRY_DOWN_AFTER`]).
    pub fn with_retry_every(mut self, every: std::time::Duration) -> FleetManager {
        self.retry_every = every;
        self
    }

    /// Serves `model` only on nodes whose tokenizer has `digest` ([`crate::fleet::tokenizer_digest`]);
    /// a node that does not say is taken at its word.
    pub fn expect_tokenizer(&self, model: &str, digest: u64) {
        self.tokenizers.write().expect("tokenizers").insert(model.to_string(), digest);
    }

    /// As [`Self::expect_tokenizer`], for a model the head holds no digest for yet: the first
    /// node to bring a model sets the digest the others are held to. A digest of 0 (a node that
    /// does not say) sets none.
    pub fn expect_tokenizer_first(&self, model: &str, digest: u64) {
        if digest != 0 {
            self.tokenizers.write().expect("tokenizers").entry(model.to_string()).or_insert(digest);
        }
    }

    /// How the head's connections are kept alive (default [`Liveness::DEFAULT`]); the
    /// background tend reads each idle one every `heartbeat`.
    pub fn with_liveness(mut self, liveness: Liveness) -> FleetManager {
        self.liveness = liveness;
        self
    }

    /// Remembers in `path` which node ran each prompt prefix, so a restarted head still places
    /// a conversation's next turn on the node that has it warm.
    pub fn with_warm_log(mut self, path: std::path::PathBuf) -> FleetManager {
        self.warm = Mutex::new(crate::fleet_warm::Warm::kept_in(path));
        self
    }

    fn mark_unhealthy(&self, i: usize, why: &dyn std::fmt::Display) {
        let mut sh = self.shared.lock().expect("shared");
        if sh.meta[i].down_since.is_none() {
            let now = std::time::Instant::now();
            sh.meta[i].down_since = Some(now);
            sh.meta[i].last_retry = Some(now);
            sh.meta[i].since = now;
            tracing::warn!("fleet: node {} is down ({why}); retrying it in the background", self.label(&sh, i));
            drop(sh);
            self.changed();
        }
    }

    fn mark_up(&self, i: usize) {
        let mut sh = self.shared.lock().expect("shared");
        if sh.meta[i].removed {
            return;
        }
        if let Some(since) = sh.meta[i].down_since.take() {
            sh.meta[i].since = std::time::Instant::now();
            tracing::info!("fleet: node {} is back after {} s", self.label(&sh, i), since.elapsed().as_secs());
        }
    }

    fn label(&self, sh: &Shared, i: usize) -> String {
        let node = self.node(i);
        let addr = &node.spec.addr;
        match sh.meta[i].identity.as_str() {
            "" => addr.clone(),
            id => format!("{id} ({addr})"),
        }
    }

    fn identity(&self, i: usize) -> String {
        let sh = self.shared.lock().expect("shared");
        self.label(&sh, i)
    }

    fn active_node(&self, session: u64) -> Result<usize, DaemonError> {
        let sh = self.shared.lock().expect("shared");
        let p = sh
            .sessions
            .get(&session)
            .ok_or(DaemonError::UnknownSession(session))?;
        if p.parked {
            return Err(DaemonError::Config("session is parked; resume it first"));
        }
        Ok(p.node)
    }

    fn ensure_connected(&self, i: usize, guard: &mut Option<FleetHead>) -> Result<(), DaemonError> {
        if guard.is_some() {
            return Ok(());
        }
        let node = self.node(i);
        let spec = &node.spec;
        if node.removed.load(Ordering::SeqCst) {
            return Err(DaemonError::FleetNode { addr: spec.addr.clone(), why: crate::fleet::REMOVED_WHY.into() });
        }
        if spec.addr.starts_with(JOINED) {
            let e = DaemonError::FleetNode { addr: spec.addr.clone(), why: "left; waiting for it to join again".into() };
            self.mark_unhealthy(i, &e);
            return Err(e);
        }
        match FleetHead::connect(&spec.addr, spec.auth.clone()) {
            Ok(mut head) => {
                head.keep_alive(self.liveness);
                watch(&node, &mut head, &self.counted);
                self.sync_meta(i, &head);
                *guard = Some(head);
                self.changed();
                Ok(())
            }
            Err(e) => {
                self.mark_unhealthy(i, &e);
                Err(e)
            }
        }
    }

    /// A fresh connection knows none of the sessions placed over the one it replaced; this
    /// places the session on it again from what the head kept.
    fn rebind(&self, session: u64, head: &mut FleetHead) -> Result<(), DaemonError> {
        if head.knows(session) {
            return Ok(());
        }
        let p = self
            .shared
            .lock()
            .expect("shared")
            .sessions
            .get(&session)
            .cloned()
            .ok_or(DaemonError::UnknownSession(session))?;
        let epoch = head.assign_for(session, p.params, p.qos_class, &p.codec, &p.model, self.lease)?;
        if !p.tokens.is_empty() {
            head.append(session, &p.tokens)?;
        }
        if let Some(p) = self.shared.lock().expect("shared").sessions.get_mut(&session) {
            p.epoch = epoch;
        }
        Ok(())
    }

    /// Rebinds the session on the slot's connection, dropping the connection only when the link
    /// itself failed.
    fn rebind_on(&self, session: u64, guard: &mut Option<FleetHead>) -> Result<(), DaemonError> {
        let r = self.rebind(session, guard.as_mut().expect("connected"));
        if let Err(e) = &r {
            if is_fatal_node(e) {
                *guard = None;
            }
        }
        r
    }

    pub fn advertised_context(&self, model: &str) -> Option<u64> {
        let sh = self.shared.lock().expect("shared");
        (0..self.node_count())
            .filter(|&i| sh.meta[i].up() && Self::serves(&sh, i, model))
            .map(|i| Self::window(&sh, i, model))
            .filter(|&c| c > 0)
            .max()
    }

    /// The longest context node `i` holds for `model`; 0 when not known.
    fn window(sh: &Shared, i: usize, model: &str) -> u64 {
        let meta = &sh.meta[i];
        meta.windows.iter().find(|(m, _)| m == model).map_or(meta.max_context_tokens, |&(_, w)| w)
    }

    fn serves(sh: &Shared, i: usize, model: &str) -> bool {
        !sh.meta[i].learned || sh.meta[i].models.iter().any(|m| m == model)
    }

    /// Whether node `i` states each of `needs`, or has not said yet: one learned at placement
    /// is asked again there.
    fn states(sh: &Shared, i: usize, needs: u64) -> bool {
        !sh.meta[i].learned || sh.meta[i].feature_flags & needs == needs
    }

    /// For a generation that asks `needs` of its node: a refusal naming the nodes up that serve
    /// `model` when none of them states it; none while one does, or none is up to say.
    pub fn needs_refusal(&self, model: &str, needs: u64) -> Option<DaemonError> {
        if needs == 0 {
            return None;
        }
        let sh = self.shared.lock().expect("shared");
        let serving: Vec<usize> =
            (0..sh.meta.len()).filter(|&i| sh.meta[i].up() && sh.meta[i].learned && Self::serves(&sh, i, model)).collect();
        if serving.is_empty() || serving.iter().any(|&i| Self::states(&sh, i, needs)) {
            return None;
        }
        let names: Vec<String> = serving.iter().map(|&i| sh.meta[i].identity.clone()).collect();
        Some(crate::fleet::older_node(&names.join(", "), crate::fleet::needs_what(needs)))
    }

    fn holds(sh: &Shared, i: usize, model: &str, len: u64) -> bool {
        let max = Self::window(sh, i, model);
        max == 0 || len <= max
    }

    fn length_refusal(&self, cand: &[usize], model: &str, len: u64) -> Option<DaemonError> {
        let sh = self.shared.lock().expect("shared");
        let eligible: Vec<usize> =
            cand.iter().copied().filter(|&i| Self::serves(&sh, i, model)).collect();
        if eligible.is_empty() || eligible.iter().any(|&i| Self::holds(&sh, i, model, len)) {
            return None;
        }
        Some(DaemonError::StreamTooLong {
            len,
            max: eligible.iter().map(|&i| Self::window(&sh, i, model)).max().unwrap_or(0),
        })
    }

    fn sync_meta(&self, i: usize, head: &FleetHead) {
        let mut sh = self.shared.lock().expect("shared");
        let cap = &head.node().capacity;
        let (models, refused): (Vec<String>, Vec<String>) = {
            let ours = self.tokenizers.read().expect("tokenizers");
            head.node().loadable_models.iter().cloned().partition(|m| {
                let theirs = head.tokenizer_of(m);
                ours.get(m).is_none_or(|&d| d == 0 || theirs == 0 || d == theirs)
            })
        };
        if !refused.is_empty() && sh.meta[i].tokenizer_refused != refused {
            tracing::warn!(
                "fleet: node {} tokenizes {} otherwise than this head does, so nothing for it is placed there; \
                 serve the same build of the model on both",
                self.label(&sh, i),
                refused.join(", ")
            );
        }
        sh.meta[i].tokenizer_refused = refused;
        sh.meta[i].models = models;
        sh.meta[i].max_context_tokens = cap.max_context_tokens;
        sh.meta[i].windows = head.models().iter().map(|m| (m.name.clone(), m.max_context_tokens)).collect();
        sh.meta[i].max_lanes = cap.max_lanes;
        sh.meta[i].feature_flags = head.node().feature_flags;
        sh.meta[i].identity = head.node().node_identity.clone();
        sh.meta[i].learned = true;
        sh.meta[i].load = Self::load_from(cap);
        let node = self.node(i);
        if self.conns_by_lanes && !node.spec.addr.starts_with(JOINED) {
            let (lanes, pool) = (cap.max_lanes.max(1) as usize, node.conns.len());
            let was = node.open.swap(lanes.min(pool), std::sync::atomic::Ordering::Relaxed);
            if lanes > pool && was != pool {
                tracing::warn!(
                    "fleet: node {} has {lanes} lanes; the head opens at most {pool} connections to it",
                    self.label(&sh, i)
                );
            }
        }
    }

    fn load_from(cap: &superfluid_proto::handshake::CapacitySummary) -> NodeLoad {
        NodeLoad {
            kv_used: cap.kv_blocks_used,
            kv_total: cap.kv_blocks_total,
            lanes_active: cap.lanes_active,
            queue_depth: cap.queue_depth,
            decode_tokens_per_s: cap.decode_tokens_per_s,
            prefill_tokens_per_s: cap.prefill_tokens_per_s,
            at: Some(std::time::Instant::now()),
        }
    }

    fn replacement_shape(tokens: &[u32], expected_out: u64, needs: u64) -> RequestShape {
        RequestShape {
            prompt_tokens: tokens.len() as u64,
            expected_out,
            warm: None,
            needs,
        }
    }

    fn candidates_claiming(
        &self,
        model: &str,
        claim_for: Option<u64>,
        shape: RequestShape,
    ) -> Vec<usize> {
        let mut sh = self.shared.lock().expect("shared");
        let mut load = vec![0usize; self.node_count()];
        for p in sh.sessions.values() {
            if !p.parked {
                load[p.node] += 1;
            }
        }
        let mut cand: Vec<usize> = (0..self.node_count())
            .filter(|&i| sh.meta[i].up() && Self::serves(&sh, i, model) && Self::states(&sh, i, shape.needs))
            .collect();
        match self.policy {
            PlacementPolicy::LoadAware => {
                let fits: Vec<usize> = cand
                    .iter()
                    .copied()
                    .filter(|&i| Self::holds(&sh, i, model, shape.prompt_tokens))
                    .collect();
                let judged: &[usize] = if fits.is_empty() { &cand } else { &fits };
                let hot: Vec<usize> = judged
                    .iter()
                    .copied()
                    .filter(|&i| {
                        sh.meta[i].load.pool_pct().is_some_and(|p| p >= self.pool_high_pct as u64)
                    })
                    .collect();
                if hot.len() < judged.len() {
                    cand.retain(|i| !hot.contains(i));
                }
                let inflight = sh.inflight.clone();
                let mean = |rate: fn(&NodeLoad) -> u32| {
                    let known: Vec<u64> =
                        cand.iter().map(|&i| rate(&sh.meta[i].load) as u64).filter(|&r| r > 0).collect();
                    known.iter().sum::<u64>() / (known.len() as u64).max(1)
                };
                let typical = (mean(|l| l.decode_tokens_per_s), mean(|l| l.prefill_tokens_per_s));
                cand.sort_by_key(|&i| {
                    (
                        sh.meta[i].load.eta_ms(inflight[i], shape.prompt_tokens, shape.expected_out, typical),
                        load[i],
                    )
                });
            }
            PlacementPolicy::LeastLoaded => {
                let inflight = sh.inflight.clone();
                cand.sort_by_key(|&i| load[i] + inflight[i] as usize);
            }
            PlacementPolicy::RoundRobin => {
                let n = self.node_count().max(1);
                let c = sh.rr_cursor % n;
                cand.sort_by_key(|&i| (i + n - c) % n);
                sh.rr_cursor = sh.rr_cursor.wrapping_add(1);
            }
        }
        if let Some(w) = shape.warm.filter(|_| self.policy != PlacementPolicy::RoundRobin) {
            if let Some(at) = cand.iter().position(|&i| i == w) {
                let lanes = self.node(w).open.load(Ordering::Relaxed).max(1);
                if (sh.inflight[w] as usize) < lanes {
                    let w = cand.remove(at);
                    cand.insert(0, w);
                }
            }
        }
        if let (Some(session), Some(&winner)) = (claim_for, cand.first()) {
            Self::claim_locked(&mut sh, winner, session);
        }
        cand
    }

    /// The slot's connection, dropped first if the node closed it while it sat idle: a write
    /// into a closed socket can look like it succeeded.
    fn checkout_live(node_conn: &NodeConn, slot: usize) -> std::sync::MutexGuard<'_, Option<FleetHead>> {
        Self::checkout_live_by(node_conn, slot, None).expect("no deadline to pass")
    }

    /// As [`Self::checkout_live`], none once `deadline` passes with the slot still held.
    fn checkout_live_by(
        node_conn: &NodeConn,
        slot: usize,
        deadline: Option<std::time::Instant>,
    ) -> Option<std::sync::MutexGuard<'_, Option<FleetHead>>> {
        let mut guard = node_conn.checkout_at_by(slot, deadline)?;
        if guard.as_mut().is_some_and(|h| h.drain_status().is_err()) {
            *guard = None;
        }
        Some(guard)
    }

    fn slot_of(&self, session: u64) -> usize {
        self.shared
            .lock()
            .expect("shared")
            .sessions
            .get(&session)
            .map(|p| p.slot)
            .unwrap_or(0)
    }

    fn claim_locked(sh: &mut Shared, node: usize, session: u64) {
        if let Some(prev) = sh.claims.insert(session, node) {
            if prev == node {
                return;
            }
            if let Some(n) = sh.inflight.get_mut(prev) {
                *n = n.saturating_sub(1);
            }
        }
        if let Some(n) = sh.inflight.get_mut(node) {
            *n = n.saturating_add(1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn place(
        &self,
        session: u64,
        params: GenParams,
        qos_class: u8,
        codec: &str,
        model: &str,
        tokens: &[u32],
        expected_out: u64,
    ) -> Result<usize, DaemonError> {
        let placed = self.place_by(session, params, qos_class, 0, codec, model, tokens, expected_out, None)?;
        Ok(placed.expect("no deadline to pass"))
    }

    /// As [`Self::place`], for a generation that must start by `deadline`: none once it passes
    /// before the session is placed (every connection to a node serving the model held by
    /// another generation meanwhile), rather than placed for a generation already too late.
    /// Placed only on a node that states each of `needs` ([`RequestShape::needs`]).
    #[allow(clippy::too_many_arguments)]
    pub fn place_by(
        &self,
        session: u64,
        params: GenParams,
        qos_class: u8,
        needs: u64,
        codec: &str,
        model: &str,
        tokens: &[u32],
        expected_out: u64,
        deadline: Option<std::time::Instant>,
    ) -> Result<Option<usize>, DaemonError> {
        let warm = self.warm_node(model, tokens);
        let cand = self.candidates_claiming(
            model,
            Some(session),
            RequestShape {
                prompt_tokens: tokens.len() as u64,
                expected_out,
                warm,
                needs,
            },
        );
        let release_on_error = |e: DaemonError| {
            InFlight::release(&self.shared, session);
            e
        };
        if let Some(e) = cand.is_empty().then(|| self.needs_refusal(model, needs)).flatten() {
            return Err(release_on_error(e));
        }
        if cand.is_empty() {
            return Err(release_on_error(DaemonError::NoNode(
                "no healthy node can serve the model",
            )));
        }
        let len = tokens.len() as u64;
        if let Some(e) = self.length_refusal(&cand, model, len) {
            return Err(release_on_error(e));
        }
        let late = || deadline.is_some_and(|at| std::time::Instant::now() >= at);
        let mut last_err = None;
        for &i in &cand {
            if late() {
                break;
            }
            match self.try_place_by(i, session, params, qos_class, needs, codec, model, tokens, deadline) {
                Ok(true) => {
                    tracing::info!(
                        "fleet: session {session} ({} prompt tokens) placed on {}",
                        tokens.len(),
                        self.identity(i)
                    );
                    return Ok(Some(i));
                }
                Ok(false) => continue,
                Err(e) => {
                    self.mark_unhealthy(i, &e);
                    self.node(i).reset();
                    last_err = Some(e);
                }
            }
        }
        if late() {
            InFlight::release(&self.shared, session);
            return Ok(None);
        }
        if let Some(e) = self.length_refusal(&cand, model, len).or_else(|| self.needs_refusal(model, needs)) {
            return Err(release_on_error(e));
        }
        Err(release_on_error(last_err.unwrap_or(DaemonError::NoNode(
            "no reachable node serves the model",
        ))))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_place_on(
        &self,
        i: usize,
        session: u64,
        params: GenParams,
        qos_class: u8,
        needs: u64,
        codec: &str,
        model: &str,
        tokens: &[u32],
    ) -> Result<bool, DaemonError> {
        self.try_place_by(i, session, params, qos_class, needs, codec, model, tokens, None)
    }

    /// As [`Self::try_place_on`], not placed once `deadline` passes while every connection to
    /// the node is held.
    #[allow(clippy::too_many_arguments)]
    fn try_place_by(
        &self,
        i: usize,
        session: u64,
        params: GenParams,
        qos_class: u8,
        needs: u64,
        codec: &str,
        model: &str,
        tokens: &[u32],
        deadline: Option<std::time::Instant>,
    ) -> Result<bool, DaemonError> {
        let node = self.node(i);
        // A node that dialed in holds a link per lane, and the head cannot dial one again: a
        // link found lost here empties its slot, and the node's other lanes are tried before
        // the node is taken for gone (a lane whose link dropped dials again in a moment, and
        // the lanes still up serve meanwhile). `checkout_free` passes an empty slot over while
        // another holds a link, so each turn takes a lane not tried yet.
        let joined = node.spec.addr.starts_with(JOINED);
        let mut untried = node.conns.len();
        let (slot, mut guard) = loop {
            let Some((slot, mut guard)) = node.checkout_free(deadline) else {
                return Ok(false);
            };
            let lost = guard.as_mut().and_then(|h| h.drain_status().err());
            if let Some(e) = &lost {
                *guard = None;
                tracing::debug!(slot, error = %e, "fleet: a link to node {} was lost", self.identity(i));
            }
            untried = untried.saturating_sub(1);
            if !(lost.is_some() && joined && untried > 0) {
                break (slot, guard);
            }
        };
        self.ensure_connected(i, &mut guard)?;
        self.flush_forgets(i, slot, guard.as_mut().expect("connected"));
        self.sync_meta(i, guard.as_ref().expect("connected"));
        {
            let sh = self.shared.lock().expect("shared");
            if !Self::serves(&sh, i, model) {
                return Ok(false);
            }
            if !Self::holds(&sh, i, model, tokens.len() as u64) || !Self::states(&sh, i, needs) {
                return Ok(false);
            }
        }
        let head = guard.as_mut().expect("connected");
        let epoch = match head.assign_for(session, params, qos_class, codec, model, self.lease) {
            Ok(epoch) => epoch,
            Err(e) => {
                *guard = None;
                return Err(e);
            }
        };
        if !tokens.is_empty() {
            if let Err(e) = head.append(session, tokens) {
                *guard = None;
                return Err(e);
            }
        }
        InFlight::claim(&self.shared, i, session);
        self.shared.lock().expect("shared").sessions.insert(
            session,
            Placed {
                node: i,
                params,
                qos_class,
                needs,
                codec: codec.to_string(),
                model: model.to_string(),
                tokens: tokens.to_vec(),
                slot,
                epoch,
                parked: false,
            },
        );
        Ok(true)
    }

    pub fn append(&self, session: u64, tokens: &[u32]) -> Result<(), DaemonError> {
        let node = self.active_node(session)?;
        let len = tokens.len() as u64;
        let fits = {
            let sh = self.shared.lock().expect("shared");
            let model = sh.sessions.get(&session).map(|p| p.model.clone()).unwrap_or_default();
            Self::holds(&sh, node, &model, len)
        };
        if !fits {
            return self.re_place_grown(session, node, tokens);
        }
        {
            let node_conn = self.node(node);
            let mut guard = Self::checkout_live(&node_conn, self.slot_of(session));
            self.ensure_connected(node, &mut guard)?;
            self.rebind_on(session, &mut guard)?;
            let head = guard.as_mut().expect("connected");
            if let Err(e) = head.append(session, tokens) {
                *guard = None;
                return Err(e);
            }
            self.sync_meta(node, head);
        }
        if let Some(p) = self.shared.lock().expect("shared").sessions.get_mut(&session) {
            p.tokens = tokens.to_vec();
        }
        Ok(())
    }

    fn re_place_grown(
        &self,
        session: u64,
        from: usize,
        tokens: &[u32],
    ) -> Result<(), DaemonError> {
        let placed = {
            let sh = self.shared.lock().expect("shared");
            sh.sessions.get(&session).cloned().ok_or(DaemonError::UnknownSession(session))?
        };
        let cand: Vec<usize> = self
            .candidates_claiming(
                &placed.model,
                Some(session),
                Self::replacement_shape(tokens, 0, placed.needs),
            )
            .into_iter()
            .filter(|&i| i != from)
            .collect();
        let len = tokens.len() as u64;
        if let Some(e) = self.length_refusal(&cand, &placed.model, len) {
            return Err(e);
        }
        for &i in &cand {
            match self.try_place_on(
                i,
                session,
                placed.params,
                placed.qos_class,
                placed.needs,
                &placed.codec,
                &placed.model,
                tokens,
            ) {
                Ok(true) => return Ok(()),
                Ok(false) => continue,
                Err(e) => {
                    self.mark_unhealthy(i, &e);
                    self.node(i).reset();
                }
            }
        }
        if let Some(e) = self.length_refusal(&cand, &placed.model, len) {
            return Err(e);
        }
        Err(DaemonError::Config(
            "no reachable node can hold the session's grown context",
        ))
    }

    pub fn generate(
        &self,
        session: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
    ) -> Result<FleetGeneration, DaemonError> {
        let node = self.active_node(session)?;

        match self.generate_on(node, session, max_new_tokens, max_wall_ms) {
            Ok(g) => return Ok(g),
            Err(e) if !is_fatal_node(&e) => return Err(e),
            Err(e) => self.mark_unhealthy(node, &e),
        }
        self.node(node).reset();
        let placed = self
            .shared
            .lock()
            .expect("shared")
            .sessions
            .get(&session)
            .cloned()
            .expect("placed session");
        let cand: Vec<usize> = self
            .candidates_claiming(
                &placed.model,
                Some(session),
                Self::replacement_shape(&placed.tokens, max_new_tokens, placed.needs),
            )
            .into_iter()
            .filter(|&i| i != node)
            .collect();
        for i in cand {
            match self.try_place_on(
                i,
                session,
                placed.params,
                placed.qos_class,
                placed.needs,
                &placed.codec,
                &placed.model,
                &placed.tokens,
            ) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(e) => {
                    self.mark_unhealthy(i, &e);
                    self.node(i).reset();
                    continue;
                }
            }
            tracing::warn!("fleet: session {session} moved to {}", self.identity(i));
            match self.generate_on(i, session, max_new_tokens, max_wall_ms) {
                Ok(g) => return Ok(g),
                Err(e) => self.mark_unhealthy(i, &e),
            }
            self.node(i).reset();
        }
        Err(DaemonError::Generation(
            "generation failed and no healthy node could take over the session".into(),
        ))
    }

    fn map_refusal(
        &self,
        node: usize,
        session: u64,
        r: Result<FleetGeneration, DaemonError>,
    ) -> Result<FleetGeneration, DaemonError> {
        let g = r?;
        if g.finish == crate::nodeagent::FINISH_DECLINED {
            return Err(DaemonError::Generation(format!(
                "node {} declined session {session} (stale epoch or replayed command)",
                self.shared.lock().expect("shared").meta[node].identity
            )));
        }
        if g.finish != crate::nodeagent::FINISH_REFUSED {
            return Ok(g);
        }
        let sh = self.shared.lock().expect("shared");
        let (len, model) = sh.sessions.get(&session).map(|p| (p.tokens.len() as u64, p.model.as_str())).unwrap_or((0, ""));
        Err(DaemonError::StreamTooLong {
            len,
            max: Self::window(&sh, node, model),
        })
    }

    fn generate_on(
        &self,
        node: usize,
        session: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
    ) -> Result<FleetGeneration, DaemonError> {
        let _inflight = InFlight::guard(&self.shared, node, session);
        let node_conn = self.node(node);
        let mut guard = Self::checkout_live(&node_conn, self.slot_of(session));
        self.ensure_connected(node, &mut guard)?;
        self.rebind_on(session, &mut guard)?;
        let head = guard.as_mut().expect("connected");
        let r = head.generate(session, max_new_tokens, max_wall_ms);
        if let Ok(g) = &r {
            node_conn.decoded.fetch_add(g.tokens.len() as u64, Ordering::Relaxed);
        }
        if let Err(e) = &r {
            if is_fatal_node(e) {
                *guard = None;
            }
        }
        if let Some(head) = guard.as_ref() {
            self.sync_meta(node, head);
        }
        drop(guard);
        self.map_refusal(node, session, r)
    }

    pub fn generate_streaming(
        &self,
        session: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
        on_tokens: impl FnMut(&[u32]),
    ) -> Result<FleetGeneration, DaemonError> {
        self.generate_streaming_with(session, max_new_tokens, max_wall_ms, None, &mut |_| {}, on_tokens)
    }

    /// As [`Self::generate_streaming`], with what the generation asks beyond its sampling, sent
    /// to whichever node runs it, and `on_logprobs` told the log-probabilities it asked for.
    pub fn generate_streaming_with(
        &self,
        session: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
        opts: Option<&crate::fleet::Ask<'_>>,
        on_logprobs: &mut dyn FnMut(&[superfluid_proto::linkf::TokenLogprobMsg]),
        on_tokens: impl FnMut(&[u32]),
    ) -> Result<FleetGeneration, DaemonError> {
        self.generate_streaming_by(session, max_new_tokens, max_wall_ms, None, opts, on_logprobs, on_tokens)
    }

    /// As [`Self::generate_streaming_with`], for a generation that must start by `deadline`: the
    /// wait for the session's connection counts against it, one that passes meanwhile ends the
    /// generation unstarted (expired, no tokens), and the node is given only the time left.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_by(
        &self,
        session: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
        deadline: Option<std::time::Instant>,
        opts: Option<&crate::fleet::Ask<'_>>,
        on_logprobs: &mut dyn FnMut(&[superfluid_proto::linkf::TokenLogprobMsg]),
        mut on_tokens: impl FnMut(&[u32]),
    ) -> Result<FleetGeneration, DaemonError> {
        let (node, flag) = {
            let mut sh = self.shared.lock().expect("shared");
            let p = sh
                .sessions
                .get(&session)
                .ok_or(DaemonError::UnknownSession(session))?;
            if p.parked {
                return Err(DaemonError::Config("session is parked; resume it first"));
            }
            let node = p.node;
            let flag = sh
                .cancels
                .entry(session)
                .or_insert_with(|| Arc::new(AtomicBool::new(false)))
                .clone();
            flag.store(false, Ordering::Relaxed);
            (node, flag)
        };

        let mut all_tokens: Vec<u32> = Vec::new();

        match self.generate_streaming_on(node, session, max_new_tokens, max_wall_ms, deadline, &flag, opts, on_logprobs, |b| {
            all_tokens.extend_from_slice(b);
            on_tokens(b);
        }) {
            Ok(g) => return Ok(g),
            Err(e) if !is_fatal_node(&e) => return Err(e),
            Err(e) => self.mark_unhealthy(node, &e),
        }

        let placed = self
            .shared
            .lock()
            .expect("shared")
            .sessions
            .get(&session)
            .cloned()
            .expect("placed session");
        let input = placed.tokens.clone();
        let mut tried = vec![node];
        loop {
            let remaining = max_new_tokens.saturating_sub(all_tokens.len() as u64);
            if remaining == 0 {
                return Ok(FleetGeneration {
                    tokens: all_tokens,
                    finish: superfluid_abi::finish::LENGTH,
                    expired: false,
                });
            }
            if deadline.is_some_and(|at| std::time::Instant::now() >= at) {
                return Ok(FleetGeneration {
                    tokens: all_tokens,
                    finish: crate::nodeagent::FINISH_EXPIRED,
                    expired: true,
                });
            }
            let cand: Vec<usize> = self
                .candidates_claiming(
                    &placed.model,
                    Some(session),
                    Self::replacement_shape(&input, remaining, placed.needs),
                )
                .into_iter()
                .filter(|i| !tried.contains(i))
                .collect();
            if cand.is_empty() {
                return Err(DaemonError::Generation(
                    "streaming generation failed and no healthy node could take over".into(),
                ));
            }
            let i = cand[0];
            tried.push(i);
            let mut ctx = input.clone();
            ctx.extend_from_slice(&all_tokens);
            match self.try_place_by(
                i,
                session,
                placed.params,
                placed.qos_class,
                placed.needs,
                &placed.codec,
                &placed.model,
                &ctx,
                deadline,
            ) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(e) => {
                    self.mark_unhealthy(i, &e);
                    self.node(i).reset();
                    continue;
                }
            }
            tracing::warn!(
                "fleet: session {session} moved to {} after {} streamed tokens",
                self.identity(i),
                all_tokens.len()
            );
            match self.generate_streaming_on(i, session, remaining, max_wall_ms, deadline, &flag, opts, on_logprobs, |b| {
                all_tokens.extend_from_slice(b);
                on_tokens(b);
            }) {
                Ok(g) => {
                    return Ok(FleetGeneration {
                        tokens: all_tokens,
                        finish: g.finish,
                        expired: g.expired,
                    })
                }
                Err(e) if !is_fatal_node(&e) => return Err(e),
                Err(e) => self.mark_unhealthy(i, &e),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_streaming_on(
        &self,
        node: usize,
        session: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
        deadline: Option<std::time::Instant>,
        flag: &AtomicBool,
        opts: Option<&crate::fleet::Ask<'_>>,
        on_logprobs: &mut dyn FnMut(&[superfluid_proto::linkf::TokenLogprobMsg]),
        mut on_tokens: impl FnMut(&[u32]),
    ) -> Result<FleetGeneration, DaemonError> {
        let _inflight = InFlight::guard(&self.shared, node, session);
        let node_conn = self.node(node);
        // Another session placed on the same connection may hold it now: the wait for it counts
        // against the deadline, and the node is given what is left once it is had.
        let unstarted = || FleetGeneration { tokens: Vec::new(), finish: crate::nodeagent::FINISH_EXPIRED, expired: true };
        let Some(mut guard) = Self::checkout_live_by(&node_conn, self.slot_of(session), deadline) else {
            return Ok(unstarted());
        };
        let max_wall_ms = match deadline.map(|at| at.saturating_duration_since(std::time::Instant::now())) {
            Some(left) if left.is_zero() => return Ok(unstarted()),
            Some(left) => max_wall_ms.min(left.as_millis().max(1) as u64),
            None => max_wall_ms,
        };
        self.ensure_connected(node, &mut guard)?;
        self.rebind_on(session, &mut guard)?;
        let head = guard.as_mut().expect("connected");
        let decoded = &node_conn.decoded;
        let r = head.generate_streaming_with(session, max_new_tokens, max_wall_ms, flag, opts, on_logprobs, |b: &[u32]| {
            decoded.fetch_add(b.len() as u64, Ordering::Relaxed);
            on_tokens(b);
        });
        if let Err(e) = &r {
            if is_fatal_node(e) {
                *guard = None;
            }
        }
        if let Some(head) = guard.as_ref() {
            self.sync_meta(node, head);
        }
        drop(guard);
        self.map_refusal(node, session, r)
    }

    /// Runs a state operation on one node serving `model`, the next one tried when a node
    /// fails.
    pub fn state_sync(
        &self,
        model: &str,
        req: superfluid_proto::linkw::StateSyncReqMsg,
        blobs: &[crate::fleet::Blob],
    ) -> Result<superfluid_proto::linkw::StateSyncOkMsg, DaemonError> {
        self.on_a_node(model, |head| head.state_sync(model, req.clone(), blobs))
    }

    /// As [`Self::state_sync`], on the node's connection for short calls and not a lane's
    /// ([`NodeConn::checkout_aside`]): for a question the head asks of its own accord, as it
    /// asks for the nodes' capability record, which no request waits for.
    pub fn state_sync_aside(
        &self,
        model: &str,
        req: superfluid_proto::linkw::StateSyncReqMsg,
    ) -> Result<superfluid_proto::linkw::StateSyncOkMsg, DaemonError> {
        self.on_a_node_by(model, NodeConn::checkout_aside, |head| head.state_sync(model, req.clone(), &[]))
    }

    /// [`FleetManager::state_sync`] for a streamed transcription, each segment told as the node
    /// has it. Once one has been told, a node lost after it fails the call rather than starting
    /// over on another, which would tell those segments twice.
    pub fn state_sync_streaming(
        &self,
        model: &str,
        req: superfluid_proto::linkw::StateSyncReqMsg,
        blobs: &[crate::fleet::Blob],
        on_segment: &mut dyn FnMut(superfluid_proto::linkw::TranscribeSegmentMsg),
    ) -> Result<superfluid_proto::linkw::StateSyncOkMsg, DaemonError> {
        let mut told = false;
        self.on_a_node(model, |head| {
            let answer = head.state_sync_streaming(model, req.clone(), blobs, &mut |seg| {
                told = true;
                on_segment(seg);
            });
            match answer {
                Err(e) if told && is_fatal_node(&e) => Err(DaemonError::Generation(format!("the node transcribing was lost: {e}"))),
                answer => answer,
            }
        })
    }

    /// Runs a state operation on every node up that serves `model`, as a LoRA must be on each
    /// node a request can land on; the answer is the last node's.
    pub fn state_sync_all(
        &self,
        model: &str,
        req: superfluid_proto::linkw::StateSyncReqMsg,
    ) -> Result<superfluid_proto::linkw::StateSyncOkMsg, DaemonError> {
        let cand = self.candidates_claiming(model, None, RequestShape::default());
        let mut answer = Err(DaemonError::NoNode("no healthy node can serve the model"));
        for i in cand {
            answer = Ok(self.state_sync_on(i, model, req.clone(), &[])?);
        }
        answer
    }

    fn state_sync_on(
        &self,
        i: usize,
        model: &str,
        req: superfluid_proto::linkw::StateSyncReqMsg,
        blobs: &[crate::fleet::Blob],
    ) -> Result<superfluid_proto::linkw::StateSyncOkMsg, DaemonError> {
        self.on_node(i, |head| head.state_sync(model, req, blobs))
    }

    /// Runs `call` on an idle connection to node `i`, connecting it first if it has to; a node
    /// whose link fails is down.
    fn on_node<R>(&self, i: usize, call: impl FnOnce(&mut FleetHead) -> Result<R, DaemonError>) -> Result<R, DaemonError> {
        self.on_node_by(i, NodeConn::checkout_idle, call)
    }

    /// As [`Self::on_node`], on the connection `checkout` gives.
    fn on_node_by<R>(
        &self,
        i: usize,
        checkout: fn(&NodeConn) -> std::sync::MutexGuard<'_, Option<FleetHead>>,
        call: impl FnOnce(&mut FleetHead) -> Result<R, DaemonError>,
    ) -> Result<R, DaemonError> {
        let node = self.node(i);
        let mut guard = checkout(&node);
        if guard.as_mut().is_some_and(|h| h.drain_status().is_err()) {
            *guard = None;
        }
        self.ensure_connected(i, &mut guard)?;
        let r = call(guard.as_mut().expect("connected"));
        if let Err(e) = &r {
            if is_fatal_node(e) {
                *guard = None;
                self.mark_unhealthy(i, e);
            }
        }
        r
    }

    /// Runs `call` on one node serving `model`, the next tried when a node fails.
    fn on_a_node<R>(&self, model: &str, call: impl FnMut(&mut FleetHead) -> Result<R, DaemonError>) -> Result<R, DaemonError> {
        self.on_a_node_by(model, NodeConn::checkout_idle, call)
    }

    /// As [`Self::on_a_node`], on the connection `checkout` gives of each node tried.
    fn on_a_node_by<R>(
        &self,
        model: &str,
        checkout: fn(&NodeConn) -> std::sync::MutexGuard<'_, Option<FleetHead>>,
        mut call: impl FnMut(&mut FleetHead) -> Result<R, DaemonError>,
    ) -> Result<R, DaemonError> {
        let cand = self.candidates_claiming(model, None, RequestShape::default());
        let mut last = None;
        for i in cand {
            match self.on_node_by(i, checkout, &mut call) {
                Ok(r) => return Ok(r),
                Err(e) if is_fatal_node(&e) => last = Some(e),
                Err(e) => return Err(e),
            }
        }
        Err(last.unwrap_or(DaemonError::NoNode("no healthy node can serve the model")))
    }

    /// The tokenizer of a node serving `model`, for a head with no copy of it; encoding asks a
    /// node serving the model each time.
    pub fn remote_tokenizer(self: &Arc<Self>, model: &str) -> Result<crate::fleet::RemoteTokenizer, DaemonError> {
        let export = self.on_a_node(model, |head| head.tokenizer_export(model))?;
        if export.vocab.is_empty() {
            return Err(DaemonError::Generation(format!(
                "no node serving {model} shares a tokenizer; give the head --model a path to the model's files"
            )));
        }
        Ok(crate::fleet::RemoteTokenizer::new(Arc::clone(self), model.to_string(), export))
    }

    /// Text a node serving `model` encodes.
    pub fn tokenize(&self, model: &str, text: &superfluid_proto::linkf::TokenizeMsg) -> Result<Option<Vec<u32>>, DaemonError> {
        self.on_a_node(model, |head| head.tokenize(model, text.clone()))
    }

    pub fn cancel(&self, session: u64) -> Result<(), DaemonError> {
        let sh = self.shared.lock().expect("shared");
        if !sh.sessions.contains_key(&session) {
            return Err(DaemonError::UnknownSession(session));
        }
        if let Some(flag) = sh.cancels.get(&session) {
            flag.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    pub fn park(&self, session: u64) -> Result<(), DaemonError> {
        let node = {
            let mut sh = self.shared.lock().expect("shared");
            let p = sh
                .sessions
                .get_mut(&session)
                .ok_or(DaemonError::UnknownSession(session))?;
            if p.parked {
                return Ok(());
            }
            p.parked = true;
            (p.node, p.slot, p.epoch)
        };
        let (node, slot, epoch) = node;
        let node_conn = self.node(node);
        let mut guard = Self::checkout_live(&node_conn, slot);
        if self.ensure_connected(node, &mut guard).is_ok() {
            if let Err(e) = guard.as_mut().expect("connected").revoke(session, epoch) {
                *guard = None;
                self.mark_unhealthy(node, &e);
            }
        }
        Ok(())
    }

    pub fn resume(&self, session: u64) -> Result<usize, DaemonError> {
        let placed = {
            let sh = self.shared.lock().expect("shared");
            let p = sh
                .sessions
                .get(&session)
                .ok_or(DaemonError::UnknownSession(session))?;
            if !p.parked {
                return Err(DaemonError::Config("session is not parked"));
            }
            p.clone()
        };
        let cand = self.candidates_claiming(
            &placed.model,
            Some(session),
            Self::replacement_shape(&placed.tokens, 0, placed.needs),
        );
        if cand.is_empty() {
            InFlight::release(&self.shared, session);
            return Err(DaemonError::NoNode("no healthy node can serve the model"));
        }
        let mut last_err = None;
        for i in cand {
            match self.try_place_on(
                i,
                session,
                placed.params,
                placed.qos_class,
                placed.needs,
                &placed.codec,
                &placed.model,
                &placed.tokens,
            ) {
                Ok(true) => return Ok(i),
                Ok(false) => continue,
                Err(e) => {
                    self.mark_unhealthy(i, &e);
                    self.node(i).reset();
                    last_err = Some(e);
                }
            }
        }
        Err(last_err.unwrap_or(DaemonError::NoNode("no reachable node serves the model")))
    }

    /// Ends a session the caller is done with: the head drops its record, and the node the
    /// context it kept (now if its connection is free, else the next time it is).
    pub fn finish(&self, session: u64) {
        let placed = {
            let mut sh = self.shared.lock().expect("shared");
            sh.cancels.remove(&session);
            sh.sessions.remove(&session)
        };
        InFlight::release(&self.shared, session);
        let Some(p) = placed else { return };
        let identity = self.shared.lock().expect("shared").meta[p.node].identity.clone();
        if !identity.is_empty() {
            self.warm.lock().expect("warm").ran(&p.model, &p.tokens, &identity);
        }
        self.shared.lock().expect("shared").forgets.push((p.node, p.slot, session, p.epoch));
        let node = self.node(p.node);
        let lock = node.conns[p.slot].try_lock();
        if let Ok(mut guard) = lock {
            if let Some(head) = guard.as_mut() {
                self.flush_forgets(p.node, p.slot, head);
            }
        }
    }

    fn flush_forgets(&self, node: usize, slot: usize, head: &mut FleetHead) {
        let due: Vec<(u64, u64)> = {
            let mut sh = self.shared.lock().expect("shared");
            if sh.forgets.is_empty() {
                return;
            }
            let (due, keep) = sh.forgets.drain(..).partition(|&(n, s, _, _)| n == node && s == slot);
            sh.forgets = keep;
            due.into_iter().map(|(_, _, session, epoch)| (session, epoch)).collect()
        };
        for (session, epoch) in due {
            let _ = head.revoke(session, epoch);
        }
    }

    /// Connects to every node once, so the head learns each one (or why it cannot) at start.
    pub fn probe(&self) -> Vec<Result<NodeReport, DaemonError>> {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..self.node_count())
                .map(|i| {
                    scope.spawn(move || {
                        let node = self.node(i);
                        let mut guard = node.checkout_at(0);
                        self.ensure_connected(i, &mut guard)?;
                        let node = guard.as_ref().expect("connected").node();
                        Ok(NodeReport {
                            addr: self.node(i).spec.addr.clone(),
                            identity: node.node_identity.clone(),
                            models: node.loadable_models.clone(),
                            max_context_tokens: node.capacity.max_context_tokens,
                            max_lanes: node.capacity.max_lanes,
                        })
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().expect("probe thread")).collect()
        })
    }

    /// Reads every idle connection, which sends the node a heartbeat when one is due and
    /// answers its lease renewals; drops the ones a node closed or went silent on, and finishes
    /// deferred session ends. A connection in use is read by the call using it.
    pub fn keepalive(&self) {
        let nodes: Vec<Arc<NodeConn>> = self.nodes.read().expect("nodes").clone();
        for (i, node) in nodes.iter().enumerate() {
            let mut dropped = None;
            for (slot, conn) in node.conns.iter().enumerate() {
                let Ok(mut guard) = conn.try_lock() else { continue };
                let Some(head) = guard.as_mut() else { continue };
                self.flush_forgets(i, slot, head);
                match head.drain_status() {
                    Ok(()) => self.sync_meta(i, head),
                    Err(e) => {
                        *guard = None;
                        dropped = Some(e);
                    }
                }
            }
            if let Ok(mut guard) = node.control.try_lock() {
                if guard.as_mut().is_some_and(|h| h.drain_status().is_err()) {
                    *guard = None;
                }
            }
            // With its last connection gone the node is down until the background retry reaches
            // it again, which also learns what it serves now: a node that restarted under another
            // model name would otherwise be passed over for the name it had.
            if let Some(e) = dropped {
                if node.conns.iter().all(|c| c.try_lock().is_ok_and(|g| g.is_none())) {
                    self.mark_unhealthy(i, &e);
                }
            }
        }
    }

    /// Tries every node that failed and is due a retry, in parallel and outside the connection
    /// slots; one that answers is placed on again. Requests never wait on a down node.
    pub fn retry_down(&self) {
        let due: Vec<usize> = {
            let mut sh = self.shared.lock().expect("shared");
            let now = std::time::Instant::now();
            let mut due = Vec::new();
            for (i, m) in sh.meta.iter_mut().enumerate() {
                if m.down_since.is_some() && !m.removed && m.last_retry.is_none_or(|t| now.duration_since(t) >= self.retry_every) {
                    m.last_retry = Some(now);
                    due.push(i);
                }
            }
            due
        };
        std::thread::scope(|scope| {
            for i in due {
                scope.spawn(move || {
                    let node = self.node(i);
                    let spec = &node.spec;
                    // A joined node comes back when it dials in again.
                    if spec.addr.starts_with(JOINED) {
                        return;
                    }
                    match FleetHead::connect(&spec.addr, spec.auth.clone()) {
                        Ok(mut head) => {
                            head.keep_alive(self.liveness);
                            watch(&node, &mut head, &self.counted);
                            self.sync_meta(i, &head);
                            self.mark_up(i);
                            if let Ok(mut slot) = node.conns[0].try_lock() {
                                if slot.is_none() {
                                    *slot = Some(head);
                                }
                            }
                            self.changed();
                        }
                        Err(e) => tracing::debug!("fleet: {e}"),
                    }
                });
            }
        });
    }

    pub fn tend(&self) {
        self.keepalive();
        self.retry_down();
        self.warm.lock().expect("warm").save();
    }

    /// The node, up and serving `model`, that last ran the longest prefix of `tokens`.
    fn warm_node(&self, model: &str, tokens: &[u32]) -> Option<usize> {
        let warm = self.warm.lock().expect("warm");
        let (identity, _) = warm.warmest(model, tokens)?;
        let sh = self.shared.lock().expect("shared");
        (0..sh.meta.len()).find(|&i| sh.meta[i].identity == identity && sh.meta[i].up() && Self::serves(&sh, i, model))
    }

    pub fn spawn_keepalive(self: &Arc<Self>) {
        let mgr = Arc::downgrade(self);
        let tick = self.retry_every.min(self.liveness.heartbeat);
        std::thread::Builder::new()
            .name("fleet-keepalive".into())
            .spawn(move || loop {
                std::thread::sleep(tick);
                let Some(mgr) = mgr.upgrade() else { return };
                mgr.tend();
            })
            .expect("spawn the fleet keepalive");
    }
}

/// Whether a slot holds a connection, for [`FleetManager::adopt`], which must not wait on one:
/// a call holds a slot's lock while it waits for the shared state adopt holds. A slot whose lock
/// is held is in use, so connected.
fn in_use(slot: &Mutex<Option<FleetHead>>) -> bool {
    slot.try_lock().map_or(true, |g| g.is_some())
}

fn is_fatal_node(e: &DaemonError) -> bool {
    matches!(
        e,
        DaemonError::FleetNode { .. }
            | DaemonError::Fleet(superfluid_linkf::LinkFError::Closed)
            | DaemonError::Fleet(superfluid_linkf::LinkFError::TimedOut)
            | DaemonError::Fleet(superfluid_linkf::LinkFError::Io(_))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodeagent::NodeAgent;
    use superfluid_proto::linkw::StateSyncReqMsg;

    /// A mock node with two lanes that takes the connections a head dials; its address.
    fn dialed_node() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let dir = std::env::temp_dir().join(format!("superfluid-fleet-manager-{}-{}", std::process::id(), addr.replace(':', "-")));
        std::fs::create_dir_all(&dir).unwrap();
        let store = crate::SessionStore::open(&dir.join("wal.log")).unwrap();
        let host = crate::EngineHost::spawn(|| (superfluid_engine::MockEngine::new(superfluid_engine::EngineConfig::default()), None)).unwrap();
        let daemon = Arc::new(crate::Daemon::new(store, host, Box::new(crate::MockCodec), 2));
        let agent = NodeAgent::new(daemon, "box-a", "mock").with_max_lanes(2);
        std::thread::spawn(move || {
            for sock in listener.incoming() {
                let Ok(sock) = sock else { break };
                let mut conn = agent.connection();
                std::thread::spawn(move || {
                    let _ = conn.serve(superfluid_linkf::Endpoint::from_tcp(sock).unwrap());
                });
            }
        });
        addr
    }

    /// A head that dials the node at `addr`, with no connection made yet.
    fn head_of(addr: &str) -> FleetManager {
        let lease = Lease { duration_ms: 60_000, renew_by_ms: 40_000 };
        FleetManager::new(vec![NodeSpec { addr: addr.to_string(), auth: Vec::new() }], PlacementPolicy::LeastLoaded, lease)
    }

    fn connected(slot: &Mutex<Option<FleetHead>>) -> bool {
        slot.lock().unwrap().is_some()
    }

    #[test]
    fn a_question_the_head_asks_of_its_own_accord_leaves_the_lanes_connections_alone() {
        // An ordinary short call takes a lane's connection that is idle, and dials it.
        let node_addr = dialed_node();
        let fleet = head_of(&node_addr);
        let _ = fleet.state_sync("mock", StateSyncReqMsg::Capabilities, &[]);
        let node = fleet.node(0);
        assert!(connected(&node.conns[0]) && !connected(&node.control), "a request's short call runs on an idle lane's connection");

        // The head's own question takes the connection for short calls, whatever the lanes do:
        // an idle lane's may be the one a session was just placed on.
        let fleet = head_of(&node_addr);
        let _ = fleet.state_sync_aside("mock", StateSyncReqMsg::Capabilities);
        let node = fleet.node(0);
        assert!(connected(&node.control), "asked on the connection for short calls");
        assert!(node.conns.iter().all(|lane| !connected(lane)), "and no lane's was dialed or held for it");
    }
}
