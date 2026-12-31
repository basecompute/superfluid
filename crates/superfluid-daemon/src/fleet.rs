//! The head daemon's fleet edge.

use std::collections::BTreeMap;

use superfluid_linkf::{Endpoint, HeadSession, Liveness};
use superfluid_proto::handshake::HelloAckF;
use superfluid_proto::linkf::{
    self, msg_type, AppendContentMsg, GenerateCancelMsg, GenerationBudgetsMsg, Lease, TokenEventPayload,
};

use crate::codec::TextCodec;
use superfluid_engine::StageOutput;
use crate::wal::GenParams;
use crate::DaemonError;

pub fn encode_params(params: &GenParams) -> Vec<u8> {
    postcard::to_stdvec(params).expect("GenParams postcard")
}

pub fn decode_params(bytes: &[u8]) -> GenParams {
    postcard::from_bytes(bytes).unwrap_or_default()
}

pub fn encode_tokens(tokens: &[u32]) -> Vec<u8> {
    postcard::to_stdvec(&tokens.to_vec()).expect("tokens postcard")
}

pub fn decode_tokens(bytes: &[u8]) -> Result<Vec<u32>, DaemonError> {
    postcard::from_bytes(bytes).map_err(DaemonError::Codec)
}

#[derive(Debug, Clone)]
pub struct FleetGeneration {
    pub tokens: Vec<u32>,
    pub finish: u32,
    pub expired: bool,
}

#[derive(Debug, Clone)]
pub struct FleetSegment {
    pub channel: u32,
    pub text: String,
    pub tool: Option<(String, String)>,
}

#[derive(Debug, Clone)]
struct Placement {
    params: GenParams,
    qos_class: u8,
    codec: String,
    /// The model the session is for, named to the node again when it is placed again.
    model: String,
    lease: Lease,
    tokens: Vec<u32>,
}

/// What a tokenizer turns tokens into, as a digest: two tokenizers with one digest give every
/// token id the same bytes.
pub fn tokenizer_digest(tok: &dyn superfluid_engine::Tokenizer) -> u64 {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    let n = tok.vocab_size();
    h.update(n.to_le_bytes());
    for t in 0..n {
        let bytes = tok.token_bytes(t);
        h.update((bytes.len() as u32).to_le_bytes());
        h.update(&bytes);
    }
    let d = h.finalize();
    u64::from_le_bytes(d[..8].try_into().expect("8 bytes")).max(1)
}

/// A tokenizer a head without the model takes from a node serving it: what it says without
/// encoding is the node's own, kept here, and text is encoded by a node serving the model,
/// once per request rather than once per token. Text it encoded before is answered here: a
/// conversation sends its system prompt and earlier turns again with every turn.
pub struct RemoteTokenizer {
    fleet: std::sync::Arc<crate::fleet_manager::FleetManager>,
    model: String,
    export: linkf::TokenizerExportMsg,
    encoded: std::sync::Mutex<Encoded>,
}

/// Encodings kept by the SHA-256 of what was encoded, up to [`ENCODED_TOKENS`] tokens, the
/// least recently used going first.
#[derive(Default)]
struct Encoded {
    by_text: std::collections::HashMap<[u8; 32], (Vec<u32>, u64)>,
    tokens: usize,
    clock: u64,
}

const ENCODED_TOKENS: usize = 2_000_000;

impl Encoded {
    fn get(&mut self, key: &[u8; 32]) -> Option<Vec<u32>> {
        self.clock += 1;
        let clock = self.clock;
        self.by_text.get_mut(key).map(|(tokens, at)| {
            *at = clock;
            tokens.clone()
        })
    }

    fn put(&mut self, key: [u8; 32], tokens: Vec<u32>) {
        self.clock += 1;
        self.tokens += tokens.len();
        if let Some((old, _)) = self.by_text.insert(key, (tokens, self.clock)) {
            self.tokens -= old.len();
        }
        if self.tokens > ENCODED_TOKENS {
            let mut ages: Vec<([u8; 32], u64, usize)> = self.by_text.iter().map(|(k, (t, at))| (*k, *at, t.len())).collect();
            ages.sort_unstable_by_key(|&(_, at, _)| at);
            for (k, _, n) in ages {
                if self.tokens <= ENCODED_TOKENS / 2 {
                    break;
                }
                self.by_text.remove(&k);
                self.tokens -= n;
            }
        }
    }
}

impl RemoteTokenizer {
    pub fn new(fleet: std::sync::Arc<crate::fleet_manager::FleetManager>, model: String, export: linkf::TokenizerExportMsg) -> RemoteTokenizer {
        RemoteTokenizer { fleet, model, export, encoded: Default::default() }
    }

    /// The node's tokenizer digest, which every node serving the model is held to.
    pub fn digest(&self) -> u64 {
        self.export.digest
    }

    fn encode_by(&self, text: linkf::TokenizeMsg) -> Option<Vec<u32>> {
        use sha2::Digest;
        let key: [u8; 32] = sha2::Sha256::digest(postcard::to_allocvec(&text).ok()?).into();
        if let Some(tokens) = self.encoded.lock().expect("encoded").get(&key) {
            return Some(tokens);
        }
        match self.fleet.tokenize(&self.model, &text) {
            Ok(Some(tokens)) => {
                self.encoded.lock().expect("encoded").put(key, tokens.clone());
                Some(tokens)
            }
            Ok(tokens) => tokens,
            Err(e) => {
                tracing::warn!("fleet: no node serving {} could encode a request's text: {e}", self.model);
                None
            }
        }
    }
}

impl superfluid_engine::Tokenizer for RemoteTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_by(linkf::TokenizeMsg::Encode(text.to_string())).unwrap_or_default()
    }

    fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.export.vocab.get(token as usize).cloned().unwrap_or_default()
    }

    fn vocab_size(&self) -> u32 {
        self.export.vocab.len() as u32
    }

    fn special_tokens(&self) -> Vec<(String, u32)> {
        self.export.specials.clone()
    }

    fn bos_token(&self) -> Option<u32> {
        self.export.bos
    }

    fn eos_token(&self) -> u32 {
        self.export.eos
    }

    fn chat_template_jinja(&self) -> String {
        self.export.chat_template.clone()
    }

    fn chat_template_named(&self, name: &str) -> Option<String> {
        self.export.named_templates.iter().find(|(n, _)| n == name).map(|(_, t)| t.clone())
    }

    fn encode_plain(&self, text: &str) -> Option<Vec<u32>> {
        self.export.plain.then(|| self.encode_by(linkf::TokenizeMsg::Plain(text.to_string()))).flatten()
    }

    fn encode_pieces(&self, pieces: &[(&str, bool)]) -> Option<Vec<u32>> {
        let pieces = pieces.iter().map(|(p, s)| (p.to_string(), *s)).collect();
        self.export.pieces.then(|| self.encode_by(linkf::TokenizeMsg::Pieces(pieces))).flatten()
    }
}

/// What a node released before it cannot be asked, as `unsupported_on_fleet`: `nodes` names it,
/// or each of them.
pub(crate) fn older_node(nodes: &str, what: &str) -> DaemonError {
    DaemonError::Unsupported(crate::Refusal::new(
        "unsupported_on_fleet",
        None,
        format!("node {nodes} runs an older superfluid that cannot take {what}; update it"),
    ))
}

/// What a node that does not state `needs` ([`HelloAckF::feature_flags`]) cannot take, for
/// [`older_node`].
pub(crate) fn needs_what(needs: u64) -> &'static str {
    if needs & superfluid_proto::handshake::BATCH_INVARIANT != 0 {
        "a batch-invariant lane"
    } else {
        "what this generation asks"
    }
}

/// A file a request names, sent to the node by its SHA-256 (in hex) before the request.
#[derive(Debug, Clone)]
pub struct Blob {
    pub hash: String,
    pub path: std::path::PathBuf,
}

/// What a generation asks beyond its sampling: its options, and the blobs they name.
pub struct Ask<'a> {
    pub opts: &'a linkf::GenerateOptsMsg,
    pub blobs: &'a [Blob],
}

/// A blob crosses in pieces this size, under the frame limit.
const BLOB_CHUNK: usize = 4 << 20;

pub struct FleetHead {
    head: HeadSession,
    endpoint: Endpoint,
    node: HelloAckF,
    next_generation: u64,
    placements: BTreeMap<u64, Placement>,
    addr: String,
    auth: Vec<u8>,
    on_status: Option<StatusHook>,
    on_stats: Option<StatsHook>,
    liveness: Liveness,
    /// The blobs this connection has sent, which the node keeps.
    blobs_sent: std::collections::HashSet<String>,
    /// The node's tokenizer digest (0: not known, as from a node on version 2).
    tokenizer: u64,
    /// Each model the node serves with its own tokenizer and window, as a node on version 4
    /// tells them; empty from one before it, whose one model has [`Self::tokenizer`] and the
    /// window its capacity reports.
    models: Vec<linkf::NodeModelMsg>,
    /// Set when the head removes the node ([`FleetHead::removed_when`]).
    removed: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Whether the node was told it was removed, which is said once.
    told_removed: bool,
}

/// Told each capacity a node reports, as the call that reads it, a generation included, reads it.
pub type StatusHook = std::sync::Arc<dyn Fn(&superfluid_proto::handshake::CapacitySummary) + Send + Sync>;

/// Told the scheduler counters each status carries, as [`StatusHook`] is told its capacity; a
/// node released before them reports none.
pub type StatsHook = std::sync::Arc<dyn Fn(&linkf::NodeStatsMsg) + Send + Sync>;

/// Epochs and command ids are numbered across every connection this head makes: a node keeps
/// a session's across connections, and refuses an epoch or command it has already seen.
static NEXT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static NEXT_COMMANDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn fresh_session_state() -> HeadSession {
    HeadSession::starting_at(NEXT_COMMANDS.fetch_add(1 << 32, std::sync::atomic::Ordering::Relaxed))
}

pub const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

pub const HANDSHAKE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// How long the head waits, once it has told a node it was removed, for the node to close the
/// link before the head does: closed at once, the link could be reset before the node read it.
const REMOVED_GRACE: std::time::Duration = std::time::Duration::from_secs(1);

/// Why a removed node's calls fail.
pub const REMOVED_WHY: &str = "removed from the fleet";

fn closed_at_handshake() -> String {
    "closed the connection at the handshake; check that --fleet-auth holds the token in the node's --auth-file".into()
}

/// Dials `addr` and opens the link: encrypted and keyed by the token when there is one.
fn handshake(addr: &str, auth: Vec<u8>) -> Result<(Endpoint, HelloAckF), DaemonError> {
    let node = |why: String| DaemonError::FleetNode { addr: addr.to_string(), why };
    let stream = Endpoint::tcp_connect_within(addr, CONNECT_TIMEOUT).map_err(|e| node(format!("unreachable ({e})")))?;
    let opened = if auth.is_empty() {
        Endpoint::from_tcp(stream)
    } else {
        Endpoint::from_tcp_secure(stream, &auth, superfluid_linkf::Role::Initiator, HANDSHAKE_TIMEOUT)
    };
    hello(opened, addr, auth, None, "--fleet-auth and the node's --auth-file differ")
}

/// The head's side of the handshake on a stream just opened to `peer`, dialed or accepted,
/// with each way it can fail named for the operator; `mismatch` says what differs when the
/// token is refused.
fn hello(
    opened: Result<Endpoint, superfluid_linkf::LinkFError>,
    peer: &str,
    auth: Vec<u8>,
    serves: Option<superfluid_proto::handshake::Served>,
    mismatch: &str,
) -> Result<(Endpoint, HelloAckF), DaemonError> {
    use superfluid_linkf::LinkFError;
    let node = |why: String| DaemonError::FleetNode { addr: peer.to_string(), why };
    let mut endpoint = match opened {
        Ok(ep) => ep,
        Err(LinkFError::Unauthorized) => return Err(node(format!("refused the fleet token: {mismatch}"))),
        Err(LinkFError::TimedOut) => {
            return Err(node(format!("did not finish the handshake within {} s", HANDSHAKE_TIMEOUT.as_secs())))
        }
        Err(LinkFError::Closed | LinkFError::Io(_)) if !auth.is_empty() => return Err(node(closed_at_handshake())),
        Err(e) => return Err(node(e.to_string())),
    };
    let answered = match serves {
        Some(serves) => endpoint.hello_as_head_serving_within(auth, serves, HANDSHAKE_TIMEOUT),
        None => endpoint.hello_as_head_within(auth, HANDSHAKE_TIMEOUT),
    };
    match answered {
        Ok(ack) => Ok((endpoint, ack)),
        Err(LinkFError::Unauthorized) => Err(node(format!("refused the fleet token: {mismatch}"))),
        Err(LinkFError::Closed | LinkFError::Io(_)) => Err(node(closed_at_handshake())),
        Err(LinkFError::TimedOut) => Err(node(format!(
            "did not answer the handshake within {} s; is superfluid-noded listening there?",
            HANDSHAKE_TIMEOUT.as_secs()
        ))),
        Err(e) => Err(node(e.to_string())),
    }
}

/// Tells the node at the other end of `endpoint` the head removed it ([`msg_type::REMOVED`]),
/// and closes the link once the node has closed its end, or after [`REMOVED_GRACE`].
fn tell_removed(endpoint: &mut Endpoint) {
    if endpoint.send(msg_type::REMOVED, &()).is_ok() {
        let by = std::time::Instant::now() + REMOVED_GRACE;
        while std::time::Instant::now() < by && endpoint.pump().is_ok() {}
    }
    let _ = endpoint.shutdown();
}

fn is_transient(e: &DaemonError) -> bool {
    matches!(
        e,
        DaemonError::Fleet(superfluid_linkf::LinkFError::Closed)
            | DaemonError::Fleet(superfluid_linkf::LinkFError::TimedOut)
            | DaemonError::Fleet(superfluid_linkf::LinkFError::Io(_))
    )
}

impl FleetHead {
    pub fn connect(addr: &str, auth: Vec<u8>) -> Result<FleetHead, DaemonError> {
        let (endpoint, node) = handshake(addr, auth.clone())?;
        let mut head = FleetHead::from_parts(endpoint, node, addr.to_string(), auth);
        head.read_tokenizer()?;
        Ok(head)
    }

    /// A node that dialed in; the head still opens the handshake, encrypted when it has a token.
    pub fn accept(sock: std::net::TcpStream, auth: Vec<u8>) -> Result<FleetHead, DaemonError> {
        let peer = sock.peer_addr().map(|a| a.to_string()).unwrap_or_default();
        Self::accept_stating(sock, auth, None, &|_| false)?
            .ok_or_else(|| DaemonError::FleetNode { addr: peer, why: "it only asked what this head serves".into() })
    }

    /// As [`Self::accept`], stating in the hello what the head serves; `None` for a node that
    /// only asked that ([`superfluid_proto::handshake::ASKS_ONLY`]) and hung up, which is not
    /// taken in, and for one `refused` names by its identity, a node the head removed: it is told
    /// so ([`msg_type::REMOVED`]) whether it came to serve or only to ask.
    pub fn accept_serving(
        sock: std::net::TcpStream,
        auth: Vec<u8>,
        serves: superfluid_proto::handshake::Served,
        refused: &dyn Fn(&str) -> bool,
    ) -> Result<Option<FleetHead>, DaemonError> {
        Self::accept_stating(sock, auth, Some(serves), refused)
    }

    fn accept_stating(
        sock: std::net::TcpStream,
        auth: Vec<u8>,
        serves: Option<superfluid_proto::handshake::Served>,
        refused: &dyn Fn(&str) -> bool,
    ) -> Result<Option<FleetHead>, DaemonError> {
        let peer = sock.peer_addr().map(|a| a.to_string()).unwrap_or_default();
        let opened = if auth.is_empty() {
            Endpoint::from_tcp(sock)
        } else {
            Endpoint::from_tcp_secure(sock, &auth, superfluid_linkf::Role::Initiator, HANDSHAKE_TIMEOUT)
        };
        let (mut endpoint, node) = hello(opened, &peer, auth.clone(), serves, "its token differs from this head's")?;
        if refused(&node.node_identity) {
            tell_removed(&mut endpoint);
            return Ok(None);
        }
        if node.feature_flags & superfluid_proto::handshake::ASKS_ONLY != 0 {
            return Ok(None);
        }
        let mut head = FleetHead::from_parts(endpoint, node, String::new(), auth);
        head.read_tokenizer()?;
        Ok(Some(head))
    }

    fn from_parts(mut endpoint: Endpoint, node: HelloAckF, addr: String, auth: Vec<u8>) -> FleetHead {
        endpoint.keep_alive(Liveness::DEFAULT);
        FleetHead {
            head: fresh_session_state(),
            endpoint,
            node,
            next_generation: 1,
            placements: BTreeMap::new(),
            addr,
            auth,
            on_status: None,
            on_stats: None,
            liveness: Liveness::DEFAULT,
            blobs_sent: std::collections::HashSet::new(),
            tokenizer: 0,
            models: Vec::new(),
            removed: None,
            told_removed: false,
        }
    }

    /// The node's tokenizer digest, 0 when it did not say.
    pub fn tokenizer(&self) -> u64 {
        self.tokenizer
    }

    /// The digest of the tokenizer the node serves `model` with, 0 when it did not say: a node
    /// that tells each of its models' has its own for each, and one that does not has one.
    pub fn tokenizer_of(&self, model: &str) -> u64 {
        match self.models.iter().find(|m| m.name == model) {
            Some(m) => m.tokenizer,
            None if self.models.is_empty() => self.tokenizer,
            None => 0,
        }
    }

    /// The longest context the node holds for `model`, 0 when not known: its own window, from a
    /// node that tells each of its models', else the one its capacity reports.
    pub fn window_of(&self, model: &str) -> u64 {
        match self.models.iter().find(|m| m.name == model) {
            Some(m) => m.max_context_tokens,
            None => self.node.capacity.max_context_tokens,
        }
    }

    /// Each model the node told with its tokenizer and window; empty from a node before
    /// version 4.
    pub fn models(&self) -> &[linkf::NodeModelMsg] {
        &self.models
    }

    /// Reads the tokenizer digest a node on version 3 sends just after the handshake, with each
    /// of its models' on version 4.
    fn read_tokenizer(&mut self) -> Result<(), DaemonError> {
        if self.endpoint.version() < 3 {
            return Ok(());
        }
        let by = std::time::Instant::now() + HANDSHAKE_TIMEOUT;
        loop {
            for frame in self.pump()? {
                if frame.msg_type == msg_type::TOKENIZER {
                    let told = linkf::TokenizerMsg::decode(&frame.payload)?;
                    self.tokenizer = told.digest;
                    self.models = told.models;
                    return Ok(());
                }
                self.absorb(frame)?;
            }
            if std::time::Instant::now() >= by {
                return Err(superfluid_linkf::LinkFError::TimedOut.into());
            }
        }
    }

    /// Sends each of `blobs` this connection has not sent yet.
    fn send_blobs(&mut self, blobs: &[Blob]) -> Result<(), DaemonError> {
        for blob in blobs {
            if self.blobs_sent.contains(&blob.hash) {
                continue;
            }
            let bytes = std::fs::read(&blob.path).map_err(DaemonError::Io)?;
            let mut content_hash = [0u8; 32];
            for (i, b) in content_hash.iter_mut().enumerate() {
                *b = u8::from_str_radix(blob.hash.get(i * 2..i * 2 + 2).unwrap_or("00"), 16).unwrap_or(0);
            }
            let transfer_id = self.next_generation;
            self.next_generation += 1;
            self.endpoint.send(
                msg_type::XFER_BEGIN,
                &linkf::XferBeginMsg { transfer_id, total_len: bytes.len() as u64, checksum: 0, content_type: 0, content_hash },
            )?;
            for (i, chunk) in bytes.chunks(BLOB_CHUNK).enumerate() {
                let msg = linkf::XferChunkMsg { transfer_id, offset: (i * BLOB_CHUNK) as u64, data: chunk.to_vec() };
                self.endpoint.send(msg_type::XFER_CHUNK, &msg)?;
            }
            self.endpoint.send(msg_type::XFER_END, &linkf::XferEndMsg { transfer_id })?;
            self.blobs_sent.insert(blob.hash.clone());
        }
        Ok(())
    }

    /// How long the head waits on a peer that says nothing where its silence does not end the
    /// wait (a version 2 node): the silence limit, or the default one when that is off.
    fn grace(&self) -> std::time::Duration {
        match self.liveness.silence {
            t if t.is_zero() => Liveness::DEFAULT.silence,
            t => t,
        }
    }

    /// When the head stops waiting on a generation: [`Self::grace`] past its own wall-clock
    /// budget, as the node ends it at the budget, so one that has not by then never will.
    fn wall_deadline(&self, max_wall_ms: u64) -> Option<std::time::Instant> {
        (max_wall_ms > 0)
            .then(|| std::time::Instant::now() + std::time::Duration::from_millis(max_wall_ms) + self.grace())
    }

    /// The next frames the node sends, or `TimedOut` when none come `within`.
    fn frames_within(&mut self, within: std::time::Duration) -> Result<Vec<superfluid_proto::Frame>, DaemonError> {
        let by = std::time::Instant::now() + within;
        loop {
            let frames = self.pump()?;
            if !frames.is_empty() {
                return Ok(frames);
            }
            if std::time::Instant::now() >= by {
                return Err(superfluid_linkf::LinkFError::TimedOut.into());
            }
        }
    }

    /// Keeps this connection, and the ones that replace it, alive as `liveness` says.
    pub fn keep_alive(&mut self, liveness: Liveness) {
        self.liveness = liveness;
        self.endpoint.keep_alive(liveness);
    }

    /// Tells `hook` every status the node sends from now on, over this connection and the ones
    /// that replace it.
    pub fn on_status(&mut self, hook: StatusHook) {
        self.on_status = Some(hook);
    }

    /// Tells `hook` the scheduler counters of every status the node sends from now on, as
    /// [`Self::on_status`] does its capacity.
    pub fn on_stats(&mut self, hook: StatsHook) {
        self.on_stats = Some(hook);
    }

    fn reconnect_self(&mut self) -> Result<(), DaemonError> {
        let (addr, auth) = (self.addr.clone(), self.auth.clone());
        self.reconnect(&addr, auth)?;
        Ok(())
    }

    pub fn node(&self) -> &HelloAckF {
        &self.node
    }

    /// Ends this connection's calls once `removed` is set, as the head sets it when it removes
    /// the node: the next read tells the node so and fails as a lost node's does, and the
    /// connection is not dialed again.
    pub fn removed_when(&mut self, removed: std::sync::Arc<std::sync::atomic::AtomicBool>) {
        self.removed = Some(removed);
    }

    fn is_removed(&self) -> bool {
        self.removed.as_ref().is_some_and(|r| r.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn removed_error(&self) -> DaemonError {
        DaemonError::FleetNode { addr: self.node.node_identity.clone(), why: REMOVED_WHY.into() }
    }

    /// The frames the node sent since the last read; once the node is removed, it is told so and
    /// the read fails.
    fn pump(&mut self) -> Result<Vec<superfluid_proto::Frame>, DaemonError> {
        if self.is_removed() {
            self.say_removed();
            return Err(self.removed_error());
        }
        Ok(self.endpoint.pump()?)
    }

    /// Tells the node the head removed it ([`msg_type::REMOVED`]) and closes the link once the
    /// node has closed its end, or after [`REMOVED_GRACE`]. A node that predates the message sees
    /// only the link close.
    pub fn say_removed(&mut self) {
        if !std::mem::replace(&mut self.told_removed, true) {
            tell_removed(&mut self.endpoint);
        }
    }

    /// Reads what the node sent while the connection sat idle, which also sends it a heartbeat
    /// when one is due; an error means it is gone.
    /// Asks a node that dialed in for a connection for short calls ([`msg_type::CONTROL_ASK`]).
    pub fn ask_control(&mut self) -> Result<(), DaemonError> {
        self.endpoint.send(msg_type::CONTROL_ASK, &())?;
        Ok(())
    }

    pub fn drain_status(&mut self) -> Result<(), DaemonError> {
        for frame in self.pump()? {
            self.absorb(frame)?;
        }
        Ok(())
    }

    /// Takes what any read of the link can carry, a status or a lease renewal, and hands back
    /// the frames left for the caller.
    fn absorb(&mut self, frame: superfluid_proto::Frame) -> Result<Option<superfluid_proto::Frame>, DaemonError> {
        match frame.msg_type {
            msg_type::NODE_STATUS => {
                if let Ok(m) = linkf::NodeStatusMsg::decode(&frame.payload) {
                    self.node.capacity = m.capacity;
                    if let Some(hook) = &self.on_status {
                        hook(&self.node.capacity);
                    }
                    if let (Some(hook), Some(stats)) = (&self.on_stats, &m.stats) {
                        hook(stats);
                    }
                    if !m.loadable_models.is_empty() {
                        self.node.loadable_models = m.loadable_models;
                    }
                }
                Ok(None)
            }
            msg_type::LEASE_RENEW => {
                let m: linkf::LeaseRenewMsg = postcard::from_bytes(&frame.payload)?;
                if let Some(grant) = self.head.on_lease_renew(&m) {
                    self.endpoint.send(msg_type::LEASE_GRANT, &grant)?;
                }
                Ok(None)
            }
            _ => Ok(Some(frame)),
        }
    }

    pub fn knows(&self, session_id: u64) -> bool {
        self.head.current_epoch(session_id).is_some()
    }


    pub fn reconnect(&mut self, addr: &str, auth: Vec<u8>) -> Result<Vec<u64>, DaemonError> {
        if self.is_removed() {
            self.say_removed();
            return Err(self.removed_error());
        }
        let _ = self.endpoint.shutdown();
        if addr.is_empty() {
            return Err(DaemonError::FleetNode {
                addr: self.node.node_identity.clone(),
                why: "dialed in on its own; waiting for it to join again".into(),
            });
        }
        let (mut endpoint, node) = handshake(addr, auth)?;
        endpoint.keep_alive(self.liveness);
        self.node = node;
        self.endpoint = endpoint;
        self.blobs_sent.clear();
        self.read_tokenizer()?;
        let rec = self.head.reconcile();
        self.endpoint.send(msg_type::RECONCILE, &rec)?;

        let mut received: std::collections::BTreeSet<(u64, u64, u64)> =
            std::collections::BTreeSet::new();
        let ack = loop {
            let mut got = None;
            for frame in self.frames_within(self.grace())? {
                let Some(frame) = self.absorb(frame)? else { continue };
                match frame.msg_type {
                    msg_type::RECONCILE_ACK => {
                        got = Some(postcard::from_bytes::<linkf::ReconcileAckMsg>(&frame.payload)?);
                    }
                    msg_type::TOKEN_EVENTS => {
                        let m: linkf::TokenEventsMsg = postcard::from_bytes(&frame.payload)?;
                        for ev in &m.events {
                            received.insert((ev.session_id, ev.generation_id, ev.event_seq));
                        }
                        for a in self.head.on_token_events(&m) {
                            self.endpoint.send(msg_type::WATERMARK_ACK, &a)?;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(a) = got {
                break a;
            }
        };

        let mut expected: std::collections::BTreeSet<(u64, u64, u64)> =
            std::collections::BTreeSet::new();
        for s in &ack.sessions {
            if self.head.current_epoch(s.session_id).is_some() {
                for r in &s.retry_ranges {
                    for seq in r.from_seq..=r.to_seq {
                        let id = (s.session_id, r.generation_id, seq);
                        if !received.contains(&id) {
                            expected.insert(id);
                        }
                    }
                }
            }
        }
        while !expected.is_empty() {
            for frame in self.frames_within(self.grace())? {
                let Some(frame) = self.absorb(frame)? else { continue };
                if frame.msg_type != msg_type::TOKEN_EVENTS {
                    continue;
                }
                let m: linkf::TokenEventsMsg = postcard::from_bytes(&frame.payload)?;
                for ev in &m.events {
                    expected.remove(&(ev.session_id, ev.generation_id, ev.event_seq));
                }
                for a in self.head.on_token_events(&m) {
                    self.endpoint.send(msg_type::WATERMARK_ACK, &a)?;
                }
            }
        }

        // A session the node still holds may have missed the last append, written into the
        // connection that dropped; resend each one's latest content.
        let reassigned = self.head.on_reconcile_ack(&ack);
        for s in ack.sessions.iter().filter(|s| s.held && !reassigned.contains(&s.session_id)) {
            if let (Some(p), Some(epoch)) =
                (self.placements.get(&s.session_id).cloned(), self.head.current_epoch(s.session_id))
            {
                if !p.tokens.is_empty() {
                    self.send_append(s.session_id, epoch, &p.tokens)?;
                }
            }
        }
        let mut replaced = Vec::new();
        for session_id in reassigned {
            if let Some(p) = self.placements.get(&session_id).cloned() {
                if let Some(epoch) = self.head.current_epoch(session_id) {
                    let mut msg = self.head.assign_session(
                        session_id,
                        epoch,
                        p.lease,
                        p.qos_class,
                        &p.codec,
                    );
                    msg.params = encode_params(&p.params);
                    msg.model = p.model.clone();
                    self.endpoint.send(msg_type::SESSION_ASSIGN, &msg)?;
                    if !p.tokens.is_empty() {
                        self.send_append(session_id, epoch, &p.tokens)?;
                    }
                    replaced.push(session_id);
                }
            }
        }
        Ok(replaced)
    }

    /// Places the session on the node, for its first model.
    pub fn assign(
        &mut self,
        session_id: u64,
        params: GenParams,
        qos_class: u8,
        codec: &str,
        lease: Lease,
    ) -> Result<u64, DaemonError> {
        self.assign_for(session_id, params, qos_class, codec, "", lease)
    }

    /// Places the session on the node for `model`, which a node serving several runs it on; an
    /// empty name is the node's first.
    #[allow(clippy::too_many_arguments)]
    pub fn assign_for(
        &mut self,
        session_id: u64,
        params: GenParams,
        qos_class: u8,
        codec: &str,
        model: &str,
        lease: Lease,
    ) -> Result<u64, DaemonError> {
        let entry = self.placements.entry(session_id).or_insert(Placement {
            params,
            qos_class,
            codec: codec.to_string(),
            model: model.to_string(),
            lease,
            tokens: Vec::new(),
        });
        entry.params = params;
        entry.qos_class = qos_class;
        entry.codec = codec.to_string();
        entry.model = model.to_string();
        entry.lease = lease;

        let epoch = NEXT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut msg = self.head.assign_session(session_id, epoch, lease, qos_class, codec);
        msg.params = encode_params(&params);
        msg.model = model.to_string();
        match self.endpoint.send(msg_type::SESSION_ASSIGN, &msg) {
            Ok(()) => Ok(epoch),
            Err(e) => {
                let e: DaemonError = e.into();
                if is_transient(&e) {
                    self.reconnect_self()?;
                    Ok(self.head.current_epoch(session_id).unwrap_or(epoch))
                } else {
                    Err(e)
                }
            }
        }
    }

    pub fn park(&mut self, session_id: u64) -> Result<(), DaemonError> {
        let epoch = self.head.current_epoch(session_id).unwrap_or(0);
        self.revoke(session_id, epoch)
    }

    /// Ends the session on the node, which frees the context it kept. `epoch` is the one it was
    /// last assigned, so this also reaches a session placed over another connection.
    pub fn revoke(&mut self, session_id: u64, epoch: u64) -> Result<(), DaemonError> {
        self.placements.remove(&session_id);
        let msg = match self.head.revoke(session_id) {
            Some(msg) => msg,
            None => linkf::SessionRevokeMsg { command_id: self.head.next_command(session_id), session_id, epoch },
        };
        self.endpoint.send(msg_type::SESSION_REVOKE, &msg)?;
        Ok(())
    }

    pub fn append(&mut self, session_id: u64, tokens: &[u32]) -> Result<(), DaemonError> {
        let epoch = self
            .head
            .current_epoch(session_id)
            .ok_or(DaemonError::Protocol("append before assign"))?;
        if let Some(p) = self.placements.get_mut(&session_id) {
            p.tokens = tokens.to_vec();
        }
        match self.send_append(session_id, epoch, tokens) {
            Ok(()) => Ok(()),
            Err(e) if is_transient(&e) => {
                self.reconnect_self()
            }
            Err(e) => Err(e),
        }
    }

    fn send_append(&mut self, session_id: u64, epoch: u64, tokens: &[u32]) -> Result<(), DaemonError> {
        let msg = AppendContentMsg {
            command_id: self.head.next_command(session_id),
            session_id,
            epoch,
            blocks: encode_tokens(tokens),
            spans: Vec::new(),
            media_refs: Vec::new(),
        };
        self.endpoint.send(msg_type::APPEND_CONTENT, &msg)?;
        Ok(())
    }

    pub fn generate(
        &mut self,
        session_id: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
    ) -> Result<FleetGeneration, DaemonError> {
        let generation_id = self.next_generation;
        self.next_generation += 1;
        for attempt in 0..2 {
            match self.generate_once(session_id, generation_id, max_new_tokens, max_wall_ms) {
                Ok(g) => return Ok(g),
                Err(e) if attempt == 0 && is_transient(&e) => {
                    self.reconnect_self()?;
                    if let Some(g) = self.recovered_generation(session_id, generation_id) {
                        self.head.retire_generation(session_id, generation_id);
                        return Ok(g);
                    }
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        unreachable!("generate retried at most once")
    }

    pub fn generate_streaming(
        &mut self,
        session_id: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
        cancel: &std::sync::atomic::AtomicBool,
        on_tokens: impl FnMut(&[u32]),
    ) -> Result<FleetGeneration, DaemonError> {
        self.generate_streaming_with(session_id, max_new_tokens, max_wall_ms, cancel, None, &mut |_| {}, on_tokens)
    }

    /// As [`Self::generate_streaming`], with what the generation asks beyond its sampling, and
    /// `on_logprobs` told the log-probabilities it asked for.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with(
        &mut self,
        session_id: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
        cancel: &std::sync::atomic::AtomicBool,
        opts: Option<&Ask<'_>>,
        on_logprobs: &mut dyn FnMut(&[linkf::TokenLogprobMsg]),
        mut on_tokens: impl FnMut(&[u32]),
    ) -> Result<FleetGeneration, DaemonError> {
        let mut delivered = false;
        let first = self.generate_streaming_once(session_id, max_new_tokens, max_wall_ms, cancel, opts, on_logprobs, |t| {
            delivered = true;
            on_tokens(t)
        });
        match first {
            // A connection the node dropped while idle fails before anything streams; nothing
            // reached the caller, so the generation can start over on a fresh one.
            Err(e) if !delivered && is_transient(&e) => {
                self.reconnect_self()?;
                self.generate_streaming_once(session_id, max_new_tokens, max_wall_ms, cancel, opts, on_logprobs, on_tokens)
            }
            r => r,
        }
    }

    /// Refuses what a node on version 2 cannot be asked.
    fn needs_v3(&self, what: &str) -> Result<(), DaemonError> {
        if self.endpoint.version() >= 3 {
            return Ok(());
        }
        Err(older_node(&self.node.node_identity, what))
    }

    /// Refuses what a node that does not state each of `needs` ([`HelloAckF::feature_flags`])
    /// cannot be asked.
    fn needs_flags(&self, needs: u64) -> Result<(), DaemonError> {
        if self.node.feature_flags & needs == needs {
            return Ok(());
        }
        Err(older_node(&self.node.node_identity, needs_what(needs)))
    }

    /// The tokenizer the node serves `model` with, whole but for encoding, for a head with no
    /// copy of the model.
    pub fn tokenizer_export(&mut self, model: &str) -> Result<linkf::TokenizerExportMsg, DaemonError> {
        self.needs_v3("sharing its tokenizer")?;
        let request_id = self.next_generation;
        self.next_generation += 1;
        let req = linkf::TokenizerExportReqMsg { request_id, model: model.to_string() };
        self.endpoint.send(msg_type::TOKENIZER_EXPORT_REQ, &req)?;
        loop {
            for frame in self.endpoint.wait_frames()? {
                let Some(frame) = self.absorb(frame)?.filter(|f| f.msg_type == msg_type::TOKENIZER_EXPORT) else {
                    continue;
                };
                let m: linkf::TokenizerExportMsg = postcard::from_bytes(&frame.payload)?;
                if m.request_id == request_id {
                    return Ok(m);
                }
            }
        }
    }

    /// Text the tokenizer the node serves `model` with encodes; none when it does not encode
    /// that way.
    pub fn tokenize(&mut self, model: &str, text: linkf::TokenizeMsg) -> Result<Option<Vec<u32>>, DaemonError> {
        self.needs_v3("encoding text")?;
        let request_id = self.next_generation;
        self.next_generation += 1;
        self.endpoint.send(msg_type::TOKENIZE_REQ, &linkf::TokenizeReqMsg { request_id, text, model: model.to_string() })?;
        loop {
            for frame in self.endpoint.wait_frames()? {
                let Some(frame) = self.absorb(frame)?.filter(|f| f.msg_type == msg_type::TOKENIZE_RESP) else {
                    continue;
                };
                let m: linkf::TokenizeRespMsg = postcard::from_bytes(&frame.payload)?;
                if m.request_id == request_id {
                    return Ok(m.tokens);
                }
            }
        }
    }

    /// Runs one Link W state operation on the engine the node serves `model` on.
    pub fn state_sync(
        &mut self,
        model: &str,
        req: superfluid_proto::linkw::StateSyncReqMsg,
        blobs: &[Blob],
    ) -> Result<superfluid_proto::linkw::StateSyncOkMsg, DaemonError> {
        self.state_sync_streaming(model, req, blobs, &mut |_| {})
    }

    /// [`FleetHead::state_sync`], a streamed transcription's segments told to `on_segment` as
    /// the node has them.
    pub fn state_sync_streaming(
        &mut self,
        model: &str,
        req: superfluid_proto::linkw::StateSyncReqMsg,
        blobs: &[Blob],
        on_segment: &mut dyn FnMut(superfluid_proto::linkw::TranscribeSegmentMsg),
    ) -> Result<superfluid_proto::linkw::StateSyncOkMsg, DaemonError> {
        self.needs_v3("this operation")?;
        self.send_blobs(blobs)?;
        let request_id = self.next_generation;
        self.next_generation += 1;
        self.endpoint.send(msg_type::STATE_SYNC_REQ, &linkf::StateSyncReqF { request_id, req, model: model.to_string() })?;
        loop {
            for frame in self.endpoint.wait_frames()? {
                let Some(frame) = self.absorb(frame)? else { continue };
                if frame.msg_type == msg_type::STATE_SYNC_SEGMENT {
                    let m: linkf::StateSyncSegmentF = postcard::from_bytes(&frame.payload)?;
                    if m.request_id == request_id {
                        on_segment(m.segment);
                    }
                    continue;
                }
                if frame.msg_type != msg_type::STATE_SYNC_RESP {
                    continue;
                }
                let m: linkf::StateSyncRespF = postcard::from_bytes(&frame.payload)?;
                if m.request_id == request_id {
                    return m
                        .result
                        .map_err(|e| DaemonError::Generation(format!("node {}: {e}", self.node.node_identity)));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_streaming_once(
        &mut self,
        session_id: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
        cancel: &std::sync::atomic::AtomicBool,
        opts: Option<&Ask<'_>>,
        on_logprobs: &mut dyn FnMut(&[linkf::TokenLogprobMsg]),
        mut on_tokens: impl FnMut(&[u32]),
    ) -> Result<FleetGeneration, DaemonError> {
        if let Some(ask) = opts {
            self.needs_v3("these generation options")?;
            if ask.opts.batch_invariant {
                self.needs_flags(superfluid_proto::handshake::BATCH_INVARIANT)?;
            }
        }
        let generation_id = self.next_generation;
        self.next_generation += 1;
        let req = self
            .head
            .generate(
                session_id,
                generation_id,
                GenerationBudgetsMsg { max_new_tokens, max_wall_ms },
            )
            .ok_or(DaemonError::Protocol("generate before assign"))?;
        if let Some(ask) = opts {
            self.send_blobs(ask.blobs)?;
            let o = linkf::GenerateOptsMsg { session_id, generation_id, ..ask.opts.clone() };
            self.endpoint.send(msg_type::GENERATE_OPTS, &o)?;
        }
        self.endpoint.send(msg_type::GENERATE_REQ, &req)?;

        let mut tokens = Vec::new();
        let mut finish = 0u32;
        let mut done = false;
        let mut cancel_sent = false;
        let deadline = self.wall_deadline(max_wall_ms);
        // Asked for log-probabilities, the node's tokens go on only once theirs have (LogprobGate).
        let mut gate = LogprobGate::new(opts.is_some_and(|a| a.opts.top_logprobs.is_some()));
        while !done {
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                return Err(superfluid_linkf::LinkFError::TimedOut.into());
            }
            if !cancel_sent && cancel.load(std::sync::atomic::Ordering::Relaxed) {
                self.endpoint.send(
                    msg_type::GENERATE_CANCEL,
                    &GenerateCancelMsg { session_id, generation_id },
                )?;
                cancel_sent = true;
            }
            // One read at a time, not a wait for frames: a version 2 node is never given up for
            // silence, so the deadline above is what ends a wait on one that went quiet.
            for frame in self.pump()? {
                let Some(frame) = self.absorb(frame)?.filter(|f| f.msg_type == msg_type::TOKEN_EVENTS) else {
                    continue;
                };
                let m: linkf::TokenEventsMsg = postcard::from_bytes(&frame.payload)?;
                for ev in &m.events {
                    if ev.session_id == session_id && ev.generation_id == generation_id {
                        let go = match &ev.payload {
                            TokenEventPayload::Tokens(t) => {
                                tokens.extend_from_slice(t);
                                gate.tokens(t)
                            }
                            TokenEventPayload::Logprobs(items) => {
                                on_logprobs(items);
                                gate.logprobs(items.len())
                            }
                            TokenEventPayload::Finish { reason } => {
                                finish = *reason;
                                done = true;
                                gate.finish()
                            }
                            _ => Vec::new(),
                        };
                        if !go.is_empty() {
                            on_tokens(&go);
                        }
                    }
                }
                for ack in self.head.on_token_events(&m) {
                    self.endpoint.send(msg_type::WATERMARK_ACK, &ack)?;
                }
            }
        }
        let expired = finish == u32::MAX;
        self.head.retire_generation(session_id, generation_id);
        Ok(FleetGeneration { tokens, finish, expired })
    }

    pub fn forward_stage(
        &mut self,
        tokens: &[u32],
        start_layer: u32,
        end_layer: u32,
        hidden_in: Option<Vec<u8>>,
    ) -> Result<superfluid_engine::StageOutput, DaemonError> {
        let request_id = self.next_generation;
        self.next_generation += 1;
        let req = linkf::StageForwardReqMsg {
            request_id,
            tokens: tokens.to_vec(),
            start_layer,
            end_layer,
            hidden_in,
        };
        self.endpoint.send(msg_type::STAGE_FORWARD_REQ, &req)?;
        loop {
            for frame in self.endpoint.wait_frames()? {
                let Some(frame) = self.absorb(frame)? else { continue };
                if frame.msg_type == msg_type::STAGE_FORWARD_RESP {
                    let m: linkf::StageForwardRespMsg = postcard::from_bytes(&frame.payload)?;
                    if m.request_id != request_id {
                        continue;
                    }
                    return match (m.hidden, m.token) {
                        (Some(h), None) => Ok(superfluid_engine::StageOutput::Hidden(h)),
                        (None, Some(t)) => Ok(superfluid_engine::StageOutput::Token(t)),
                        _ => Err(DaemonError::Generation(
                            "stage node could not run the forward (engine lacks staged forward)".into(),
                        )),
                    };
                }
            }
        }
    }

    pub fn generate_chat(
        &mut self,
        session_id: u64,
        codec: &dyn TextCodec,
        messages: &[crate::codec::ChatMessage],
        tools: &[String],
        max_new_tokens: u64,
        max_wall_ms: u64,
    ) -> Result<Vec<FleetSegment>, DaemonError> {
        let prompt = codec
            .render_prompt_structured(messages, tools)
            .ok_or(DaemonError::Protocol("codec has no chat dialect"))?;
        self.append(session_id, &prompt)?;
        let gen = self.generate(session_id, max_new_tokens, max_wall_ms)?;

        let mut chan = crate::codec::primed_channelizer(codec, &prompt);
        let schemas = crate::codec::ToolSchemas::from_jsons(tools);
        let mut segments = Vec::new();
        for run in chan.split(&gen.tokens) {
            let text = if run.channel == crate::wal::channel::TOOL_CALL {
                codec.decode_tool(&run.text)
            } else {
                codec.decode(&run.text)
            };
            let tool = if run.channel == crate::wal::channel::TOOL_CALL && run.closes {
                codec.parse_tool_call_with(&text, Some(&schemas))
            } else {
                None
            };
            if !text.is_empty() || tool.is_some() {
                segments.push(FleetSegment {
                    channel: run.channel,
                    text,
                    tool,
                });
            }
        }
        let held = chan.finish();
        if !held.is_empty() {
            let ch = chan.current_channel();
            let text = if ch == crate::wal::channel::TOOL_CALL {
                codec.decode_tool(&held)
            } else {
                codec.decode(&held)
            };
            segments.push(FleetSegment { channel: ch, text, tool: None });
        }
        Ok(segments)
    }

    fn recovered_generation(
        &self,
        session_id: u64,
        generation_id: u64,
    ) -> Option<FleetGeneration> {
        let epoch = self.head.current_epoch(session_id)?;
        let mut events: Vec<_> = self
            .head
            .wal()
            .session_events(session_id)
            .iter()
            .filter(|c| c.event.epoch == epoch && c.event.generation_id == generation_id)
            .collect();
        events.sort_by_key(|c| c.event.event_seq);
        let mut tokens = Vec::new();
        let mut finish = None;
        for c in events {
            match &c.event.payload {
                TokenEventPayload::Tokens(t) => tokens.extend_from_slice(t),
                TokenEventPayload::Finish { reason } => finish = Some(*reason),
                _ => {}
            }
        }
        let finish = finish?;
        Some(FleetGeneration {
            tokens,
            finish,
            expired: finish == crate::nodeagent::FINISH_EXPIRED,
        })
    }

    fn generate_once(
        &mut self,
        session_id: u64,
        generation_id: u64,
        max_new_tokens: u64,
        max_wall_ms: u64,
    ) -> Result<FleetGeneration, DaemonError> {
        let req = self
            .head
            .generate(
                session_id,
                generation_id,
                GenerationBudgetsMsg {
                    max_new_tokens,
                    max_wall_ms,
                },
            )
            .ok_or(DaemonError::Protocol("generate before assign"))?;
        self.endpoint.send(msg_type::GENERATE_REQ, &req)?;

        let mut tokens = Vec::new();
        let mut finish = 0u32;
        let mut expired = false;
        let mut done = false;
        let deadline = self.wall_deadline(max_wall_ms);
        while !done {
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                return Err(superfluid_linkf::LinkFError::TimedOut.into());
            }
            // One read at a time, not a wait for frames: a version 2 node is never given up for
            // silence, so the deadline above is what ends a wait on one that went quiet.
            for frame in self.pump()? {
                let Some(frame) = self.absorb(frame)?.filter(|f| f.msg_type == msg_type::TOKEN_EVENTS) else {
                    continue;
                };
                let m: linkf::TokenEventsMsg = postcard::from_bytes(&frame.payload)?;
                for ev in &m.events {
                    if ev.session_id == session_id && ev.generation_id == generation_id {
                        match &ev.payload {
                            TokenEventPayload::Tokens(t) => tokens.extend_from_slice(t),
                            TokenEventPayload::Finish { reason } => {
                                finish = *reason;
                                done = true;
                            }
                            _ => {}
                        }
                    }
                }
                for ack in self.head.on_token_events(&m) {
                    self.endpoint.send(msg_type::WATERMARK_ACK, &ack)?;
                }
            }
        }
        if finish == u32::MAX {
            expired = true;
        }
        self.head.retire_generation(session_id, generation_id);
        Ok(FleetGeneration {
            tokens,
            finish,
            expired,
        })
    }

    pub fn wal(&self) -> &superfluid_linkf::WalStub {
        self.head.wal()
    }
}

pub struct PipelineFleet {
    stages: Vec<FleetHead>,
    boundaries: Vec<u32>,
}

impl PipelineFleet {
    pub fn connect(nodes: Vec<(String, Vec<u8>)>, n_layers: u32) -> Result<PipelineFleet, DaemonError> {
        if nodes.is_empty() {
            return Err(DaemonError::Config("a pipeline needs at least one stage node"));
        }
        let p = nodes.len() as u32;
        let boundaries: Vec<u32> = (0..p).map(|i| ((i + 1) * n_layers) / p).collect();
        let mut stages = Vec::with_capacity(nodes.len());
        for (addr, auth) in nodes {
            stages.push(FleetHead::connect(&addr, auth)?);
        }
        Ok(PipelineFleet { stages, boundaries })
    }

    pub fn boundaries(&self) -> &[u32] {
        &self.boundaries
    }

    fn forward_one(&mut self, context: &[u32]) -> Result<u32, DaemonError> {
        let mut hidden: Option<Vec<u8>> = None;
        let mut start = 0u32;
        let n = self.stages.len();
        for i in 0..n {
            let end = self.boundaries[i];
            let empty: Vec<u32> = Vec::new();
            let tokens: &[u32] = if i == 0 { context } else { &empty };
            match self.stages[i].forward_stage(tokens, start, end, hidden.take())? {
                StageOutput::Hidden(h) => hidden = Some(h),
                StageOutput::Token(t) => return Ok(t),
            }
            start = end;
        }
        Err(DaemonError::Protocol(
            "pipeline finished every stage without a token — last stage must reach n_layers",
        ))
    }

    pub fn generate(&mut self, context: &[u32], max_tokens: u32) -> Result<Vec<u32>, DaemonError> {
        let mut ctx = context.to_vec();
        let mut out = Vec::with_capacity(max_tokens as usize);
        for _ in 0..max_tokens {
            let tok = self.forward_one(&ctx)?;
            out.push(tok);
            ctx.push(tok);
        }
        Ok(out)
    }
}

/// A node's tokens and their log-probabilities come as separate events, and their order on the link isn't fixed: the
/// node sends log-probabilities as the engine has them and batches its tokens, so a batch of tokens can come before
/// the log-probabilities of its own. A response takes one log-probability from the front of its queue for each token
/// it commits, so a token that went on first got none, and the ones that came after it were dropped or went to the
/// wrong tokens. With log-probabilities asked for, a token goes on only once its own has come (they come in the
/// tokens' order); the node sends them all before the finish, which passes on whatever is still held.
struct LogprobGate {
    on: bool,
    held: Vec<u32>,
    /// Log-probabilities that came for tokens not yet passed on.
    ahead: usize,
}

impl LogprobGate {
    fn new(on: bool) -> LogprobGate {
        LogprobGate { on, held: Vec::new(), ahead: 0 }
    }

    /// Tokens that came: the ones that go on now.
    fn tokens(&mut self, t: &[u32]) -> Vec<u32> {
        if !self.on {
            return t.to_vec();
        }
        self.held.extend_from_slice(t);
        self.release()
    }

    /// `n` log-probabilities that came (and went on): the held tokens they cover, to go on now.
    fn logprobs(&mut self, n: usize) -> Vec<u32> {
        if !self.on {
            return Vec::new();
        }
        self.ahead += n;
        self.release()
    }

    /// The generation finished: whatever is still held.
    fn finish(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.held)
    }

    fn release(&mut self) -> Vec<u32> {
        let n = self.ahead.min(self.held.len());
        self.ahead -= n;
        self.held.drain(..n).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Encoded, LogprobGate, ENCODED_TOKENS};

    #[test]
    fn tokens_that_come_before_their_logprobs_wait_for_them_and_the_finish_passes_on_the_rest() {
        // As the fleet head test saw it on a busy runner: a batch of tokens, then its log-probabilities.
        let mut g = LogprobGate::new(true);
        assert_eq!(g.tokens(&[1, 2, 3, 4]), Vec::<u32>::new());
        assert_eq!(g.logprobs(2), vec![1, 2]);
        assert_eq!(g.logprobs(2), vec![3, 4]);
        // Log-probabilities first, as on an idle node: the tokens go on as they come.
        assert_eq!(g.logprobs(3), Vec::<u32>::new());
        assert_eq!(g.tokens(&[5, 6]), vec![5, 6]);
        assert_eq!(g.tokens(&[7, 8]), vec![7]);
        assert_eq!(g.finish(), vec![8]);
        assert_eq!(g.finish(), Vec::<u32>::new());
    }

    #[test]
    fn without_logprobs_asked_for_tokens_go_on_as_they_come() {
        let mut g = LogprobGate::new(false);
        assert_eq!(g.tokens(&[1, 2]), vec![1, 2]);
        assert_eq!(g.logprobs(5), Vec::<u32>::new());
        assert_eq!(g.finish(), Vec::<u32>::new());
    }

    #[test]
    fn text_encoded_before_is_answered_and_the_least_used_goes_first() {
        let mut enc = Encoded::default();
        let (a, b, c) = ([1u8; 32], [2u8; 32], [3u8; 32]);
        enc.put(a, vec![7; 10]);
        assert_eq!(enc.get(&a), Some(vec![7; 10]));
        assert_eq!(enc.get(&b), None);
        enc.put(a, vec![8; 4]);
        assert_eq!((enc.get(&a), enc.tokens), (Some(vec![8; 4]), 4), "the same text again replaces it");

        enc.put(b, vec![0; ENCODED_TOKENS / 2]);
        assert!(enc.get(&a).is_some(), "a is used after b");
        enc.put(c, vec![0; ENCODED_TOKENS / 2]);
        // Over the bound, the least recently used go until half of it is left.
        assert_eq!((enc.get(&b), enc.get(&a)), (None, None));
        assert!(enc.get(&c).is_some(), "the newest stays");
        assert_eq!(enc.tokens, ENCODED_TOKENS / 2);
    }
}
