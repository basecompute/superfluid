//! Streaming a tool call while the model is still writing it.

use crate::codec::Delims;

#[derive(Clone)]
pub enum ToolFragmentMode {
    Json,
    /// A `<function=name>` / `<parameter=key>` body: an argument the tool declares a string
    /// streams as it is written, any other argument once it is closed.
    Delimited(Delims),
    /// Gemma 4's `call:name{key:value,...}` body: a `<|"|>`-quoted string argument streams as it
    /// is written, any other argument once it is closed.
    Gemma,
    None,
}

#[derive(Debug, PartialEq)]
pub struct ToolDelta {
    pub opening: bool,
    pub name: String,
    pub arguments: String,
}

pub struct ToolCallStream {
    mode: ToolFragmentMode,
    body: String,
    opened: bool,
    complete: bool,
    sent: String,
    args_start: Option<usize>,
    depth: usize,
    scan_pos: usize,
    scan_in_str: bool,
    scan_esc: bool,
    arg_cursor: Option<usize>,
    /// Each argument sent so far, with the value it was sent with.
    members: Vec<(String, serde_json::Value)>,
    schemas: Option<std::sync::Arc<crate::codec::ToolSchemas>>,
    gemma: GemmaScan,
    /// The delimited wire's string argument still being written.
    open_param: Option<OpenParam>,
}

/// A delimited string argument whose close has not arrived: its key, the text sent of it, and the
/// byte offset in the body of its first text not yet sent.
struct OpenParam {
    key: String,
    streamed: String,
    at: usize,
}

/// Where the Gemma scan stands: the byte offset in the body of the first argument text not yet
/// streamed, the string argument still open (its key and the text sent of it), and whether the
/// argument object has ended.
#[derive(Default)]
struct GemmaScan {
    cursor: usize,
    open_string: Option<(String, String)>,
    ended: bool,
}

impl ToolCallStream {
    pub fn new(mode: ToolFragmentMode) -> Self {
        Self {
            mode,
            body: String::new(),
            opened: false,
            complete: false,
            sent: String::new(),
            args_start: None,
            depth: 0,
            scan_pos: 0,
            scan_in_str: false,
            scan_esc: false,
            arg_cursor: None,
            members: Vec::new(),
            schemas: None,
            gemma: GemmaScan::default(),
            open_param: None,
        }
    }

    pub fn with_schemas(mut self, schemas: Option<std::sync::Arc<crate::codec::ToolSchemas>>) -> Self {
        self.schemas = schemas;
        self
    }

    pub fn opened(&self) -> bool {
        self.opened
    }

    /// The call's text fed since the last reset.
    pub fn body(&self) -> &str {
        &self.body
    }

    pub fn reset(&mut self) {
        let mode = self.mode.clone();
        let schemas = self.schemas.take();
        *self = Self::new(mode).with_schemas(schemas);
    }

    pub fn feed(&mut self, text: &str) -> Vec<ToolDelta> {
        self.body.push_str(text);
        let mut out = Vec::new();
        if self.complete {
            return out;
        }
        match self.mode.clone() {
            ToolFragmentMode::Json => self.step_json(&mut out),
            ToolFragmentMode::Delimited(d) => self.step_delimited(&d, &mut out),
            ToolFragmentMode::Gemma => self.step_gemma(&mut out),
            ToolFragmentMode::None => {}
        }
        out
    }

    pub fn finish(&mut self, arguments: &str) -> Vec<ToolDelta> {
        let mut out = Vec::new();
        if self.complete {
            return out;
        }
        match self.mode.clone() {
            ToolFragmentMode::Json => self.step_json(&mut out),
            ToolFragmentMode::Delimited(d) => self.step_delimited(&d, &mut out),
            ToolFragmentMode::Gemma => self.step_gemma(&mut out),
            ToolFragmentMode::None => {}
        }
        if !self.opened || self.complete {
            return out;
        }
        if self.sent.is_empty() {
            self.emit(&mut out, arguments.to_string());
        } else {
            match self.mode {
                ToolFragmentMode::Json => {
                    self.emit(&mut out, "}".repeat(self.depth));
                }
                _ => {
                    let parsed = match serde_json::from_str::<serde_json::Value>(arguments) {
                        Ok(serde_json::Value::Object(m)) => m,
                        _ => serde_json::Map::new(),
                    };
                    let open = self.gemma.open_string.take().or_else(|| self.open_param.take().map(|p| (p.key, p.streamed)));
                    if let Some((key, streamed)) = open {
                        // The parse ends a string the body cut off at the body's end, so its
                        // value holds the text streamed so far and any held-back tail.
                        let rest = match parsed.get(&key) {
                            Some(serde_json::Value::String(v)) => v.strip_prefix(streamed.as_str()),
                            _ => None,
                        };
                        let rest = rest.unwrap_or_default().to_string();
                        self.emit(&mut out, format!("{}\"", json_string_body(&rest)));
                        if let Some(last) = self.members.last_mut() {
                            last.1 = serde_json::Value::String(streamed + &rest);
                        }
                    }
                    // A member not sent goes out now. So does one the parse settled differently
                    // from what streamed (a repeated key, whose last value the parse keeps): sent
                    // again, it is the later duplicate, the one a JSON reader keeps.
                    for (key, value) in parsed {
                        if self.members.iter().any(|(k, v)| *k == key && *v == value) {
                            continue;
                        }
                        self.emit(
                            &mut out,
                            format!(",{}:{}", serde_json::Value::String(key), value),
                        );
                    }
                    self.emit(&mut out, "}".to_string());
                }
            }
        }
        self.complete = true;
        out
    }

    fn step_json(&mut self, out: &mut Vec<ToolDelta>) {
        if !self.opened {
            match json_call_start(&self.body) {
                None => return,
                // Not a JSON call: a `"name"` further in belongs to some value (a file's content
                // in an XML call), not to the call. The route sends the call whole once parsed.
                Some(false) => {
                    self.complete = true;
                    return;
                }
                Some(true) => {}
            }
            match json_member_string(&self.body, "name") {
                Some(name) if !name.is_empty() => self.open(out, name),
                _ => return,
            }
        }
        if self.args_start.is_none() {
            let v = json_member_value_start(&self.body, "arguments")
                .or_else(|| json_member_value_start(&self.body, "parameters"))
                .or_else(|| json_member_value_start(&self.body, "args"));
            let Some(v) = v else { return };
            let first = self.body.as_bytes()[v];
            if first != b'{' && first != b'[' {
                self.mode = ToolFragmentMode::None;
                return;
            }
            self.args_start = Some(v);
            self.scan_pos = v;
        }
        let start = self.args_start.expect("located above");
        let end = self.scan_json_value();
        let already = start + self.sent.len();
        if end > already {
            let fragment = self.body[already..end].to_string();
            self.emit(out, fragment);
        }
    }

    fn scan_json_value(&mut self) -> usize {
        let b = self.body.as_bytes();
        while self.scan_pos < b.len() {
            let c = b[self.scan_pos];
            self.scan_pos += 1;
            if self.scan_in_str {
                if self.scan_esc {
                    self.scan_esc = false;
                } else if c == b'\\' {
                    self.scan_esc = true;
                } else if c == b'"' {
                    self.scan_in_str = false;
                }
                continue;
            }
            match c {
                b'"' => self.scan_in_str = true,
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        self.complete = true;
                        return self.scan_pos;
                    }
                }
                _ => {}
            }
        }
        if self.scan_esc {
            b.len() - 1
        } else {
            b.len()
        }
    }

    fn step_delimited(&mut self, d: &Delims, out: &mut Vec<ToolDelta>) {
        if !self.opened {
            match d.peek_name(&self.body) {
                Some(name) => self.open(out, name),
                None => return,
            }
        }
        loop {
            if self.open_param.is_some() {
                if !self.stream_param(d, out) {
                    return;
                }
                continue;
            }
            let mut cursor = self.arg_cursor;
            let closed = d.closed_args(&self.body, &mut cursor, self.schemas.as_deref());
            self.arg_cursor = cursor;
            for (key, value) in closed {
                if self.sent_key(&key) {
                    continue;
                }
                let sep = if self.members.is_empty() { "{" } else { "," };
                let fragment = format!("{sep}{}:{}", serde_json::Value::String(key.clone()), value);
                self.members.push((key, value));
                self.emit(out, fragment);
            }
            // The argument still open: one declared a string is its text as written, so that
            // text goes out as it arrives. Any other is typed from its whole value, and a
            // repeated key is settled by the parse: both wait for their close.
            let Some(cursor) = self.arg_cursor else { return };
            match d.open_string_arg(&self.body, cursor, self.schemas.as_deref()) {
                Some((key, at)) if !self.sent_key(&key) => {
                    let sep = if self.members.is_empty() { "{" } else { "," };
                    let fragment = format!("{sep}{}:\"", serde_json::Value::String(key.clone()));
                    // Its value is set as the string closes.
                    self.members.push((key.clone(), serde_json::Value::Null));
                    self.emit(out, fragment);
                    self.open_param = Some(OpenParam { key, streamed: String::new(), at });
                }
                _ => return,
            }
        }
    }

    /// Streams the open string argument's new text; true once its close has arrived. A tail that
    /// could be the start of the close is held back for the next feed, and so is trailing
    /// whitespace: a parse that trims the end of a body cut off there drops it.
    fn stream_param(&mut self, d: &Delims, out: &mut Vec<ToolDelta>) -> bool {
        let Some(p) = self.open_param.as_mut() else { return true };
        let rest = &self.body[p.at..];
        let (settled, closed) = d.settled_value(rest);
        let text = if closed { &rest[..settled] } else { rest[..settled].trim_end() };
        let text = text.to_string();
        p.at += text.len();
        p.streamed.push_str(&text);
        let mut fragment = json_string_body(&text);
        if closed {
            fragment.push('"');
            if let Some(p) = self.open_param.take() {
                // Where `closed_args` leaves it: at the close, before the next key.
                self.arg_cursor = Some(p.at);
                if let Some(last) = self.members.last_mut() {
                    last.1 = serde_json::Value::String(p.streamed);
                }
            }
        }
        self.emit(out, fragment);
        closed
    }

    fn step_gemma(&mut self, out: &mut Vec<ToolDelta>) {
        use crate::codec::GEMMA_TOOL_OPEN;
        if !self.opened {
            let t = self.body.trim_start();
            let t = t.strip_prefix(GEMMA_TOOL_OPEN).map_or(t, str::trim_start);
            let Some(rest) = t.strip_prefix("call:") else {
                // Not a Gemma call (or not yet): the route sends what it parses whole.
                if !"call:".starts_with(t) && !GEMMA_TOOL_OPEN.starts_with(t) {
                    self.complete = true;
                }
                return;
            };
            let Some(brace) = rest.find('{') else { return };
            let name = rest[..brace].trim();
            if name.is_empty() {
                self.complete = true;
                return;
            }
            let name = name.to_string();
            self.gemma.cursor = self.body.len() - rest.len() + brace + 1;
            self.open(out, name);
        }
        while !self.gemma.ended {
            if self.gemma.open_string.is_some() {
                if !self.stream_gemma_string(out) {
                    return;
                }
                continue;
            }
            // The next member, read the way parse_gemma_tool_call reads it.
            let rest = &self.body[self.gemma.cursor..];
            let r = rest.trim_start_matches([' ', ',', '\n']);
            if r.is_empty() {
                return;
            }
            if r.starts_with('}') {
                self.gemma.ended = true;
                return;
            }
            let Some(k) = r.find([':', ',', '}', ']']) else { return };
            if r.as_bytes()[k] != b':' {
                self.gemma.ended = true;
                return;
            }
            let key = r[..k].trim_end_matches([' ', '\n']).to_string();
            let v = r[k + 1..].trim_start_matches([' ', '\n', '\t']);
            let v_at = self.body.len() - v.len();
            if v.is_empty() || (v.len() < GEMMA_QUOTE.len() && GEMMA_QUOTE.starts_with(v)) {
                return;
            }
            if self.sent_key(&key) {
                // A repeated key: the parse keeps the last value, so the close sends what is left,
                // that value included.
                self.gemma.ended = true;
                return;
            }
            let sep = if self.members.is_empty() { "{" } else { "," };
            if v.starts_with(GEMMA_QUOTE) {
                let fragment = format!("{sep}{}:\"", serde_json::Value::String(key.clone()));
                // Its value is set as the string closes.
                self.members.push((key.clone(), serde_json::Value::Null));
                self.emit(out, fragment);
                self.gemma.cursor = v_at + GEMMA_QUOTE.len();
                self.gemma.open_string = Some((key, String::new()));
                continue;
            }
            // Any other value goes out once the parser stops short of the body's end: only then
            // has the text that closes it arrived.
            let cs: Vec<char> = v.chars().collect();
            let mut p = 0;
            let value = crate::codec::gemma_parse_value(&cs, &mut p, false);
            if p >= cs.len() {
                return;
            }
            let used: usize = cs[..p].iter().map(|c| c.len_utf8()).sum();
            let fragment = format!("{sep}{}:{}", serde_json::Value::String(key.clone()), value);
            self.members.push((key, value));
            self.emit(out, fragment);
            self.gemma.cursor = v_at + used;
        }
    }

    /// Streams the open string argument's new text; true once its closing quote is consumed.
    /// A tail that could be the start of the closing quote is held back for the next feed, and so
    /// is trailing whitespace: if the body ends there, the parse trims it off the string.
    fn stream_gemma_string(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let rest = &self.body[self.gemma.cursor..];
        let (text, closed) = match rest.find(GEMMA_QUOTE) {
            Some(i) => (&rest[..i], true),
            None => {
                let hold = (1..GEMMA_QUOTE.len())
                    .rev()
                    .find(|&h| rest.len() >= h && rest.ends_with(&GEMMA_QUOTE[..h]))
                    .unwrap_or(0);
                let text = &rest[..rest.len() - hold];
                (if hold == 0 { text.trim_end() } else { text }, false)
            }
        };
        let text = text.to_string();
        self.gemma.cursor += text.len();
        let mut fragment = json_string_body(&text);
        if let Some((_, streamed)) = self.gemma.open_string.as_mut() {
            streamed.push_str(&text);
        }
        if closed {
            fragment.push('"');
            self.gemma.cursor += GEMMA_QUOTE.len();
            if let Some((_, streamed)) = self.gemma.open_string.take() {
                if let Some(last) = self.members.last_mut() {
                    last.1 = serde_json::Value::String(streamed);
                }
            }
        }
        self.emit(out, fragment);
        closed
    }

    fn sent_key(&self, key: &str) -> bool {
        self.members.iter().any(|(k, _)| k == key)
    }

    fn open(&mut self, out: &mut Vec<ToolDelta>, name: String) {
        out.push(ToolDelta {
            opening: true,
            name,
            arguments: String::new(),
        });
        self.opened = true;
    }

    fn emit(&mut self, out: &mut Vec<ToolDelta>, fragment: String) {
        if fragment.is_empty() {
            return;
        }
        self.sent.push_str(&fragment);
        if let Some(last) = out.last_mut() {
            if last.opening && last.arguments.is_empty() {
                last.arguments = fragment;
                return;
            }
        }
        out.push(ToolDelta {
            opening: false,
            name: String::new(),
            arguments: fragment,
        });
    }
}

use crate::codec::GEMMA_QUOTE_STR as GEMMA_QUOTE;

/// `s` as the inside of a JSON string literal.
fn json_string_body(s: &str) -> String {
    let quoted = serde_json::Value::String(s.to_string()).to_string();
    quoted[1..quoted.len() - 1].to_string()
}

fn json_member_value_start(body: &str, key: &str) -> Option<usize> {
    let quoted = format!("\"{key}\"");
    let b = body.as_bytes();
    let (mut depth, mut in_str, mut esc, mut expect_key) = (0i32, false, false, false);
    let mut found = None;
    for (i, &c) in b.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        match c {
            b'"' => {
                if depth == 1 && expect_key && body[i..].starts_with(&quoted) {
                    found = Some(i);
                    break;
                }
                in_str = true;
            }
            b'{' => {
                depth += 1;
                expect_key = depth == 1;
            }
            b'[' => {
                depth += 1;
                expect_key = false;
            }
            b'}' | b']' => {
                depth -= 1;
                expect_key = false;
            }
            b',' => expect_key = depth == 1,
            b':' => expect_key = false,
            _ => {}
        }
    }
    let k = found?;
    let colon = k + body[k..].find(':')?;
    body[colon + 1..]
        .find(|c: char| !c.is_whitespace())
        .map(|off| colon + 1 + off)
}

/// Whether `body` is a JSON call so far: `Some(true)` once its first value opens with `{`, after
/// whitespace and at most a markdown fence; `Some(false)` once it cannot be; `None` while too
/// little has arrived to tell.
fn json_call_start(body: &str) -> Option<bool> {
    let t = body.trim_start();
    let t = match t.strip_prefix("```") {
        Some(rest) => {
            let lang_ok = |s: &str| s.trim().chars().all(|c| c.is_ascii_alphanumeric());
            let Some(nl) = rest.find('\n') else {
                return if lang_ok(rest) { None } else { Some(false) };
            };
            if !lang_ok(&rest[..nl]) {
                return Some(false);
            }
            rest[nl + 1..].trim_start()
        }
        None if "```".starts_with(t) => return None,
        None => t,
    };
    t.chars().next().map(|c| c == '{')
}

fn json_member_string(body: &str, key: &str) -> Option<String> {
    let p = json_member_value_start(body, key)?;
    if *body.as_bytes().get(p)? != b'"' {
        return None;
    }
    let mut esc = false;
    for (off, c) in body[p + 1..].char_indices() {
        if esc {
            esc = false;
        } else if c == '\\' {
            esc = true;
        } else if c == '"' {
            return serde_json::from_str::<String>(&body[p..p + off + 2]).ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drive(mode: ToolFragmentMode, chunks: &[&str], parsed_args: &str) -> (Vec<String>, String) {
        let mut s = ToolCallStream::new(mode);
        let mut names = Vec::new();
        let mut args = String::new();
        let mut open_seen = false;
        let mut take = |deltas: Vec<ToolDelta>, names: &mut Vec<String>, args: &mut String| {
            for d in deltas {
                if d.opening {
                    open_seen = true;
                    names.push(d.name);
                } else {
                    assert!(open_seen, "an arguments fragment preceded the name");
                }
                args.push_str(&d.arguments);
            }
        };
        for c in chunks {
            take(s.feed(c), &mut names, &mut args);
        }
        take(s.finish(parsed_args), &mut names, &mut args);
        (names, args)
    }

    #[test]
    fn json_streams_raw_argument_bytes_after_the_name() {
        let (names, args) = drive(
            ToolFragmentMode::Json,
            &[
                "{\"name\": \"get_wea",
                "ther\", \"arguments\": {\"city\": \"Tok",
                "yo\", \"unit\": \"c\"}}",
            ],
            "{\"city\":\"Tokyo\",\"unit\":\"c\"}",
        );
        assert_eq!(names, vec!["get_weather"]);
        assert_eq!(args, "{\"city\": \"Tokyo\", \"unit\": \"c\"}");
    }

    #[test]
    fn json_opens_before_any_argument_byte() {
        let mut s = ToolCallStream::new(ToolFragmentMode::Json);
        let d = s.feed("{\"name\": \"ping\", \"argu");
        assert_eq!(d.len(), 1);
        assert!(d[0].opening && d[0].name == "ping" && d[0].arguments.is_empty());
        assert!(s.opened());
    }

    #[test]
    fn json_holds_back_a_partial_escape() {
        let mut s = ToolCallStream::new(ToolFragmentMode::Json);
        let mut sent = String::new();
        for d in s.feed("{\"name\":\"f\",\"arguments\":{\"s\":\"a\\") {
            assert!(!d.arguments.ends_with('\\'), "fragment ended mid-escape");
            sent.push_str(&d.arguments);
        }
        for d in s.feed("n b\"}}") {
            sent.push_str(&d.arguments);
        }
        assert_eq!(sent, "{\"s\":\"a\\n b\"}");
    }

    #[test]
    fn json_closes_a_call_the_parser_salvaged_from_a_cut_body() {
        let (_, args) = drive(
            ToolFragmentMode::Json,
            &["{\"name\":\"f\",\"arguments\":{\"a\":{\"b\":1"],
            "{\"a\":{\"b\":1}}",
        );
        assert_eq!(args, "{\"a\":{\"b\":1}}");
        assert!(serde_json::from_str::<serde_json::Value>(&args).is_ok());
    }

    #[test]
    fn json_argument_less_call_still_gets_an_object() {
        let (names, args) = drive(ToolFragmentMode::Json, &["{\"name\":\"ping\"}"], "{}");
        assert_eq!(names, vec!["ping"]);
        assert_eq!(args, "{}");
    }

    #[test]
    fn json_string_valued_arguments_stay_one_shot() {
        let mut s = ToolCallStream::new(ToolFragmentMode::Json);
        let deltas = s.feed("{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":1}\"}");
        assert!(s.opened());
        assert!(deltas.iter().all(|d| d.arguments.is_empty()));
        let rest = s.finish("{\"a\":1}");
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].arguments, "{\"a\":1}");
    }

    fn qwen_wire() -> ToolFragmentMode {
        ToolFragmentMode::Delimited(Delims::for_test(
            "<function=",
            ">\n",
            "<parameter=",
            ">\n",
            "\n</parameter>\n",
        ))
    }

    #[test]
    fn delimited_streams_one_closed_argument_at_a_time() {
        let mut s = ToolCallStream::new(qwen_wire());
        let mut args = String::new();
        let d = s.feed("<function=get_weather>\n<parameter=city>\nTok");
        assert_eq!(d.len(), 1);
        assert!(d[0].opening && d[0].name == "get_weather" && d[0].arguments.is_empty());
        for d in s.feed("yo\n</parameter>\n") {
            args.push_str(&d.arguments);
        }
        assert_eq!(
            args, "{\"city\":\"Tokyo\"",
            "a closed value streams, the object stays open"
        );
        for d in s.feed("<parameter=days>\n3\n</parameter>\n") {
            args.push_str(&d.arguments);
        }
        assert_eq!(
            args, "{\"city\":\"Tokyo\",\"days\":3",
            "typed on the way out"
        );
        for d in s.finish("{\"city\":\"Tokyo\",\"days\":3}") {
            args.push_str(&d.arguments);
        }
        assert_eq!(args, "{\"city\":\"Tokyo\",\"days\":3}");
        let v: serde_json::Value =
            serde_json::from_str(&args).expect("fragments reassemble to JSON");
        assert_eq!(v["days"], 3);
    }

    #[test]
    fn delimited_types_streamed_values_from_the_declared_schema() {
        let schemas = crate::codec::ToolSchemas::of_values(&[serde_json::json!({
            "type": "function",
            "function": {"name": "serve", "parameters": {"type": "object", "properties": {
                "port": {"type": "string"}, "workers": {"type": "integer"}
            }}}
        })]);
        let mut s = ToolCallStream::new(qwen_wire()).with_schemas(schemas);
        for round in 0..2 {
            let mut args = String::new();
            for chunk in [
                "<function=serve>\n<parameter=port>\n8080\n</parameter>\n",
                "<parameter=workers>\n4\n</parameter>\n</function>",
            ] {
                for d in s.feed(chunk) {
                    args.push_str(&d.arguments);
                }
            }
            assert_eq!(args, "{\"port\":\"8080\",\"workers\":4", "round {round}");
            s.reset();
        }
        let mut blind = ToolCallStream::new(qwen_wire());
        let args: String = blind
            .feed("<function=serve>\n<parameter=port>\n8080\n</parameter>\n")
            .into_iter()
            .map(|d| d.arguments)
            .collect();
        assert_eq!(args, "{\"port\":8080");
    }

    #[test]
    fn delimited_zero_argument_call_gets_an_object() {
        let mut s = ToolCallStream::new(qwen_wire());
        let _ = s.feed("<function=ping>\n");
        let rest = s.finish("{}");
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].arguments, "{}");
    }

    #[test]
    fn delimited_hands_over_a_value_only_the_final_parse_recovered() {
        let mut s = ToolCallStream::new(qwen_wire());
        let mut args = String::new();
        for chunk in [
            "<function=f>\n<parameter=a>\n1\n</parameter>\n",
            "<parameter=b>\n22",
        ] {
            for d in s.feed(chunk) {
                args.push_str(&d.arguments);
            }
        }
        assert_eq!(args, "{\"a\":1");
        for d in s.finish("{\"a\":1,\"b\":22}") {
            args.push_str(&d.arguments);
        }
        assert_eq!(
            args, "{\"a\":1,\"b\":22}",
            "the value only the final parse recovered is handed over at the close"
        );
        assert!(serde_json::from_str::<serde_json::Value>(&args).is_ok());
    }

    fn write_schemas() -> Option<std::sync::Arc<crate::codec::ToolSchemas>> {
        crate::codec::ToolSchemas::of_values(&[serde_json::json!({
            "type": "function",
            "function": {"name": "write", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "mode": {"type": "integer"},
                "note": {"type": ["string", "null"]}
            }}}
        })])
    }

    fn sent(deltas: Vec<ToolDelta>) -> String {
        deltas.into_iter().map(|d| d.arguments).collect()
    }

    #[test]
    fn delimited_streams_a_string_argument_as_it_is_written() {
        let mut s = ToolCallStream::new(qwen_wire()).with_schemas(write_schemas());
        let d = s.feed("<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\nimport os");
        assert!(d[0].opening && d[0].name == "write");
        let mut args = sent(d);
        assert_eq!(args, "{\"path\":\"a.py\",\"content\":\"import os", "the open string's text is out");
        // A tail that could be the start of the close is held until the next text settles it.
        let step = sent(s.feed("\nprint(\"hi\")\n</para"));
        assert_eq!(step, "\\nprint(\\\"hi\\\")");
        args.push_str(&step);
        let step = sent(s.feed("meter>\n<parameter=mode>\n420\n</parameter>\n</function>"));
        assert_eq!(step, "\",\"mode\":420", "the close ends the string; the next argument follows");
        args.push_str(&step);
        args.push_str(&sent(s.finish("{\"path\":\"a.py\",\"content\":\"import os\\nprint(\\\"hi\\\")\",\"mode\":420}")));
        assert_eq!(args, "{\"path\":\"a.py\",\"content\":\"import os\\nprint(\\\"hi\\\")\",\"mode\":420}");
    }

    #[test]
    fn delimited_releases_text_that_only_began_like_the_close() {
        let mut s = ToolCallStream::new(qwen_wire()).with_schemas(write_schemas());
        let mut args = sent(s.feed("<function=write>\n<parameter=content>\nx\n</param"));
        assert_eq!(args, "{\"content\":\"x");
        args.push_str(&sent(s.feed("s> is not the end\n</parameter>\n</function>")));
        assert_eq!(args, "{\"content\":\"x\\n</params> is not the end\"");
    }

    #[test]
    fn delimited_streams_only_an_argument_declared_a_string() {
        // Declared an integer, or not declared: its type is known only from the whole value.
        let mut s = ToolCallStream::new(qwen_wire()).with_schemas(write_schemas());
        assert_eq!(sent(s.feed("<function=write>\n<parameter=mode>\n42")), "");
        assert_eq!(sent(s.feed("0\n</parameter>\n<parameter=other>\ntext so far")), "{\"mode\":420");
        let mut blind = ToolCallStream::new(qwen_wire());
        assert_eq!(sent(blind.feed("<function=write>\n<parameter=content>\nimport os")), "");
        // A union that admits a string is a string on this wire, whatever it reads.
        let mut u = ToolCallStream::new(qwen_wire()).with_schemas(write_schemas());
        assert_eq!(sent(u.feed("<function=write>\n<parameter=note>\nnull and more")), "{\"note\":\"null and more");
    }

    #[test]
    fn delimited_ends_a_string_the_call_cut_off() {
        let mut s = ToolCallStream::new(qwen_wire()).with_schemas(write_schemas());
        let mut args = sent(s.feed("<function=write>\n<parameter=content>\nline one\n  "));
        assert_eq!(args, "{\"content\":\"line one", "trailing whitespace waits for what follows it");
        // The call closed without the parameter's own close: the parse keeps the text to the end.
        args.push_str(&sent(s.finish("{\"content\":\"line one\\n  \"}")));
        assert_eq!(args, "{\"content\":\"line one\\n  \"}");
        // A parse that trimmed the tail still ends the string where it stood.
        let mut t = ToolCallStream::new(qwen_wire()).with_schemas(write_schemas());
        let mut args = sent(t.feed("<function=write>\n<parameter=content>\nline one\n  "));
        args.push_str(&sent(t.finish("{\"content\":\"line one\"}")));
        assert_eq!(args, "{\"content\":\"line one\"}");
    }

    /// Feeds `body` in `step`-byte chunks (on char boundaries), finishes with the wire's own
    /// parse, and checks the fragments reassemble to that parse. Returns the longest arguments
    /// fragment one feed sent.
    fn drive_delimited(body: &str, step: usize) -> usize {
        let ToolFragmentMode::Delimited(d) = qwen_wire() else { unreachable!() };
        let schemas = write_schemas();
        let (_, parsed) = d.parse(body, schemas.as_deref()).expect("the wire parses it");
        let mut s = ToolCallStream::new(qwen_wire()).with_schemas(schemas);
        let (mut opened, mut args, mut longest) = (0, String::new(), 0);
        let mut i = 0;
        while i < body.len() {
            let mut j = (i + step).min(body.len());
            while !body.is_char_boundary(j) {
                j += 1;
            }
            let before = args.len();
            for d in s.feed(&body[i..j]) {
                opened += usize::from(d.opening);
                args.push_str(&d.arguments);
            }
            longest = longest.max(args.len() - before);
            i = j;
        }
        args.push_str(&sent(s.finish(&parsed)));
        assert_eq!(opened, 1, "one call announced: {body}");
        let got: serde_json::Value =
            serde_json::from_str(&args).unwrap_or_else(|e| panic!("step {step}: fragments are not JSON ({e}): {args}"));
        let want: serde_json::Value = serde_json::from_str(&parsed).unwrap();
        assert_eq!(got, want, "step {step}: {body}");
        longest
    }

    const DELIMITED_CALLS: &[&str] = &[
        "<function=write>\n<parameter=path>\nnotes/tea.md\n</parameter>\n<parameter=content>\n# Tea\n\nFirst \"brewed\" in China\\, <b>then</b> everywhere: 100%\n</parameter>\n</function>",
        "<function=write>\n<parameter=content>\n\n    indented\n\n</parameter>\n<parameter=mode>\n420\n</parameter>\n</function>",
        "<function=write>\n<parameter=content>\n<parameter=x>\n</param\n</parameter\n</parameter>\n</function>",
        "<function=write>\n<parameter=content>\ncaf\u{e9} \u{1f375}\t\u{1}\n</parameter>\n<parameter=note>\n8080\n</parameter>\n</function>",
        "<function=write>\n<parameter=content>\n\n</parameter>\n<parameter=path>\n \n</parameter>\n</function>",
        "<function=write>\n<parameter=path>\nwrong.md\n</parameter>\n<parameter=path>\ncorrect.md\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>",
        "<function=write>\n<parameter=mode>\n1\n</parameter>\n<parameter=content>\na\n</parameter>\n<parameter=mode>\n2\n</parameter>\n</function>",
        "<function=write>\n<parameter=content>\ncut off before its close  \n",
        "<function=write>\n<parameter=path>\na\n</parameter>\n<parameter=content>\nno newline before the close</parameter>\n</function>",
        "<function=write>\n</function>",
        "\n<function=write>\n<parameter=undeclared>\n{\"k\": [1, 2]}\n</parameter>\n</function>\n",
    ];

    #[test]
    fn delimited_reassembles_to_the_wire_parse_at_every_chunking() {
        for body in DELIMITED_CALLS {
            for step in [1, 2, 3, 5, 7, 13, 64, 10_000] {
                drive_delimited(body, step);
            }
        }
        // Fed a few bytes at a time, a long string goes out a few bytes at a time: no feed sends
        // more than the text it brought, the tail held before it and the next key's opener.
        let longest = drive_delimited(DELIMITED_CALLS[0], 5);
        assert!(longest <= 40, "one feed sent {longest} bytes of arguments");
    }

    #[test]
    fn json_name_is_decoded_by_the_json_parser() {
        let mut s = ToolCallStream::new(ToolFragmentMode::Json);
        let d = s.feed(r#"{"name":"get\u005fweather","arguments":{}}"#);
        assert_eq!(d[0].name, "get_weather");
    }

    #[test]
    fn json_name_comes_from_a_key_not_a_value() {
        let mut s = ToolCallStream::new(ToolFragmentMode::Json);
        let d = s.feed(r#"{"note":"name","alias":"wrong","name":"right","arguments":{}}"#);
        assert_eq!(d[0].name, "right");
    }

    #[test]
    fn json_never_opens_a_call_on_a_name_inside_xml_text() {
        // An XML call writing a package.json: its content's "name" is not the call's.
        let mut s = ToolCallStream::new(ToolFragmentMode::Json);
        for chunk in [
            "<function=write>\n<parameter=path>\npackage.json\n</parameter>\n",
            "<parameter=content>\n{\"name\": \"demo\", ",
            "\"arguments\": {}}\n</parameter>\n</function>",
        ] {
            assert!(s.feed(chunk).is_empty(), "opened on {chunk:?}");
        }
        assert!(!s.opened(), "the route sends the call whole, under its parsed name");
        assert!(s.finish("{\"path\":\"package.json\",\"content\":\"...\"}").is_empty());
    }

    #[test]
    fn json_opens_after_leading_whitespace_and_a_fence() {
        let (names, args) = drive(
            ToolFragmentMode::Json,
            &["\n", "`", "``js", "on\n", "{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n```"],
            "{\"x\":1}",
        );
        assert_eq!(names, vec!["f"]);
        assert_eq!(args, "{\"x\": 1}");
    }

    #[test]
    fn json_call_start_waits_until_it_can_tell() {
        for undecided in ["", "  \n", "`", "``", "```", "```json", "```json\n", "```\n  "] {
            assert_eq!(json_call_start(undecided), None, "{undecided:?}");
        }
        for json in ["{", " \n{\"name\"", "```\n{", "```json\n  {"] {
            assert_eq!(json_call_start(json), Some(true), "{json:?}");
        }
        for not in ["<function=f>", "call:f{", "[{\"name\"", "`x", "```js on\n{", "I'll call {"] {
            assert_eq!(json_call_start(not), Some(false), "{not:?}");
        }
    }

    #[test]
    fn none_mode_never_fragments() {
        let mut s = ToolCallStream::new(ToolFragmentMode::None);
        assert!(s.feed("call:f{x:1}").is_empty());
        assert!(s.finish("{\"x\":1}").is_empty());
        assert!(
            !s.opened(),
            "an unfragmented call is emitted whole by the route"
        );
    }

    /// Feeds `body` in `step`-byte chunks (on char boundaries), finishes with the codec's own
    /// parse, and checks the fragments reassemble to that parse.
    fn drive_gemma(body: &str, step: usize) -> (Vec<String>, serde_json::Value, usize) {
        let (_, parsed) = crate::codec::parse_gemma_tool_call(body).expect("the codec parses it");
        let mut s = ToolCallStream::new(ToolFragmentMode::Gemma);
        let (mut names, mut args, mut before_finish) = (Vec::new(), String::new(), 0);
        let take = |deltas: Vec<ToolDelta>, names: &mut Vec<String>, args: &mut String| {
            for d in deltas {
                if d.opening {
                    names.push(d.name);
                } else {
                    assert!(!names.is_empty(), "an arguments fragment preceded the name");
                }
                args.push_str(&d.arguments);
            }
        };
        let mut i = 0;
        while i < body.len() {
            let mut j = (i + step).min(body.len());
            while !body.is_char_boundary(j) {
                j += 1;
            }
            take(s.feed(&body[i..j]), &mut names, &mut args);
            i = j;
        }
        before_finish += args.len();
        take(s.finish(&parsed), &mut names, &mut args);
        let got: serde_json::Value = serde_json::from_str(&args)
            .unwrap_or_else(|e| panic!("fragments are not JSON ({e}): {args}"));
        let want: serde_json::Value = serde_json::from_str(&parsed).unwrap();
        assert_eq!(got, want, "step {step}: {body}");
        (names, got, before_finish)
    }

    const GEMMA_CALLS: &[&str] = &[
        "call:write_file{path:<|\"|>notes/tea.md<|\"|>,content:<|\"|># Tea\n\nFirst \"brewed\" in China\\, <b>then</b> everywhere: 100% <|\"|>}",
        "call:bash{command:ls -R}",
        "call:grep{pattern:hello, world, path:notes.txt}",
        "call:f{a:true, b:false, c:5, d:1.5, e:null, s:plain text}",
        "call:f{a:<|\"|>x, y} z<|\"|>}",
        "call:f{o:{k:v, n:<|\"|>q}<|\"|>}, l:[1, 2, 3], t:<|\"|>tail<|\"|>}",
        "call:f{s:<|\"|>a <| b <|\" c <|\"| d<|\"|>}",
        "call:f{s:<|\"|>caf\u{e9} \u{1f375}<|\"|>, n:2}",
        "call:ping{}",
        "<|tool_call>call:f{x:1}<tool_call|>",
        "\ncall:f{x:<|\"|>1<|\"|>}",
        "call:write_file{path:<|\"|>wrong.md<|\"|>,path:<|\"|>correct.md<|\"|>,content:<|\"|>hello<|\"|>}",
        "call:f{n:1, m:<|\"|>a<|\"|>, n:2}",
        "call:f{n:1, n:1, m:x}",
        "call:f{s:<|\"|>a \n b<|\"|>, t:<|\"|> \n<|\"|>}",
    ];

    #[test]
    fn gemma_reassembles_to_the_codec_parse_at_every_chunking() {
        for body in GEMMA_CALLS {
            for step in [1, 2, 3, 5, 7, 64, 10_000] {
                let (names, _, _) = drive_gemma(body, step);
                assert_eq!(names.len(), 1, "one call announced: {body}");
            }
        }
    }

    #[test]
    fn gemma_streams_a_string_argument_while_it_is_written() {
        let mut s = ToolCallStream::new(ToolFragmentMode::Gemma);
        let d = s.feed("call:write_file{path:<|\"|>a.md<|\"|>,content:<|\"|>Hello");
        assert!(d[0].opening && d[0].name == "write_file");
        let sent: String = d.iter().map(|d| d.arguments.as_str()).collect();
        assert_eq!(sent, "{\"path\":\"a.md\",\"content\":\"Hello");
        let more: String = s.feed(" wor").into_iter().map(|d| d.arguments).collect();
        assert_eq!(more, " wor", "each new piece of the string goes out as it arrives");
        let more: String = s.feed("ld\n<|").into_iter().map(|d| d.arguments).collect();
        assert_eq!(more, "ld\\n", "a tail that may open the closing quote waits");
        let more: String = s.feed("\"|>}").into_iter().map(|d| d.arguments).collect();
        assert_eq!(more, "\"");
        let rest: String = s.finish("{\"path\":\"a.md\",\"content\":\"Hello world\\n\"}").into_iter().map(|d| d.arguments).collect();
        assert_eq!(rest, "}");
    }

    #[test]
    fn gemma_sends_a_bare_value_once_it_is_closed() {
        let mut s = ToolCallStream::new(ToolFragmentMode::Gemma);
        let d: String = s.feed("call:f{n:12").into_iter().map(|d| d.arguments).collect();
        assert_eq!(d, "", "12 may still grow");
        let d: String = s.feed("3, m").into_iter().map(|d| d.arguments).collect();
        assert_eq!(d, "", "the comma alone does not close it: `123, m` could be one value");
        let d: String = s.feed(":x").into_iter().map(|d| d.arguments).collect();
        assert_eq!(d, "{\"n\":123");
    }

    #[test]
    fn gemma_hands_over_a_string_the_body_cut_off() {
        // The lane stopped mid-string (max_tokens): the parse keeps what was written.
        let body = "call:write_file{path:<|\"|>a.md<|\"|>,content:<|\"|>half a line <|";
        let (_, got, _) = drive_gemma(body, 4);
        assert_eq!(got["content"], "half a line <|");
    }

    #[test]
    fn gemma_keeps_the_last_value_of_a_repeated_key() {
        let body = "call:write_file{path:<|\"|>wrong.md<|\"|>,path:<|\"|>correct.md<|\"|>,content:<|\"|>hello<|\"|>}";
        for step in [1, 2, 3, 5, 7, 64, 10_000] {
            let (_, got, _) = drive_gemma(body, step);
            assert_eq!(got["path"], "correct.md", "step {step}");
            assert_eq!(got["content"], "hello", "step {step}");
        }
    }

    #[test]
    fn gemma_holds_back_whitespace_the_parse_may_trim() {
        // Cut off after the whitespace: the parse trims it, and so must the stream.
        for body in [
            "call:write_file{content:<|\"|>hello\n ",
            "call:write_file{path:<|\"|>a.md<|\"|>,content:<|\"|>hello \t\n",
        ] {
            for step in [1, 2, 3, 5, 7, 64, 10_000] {
                let (_, got, _) = drive_gemma(body, step);
                assert_eq!(got["content"], "hello", "step {step}: {body:?}");
            }
        }
        let mut s = ToolCallStream::new(ToolFragmentMode::Gemma);
        let d: String = s.feed("call:f{s:<|\"|>a \n").into_iter().map(|d| d.arguments).collect();
        assert_eq!(d, "{\"s\":\"a", "the trailing whitespace waits");
        let d: String = s.feed("b").into_iter().map(|d| d.arguments).collect();
        assert_eq!(d, " \\nb", "and goes out once text follows it");
    }

    #[test]
    fn delimited_keeps_the_last_value_of_a_repeated_parameter() {
        let d = match qwen_wire() {
            ToolFragmentMode::Delimited(d) => d,
            _ => unreachable!(),
        };
        let body = "<function=w>\n<parameter=path>\nwrong.md\n</parameter>\n<parameter=path>\ncorrect.md\n</parameter>\n<parameter=n>\n1\n</parameter>\n</function>";
        let (_, parsed) = d.parse(body, None).expect("parses");
        let (_, args) = drive(qwen_wire(), &[body], &parsed);
        let got: serde_json::Value = serde_json::from_str(&args).expect("JSON");
        assert_eq!(got, serde_json::from_str::<serde_json::Value>(&parsed).unwrap());
        assert_eq!(got["path"], "correct.md");
    }

    #[test]
    fn gemma_streams_most_of_a_long_file_before_the_close() {
        let content = "line of the note\n".repeat(200);
        let body = format!("call:write_file{{path:<|\"|>n.md<|\"|>,content:<|\"|>{content}<|\"|>}}");
        let (_, got, before_finish) = drive_gemma(&body, 6);
        assert_eq!(got["content"], content.as_str());
        assert!(before_finish > content.len(), "streamed {before_finish} bytes before the close");
    }

    #[test]
    fn gemma_leaves_non_calls_to_the_route() {
        for text in ["I'll write the file now.", "{\"name\":\"f\"}", "call f{x:1}", "call:{x:1}"] {
            let mut s = ToolCallStream::new(ToolFragmentMode::Gemma);
            assert!(s.feed(text).is_empty(), "{text:?}");
            assert!(!s.opened(), "{text:?} is sent whole by the route");
            assert!(s.finish("{}").is_empty());
        }
        let mut s = ToolCallStream::new(ToolFragmentMode::Gemma);
        for partial in ["\n", "<|tool", "_call>", "cal", "l:writ"] {
            assert!(s.feed(partial).is_empty(), "too early to tell at {partial:?}");
        }
        assert!(s.feed("e{").first().is_some_and(|d| d.opening && d.name == "write"));
    }

    #[test]
    fn a_reset_stream_announces_the_next_call() {
        let mut s = ToolCallStream::new(ToolFragmentMode::Json);
        let _ = s.feed("{\"name\":\"a\",\"arguments\":{\"x\":1}}");
        let _ = s.finish("{\"x\":1}");
        s.reset();
        assert!(!s.opened());
        let d = s.feed("{\"name\":\"b\",\"arguments\":{\"y\":2}}");
        assert!(d[0].opening && d[0].name == "b");
    }
}
