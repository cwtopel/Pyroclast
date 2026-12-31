// The Basalt server on the LAN (10.0.0.106:8090, Pyroclast 0.3.19 "unbound"): its /metrics, trimmed to what the page's two
// BASALT big-number boxes need. The server sends no cross-origin headers, so the page cannot ask it directly; this route
// takes the answer instead. The address can be changed with PYROCLAST_BASALT (host:port, or a whole http:// URL).
use crate::json::{q, J};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

const DEF: &str = "10.0.0.106:8090";

/// One GET of /metrics on the Basalt server, trimmed: who it is, what it is doing right now (the live speeds of the moment),
/// and its newest request (the last prompt and answer, for the numbers to fall back to when it is idle).
pub fn metrics() -> Result<String, String> {
    let here = std::env::var("PYROCLAST_BASALT").unwrap_or_else(|_| DEF.to_string());
    let (host, port) = here.rsplit_once(':').ok_or_else(|| format!("'{here}' is not a host:port"))?;
    let host = host.trim_start_matches("http://").trim_start_matches("https://");
    let port: u16 = port.parse().map_err(|_| format!("'{port}' is not a port"))?;
    let addr = (host, port).to_socket_addrs().map_err(|e| format!("Basalt at {host}: {e}"))?
        .next().ok_or_else(|| format!("Basalt at {host}: no address"))?;
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).map_err(|e| format!("Basalt at {host}:{port}: {e}"))?;
    s.set_read_timeout(Some(Duration::from_secs(3))).map_err(|e| e.to_string())?;
    s.set_write_timeout(Some(Duration::from_secs(3))).map_err(|e| e.to_string())?;
    s.write_all(format!("GET /metrics HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n").as_bytes()).map_err(|e| e.to_string())?;
    let mut b = vec![];
    s.take(1 << 20).read_to_end(&mut b).map_err(|e| e.to_string())?;
    let body = String::from_utf8_lossy(&b).split_once("\r\n\r\n").map_or("", |x| x.1).to_string();
    let m = J::parse(&body).map_err(|e| format!("Basalt said something else than metrics: {e}"))?;
    let eng = m.get("engine").ok_or("Basalt has no engine section")?;
    let live = m.get("live");
    let last = m.get("requests").and_then(|r| r.arr().first());
    let gpu = m.get("hardware_static").and_then(|h| h.get("gpus")).and_then(|g| g.arr().first()).and_then(|g| g.get("name")).and_then(J::str).unwrap_or("");
    // a number that is there: as it is; one that is not: null, so that the page can tell the two apart
    let f = |j: Option<&J>, k: &str| j.and_then(|x| x.get(k)).and_then(J::num).map_or("null".to_string(), |v| format!("{v:.1}"));
    let i = |j: Option<&J>, k: &str| j.and_then(|x| x.get(k)).and_then(J::num).map_or("0".to_string(), |v| format!("{}", v as u64));
    Ok(format!("{{\"ok\":true,\"engine\":{},\"gpu\":{},\"requests\":{},\"state\":{},\"live\":{{\"tok_s\":{},\"prefill\":{},\"generated\":{},\"prompt\":{},\"queued\":{}}},\"last\":{{\"prompt\":{},\"reused\":{},\"ms\":{},\"decode\":{},\"out\":{},\"time\":{}}}}}",
        q(eng.get("engine").and_then(J::str).unwrap_or("")),
        q(gpu),
        i(m.get("totals"), "requests"),
        q(live.and_then(|l| l.get("state")).and_then(J::str).unwrap_or("")),
        f(live, "tok_s"), f(live, "prefill_tok_s_mean"), i(live, "generated"), i(live, "prompt_tokens"), i(live, "queued"),
        i(last, "prompt_tokens"), i(last, "reused"), f(last, "prompt_ms"), f(last, "decode_tok_s"), i(last, "output_tokens"), f(last, "time")))
}