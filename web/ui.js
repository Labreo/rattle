const $ = (id) => document.getElementById(id);
const newId = () => "conv-" + Math.random().toString(36).slice(2, 10);
let conversationId = newId();
$("conv").textContent = conversationId;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

$("new").onclick = () => {
  conversationId = newId();
  $("conv").textContent = conversationId;
  $("turns").replaceChildren();
};

$("ask").onsubmit = async (ev) => {
  ev.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  const mode = document.querySelector("input[name=mode]:checked").value;
  const button = $("ask").querySelector("button");
  if (button.disabled) return; // one question at a time per conversation
  button.disabled = true;
  const turn = el("div", "turn");
  turn.append(el("div", "q", question), el("div", "meta", "Measuring…"));
  $("turns").prepend(turn);
  $("question").value = "";

  let r;
  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, conversation_id: conversationId, mode }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || res.status + " " + res.statusText);
    }
    r = await res.json();
  } catch (err) {
    turn.lastChild.textContent = "Request failed: " + err.message;
    return;
  } finally {
    button.disabled = false;
  }
  turn.lastChild.remove();
  turn.append(el("div", "answer", r.answer));
  if (r.parse_error) turn.append(el("div", "warn", "Not checked: the model's reply was not in the expected format (" + r.parse_error + ")."));

  const chips = el("div");
  const shown = new Set(r.shown_claims.map((c) => c.text + "\u0000" + c.reading_id));
  for (const v of r.verdicts) {
    const isShown = shown.has(v.claim.text + "\u0000" + v.claim.reading_id);
    const cls = !isShown ? "removed" : v.reason === "possibly_aliased" ? "aliased" : v.kept ? "kept" : "removed";
    const chip = el(r.trace_url && v.claim.reading_id ? "a" : "span", "chip " + cls);
    chip.textContent = v.claim.text + (v.reason === "ok" ? "" : "  [" + v.reason.replace("_", " ") + "]");
    if (chip.tagName === "A") { chip.href = r.trace_url; chip.target = "_blank"; chip.title = "reading " + v.claim.reading_id; }
    // v1 shows every claim; mark the ones v2 would have removed, but keep them visible.
    if (r.mode === "v1" && !v.kept) chip.className = "chip removed";
    chips.append(chip);
  }
  turn.append(chips);
  const meta = `${r.mode} · ${Math.round(r.latency_ms)} ms · ${r.tokens_in}+${r.tokens_out} tokens · ${r.tool_errors} tool errors`;
  const m = el("div", "meta", meta + " · ");
  if (r.trace_url) { const a = el("a", "", "trace"); a.href = r.trace_url; a.target = "_blank"; m.append(a); }
  turn.append(m);
};

setInterval(async () => {
  try {
    const s = await (await fetch("/status")).json();
    $("phone").textContent = s.connected ? `phone: ${s.sample_rate_hz ?? "?"} Hz${s.phone_moved ? ", moved" : ""}` : "phone: offline";
  } catch (_) { $("phone").textContent = "server offline"; }
}, 1000);
