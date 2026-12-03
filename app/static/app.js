// Chat page: talks to /api/session and /api/chat. All text goes in with textContent (no innerHTML).
const els = {
  messages: document.getElementById("messages"),
  composer: document.getElementById("composer"),
  input: document.getElementById("chat-input"),
  quickReplies: document.getElementById("quick-replies"),
  statusTitle: document.getElementById("status-title"),
  statusText: document.getElementById("status-text"),
  model: document.getElementById("model-name"),
  faqId: document.getElementById("faq-id"),
  session: document.getElementById("session-info"),
  details: document.getElementById("details-toggle"),
  newChat: document.getElementById("new-chat"),
};
const actionButtons = () => document.querySelectorAll(".scenario, .scenario-chip, .quick, .send");

let sessionId = null;
let busy = false;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// The LLM sometimes answers with **bold**: render it as <strong>, everything else as plain text.
function richText(node, text) {
  text.split(/\*\*(.+?)\*\*/g).forEach((part, i) => {
    node.appendChild(i % 2 ? el("strong", null, part) : document.createTextNode(part));
  });
  return node;
}

function addUser(text) {
  els.messages.appendChild(el("div", "msg msg-user", text));
}

function addAgent(text, meta, isError = false) {
  const turn = el("div", "agent-turn");
  turn.appendChild(richText(el("div", "msg msg-agent" + (isError ? " msg-error" : "")), text));
  if (meta) {
    const row = el("div", "meta");
    row.appendChild(el("span", "m-path", meta.path_label));
    row.appendChild(el("span", "m-by", meta.decided_by));
    meta.tool_calls.forEach((tool) => row.appendChild(el("span", "m-tool", tool)));
    row.appendChild(el("span", "m-perf", `${meta.latency_s.toFixed(1)} s · ${meta.tokens} tok`));
    turn.appendChild(row);
  }
  els.messages.appendChild(turn);
}

function setBusy(value) {
  busy = value;
  actionButtons().forEach((b) => { b.disabled = value; });
  const typing = document.getElementById("typing");
  if (value && !typing) {
    const dots = el("div", "typing");
    dots.id = "typing";
    dots.setAttribute("aria-label", "O agente está digitando");
    dots.append(el("span"), el("span"), el("span"));
    els.messages.appendChild(dots);
  } else if (!value && typing) {
    typing.remove();
  }
}

async function postJSON(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Erro ${response.status}`);
  return data;
}

async function startSession() {
  els.messages.replaceChildren();
  els.quickReplies.hidden = true;
  setBusy(true);
  document.querySelectorAll(".selected").forEach((b) => b.classList.remove("selected"));
  try {
    const data = await postJSON("/api/session");
    sessionId = data.session_id;
    els.model.textContent = data.model;
    els.faqId.textContent = data.faq_id;
    els.session.textContent = `${data.store_id} · ${data.customer_id}`;
    els.statusTitle.classList.remove("error");
    els.statusText.textContent = "Agente pronto para conversar";
    setBusy(false);
    addAgent(data.greeting);
  } catch (err) {
    setBusy(false);
    els.statusTitle.classList.add("error");
    els.statusText.textContent = "Não foi possível iniciar o agente";
    addAgent(`Não consegui iniciar a conversa: ${err.message}`, null, true);
  }
}

async function send(text, button) {
  const message = text.trim();
  if (!message || busy || !sessionId) return;
  document.querySelectorAll(".selected").forEach((b) => b.classList.remove("selected"));
  if (button && !button.classList.contains("quick")) button.classList.add("selected");
  els.quickReplies.hidden = true;
  addUser(message);
  els.input.value = "";
  setBusy(true);
  try {
    const data = await postJSON("/api/chat", { session_id: sessionId, message });
    setBusy(false);
    addAgent(data.answer, data);
    els.quickReplies.hidden = !data.pending_confirmation;
  } catch (err) {
    setBusy(false);
    addAgent(err.message, null, true);
  }
  els.input.focus();
}

els.composer.addEventListener("submit", (e) => {
  e.preventDefault();
  send(els.input.value);
});
document.querySelectorAll(".scenario, .scenario-chip, .quick").forEach((button) => {
  button.addEventListener("click", () => send(button.dataset.message, button));
});
els.details.addEventListener("click", () => {
  const show = els.details.getAttribute("aria-pressed") !== "true";
  els.details.setAttribute("aria-pressed", String(show));
  document.body.classList.toggle("hide-details", !show);
});
els.newChat.addEventListener("click", startSession);

startSession();
