/* The chat page: one dialogue at a time, answered as a stream of events. */

"use strict";

const CUSTOMERS = [
  ["cust_anya", "Аня"],
  ["cust_boris", "Борис"],
  ["cust_vera", "Вера"],
  ["cust_gleb", "Глеб"],
];

const STEPS = {
  intake: "Приём сообщения",
  router: "Классификация запроса",
  retrieval: "Поиск в базе знаний",
  route: "Выбор маршрута",
  slots: "Сбор данных",
  get_order: "Чтение заказа",
  eligibility: "Проверка условий возврата",
  prepare_action: "Подготовка действия",
  confirmation: "Чтение подтверждения",
  approval: "Заявка оператору",
  action: "Выполнение действия",
  relevance: "Оценка релевантности",
  answer: "Составление ответа",
  qa: "Проверка ответа",
  clarify: "Уточнение запроса",
  escalation: "Передача оператору",
  finish: "Завершение хода",
};

const OUTCOMES = {
  answered: "ответ дан",
  action_created: "действие выполнено",
  declined: "действие отменено",
  clarified: "задан уточняющий вопрос",
  fallback: "не удалось обработать",
  escalated: "передано оператору",
  awaiting_input: "ждём ответа",
  blocked: "сообщение заблокировано",
};

/* What the buttons of a question send, in words the rules read without a model. */
const ANSWERS = {
  confirm: "Да, подтверждаю",
  decline: "Нет, отмените действие",
  retry: "Повторить попытку",
  escalate: "Позовите оператора",
  stop: "Нет, закройте запрос",
};

const POLL_WHILE_OPERATOR_DECIDES_MS = 4000;

const elements = {
  customer: document.getElementById("customer"),
  newDialogue: document.getElementById("new-dialogue"),
  banner: document.getElementById("banner"),
  messages: document.getElementById("messages"),
  question: document.getElementById("question"),
  form: document.getElementById("compose"),
  text: document.getElementById("text"),
  send: document.getElementById("send"),
  notice: document.getElementById("notice"),
  steps: document.getElementById("steps"),
  summary: document.getElementById("summary"),
};

let conversationId = null;
let customer = null;
/* The question that still stands, if any: what the bot is waiting to hear. */
let waiting = null;
let pollTimer = null;

const storageKey = (name) => `support.${name}.${customer}`;

function currentCustomer() {
  return localStorage.getItem("support.customer") || CUSTOMERS[0][0];
}

// --- The wire ---

function parseBlock(block) {
  let name = "message";
  const data = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event: ")) name = line.slice(7);
    else if (line.startsWith("data: ")) data.push(line.slice(6));
  }
  /* Comment lines, such as the keep-alive one, carry no data and are not events. */
  return data.length ? { event: name, data: JSON.parse(data.join("\n")) } : null;
}

async function readEvents(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    for (let end = buffer.indexOf("\n\n"); end !== -1; end = buffer.indexOf("\n\n")) {
      const event = parseBlock(buffer.slice(0, end));
      buffer = buffer.slice(end + 2);
      if (event) onEvent(event);
    }
  }
}

async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const message = body && body.error ? body.error.message : `Ошибка ${response.status}`;
    throw new Error(message);
  }
  return response;
}

// --- One turn ---

async function send(text) {
  if (!conversationId || !text.trim()) return;
  text = text.trim();
  setBusy(true);
  setNotice("");
  hideQuestion();
  addBubble("user", text);
  const live = addBubble("bot", "", "streaming");
  clearTrace();
  try {
    const response = await request(`/api/conversations/${conversationId}/messages`, {
      method: "POST",
      body: JSON.stringify({ text }),
    });
    await readEvents(response, (event) => handle(event, live));
  } catch (error) {
    live.remove();
    setNotice(error.message);
  } finally {
    if (!live.dataset.final) live.remove();
    setBusy(false);
    await refresh();
  }
}

function handle(event, live) {
  const { event: name, data } = event;
  switch (name) {
    case "step":
      return showStep(data);
    case "tool":
      return showTool(data);
    case "delta":
      live.textContent += data.text;
      return;
    case "citation":
      return addSource(live, data);
    case "message":
      return showMessage(live, data);
    case "question":
      return showQuestion(data);
    case "escalation":
      return showBanner(`Обращение передано оператору. Номер обращения: ${data.ticket_id}.`);
    case "error":
      return setNotice(data.message);
    case "done":
      return showSummary(data);
  }
}

function showMessage(live, data) {
  live.textContent = data.text;
  live.className = `bubble bot ${data.kind || "answer"}`;
  live.dataset.final = "1";
  if (data.ticket_id) {
    showBanner(`Обращение передано оператору. Номер обращения: ${data.ticket_id}.`);
  }
}

// --- What the page shows ---

function addBubble(role, text, extra = "") {
  const bubble = document.createElement("div");
  bubble.className = `bubble ${role} ${extra}`.trim();
  bubble.textContent = text;
  elements.messages.append(bubble);
  scrollDown();
  return bubble;
}

function addSource(bubble, citation) {
  let sources = bubble.querySelector(".sources");
  if (!sources) {
    sources = document.createElement("div");
    sources.className = "sources";
    bubble.append(sources);
  }
  const chip = document.createElement("span");
  const heading = citation.heading_path.length
    ? citation.heading_path[citation.heading_path.length - 1]
    : citation.doc_id;
  chip.className = "source";
  chip.textContent = `[${citation.index}] ${heading} · ${citation.doc_id} v${citation.version}`;
  sources.append(chip);
}

function showBanner(text) {
  elements.banner.textContent = text;
  elements.banner.classList.remove("hidden");
}

function hideBanner() {
  elements.banner.classList.add("hidden");
}

function setNotice(text) {
  elements.notice.textContent = text;
}

function scrollDown() {
  elements.messages.scrollTop = elements.messages.scrollHeight;
}

function setBusy(busy) {
  elements.send.disabled = busy;
  elements.text.disabled = busy;
  if (!busy) elements.text.focus();
}

function clearTrace() {
  elements.steps.replaceChildren();
  elements.summary.replaceChildren();
}

function showStep(data) {
  const name = STEPS[data.name] || data.name;
  if (data.phase === "start") {
    const row = document.createElement("li");
    row.id = `step-${data.name}`;
    row.className = "pending";
    row.textContent = name;
    elements.steps.append(row);
    return;
  }
  const row = document.getElementById(`step-${data.name}`);
  if (!row) return;
  row.className = "";
  row.replaceChildren(span(name), span(`${data.latency_ms} мс`));
}

function showTool(data) {
  const row = document.createElement("li");
  row.className = `tool${data.status === "error" ? " failed" : ""}`;
  const state = data.status === "error" ? `ошибка: ${data.error_code}` : "готово";
  row.append(span(`Инструмент: ${data.name}`), span(`${state} · ${data.latency_ms} мс`));
  elements.steps.append(row);
}

/* The two ends of a row are elements, so that the style can keep them apart. */
function span(text) {
  const element = document.createElement("span");
  element.textContent = String(text);
  return element;
}

/* What the turn cost, in roubles. A server started before it said roubles answers in dollars
   alone, and is read as such. */
function cost(data) {
  if (data.cost_rub !== undefined) return rubles(data.cost_rub);
  return data.cost_usd ? `$${Number(data.cost_usd).toFixed(5)}` : "$0";
}

function showSummary(data) {
  const rows = [
    ["Исход", OUTCOMES[data.outcome] || data.outcome],
    ["Задержка", `${data.latency_ms} мс`],
    ["Первый ответ", data.ttfb_ms === null ? "—" : `${data.ttfb_ms} мс`],
    ["Вызовов модели", data.llm_calls],
    ["Стоимость хода", cost(data)],
  ];
  elements.summary.replaceChildren(
    ...rows.flatMap(([term, value]) => {
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = term;
      dd.textContent = String(value);
      return [dt, dd];
    })
  );
}

// --- The question that stands ---

function showQuestion(data) {
  addBubble("bot", data.text, "question");
  waiting = data;
  renderQuestion();
}

function renderQuestion() {
  hideQuestion();
  if (!waiting) return;
  for (const option of waiting.options || []) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = option.label;
    button.className = option.value === "confirm" ? "primary" : "";
    button.addEventListener("click", () => send(ANSWERS[option.value] || option.label));
    elements.question.append(button);
  }
  elements.question.classList.toggle("hidden", elements.question.childElementCount === 0);
}

function hideQuestion() {
  elements.question.replaceChildren();
  elements.question.classList.add("hidden");
}

// --- The dialogue as a whole ---

function render(state) {
  elements.messages.replaceChildren();
  for (const message of state.messages) {
    const role = message.role === "user" ? "user" : "bot";
    const bubble = addBubble(role, message.content, role === "bot" ? message.kind || "" : "");
    if (message.kind === "escalation" && message.ticket_id) bubble.classList.add("escalation");
    for (const citation of message.citations || []) addSource(bubble, citation);
  }
  waiting = state.scenario ? state.scenario.question : null;
  renderQuestion();
  if (state.status === "escalated" && state.ticket_id) {
    showBanner(`Диалог ведёт оператор. Номер обращения: ${state.ticket_id}.`);
  } else {
    hideBanner();
  }
}

async function refresh() {
  const state = await (await request(`/api/conversations/${conversationId}`)).json();
  render(state);
  schedulePoll();
}

/* While an operator is deciding, the answer arrives with no stream of its own. */
function schedulePoll() {
  clearTimeout(pollTimer);
  if (!waiting || waiting.kind !== "human_approval") return;
  const before = waiting.text;
  pollTimer = setTimeout(async () => {
    try {
      const state = await (await request(`/api/conversations/${conversationId}`)).json();
      const question = state.scenario ? state.scenario.question : null;
      if (!question || question.text !== before) render(state);
      schedulePoll();
    } catch {
      schedulePoll();
    }
  }, POLL_WHILE_OPERATOR_DECIDES_MS);
}

async function openDialogue(create) {
  const key = storageKey("dialogue");
  let id = create ? null : localStorage.getItem(key);
  if (!id) {
    const made = await (await request("/api/conversations", {
      method: "POST",
      body: JSON.stringify({ user_id: customer }),
    })).json();
    id = made.id;
    localStorage.setItem(key, id);
  }
  conversationId = id;
  waiting = null;
  try {
    await refresh();
  } catch (error) {
    /* A dialogue that is gone, or a service that is away: say so and keep the page usable. */
    if (error.message.includes("не найден")) {
      localStorage.removeItem(key);
      return openDialogue(true);
    }
    setNotice(error.message);
    render({ messages: [], scenario: null, status: "active" });
  }
}

// --- Start ---

for (const [id, name] of CUSTOMERS) {
  const option = document.createElement("option");
  option.value = id;
  option.textContent = `${name} (${id})`;
  elements.customer.append(option);
}
elements.customer.value = currentCustomer();
customer = elements.customer.value;

elements.customer.addEventListener("change", async () => {
  customer = elements.customer.value;
  localStorage.setItem("support.customer", customer);
  hideBanner();
  await openDialogue(false);
});

elements.newDialogue.addEventListener("click", async () => {
  hideBanner();
  await openDialogue(true);
});

elements.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = elements.text.value;
  elements.text.value = "";
  send(text);
});

openDialogue(false);
