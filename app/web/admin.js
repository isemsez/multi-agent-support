/* The operator's console: approvals waiting for a decision, and the tickets of escalations. */

"use strict";

const REASONS = {
  USER_REQUESTED: "клиент попросил человека",
  UNCLEAR_REQUEST: "запрос не распознан дважды",
  NO_RELEVANT_POLICY: "в базе знаний нет ответа",
  UNGROUNDED_ANSWER: "ответ не подтверждён базой",
  GUARDRAIL: "сработала защита",
  TOOL_FAILURE: "сервис недоступен",
  OUTCOME_UNKNOWN: "результат действия неизвестен",
};

const POLL_EVERY_MS = 5000;
const TOKEN_STORAGE = "support.admin.token";

const elements = {
  token: document.getElementById("token"),
  signIn: document.getElementById("sign-in"),
  flash: document.getElementById("flash"),
  approvals: document.getElementById("approvals"),
  tickets: document.getElementById("tickets"),
  observability: document.getElementById("observability"),
};

let token = localStorage.getItem(TOKEN_STORAGE) || "";
let timer = null;
/* What was drawn last time. The page is touched only when the answer has changed. */
let drawnApprovals = "";
let drawnTickets = "";
let drawnObservability = "";

elements.token.value = token;

function headers() {
  return { "X-Admin-Token": token, "Content-Type": "application/json" };
}

async function call(path, options = {}) {
  const response = await fetch(path, { ...options, headers: headers() });
  if (response.status === 404) {
    throw new Error("Пульт отключён или токен не задан в настройках сервиса.");
  }
  if (response.status === 401) {
    throw new Error("Неверный токен.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body && body.error ? body.error.message : `Ошибка ${response.status}`);
  }
  return response.status === 200 ? response.json() : null;
}

function flash(text, failed = false) {
  elements.flash.textContent = text;
  elements.flash.classList.toggle("error", failed);
}

function shown(value) {
  return value === null || value === undefined ? "—" : String(value);
}

function cell(row, value) {
  const td = document.createElement("td");
  td.textContent = shown(value);
  row.append(td);
  return td;
}

function table(headers, rows) {
  if (rows.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "Пока ничего.";
    return empty;
  }
  const element = document.createElement("table");
  const head = document.createElement("tr");
  for (const name of headers) {
    const th = document.createElement("th");
    th.textContent = name;
    head.append(th);
  }
  element.append(head, ...rows);
  return element;
}

function button(label, onClick, extra = "") {
  const element = document.createElement("button");
  element.type = "button";
  element.className = `small ${extra}`.trim();
  element.textContent = label;
  element.addEventListener("click", onClick);
  return element;
}

function when(moment) {
  return moment ? new Date(moment).toLocaleString("ru-RU") : "—";
}

function money(amount) {
  return `${Number(amount).toLocaleString("ru-RU")} ₽`;
}

function describe(action) {
  if (!action) return "—";
  if (action.action === "create_refund") {
    const reason = action.reason ? `. Причина: ${action.reason}` : "";
    return `Возврат ${money(action.amount)} за заказ ${action.order_id}${reason}`;
  }
  return `Отмена заказа ${action.order_id}`;
}

// --- Approvals ---

async function decide(approvalId, decision, note) {
  try {
    const result = await call(`/admin/approvals/${approvalId}/decide`, {
      method: "POST",
      body: JSON.stringify({ decision, note: note || null }),
    });
    flash(`Решение принято. Исход: ${result.outcome}.`);
    await refresh();
  } catch (error) {
    flash(error.message, true);
  }
}

function approvalRow(row) {
  const tr = document.createElement("tr");
  cell(tr, row.id.slice(0, 8));
  cell(tr, row.conversation_id.slice(0, 8));
  cell(tr, describe(row.action));
  cell(tr, when(row.requested_at));
  cell(tr, when(row.expires_at));
  const comments = (row.comments || []).map((item) => item.text).join(" · ");
  cell(tr, comments);
  const actions = document.createElement("td");
  actions.className = "row-actions";
  const note = document.createElement("input");
  note.placeholder = "Комментарий (необязательно)";
  note.setAttribute("aria-label", "Комментарий к решению");
  actions.append(
    note,
    button("Одобрить", () => decide(row.id, "approved", note.value)),
    button("Отклонить", () => decide(row.id, "rejected", note.value), "danger")
  );
  tr.append(actions);
  return tr;
}

async function renderApprovals() {
  const rows = await call("/admin/approvals");
  const fingerprint = JSON.stringify(rows);
  if (fingerprint === drawnApprovals && elements.approvals.childElementCount) return;
  drawnApprovals = fingerprint;
  elements.approvals.replaceChildren(table(
    ["Заявка", "Диалог", "Действие", "Подана", "Истекает", "Комментарии клиента", "Решение"],
    rows.map(approvalRow)
  ));
}

// --- Tickets ---

async function release(ticketId) {
  try {
    await call(`/admin/tickets/${ticketId}/release`, { method: "POST" });
    flash("Диалог возвращён боту.");
    await refresh();
  } catch (error) {
    flash(error.message, true);
  }
}

async function showTicket(ticketId) {
  const ticket = await call(`/admin/tickets/${ticketId}`);
  const summary = ticket.summary || {};
  const detail = document.getElementById("ticket-detail");
  const facts = document.createElement("p");
  facts.className = "muted";
  const order = summary.order ? summary.order.order_id : "—";
  facts.textContent = `Этап: ${shown(summary.stage)}. Запрос: ${shown(summary.request)}. Заказ: ${order}.`;
  const advice = document.createElement("p");
  advice.textContent = `Что делать: ${shown(summary.recommended)}`;
  const dialogue = document.createElement("pre");
  dialogue.className = "transcript";
  dialogue.textContent = (ticket.messages || [])
    .map((message) => `${message.role === "user" ? "КЛИЕНТ" : "БОТ"}: ${message.content}`)
    .join("\n");
  detail.replaceChildren(facts, advice, dialogue);
}

function ticketRow(row, detail) {
  const tr = document.createElement("tr");
  cell(tr, row.number);
  cell(tr, row.conversation_id.slice(0, 8));
  cell(tr, REASONS[row.reason] || row.reason);
  cell(tr, when(row.created_at));
  cell(tr, row.status === "open" ? "открыто" : "возвращено боту");
  const actions = document.createElement("td");
  actions.className = "row-actions";
  actions.append(button("Читать", async () => {
    try {
      await showTicket(row.id);
    } catch (error) {
      flash(error.message, true);
    }
  }));
  if (row.status === "open") {
    actions.append(button("Вернуть боту", () => release(row.id)));
  }
  tr.append(actions);
  return tr;
}

async function renderTickets() {
  const rows = await call("/admin/tickets");
  const fingerprint = JSON.stringify(rows);
  if (fingerprint === drawnTickets && elements.tickets.childElementCount) return;
  drawnTickets = fingerprint;
  /* The detail already read stays on the page: it is moved, not made again. */
  let detail = document.getElementById("ticket-detail");
  if (!detail) {
    detail = document.createElement("div");
    detail.id = "ticket-detail";
  }
  elements.tickets.replaceChildren(
    table(["Номер", "Диалог", "Причина", "Создано", "Статус", ""], rows.map((row) => ticketRow(row, detail))),
    detail
  );
}

// --- Observability ---

function link(label, url) {
  const element = document.createElement("a");
  element.className = "ghost";
  element.href = url;
  element.target = "_blank";
  element.rel = "noopener";
  element.textContent = label;
  return element;
}

async function renderObservability() {
  const where = await call("/admin/observability");
  const fingerprint = JSON.stringify(where);
  if (fingerprint === drawnObservability && elements.observability.childElementCount) return;
  drawnObservability = fingerprint;
  elements.observability.replaceChildren(link("Дашборд Grafana", where.grafana));
  if (where.phoenix) {
    elements.observability.append(link("Трейсы в Phoenix", where.phoenix));
  } else {
    const off = document.createElement("span");
    off.className = "muted";
    off.textContent = "Трейсы выключены: включить — TRACING_ENABLED=true и make obs";
    elements.observability.append(off);
  }
  elements.observability.append(link("Prometheus", where.prometheus));
}

// --- The page as a whole ---

async function refresh() {
  await Promise.all([renderApprovals(), renderTickets(), renderObservability()]);
}

function schedule() {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    if (token) {
      try {
        await refresh();
      } catch (error) {
        flash(error.message, true);
      }
    }
    schedule();
  }, POLL_EVERY_MS);
}

/* A form, so that Enter in the field signs in without any key handling. */
elements.signIn.addEventListener("submit", async (event) => {
  event.preventDefault();
  token = elements.token.value.trim();
  localStorage.setItem(TOKEN_STORAGE, token);
  try {
    await refresh();
    flash("Соединение установлено.");
  } catch (error) {
    flash(error.message, true);
  }
});

if (token) {
  refresh().catch((error) => flash(error.message, true));
}
schedule();
