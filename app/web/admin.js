/* The operator's console: the rollout as it stands, approvals waiting for a decision, the
   tickets of escalations, and the faults put into the services. */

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

const OUTCOMES = {
  answered: "ответ дан",
  action_created: "действие выполнено",
  declined: "клиент отказался от действия",
  clarified: "запрошено уточнение",
  fallback: "сбой сервиса",
  escalated: "передан оператору",
  awaiting_input: "ждёт данных от клиента",
  blocked: "заблокирован защитой",
};
const WAITING = {
  slot: "ждёт данных",
  confirmation: "ждёт подтверждения",
  operator: "ждёт решения оператора",
  failure_choice: "ждёт выбора при сбое",
};
/* Where the dialogue stood when it was handed over: the stage of its scenario, in words. */
const STAGES = {
  classifying: "определение запроса",
  retrieving: "поиск в базе знаний",
  generating: "составление ответа",
  slot_filling: "уточнение данных",
  checking: "проверка условий",
  awaiting_confirmation: "ожидание подтверждения",
  awaiting_approval: "ожидание решения оператора",
  executing: "выполнение действия",
  waiting_after_failure: "выбор после сбоя сервиса",
  done: "завершён",
  escalated: "передан оператору",
  cancelled: "отменён",
};
const FLAGS = { candidate: "кандидат", shadow: "тень", prompts: "промпты" };
const TARGETS = { variant: "кандидат", prompts: "промпты", index: "база знаний" };
const HOW = { admin: "вручную", canary: "автоматически" };
/* What the auto-rollback is doing, and how it is shown. */
const VERDICTS = {
  serving: ["следит", "ok"],
  few_turns: ["мало ходов", "waiting"],
  rolled_back: ["сработал", "danger"],
};
const PINNED_BY = { flag: "вручную", variant: "вариантом stable" };
const ACTIVATED_BY = { ingest: "индексацией", admin: "вручную" };
const INDEXED = { indexed: "новых версий", rebuilt: "перестроено", unchanged: "без изменений" };
const MODES = { ok: "без сбоя", error: "ошибка", timeout: "таймаут", latency: "задержка" };
const SERVICES = { orders: "заказы", refunds: "возвраты" };

const POLL_EVERY_MS = 5000;
const TOKEN_STORAGE = "support.admin.token";

const elements = {
  token: document.getElementById("token"),
  signIn: document.getElementById("sign-in"),
  flash: document.getElementById("flash"),
  approvals: document.getElementById("approvals"),
  tickets: document.getElementById("tickets"),
  observability: document.getElementById("observability"),
  releaseFigures: document.getElementById("release-figures"),
  releaseSplit: document.getElementById("release-split"),
  canary: document.getElementById("canary"),
  candidateShare: document.getElementById("candidate-share"),
  raiseCandidate: document.getElementById("raise-candidate"),
  rollbackReason: document.getElementById("rollback-reason"),
  rollbackVariant: document.querySelector('[data-rollback="variant"]'),
  rollbackPrompts: document.querySelector('[data-rollback="prompts"]'),
  rollbackIndex: document.querySelector('[data-rollback="index"]'),
  rollbackCandidateNote: document.getElementById("rollback-candidate-note"),
  promptsVersion: document.getElementById("prompts-version"),
  indexVersion: document.getElementById("index-version"),
  journal: document.getElementById("journal"),
  promptVersions: document.getElementById("prompt-versions"),
  indexVersions: document.getElementById("index-versions"),
  reindex: document.getElementById("reindex"),
  variants: document.getElementById("variants"),
  shadowEnabled: document.getElementById("shadow-enabled"),
  shadowVariant: document.getElementById("shadow-variant"),
  shadowFigures: document.getElementById("shadow-figures"),
  shadowRuns: document.getElementById("shadow-runs"),
  chaosForm: document.getElementById("chaos-form"),
  chaosService: document.getElementById("chaos-service"),
  chaosTarget: document.getElementById("chaos-target"),
  chaosMode: document.getElementById("chaos-mode"),
  chaosScope: document.getElementById("chaos-scope"),
  chaosLatency: document.getElementById("chaos-latency"),
  chaosTimes: document.getElementById("chaos-times"),
  chaosServices: document.getElementById("chaos-services"),
};

let token = localStorage.getItem(TOKEN_STORAGE) || "";
let timer = null;
/* What was drawn last time, by element. The page is touched only when the answer has changed. */
const drawn = {};
/* The last answers, for the controls that are built from them. */
let served = null;
let faults = null;

elements.token.value = token;

function headers() {
  return { "X-Admin-Token": token, "Content-Type": "application/json" };
}

async function call(path, options = {}) {
  const response = await fetch(path, { ...options, headers: headers() });
  if (response.status === 404) {
    throw new Error("Интерфейс оператора отключён или токен не задан в настройках сервиса.");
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

/* One change made from the console: asked for, said of, and everything is drawn again. */
async function act(request, said) {
  try {
    const result = await request();
    flash(said(result));
    await refresh();
  } catch (error) {
    flash(error.message, true);
  }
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

function table(headers, rows, empty = "Пока ничего.") {
  if (rows.length === 0) {
    const none = document.createElement("p");
    none.className = "empty";
    none.textContent = empty;
    return none;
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

function describe(action) {
  if (!action) return "—";
  if (action.action === "create_refund") {
    const reason = action.reason ? `. Причина: ${action.reason}` : "";
    return `Возврат ${rubles(action.amount)} за заказ ${action.order_id}${reason}`;
  }
  return `Отмена заказа ${action.order_id}`;
}

/* Draw `node` from `data` when the answer has changed since the last time it was drawn. */
function redraw(node, data, what, build) {
  const fingerprint = JSON.stringify(data);
  if (fingerprint === drawn[what] && node.childElementCount) return;
  drawn[what] = fingerprint;
  node.replaceChildren(...build(data));
}

/* A number with a noun that agrees with it: 1 ход, 2 хода, 5 ходов. */
function counted(number, one, few, many) {
  const ten = number % 10;
  const hundred = number % 100;
  const fewFits = ten >= 2 && ten <= 4 && (hundred < 12 || hundred > 14);
  const word = ten === 1 && hundred !== 11 ? one : fewFits ? few : many;
  return `${number} ${word}`;
}

function percent(share) {
  return `${Math.round(share * 100)} %`;
}

function tag(name, className, text) {
  const element = document.createElement(name);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function pill(text, kind = "") {
  return tag("span", `status ${kind}`.trim(), text);
}

/* Versions as labels, the one in service marked. */
function chips(items, isServed = () => false) {
  const box = tag("div", "chips");
  items.forEach((item, index) => {
    box.append(tag("span", isServed(item, index) ? "chip active" : "chip", item));
  });
  return box;
}

/* One figure of a row: what it is, how much, and what else there is to say of it. */
function figure(label, value, note, mark = "") {
  const box = tag("div", "figure");
  const name = tag("span", "label");
  if (mark) name.append(tag("i", `dot ${mark}`));
  name.append(label);
  box.append(name, tag("strong", "", value));
  if (note) box.append(tag("span", "note", note));
  return box;
}

/* The choices of a select, made again only when they are not what they were. */
function fill(select, options, value) {
  const wanted = JSON.stringify(options);
  if (select.dataset.options === wanted) return;
  select.replaceChildren(...options.map(([option, label]) => new Option(label, option)));
  select.dataset.options = wanted;
  select.value = value === undefined ? "" : value;
  if (select.selectedIndex < 0) select.selectedIndex = 0;
}

/* What a turn came to, in words: its outcome, what it waits for and, for an escalation, why.
   A turn that ended on a question is named by what the question waits for. */
function cameTo(figures) {
  const asked = figures.outcome === "awaiting_input" && figures.waiting;
  const reason = figures.outcome === "escalated" ? figures.escalation_reason : null;
  return [
    asked ? "" : OUTCOMES[figures.outcome] || figures.outcome,
    figures.waiting ? WAITING[figures.waiting] || figures.waiting : "",
    reason ? REASONS[reason] || reason : "",
  ]
    .filter(Boolean)
    .join(", ");
}

const DIMENSIONS = {
  intent: (value) => `намерение: ${value.live} → ${value.shadow}`,
  outcome: (value) => `результат: ${cameTo(value.live)} → ${cameTo(value.shadow)}`,
  cost: (value) =>
    `стоимость: ${price(value, "live")} → ${price(value, "shadow")}${dearer(value.times)}`,
  latency: (value) => `задержка: ${value.live} мс → ${value.shadow} мс${dearer(value.times)}`,
};

/* What a replay and the live turn cost, in roubles. A server started before it said roubles
   answers in dollars alone, and is read as such. */
function price(cost, side) {
  if (cost[`${side}_rub`] === undefined) return `$${Number(cost[side]).toFixed(4)}`;
  return rubles(cost[`${side}_rub`]);
}

function dearer(ratio) {
  return ratio ? ` (в ${Number(ratio).toLocaleString("ru-RU")} раза)` : "";
}

// --- Approvals ---

function decide(approvalId, decision, note) {
  act(
    () => call(`/admin/approvals/${approvalId}/decide`, {
      method: "POST",
      body: JSON.stringify({ decision, note: note || null }),
    }),
    (result) => `Решение принято. Исход: ${result.outcome}.`
  );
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
  redraw(elements.approvals, rows, "approvals", (kept) => [
    table(
      ["Заявка", "Диалог", "Действие", "Подана", "Истекает", "Комментарии клиента", "Решение"],
      kept.map(approvalRow)
    ),
  ]);
}

// --- Tickets ---

function release(ticketId) {
  act(
    () => call(`/admin/tickets/${ticketId}/release`, { method: "POST" }),
    () => "Диалог возвращён боту."
  );
}

async function showTicket(ticketId) {
  const ticket = await call(`/admin/tickets/${ticketId}`);
  const summary = ticket.summary || {};
  const detail = document.getElementById("ticket-detail");
  const facts = document.createElement("p");
  facts.className = "muted";
  const order = summary.order ? summary.order.order_id : "—";
  facts.textContent = `Этап: ${STAGES[summary.stage] || shown(summary.stage)}. Запрос: ${shown(summary.request)}. Заказ: ${order}.`;
  const advice = document.createElement("p");
  advice.textContent = `Что делать: ${shown(summary.recommended)}`;
  const dialogue = document.createElement("pre");
  dialogue.className = "transcript";
  dialogue.textContent = (ticket.messages || [])
    .map((message) => `${message.role === "user" ? "КЛИЕНТ" : "БОТ"}: ${message.content}`)
    .join("\n");
  detail.replaceChildren(facts, advice, dialogue);
}

function ticketRow(row) {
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
  redraw(elements.tickets, rows, "tickets", (kept) => {
    /* The detail already read stays on the page: it is moved, not made again. */
    const detail = document.getElementById("ticket-detail") || tag("div", "", undefined);
    detail.id = "ticket-detail";
    return [
      table(["Номер", "Диалог", "Причина", "Создано", "Статус", ""], kept.map(ticketRow)),
      detail,
    ];
  });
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
  redraw(elements.observability, where, "observability", (kept) => {
    const links = [link("Дашборд Grafana", kept.grafana)];
    if (kept.phoenix) {
      links.push(link("Трейсы в Phoenix", kept.phoenix));
    } else {
      links.push(tag("span", "muted", "Трейсы выключены: включить — TRACING_ENABLED=true и make obs"));
    }
    links.push(link("Prometheus", kept.prometheus));
    return links;
  });
}

// --- The release ---

function turnsOf(figures) {
  return counted(figures.turns, "ход", "хода", "ходов");
}

function fared(who, figures) {
  return (
    `${who}: успех ${percent(figures.success)}, эскалации ${percent(figures.escalations)}` +
    ` (${turnsOf(figures)})`
  );
}

/* The last check in numbers: both variants, and when it was. */
function evidence(look) {
  const at = look.at ? ` Последняя проверка: ${when(look.at)}.` : "";
  return `${fared("Кандидат", look.candidate)}; ${fared("стабильный", look.stable)}.${at}`;
}

/* Why the check took the candidate off: the first word of its reason names the figure. */
function decided(look, reason) {
  const against = (figure) =>
    `${percent(look.candidate[figure])} против ${percent(look.stable[figure])}`;
  const said = {
    success: `успех ниже, чем у стабильного: ${against("success")}`,
    escalations: `эскалаций больше, чем у стабильного: ${against("escalations")}`,
  };
  return said[String(reason).split(" ")[0]] || null;
}

/* What each verdict means, in words. */
const SAID = {
  serving: () => "повода откатить нет.",
  few_turns: (look) =>
    `выводов нет: у кандидата ${turnsOf(look.candidate)}, у стабильного ${turnsOf(look.stable)}.`,
  rolled_back: (look) =>
    `откатил кандидата — ${decided(look, look.reason) || "хуже стабильного"}.`,
};

function releaseFigures({ flags, traffic }) {
  const candidate = flags.candidate;
  const live = traffic.candidate !== null;
  const pinned = Object.entries(flags.prompts);
  return [
    figure("Стабильный вариант", `${traffic.stable_pct} %`, "новых диалогов", "stable"),
    figure(
      "Кандидат",
      live ? `${candidate.traffic_pct} %` : "не обслуживает",
      live
        ? `вариант ${candidate.variant}${candidate.raised_at ? ` · с ${when(candidate.raised_at)}` : ""}`
        : `доля ${candidate.traffic_pct} % — новые диалоги ведёт стабильный вариант`,
      "candidate"
    ),
    figure(
      "Тень",
      flags.shadow.enabled ? "включена" : "выключена",
      `прогоны на варианте ${flags.shadow.variant}`
    ),
    figure(
      "Промпты с закреплённой версией",
      String(pinned.length),
      pinned.length
        ? pinned.map(([id, version]) => `${id} → v${version}`).join(", ")
        : "нет — каждый промпт идёт с версией, заданной вариантом"
    ),
  ];
}

function autoRollback([seen, serving, raisedAt]) {
  /* A check older than the moment the candidate was raised tells of an attempt that is over. */
  const earlier = raisedAt && Date.parse(seen && seen.at) < Date.parse(raisedAt);
  const look = seen !== null && earlier ? null : seen;
  const line = tag("span", "line");
  line.append(tag("span", "label", "Автооткат:"));
  /* A check that took the candidate off is news even though the candidate is off already. */
  if (look === null || (look.verdict !== "rolled_back" && !serving)) {
    line.append(
      pill(serving ? "запускается" : "неактивен"),
      serving ? "первая проверка — в течение полминуты." : "кандидат не обслуживает — сравнивать нечего."
    );
    return [line];
  }
  const [word, kind] = VERDICTS[look.verdict];
  line.append(pill(word, kind), SAID[look.verdict](look));
  return [line, tag("span", "line muted evidence", evidence(look))];
}

async function renderRelease() {
  const state = await call("/admin/rollout");
  served = state;
  const { flags, traffic } = state;
  const candidate = flags.candidate;
  const live = traffic.candidate !== null;

  redraw(elements.releaseFigures, [flags, traffic], "releaseFigures", () =>
    releaseFigures({ flags, traffic })
  );
  redraw(elements.releaseSplit, traffic.stable_pct, "releaseSplit", (stablePct) => {
    const raised = tag("span", "candidate");
    raised.style.width = `${100 - stablePct}%`;
    raised.title = `Кандидат: ${100 - stablePct} %`;
    const stable = tag("span", "stable");
    stable.title = `Стабильный вариант: ${stablePct} %`;
    return [stable, raised];
  });
  redraw(elements.canary, [state.canary, live, candidate.raised_at], "canary", autoRollback);

  /* The controls follow the state, unless the operator is in them. */
  if (document.activeElement !== elements.candidateShare) {
    elements.candidateShare.value = String(live ? candidate.traffic_pct : 0);
  }
  elements.rollbackVariant.disabled = !live;
  redraw(
    elements.rollbackCandidateNote,
    [live, live ? candidate : null],
    "rollbackCandidateNote",
    ([serving, raised]) => [
      tag(
        "span",
        "",
        serving
          ? `вариант ${raised.variant}, доля ${raised.traffic_pct} %`
          : "сейчас не обслуживает — откатывать нечего"
      ),
    ]
  );
  redraw(elements.journal, state.events, "journal", (kept) => [
    table(["Когда", "Что", "Как", "Подробности"], kept.map(journalRow)),
  ]);
}

function journalRow(event) {
  const detail = event.detail || {};
  const tr = document.createElement("tr");
  cell(tr, when(event.at));
  cell(
    tr,
    event.kind === "rollback"
      ? `откат: ${TARGETS[detail.target] || detail.target}`
      : `флаг: ${FLAGS[detail.key] || detail.key}`
  );
  cell(tr, HOW[detail.by] || shown(detail.by));
  cell(tr, told(detail));
  return tr;
}

/* A line of the journal in words. */
function told(detail) {
  const value = detail.value || {};
  const why = detail.reason ? ` Причина: ${detail.reason}.` : "";
  if (detail.target === "variant") {
    const figures = detail.figures;
    /* With figures the auto-rollback wrote the line, and its reason is in English. */
    if (!figures) return why.trim();
    const said = decided(figures, detail.reason) || "кандидат хуже стабильного";
    return `${said[0].toUpperCase()}${said.slice(1)}.`;
  }
  if (detail.target === "prompts") {
    return `Все промпты, у которых есть версия ${detail.version}, — на ней.${why}`;
  }
  if (detail.target === "index") {
    return `Затронуто документов: ${detail.documents}.${why}`;
  }
  if (detail.key === "candidate") return `${value.variant}: доля ${value.traffic_pct} %`;
  if (detail.key === "shadow") return value.enabled ? "включена" : "выключена";
  if (detail.key === "prompts") {
    const pins = Object.entries(value).map(([id, version]) => `${id} → v${version}`);
    return pins.join(", ") || "закрепления сняты";
  }
  return "";
}

/* What a rollback did, in words: the answer says it, the figures of before say whether there
   was anything to do. */
function rolledBack(rolled) {
  if (rolled.target === "variant") {
    const was = served !== null && served.traffic.candidate !== null;
    return was
      ? `Кандидат ${served.flags.candidate.variant} больше не обслуживает:` +
        " его диалоги дальше ведёт стабильный вариант."
      : "Откатывать нечего: кандидат не обслуживался.";
  }
  if (rolled.target === "prompts") {
    return `Промпты, у которых есть версия ${rolled.to}, переведены на неё.`;
  }
  if (rolled.moved.length === 0) {
    return rolled.to === "previous"
      ? "Откатывать нечего: у каждого документа только одна версия."
      : `Откатывать нечего: все документы, у которых есть версия ${rolled.to}, уже на ней.`;
  }
  const where = rolled.to === "previous" ? "предыдущую версию" : `версию ${rolled.to}`;
  const documents = rolled.moved.map(([docId]) => docId).join(", ");
  return `Документы переведены на ${where}: ${documents}.`;
}

elements.raiseCandidate.addEventListener("click", () => {
  const share = Math.max(0, Math.min(100, Math.round(Number(elements.candidateShare.value) || 0)));
  act(
    () =>
      call("/admin/flags/candidate", {
        method: "PUT",
        body: JSON.stringify({ traffic_pct: share }),
      }),
    () => (share > 0 ? `Кандидат получает ${share} % новых диалогов.` : "Доля кандидата — 0 %.")
  );
});

for (const element of document.querySelectorAll("[data-rollback]")) {
  const target = element.dataset.rollback;
  element.addEventListener("click", () => {
    const choice = target === "prompts" ? elements.promptsVersion : elements.indexVersion;
    act(
      () =>
        call("/admin/rollback", {
          method: "POST",
          body: JSON.stringify({
            target,
            to: target === "variant" ? "stable" : choice.value,
            reason: elements.rollbackReason.value.trim(),
          }),
        }),
      (rolled) => rolledBack(rolled)
    );
  });
}

// --- Versions ---

function indexRows(rows) {
  const documents = new Map();
  for (const row of rows) {
    if (!documents.has(row.doc_id)) documents.set(row.doc_id, { title: row.title, rows: [] });
    documents.get(row.doc_id).rows.push(row);
  }
  return Array.from(documents, ([docId, { title, rows: kept }]) => {
    const tr = document.createElement("tr");
    const name = document.createElement("td");
    name.append(tag("div", "", title), tag("div", "muted", docId));
    tr.append(name);
    const versions = document.createElement("td");
    versions.append(chips(kept.map((row) => `v${row.version}`), (_, at) => kept[at].is_active));
    tr.append(versions);
    const active = kept.find((row) => row.is_active);
    cell(tr, active ? when(active.activated_at) : "—");
    cell(tr, active ? ACTIVATED_BY[active.activated_by] || active.activated_by : "—");
    return tr;
  });
}

function variantRow(variant) {
  const tr = document.createElement("tr");
  cell(tr, variant.name);
  const pins = document.createElement("td");
  pins.append(chips(Object.entries(variant.prompts || {}).map(([id, version]) => `${id} v${version}`)));
  tr.append(pins);
  cell(tr, variant.min_relevance);
  cell(tr, variant.rag_mode === "hybrid" ? "векторный и полнотекстовый" : "только векторный");
  cell(tr, variant.qa_mode === "strict" ? "проверяется до показа" : "печатается сразу");
  cell(tr, variant.human_approval_required ? "нужно" : "не нужно");
  return tr;
}

function versionChoice(prompt) {
  const select = document.createElement("select");
  const byFlag = prompt.pinned_by === "flag";
  fill(
    select,
    [["", "по варианту"], ...prompt.versions.map((version) => [String(version), `v${version}`])],
    byFlag ? String(prompt.active) : ""
  );
  select.setAttribute("aria-label", `Версия промпта ${prompt.id}`);
  select.addEventListener("change", () =>
    act(
      () =>
        call("/admin/flags/prompts", {
          method: "PUT",
          body: JSON.stringify({
            [prompt.id]: select.value === "" ? null : Number(select.value),
          }),
        }),
      () =>
        select.value === ""
          ? `Промпт ${prompt.id} снова работает на ${
              (prompt.pins || {}).stable === undefined
                ? "последней версии"
                : "версии, заданной вариантом"
            }.`
          : `Промпт ${prompt.id} закреплён на версии ${select.value}.`
    )
  );
  const td = document.createElement("td");
  td.append(select);
  return td;
}

function promptRow(prompt) {
  const tr = document.createElement("tr");
  cell(tr, prompt.id);
  const versions = document.createElement("td");
  versions.append(
    chips(prompt.versions.map((version) => `v${version}`), (text) => text === `v${prompt.active}`)
  );
  tr.append(versions);
  cell(tr, `v${prompt.active}`);
  cell(tr, PINNED_BY[prompt.pinned_by] || "ничем: берётся последняя версия");
  tr.append(versionChoice(prompt));
  return tr;
}

async function renderVersions() {
  const versions = await call("/admin/versions");
  redraw(elements.promptVersions, versions.prompts, "promptVersions", (kept) => [
    table(
      ["Промпт", "Версии", "Рабочая версия", "Чем закреплено", "Перевести на"],
      kept.map(promptRow)
    ),
  ]);
  redraw(elements.indexVersions, versions.index, "indexVersions", (kept) => [
    table(["Документ", "Версии", "Активна с", "Как"], indexRows(kept)),
  ]);
  redraw(elements.variants, versions.variants, "variants", (kept) => [
    table(
      ["Вариант", "Промпты", "Порог релевантности", "Поиск", "Ответ", "Одобрение оператора"],
      kept.map(variantRow)
    ),
  ]);
  /* What a rollback may name: the versions there are. */
  const prompts = Array.from(new Set(versions.prompts.flatMap((prompt) => prompt.versions))).sort();
  fill(
    elements.promptsVersion,
    prompts.map((version) => [String(version), `версия ${version}`]),
    prompts.length ? String(prompts[0]) : ""
  );
  const documents = Array.from(new Set(versions.index.map((row) => String(row.version)))).sort();
  fill(
    elements.indexVersion,
    [["previous", "предыдущая версия (у каждого документа своя)"], ...documents.map((version) => [version, `версия ${version}`])],
    "previous"
  );
  /* The buttons follow their lists: off while there is nothing to choose from. */
  elements.rollbackPrompts.disabled = !elements.promptsVersion.options.length;
  elements.rollbackIndex.disabled = !elements.indexVersion.options.length;
}

elements.reindex.addEventListener("click", () =>
  act(
    () => call("/admin/rag/reindex", { method: "POST" }),
    (result) => {
      const counts = {};
      for (const report of result.documents) {
        counts[report.status] = (counts[report.status] || 0) + 1;
      }
      const said = Object.entries(counts).map(([status, count]) => `${INDEXED[status] || status}: ${count}`);
      return `База знаний перечитана — ${said.join(", ")}.`;
    }
  )
);

// --- The shadow ---

function shadowRow(run) {
  const tr = document.createElement("tr");
  cell(tr, run.conversation_id.slice(0, 8));
  cell(tr, run.turn_no);
  cell(tr, `${run.live.variant} → ${run.candidate.variant}`);
  const { candidate } = run;
  const differences = Object.keys(run.diff).length;
  cell(
    tr,
    candidate.result === "skipped"
      ? `не сравнивался: ${candidate.reason}`
      : candidate.result === "failed"
        ? `ошибка: ${candidate.reason}`
        : differences
          ? "расходится"
          : `совпал: ${cameTo(run.live.figures)}`
  );
  const diff = document.createElement("td");
  if (differences) {
    const list = tag("ul", "diff");
    for (const [dimension, value] of Object.entries(run.diff)) {
      list.append(tag("li", "", DIMENSIONS[dimension](value)));
    }
    diff.append(list);
  } else {
    diff.textContent = "—";
  }
  tr.append(diff);
  cell(tr, when(run.at));
  return tr;
}

async function renderShadow() {
  const shadow = await call("/admin/shadow");
  const { figures, queue } = shadow;
  if (document.activeElement !== elements.shadowEnabled) {
    elements.shadowEnabled.checked = shadow.enabled;
  }
  elements.shadowVariant.textContent = shadow.variant;
  const waiting = (queue.queued || 0) + (queue.running || 0);
  redraw(elements.shadowFigures, [figures, queue], "shadowFigures", () => [
    figure("Прогонов", String(figures.runs)),
    figure("Совпали", String(figures.compared - figures.differing)),
    figure("Расходятся", String(figures.differing)),
    figure("Не сравнивались", String(figures.skipped), "после первого расхождения сценарий закрыт"),
    figure("Ошибок", String(figures.failed)),
    figure("В очереди", String(waiting), queue.running ? `в работе: ${queue.running}` : ""),
  ]);
  redraw(elements.shadowRuns, shadow.runs, "shadowRuns", (kept) => [
    table(
      ["Диалог", "Ход", "Живой → тень", "Чем кончился", "Расхождения", "Когда"],
      kept.map(shadowRow),
      "Прогонов ещё не было."
    ),
  ]);
}

elements.shadowEnabled.addEventListener("change", () =>
  act(
    () =>
      call("/admin/flags/shadow", {
        method: "PUT",
        body: JSON.stringify({ enabled: elements.shadowEnabled.checked }),
      }),
    () => (elements.shadowEnabled.checked ? "Тень включена." : "Тень выключена.")
  )
);

// --- Faults in the services ---

function times(count) {
  return count === 0 ? "всегда" : counted(count, "раз", "раза", "раз");
}

function ruleRow(name, rules, index) {
  const rule = rules[index];
  const tr = document.createElement("tr");
  cell(tr, rule.target);
  cell(tr, MODES[rule.mode] || rule.mode);
  cell(tr, rule.scope === "*" ? "все запросы" : rule.scope);
  cell(tr, rule.latency_ms ? `${rule.latency_ms} мс` : "—");
  cell(tr, times(rule.times));
  const actions = document.createElement("td");
  actions.className = "row-actions";
  actions.append(
    button("Снять", () =>
      act(
        () =>
          call("/admin/chaos", {
            method: "PUT",
            body: JSON.stringify({
              service: name,
              rules: rules.filter((_, at) => at !== index),
            }),
          }),
        () => `Правило снято: ${SERVICES[name] || name}, ${rule.target}.`
      )
    )
  );
  tr.append(actions);
  return tr;
}

function serviceBlock(name, service) {
  const title = SERVICES[name] || name;
  const block = tag("div", "service");
  const head = tag("div", "service-head");
  head.append(
    tag("strong", "", title),
    pill(service.available ? "доступен" : "не отвечает", service.available ? "ok" : "danger")
  );
  block.append(head);
  if (!service.available) {
    block.append(tag("p", "muted", service.error));
    return block;
  }
  block.append(
    table(
      ["Операция", "Режим", "Для", "Задержка", "Сработает", ""],
      service.rules.map((_, index) => ruleRow(name, service.rules, index)),
      "Сбоев нет."
    )
  );
  if (service.rules.length) {
    const all = tag("div", "fields");
    all.append(
      button("Снять все", () =>
        act(
          () => call(`/admin/chaos/${name}`, { method: "DELETE" }),
          () => `Сбои сняты: ${title}.`
        )
      )
    );
    block.append(all);
  }
  return block;
}

/* The operations belong to the service chosen in the form. */
function serviceChosen() {
  const name = elements.chaosService.value;
  const targets = (faults.targets[name] || []).map((target) => [target, target]);
  fill(elements.chaosTarget, targets);
  const submit = elements.chaosForm.querySelector("button");
  submit.disabled = !faults.services[name] || !faults.services[name].available;
}

async function renderChaos() {
  faults = await call("/admin/chaos");
  const names = Object.keys(faults.services);
  fill(elements.chaosService, names.map((name) => [name, SERVICES[name] || name]), names[0]);
  fill(elements.chaosMode, faults.modes.map((mode) => [mode, MODES[mode] || mode]), faults.modes[0]);
  serviceChosen();
  redraw(elements.chaosServices, faults.services, "chaosServices", (kept) =>
    Object.keys(kept).map((name) => serviceBlock(name, kept[name]))
  );
}

elements.chaosService.addEventListener("change", serviceChosen);

/* A delay is what the mode "задержка" is about: it is put there for the operator to correct. */
elements.chaosMode.addEventListener("change", () => {
  if (elements.chaosMode.value === "latency" && !elements.chaosLatency.value) {
    elements.chaosLatency.value = "2000";
  }
});

elements.chaosForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const name = elements.chaosService.value;
  const rule = {
    target: elements.chaosTarget.value,
    mode: elements.chaosMode.value,
    scope: elements.chaosScope.value.trim() || "*",
    latency_ms: Number(elements.chaosLatency.value) || 0,
    times: Number(elements.chaosTimes.value) || 0,
  };
  const held = faults && faults.services[name] ? faults.services[name].rules : [];
  act(
    () =>
      call("/admin/chaos", {
        method: "PUT",
        body: JSON.stringify({ service: name, rules: [...held, rule] }),
      }),
    () => `Сбой добавлен: ${SERVICES[name] || name}, ${rule.target} — ${MODES[rule.mode] || rule.mode}.`
  );
});

// --- The page as a whole ---

async function refresh() {
  await Promise.all([
    renderRelease(),
    renderVersions(),
    renderShadow(),
    renderApprovals(),
    renderTickets(),
    renderChaos(),
    renderObservability(),
  ]);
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
