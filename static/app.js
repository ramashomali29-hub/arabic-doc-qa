"use strict";
// Everything from the server is added as text, never as HTML, so an answer cannot inject code.

const $ = (id) => document.getElementById(id);
const log = $("log"), form = $("form"), input = $("question"), send = $("send");
const panel = $("source"), page = $("page");
let openButton = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const western = (s) => s.replace(/[٠-٩]/g, (d) => "٠١٢٣٤٥٦٧٨٩".indexOf(d));
const plainNumbers = (s) => western(s).replace(/(\d)[,٬](?=\d{3})/g, "$1").replace(/٪/g, "%");
const money = (s) => Number(s).toLocaleString("en-US", { maximumFractionDigits: 2 }) + " دينار";

// ---------- the answer ----------

function answerBody(result) {
  const box = el("div", result.grounded ? "answer" : "answer refused");
  const byNumber = new Map(result.citations.map((c) => [c.number, c]));
  for (const raw of result.answer.split(/\n+/).filter((l) => l.trim())) {
    const line = raw.replace(/^\s*(?:[*•-]\s+|#+\s+)/, "");
    const p = el("p", /^\s*[*•-]\s/.test(raw) ? "item" : "");
    p.dir = "auto";
    for (const part of line.split(/(\[[\d٠-٩\s,،]+\]|\*\*[^*]+\*\*)/)) {
      if (/^\[/.test(part)) {
        for (const n of western(part).match(/\d+/g) || []) {
          if (byNumber.has(Number(n))) p.append(citeButton(byNumber.get(Number(n)), result.answer));
        }
      } else if (/^\*\*/.test(part)) {
        p.append(el("strong", "", part.slice(2, -2)));
      } else {
        p.append(part);
      }
    }
    box.append(p);
  }
  return box;
}

function citeButton(citation, answer) {
  const button = el("button", "cite", citation.number);
  button.type = "button";
  button.setAttribute("aria-pressed", "false");
  button.setAttribute("aria-label", "افتح المصدر " + citation.number);
  button.addEventListener("click", () => showSource(citation, answer, button, true));
  return button;
}

function stepText(step) {
  if (step.tool === "search_law") return `بحث في القانون عن «${step.args.query}»`;
  if (step.tool === "get_article") return `فتح المادة ${step.args.number}`;
  if (step.tool === "calculate_income_tax") return `حساب الضريبة على دخل سنوي ${money(step.args.annual_income)}`;
  return "السؤال خارج موضوع القانون";
}

// ---------- the source beside it ----------

function showSource(citation, answer, button, byUser) {
  if (openButton) openButton.setAttribute("aria-pressed", "false");
  button.setAttribute("aria-pressed", "true");
  openButton = button;
  page.replaceChildren(...(citation.kind === "calculator" ? calculation(citation) : lawText(citation, answer)));
  if (byUser) {
    panel.classList.add("open");
    page.focus({ preventScroll: true });
  }
  const mark = page.querySelector("mark");
  if (mark) mark.scrollIntoView({ block: "center" }); else panel.scrollTop = 0;
}

// The PDF breaks lines at the page edge. Join them again, but keep each numbered item on its own line.
function paragraphs(text) {
  const starts = /^\s*(\*|-\s?\d|\d+\s?-|[أ-ي]ـ?\s?-|\d+%)/;
  const out = [];
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    if (!out.length || starts.test(line) || /:$/.test(out[out.length - 1])) out.push(line);
    else out[out.length - 1] += " " + line;
  }
  return out.map((p) => p.replace(/^-\s?(\d+)\s/, "$1- ").replace(/\s+([.:،])/g, "$1"));
}

function lawText(citation, answer) {
  const title = citation.article ? `المادة ${citation.article}` : "نص من المستند";
  const body = el("div", "law");
  // highlight the lines that hold the numbers of the answer
  const said = new Set(plainNumbers(answer.replace(/\[[^\]]*\]/g, "")).match(/\d+(?:\.\d+)?%?/g) || []);
  for (const text of paragraphs(citation.text || "")) {
    const p = el("p");
    const numbers = plainNumbers(text.replace(/^\d+-/, "")).match(/\d+(?:\.\d+)?%?/g) || [];
    const hit = numbers.some((n) => said.has(n) && (n.endsWith("%") || n.length > 3));
    p.append(hit ? el("mark", "", text) : text);
    body.append(p);
  }
  return [el("h2", "", title), el("p", "where", `صفحة ${citation.page} من ملف القانون`), body];
}

function table(caption, rows) {
  const t = el("table");
  if (caption) t.append(el("caption", "", caption));
  for (const [name, value, className] of rows) {
    const tr = el("tr", className);
    const th = el("th", "", name);
    th.scope = "row";
    tr.append(th, el("td", "", value));
    t.append(tr);
  }
  return t;
}

function calculation(citation) {
  const r = JSON.parse(citation.text);
  const rows = [["الدخل السنوي", money(r.annual_income)], ["الإعفاء الشخصي", money(r.personal_exemption)]];
  if (Number(r.dependents_exemption)) rows.push(["إعفاء المعالين", money(r.dependents_exemption)]);
  if (Number(r.expenses_exemption)) rows.push(["إعفاء النفقات", money(r.expenses_exemption)]);
  rows.push(["الدخل الخاضع للضريبة", money(r.taxable_income)]);
  const parts = r.brackets.map((b) => [`${b.rate_percent}% على ${money(b.amount)}`, money(b.tax)]);
  if (Number(r.national_contribution)) parts.push(["المساهمة الوطنية", money(r.national_contribution)]);
  parts.push(["المجموع بالسنة", money(r.total_tax), "total"]);
  return [
    el("h2", "", "حساب الضريبة"),
    el("p", "where", "حسب المادتين 9 و11، لشخص طبيعي مقيم. لا يشمل الضمان الاجتماعي."),
    table("", rows), table("الضريبة", parts),
  ];
}

// ---------- asking ----------

async function ask(question) {
  $("start").hidden = true;
  const turn = el("section", "turn");
  const status = el("p", "asked", "يبحث في القانون ويتحقق من الجواب…");
  const asked = el("p", "asked", question);
  asked.dir = "auto";
  turn.append(asked, status);
  log.append(turn);
  turn.scrollIntoView({ block: "start" });
  send.disabled = true;
  const slow = setTimeout(() => {
    status.textContent = "ما زال يعمل. قد يكون النموذج مشغولاً أو وصل الحد المجاني.";
  }, 40000);

  try {
    const response = await fetch("/agent/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
    });
    if (!response.ok) throw new Error(String(response.status));
    const result = await response.json();
    status.replaceWith(answerBody(result));
    if (result.steps.length) {
      const details = el("details");
      const list = el("ol");
      list.append(...result.steps.map((s) => el("li", "", stepText(s))));
      details.append(el("summary", "", "كيف وصل إلى الجواب"), list);
      turn.append(details);
    }
    // open the law text first; the calculation if there is no law text
    const first = result.citations.find((c) => c.kind !== "calculator") || result.citations[0];
    const button = first && [...turn.querySelectorAll(".cite")].find((b) => b.textContent === String(first.number));
    if (button) showSource(first, result.answer, button, false);
    input.value = "";
  } catch (error) {
    status.className = "failed";
    status.textContent = {
      500: "إعدادات النموذج ناقصة. راجع ملف .env ثم أعد تشغيل الخادم.",
      503: "النموذج غير متاح الآن، أو وصل الحد المجاني. أعد المحاولة بعد دقيقة.",
    }[error.message] || "تعذر الاتصال بالخادم. تأكد أنه يعمل ثم أعد المحاولة.";
  } finally {
    clearTimeout(slow);
    send.disabled = false;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (question && !send.disabled) ask(question);
});
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
for (const example of $("start").querySelectorAll("button")) {
  example.addEventListener("click", () => { input.value = example.textContent; form.requestSubmit(); });
}
function closeSource() {
  panel.classList.remove("open");
  if (openButton) openButton.focus();
}
$("close").addEventListener("click", closeSource);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && panel.classList.contains("open")) closeSource(); });
