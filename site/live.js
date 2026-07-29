/*
 * live.js — кнопка запускает НАСТОЯЩИЙ прогон blogger-scout на сервере и
 * показывает его ход построчно, пока он идёт (~10 минут). Это осознанный
 * отход от первоначального плана со статическим реплеем: реплей
 * (replay.js + run-replay.json) остаётся запасным путём и подхватывается
 * автоматически, когда живой прогон невозможен — исчерпан бюджет Apify,
 * упёрлись в суточный потолок или бэкенд недоступен (страница открыта
 * из файловой системы, сервис лежит).
 *
 * Контракт с вёрсткой:
 *   кнопка запуска  — id="runBtn"
 *   контейнер вывода — id="runOut"
 * Нет этих узлов — скрипт молча ничего не делает.
 *
 * Контракт с бэкендом (server/live_run.py):
 *   POST /api/run          -> 200 {run_id} | 429 {error, retry_after, reason, run_id?}
 *   GET  /api/run/<id>?since=N
 *                          -> {status, events, events_total, summary,
 *                              channels, candidates, offers, error, budget}
 * Формы summary/channels/candidates/offers совпадают с run-replay.json —
 * поэтому те же функции отрисовки работают и для живого прогона, и для
 * запасного журнала.
 *
 * Ключи API на клиент не приходят никогда: их читает и вырезает сервер.
 * Библиотек и сборки нет — ванильный JS.
 */
(function () {
  "use strict";

  var btn = document.getElementById("runBtn");
  var out = document.getElementById("runOut");
  if (!btn || !out) return;

  var API_RUN = "/api/run";
  var REPLAY_URL = "run-replay.json";
  var POLL_MS = 1500;
  var STORE_KEY = "bs-live-run";
  var RESUME_WINDOW_MS = 30 * 60 * 1000;

  var state = {
    runId: null,
    since: 0,
    polling: null,
    ticking: null,
    startedMs: 0,
    finished: false,
    offers: []
  };

  // --- мелочи ---------------------------------------------------------------

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function el(id) {
    return document.getElementById(id);
  }

  function fmtElapsed(ms) {
    var total = Math.max(0, Math.round(ms / 1000));
    var m = Math.floor(total / 60);
    var s = total % 60;
    return m + ":" + (s < 10 ? "0" : "") + s;
  }

  // Стили держим при себе: вёрстку и style.css делает другой человек, live.js
  // не должен от них зависеть и не должен в них лезть. Цвета — полупрозрачные
  // от currentColor, поэтому одинаково живут на светлой и тёмной теме.
  function injectStyle() {
    if (el("bsl-style")) return;
    var css = [
      "#runOut .bsl{font-size:.95rem;line-height:1.5}",
      "#runOut .bsl-note{margin:.4rem 0 .8rem;padding:.6rem .8rem;border-left:3px solid currentColor;",
      "opacity:.85;background:rgba(128,128,128,.08);border-radius:0 4px 4px 0}",
      "#runOut .bsl-note[data-kind=err]{border-left-color:#e05555}",
      "#runOut .bsl-note[data-kind=warn]{border-left-color:#d9a441}",
      "#runOut .bsl-status{display:flex;align-items:center;gap:.5rem;margin:.6rem 0;font-weight:600}",
      "#runOut .bsl-dot{width:.6rem;height:.6rem;border-radius:50%;background:#d9a441;flex:none}",
      "#runOut .bsl-status[data-state=running] .bsl-dot{animation:bsl-pulse 1.1s ease-in-out infinite}",
      "#runOut .bsl-status[data-state=done] .bsl-dot{background:#3fa66a;animation:none}",
      "#runOut .bsl-status[data-state=failed] .bsl-dot{background:#e05555;animation:none}",
      "@keyframes bsl-pulse{0%,100%{opacity:1}50%{opacity:.25}}",
      "#runOut .bsl-timer{font-weight:400;opacity:.7;font-variant-numeric:tabular-nums}",
      "#runOut .bsl-h{margin:1.2rem 0 .5rem;font-size:1rem;font-weight:700}",
      "#runOut .bsl-log{list-style:none;margin:0;padding:.5rem .7rem;max-height:22rem;overflow:auto;",
      "border:1px solid rgba(128,128,128,.28);border-radius:6px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;",
      "font-size:.82rem;line-height:1.45;background:rgba(128,128,128,.05)}",
      "#runOut .bsl-log li{padding:.05rem 0;word-break:break-word}",
      "#runOut .bsl-log li[data-lvl=WARNING]{color:#c8912e}",
      "#runOut .bsl-log li[data-lvl=ERROR]{color:#e05555}",
      "#runOut .bsl-log li[data-lvl=CRITICAL]{color:#e05555;font-weight:700}",
      "#runOut .bsl-t{opacity:.5;margin-right:.5rem;font-variant-numeric:tabular-nums}",
      "#runOut .bsl-table{width:100%;border-collapse:collapse;font-size:.86rem}",
      "#runOut .bsl-table th,#runOut .bsl-table td{padding:.35rem .5rem;text-align:left;",
      "border-bottom:1px solid rgba(128,128,128,.22)}",
      "#runOut .bsl-table th{opacity:.7;font-weight:600}",
      "#runOut .bsl-wrap{overflow-x:auto}",
      "#runOut .bsl-tag{display:inline-block;padding:.05rem .45rem;border-radius:999px;font-size:.75rem;",
      "border:1px solid rgba(128,128,128,.4)}",
      "#runOut .bsl-tag[data-s=ok]{border-color:#3fa66a;color:#3fa66a}",
      "#runOut .bsl-tag[data-s=degraded],#runOut .bsl-tag[data-s=exhausted]{border-color:#d9a441;color:#c8912e}",
      "#runOut .bsl-tag[data-s=skipped]{opacity:.6}",
      "#runOut .bsl-tag[data-s=take]{border-color:#3fa66a;color:#3fa66a}",
      "#runOut .bsl-tag[data-s=maybe]{border-color:#d9a441;color:#c8912e}",
      "#runOut .bsl-tag[data-s=reject]{opacity:.6}",
      "#runOut .bsl-card{border:1px solid rgba(128,128,128,.28);border-radius:6px;padding:.6rem .8rem;margin:.5rem 0}",
      "#runOut .bsl-card-head{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap;font-weight:700}",
      "#runOut .bsl-meta{opacity:.75;font-size:.85rem;font-weight:400;margin-top:.25rem}",
      "#runOut .bsl-why{opacity:.9;line-height:1.45;border-left:2px solid rgba(128,128,128,.35);",
      "padding-left:.55rem;margin-top:.4rem}",
      "#runOut .bsl-acts{display:flex;gap:.4rem;flex-wrap:wrap;margin-top:.5rem}",
      "#runOut .bsl-mini{font:inherit;font-size:.8rem;padding:.25rem .6rem;cursor:pointer;",
      "border:1px solid rgba(128,128,128,.45);border-radius:4px;background:transparent;color:inherit}",
      "#runOut .bsl-mini:hover{background:rgba(128,128,128,.14)}",
      "#runOut .bsl-draft{margin-top:.5rem;padding:.6rem .7rem;white-space:pre-wrap;font-size:.86rem;",
      "border:1px dashed rgba(128,128,128,.4);border-radius:4px;background:rgba(128,128,128,.06)}",
      "#runOut .bsl-len{display:block;margin-top:.5rem;opacity:.6;font-size:.78rem}",
      "#runOut .bsl-empty{opacity:.65;font-style:italic}"
    ].join("");
    var style = document.createElement("style");
    style.id = "bsl-style";
    style.textContent = css;
    document.head.appendChild(style);
  }

  // --- каркас вывода --------------------------------------------------------

  function skeleton() {
    injectStyle();
    out.hidden = false;
    out.innerHTML =
      '<div class="bsl">' +
      '<div id="bsl-note-slot"></div>' +
      '<div class="bsl-status" id="bsl-status" data-state="running">' +
      '<span class="bsl-dot"></span><span id="bsl-status-text">Запускаю прогон…</span>' +
      '<span class="bsl-timer" id="bsl-timer"></span></div>' +
      '<div class="bsl-h">Журнал прогона</div>' +
      '<ol class="bsl-log" id="bsl-log"></ol>' +
      '<div id="bsl-final"></div>' +
      "</div>";
  }

  function note(text, kind) {
    var slot = el("bsl-note-slot");
    if (!slot) return;
    slot.innerHTML = '<p class="bsl-note" data-kind="' + (kind || "info") + '">' + text + "</p>";
  }

  function setStatus(stateName, text) {
    var box = el("bsl-status");
    var label = el("bsl-status-text");
    if (box) box.setAttribute("data-state", stateName);
    if (label) label.textContent = text;
  }

  function startTicker() {
    stopTicker();
    state.ticking = setInterval(function () {
      var t = el("bsl-timer");
      if (t) t.textContent = fmtElapsed(Date.now() - state.startedMs);
    }, 1000);
  }

  function stopTicker() {
    if (state.ticking) clearInterval(state.ticking);
    state.ticking = null;
  }

  // --- отрисовка ------------------------------------------------------------

  function appendEvents(events) {
    var log = el("bsl-log");
    if (!log || !events || !events.length) return;
    var atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    var chunk = "";
    for (var i = 0; i < events.length; i++) {
      var e = events[i] || {};
      var t = typeof e.t === "number" ? e.t.toFixed(1) + "с" : "";
      chunk +=
        '<li data-lvl="' + esc(e.level || "INFO") + '"><span class="bsl-t">[' + esc(t) + "]</span>" +
        esc(e.msg) + "</li>";
    }
    log.insertAdjacentHTML("beforeend", chunk);
    if (atBottom) log.scrollTop = log.scrollHeight;
  }

  function renderChannels(channels) {
    if (!channels || !channels.length) {
      return '<p class="bsl-empty">Каналы поиска в этом прогоне не зафиксированы.</p>';
    }
    var rows = channels
      .map(function (c) {
        var st = c.status || "?";
        return (
          "<tr><td><code>" + esc(c.name || "?") + "</code></td>" +
          '<td><span class="bsl-tag" data-s="' + esc(st) + '">' + esc(st) + "</span></td>" +
          "<td>" + (typeof c.found === "number" ? c.found : "—") + "</td>" +
          "<td>" + (typeof c.items_used === "number" ? c.items_used : "—") + "</td>" +
          "<td>" + (c.reason ? esc(c.reason) : "—") + "</td></tr>"
        );
      })
      .join("");
    return (
      '<div class="bsl-wrap"><table class="bsl-table"><thead><tr>' +
      "<th>Канал</th><th>Статус</th><th>Найдено</th><th>Оплачено</th><th>Причина</th>" +
      "</tr></thead><tbody>" + rows + "</tbody></table></div>"
    );
  }

  function renderBudget(summary, budget) {
    var parts = [];
    if (summary && typeof summary.apify_spent_usd === "number") {
      parts.push("прогон израсходовал $" + summary.apify_spent_usd.toFixed(3));
    }
    if (summary && typeof summary.apify_items_used === "number") {
      parts.push(
        summary.apify_items_used +
          (typeof summary.apify_items_limit === "number" ? " из " + summary.apify_items_limit : "") +
          " оплачиваемых результатов Apify"
      );
    }
    if (budget && typeof budget.spent_usd === "number") {
      parts.push(
        "всего за месяц $" + budget.spent_usd.toFixed(2) +
          (typeof budget.limit_usd === "number" ? " из $" + budget.limit_usd.toFixed(2) : "")
      );
    }
    if (budget && typeof budget.runs_today === "number") {
      parts.push("живых прогонов сегодня " + budget.runs_today + " из " + budget.runs_per_day);
    }
    if (!parts.length) return '<p class="bsl-empty">Бюджет в этом прогоне не зафиксирован.</p>';
    return '<p class="bsl-meta">' + esc(parts.join(" · ")) + "</p>";
  }

  function renderSummary(summary) {
    if (!summary) return "";
    var pairs = [
      ["эталонов в таблице", summary.seed_refs],
      ["в карантине", summary.seed_quarantined],
      ["предложено", summary.proposed],
      ["подтверждено", summary.confirmed],
      ["не подтвердилось", summary.unverified],
      ["отклонено", summary.rejected],
      ["оценено", summary.scored],
      ["исправлено кодом", summary.corrected],
      ["писем", summary.offers]
    ];
    var line = pairs
      .filter(function (p) {
        return typeof p[1] === "number";
      })
      .map(function (p) {
        return p[0] + ": " + p[1];
      })
      .join(" · ");
    return line ? '<p class="bsl-meta">' + esc(line) + "</p>" : "";
  }

  function renderCandidates(candidates) {
    if (!candidates || !candidates.length) {
      return '<p class="bsl-empty">Подтверждённых кандидатов в этом прогоне нет.</p>';
    }
    return candidates
      .map(function (c) {
        var verdict = c.code_verdict || c.model_verdict;
        var head =
          '<div class="bsl-card-head"><span>' + esc(c.handle || "?") + "</span>" +
          (verdict ? '<span class="bsl-tag" data-s="' + esc(verdict) + '">' + esc(verdict) + "</span>" : "") +
          (c.corrected ? '<span class="bsl-tag">поправлено кодом</span>' : "") +
          "</div>";
        var meta = [];
        if (c.platform) meta.push(esc(c.platform));
        if (c.source) meta.push("канал: " + esc(c.source));
        if (typeof c.followers === "number") meta.push(c.followers.toLocaleString("ru-RU") + " подписчиков");
        if (typeof c.er === "number") meta.push("ER " + (c.er * 100).toFixed(1) + "%");
        if (typeof c.code_total === "number") meta.push("балл " + c.code_total);
        if (typeof c.posts_sample === "number") meta.push("постов в выборке " + c.posts_sample);
        var axes = "";
        if (c.axes) {
          var keys = ["visual", "delivery", "topics", "audience", "metrics"];
          var got = keys
            .filter(function (k) {
              return c.axes[k];
            })
            .map(function (k) {
              return k + " " + c.axes[k].score;
            });
          if (got.length) axes = '<div class="bsl-meta">' + esc(got.join(" · ")) + "</div>";
        }
        var url = c.url
          ? '<div class="bsl-meta"><a href="' + esc(c.url) + '" target="_blank" rel="noopener">' + esc(c.url) + "</a></div>"
          : "";
        // Отказ — такой же результат работы, как и письмо: показываем, почему
        // кандидат получил свой вердикт, и отдельно — почему ему не написали.
        var why = c.verdict_reason
          ? '<div class="bsl-meta bsl-why">' + esc(c.verdict_reason) + "</div>"
          : "";
        var flags = "";
        if (c.red_flags && c.red_flags.length) {
          flags =
            '<div class="bsl-meta bsl-why">красные флаги: ' +
            esc(c.red_flags.join("; ")) +
            "</div>";
        }
        var noOffer = c.offer_skipped
          ? '<div class="bsl-meta bsl-why">письмо не написано: ' + esc(c.offer_skipped) + "</div>"
          : "";
        return (
          '<div class="bsl-card">' + head +
          '<div class="bsl-meta">' + meta.join(" · ") + "</div>" + axes + why + flags + noOffer + url +
          "</div>"
        );
      })
      .join("");
  }

  function renderOffers(offers) {
    state.offers = offers || [];
    if (!offers || !offers.length) {
      return '<p class="bsl-empty">Черновиков писем в этом прогоне нет.</p>';
    }
    return offers
      .map(function (o, i) {
        var body = o.body || "";
        var len = typeof o.char_count === "number" ? o.char_count : body.length;
        var limitText = typeof o.limit === "number" ? " / лимит " + o.limit : "";
        var head = [];
        if (o.platform) head.push(esc(o.platform));
        if (o.variant) head.push(esc(o.variant));
        if (typeof o.attempts === "number") head.push("попыток " + o.attempts);
        return (
          '<div class="bsl-card">' +
          '<div class="bsl-card-head"><span>' + esc(o.handle || "?") + "</span>" +
          '<span class="bsl-meta">' + head.join(" · ") + "</span></div>" +
          (o.subject ? '<div class="bsl-meta">Тема: ' + esc(o.subject) + "</div>" : "") +
          '<div class="bsl-acts">' +
          '<button type="button" class="bsl-mini" data-act="toggle" data-i="' + i + '">Показать черновик</button>' +
          '<button type="button" class="bsl-mini" data-act="copy" data-i="' + i + '">Скопировать</button>' +
          "</div>" +
          '<div class="bsl-draft" id="bsl-draft-' + i + '" hidden>' + esc(body) +
          '<span class="bsl-len">' + len + " символов" + esc(limitText) + "</span></div>" +
          "</div>"
        );
      })
      .join("");
  }

  function renderFinal(data, budget) {
    var box = el("bsl-final");
    if (!box) return;
    var html = "";
    html += '<div class="bsl-h">Итог прогона</div>' + renderSummary(data.summary);
    html += '<div class="bsl-h">Каналы поиска</div>' + renderChannels(data.channels);
    html += '<div class="bsl-h">Бюджет</div>' + renderBudget(data.summary, budget);
    html += '<div class="bsl-h">Кандидаты</div>' + renderCandidates(data.candidates);
    html += '<div class="bsl-h">Черновики писем</div>' + renderOffers(data.offers);
    box.innerHTML = html;
  }

  // --- запасной путь: записанный журнал ------------------------------------

  function showReplay(reasonHtml) {
    skeleton();
    note(reasonHtml, "warn");
    setStatus("done", "Журнал последнего прогона");
    var log = el("bsl-log");
    if (log) log.innerHTML = '<li>Загружаю журнал…</li>';
    fetch(REPLAY_URL, { cache: "no-store" })
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (data) {
        if (log) log.innerHTML = "";
        appendEvents(data.events || []);
        renderFinal(data, null);
      })
      .catch(function () {
        if (log) log.innerHTML = "";
        note(
          reasonHtml +
            "<br>Записанный журнал (<code>run-replay.json</code>) тоже не загрузился. " +
            "Если страница открыта прямо из файловой системы — поднимите локальный сервер: " +
            "<code>python3 -m http.server -d site 8080</code>.",
          "err"
        );
        setStatus("failed", "Показать нечего");
      });
    releaseButton();
  }

  // --- опрос живого прогона -------------------------------------------------

  function stopPolling() {
    if (state.polling) clearTimeout(state.polling);
    state.polling = null;
  }

  function schedulePoll() {
    stopPolling();
    state.polling = setTimeout(poll, POLL_MS);
  }

  function poll() {
    if (!state.runId) return;
    fetch(API_RUN + "/" + encodeURIComponent(state.runId) + "?since=" + state.since, { cache: "no-store" })
      .then(function (r) {
        return r.json().then(function (data) {
          data.__http = r.status;
          return data;
        });
      })
      .then(function (data) {
        if (data.__http === 404) {
          finish("failed", data.error || "Прогон потерян: сервис перезапускался.");
          return;
        }
        appendEvents(data.events || []);
        if (typeof data.events_total === "number") state.since = data.events_total;

        if (data.status === "running") {
          setStatus("running", "Прогон идёт — обычно около 10 минут");
          schedulePoll();
          return;
        }
        if (data.status === "failed") {
          renderFinal(data, data.budget);
          finish("failed", data.error || "Прогон завершился с ошибкой.");
          return;
        }
        renderFinal(data, data.budget);
        finish("done", null);
      })
      .catch(function () {
        // Разрыв связи не повод бросать десятиминутный прогон — пробуем снова.
        setStatus("running", "Связь с сервером потерялась, переподключаюсь…");
        schedulePoll();
      });
  }

  function finish(stateName, errorText) {
    stopPolling();
    stopTicker();
    state.finished = true;
    try {
      localStorage.removeItem(STORE_KEY);
    } catch (e) {}
    if (stateName === "failed") {
      setStatus("failed", "Прогон не удался");
      note(esc(errorText || "Прогон завершился с ошибкой."), "err");
    } else {
      setStatus("done", "Прогон завершён за " + fmtElapsed(Date.now() - state.startedMs));
    }
    releaseButton();
  }

  function attach(runId, opts) {
    state.runId = runId;
    state.since = 0;
    state.finished = false;
    state.startedMs = (opts && opts.startedMs) || Date.now();
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify({ id: runId, ts: Date.now() }));
    } catch (e) {}
    setStatus("running", "Прогон идёт — обычно около 10 минут");
    startTicker();
    poll();
  }

  // --- кнопка ---------------------------------------------------------------

  var btnLabel = btn.textContent;

  function lockButton() {
    btnLabel = btn.disabled ? btnLabel : btn.textContent;
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    btn.textContent = "Прогон идёт…";
  }

  function releaseButton() {
    btn.disabled = false;
    btn.removeAttribute("aria-busy");
    btn.textContent = btnLabel;
  }

  function startRun() {
    skeleton();
    lockButton();
    state.startedMs = Date.now();
    startTicker();
    note(
      "Это <strong>настоящий прогон</strong>, а не запись: страница ждёт живой пайплайн — " +
        "таблица эталонов, портрет, поиск кандидатов, проверка, оценка, письма. " +
        "Занимает около 10 минут, журнал появляется по мере работы.",
      "info"
    );

    fetch(API_RUN, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })
      .then(function (r) {
        return r.json().then(function (data) {
          data.__http = r.status;
          return data;
        });
      })
      .then(function (data) {
        if (data.__http === 200 && data.run_id) {
          attach(data.run_id, null);
          return;
        }
        if (data.__http === 429 && data.reason === "busy" && data.run_id) {
          note(
            esc(data.error || "Прогон уже идёт.") +
              " Одновременно выполняется только один прогон — подключаюсь к текущему.",
            "warn"
          );
          attach(data.run_id, null);
          return;
        }
        // Бюджет исчерпан или суточный потолок — честно говорим и показываем
        // записанный журнал последнего прогона.
        stopTicker();
        showReplay(esc(data.error || "Живой прогон сейчас недоступен."));
      })
      .catch(function () {
        stopTicker();
        showReplay(
          "Сервис живого прогона недоступен — страница открыта локально или бэкенд не запущен. " +
            "Показываю журнал последнего настоящего прогона."
        );
      });
  }

  btn.addEventListener("click", function () {
    if (btn.disabled) return;
    startRun();
  });

  // Клики внутри вывода: показать/скрыть черновик и скопировать его в буфер.
  // Никакого mailto: — письма отправляет человек, инструмент только готовит.
  out.addEventListener("click", function (ev) {
    var b = ev.target && ev.target.closest ? ev.target.closest(".bsl-mini") : null;
    if (!b) return;
    var i = b.getAttribute("data-i");
    var draft = el("bsl-draft-" + i);
    if (!draft) return;

    if (b.getAttribute("data-act") === "toggle") {
      draft.hidden = !draft.hidden;
      b.textContent = draft.hidden ? "Показать черновик" : "Скрыть черновик";
      return;
    }

    var offer = state.offers[Number(i)] || {};
    var text = offer.body || "";
    if (offer.subject) text = offer.subject + "\n\n" + text;
    var done = function (ok) {
      b.textContent = ok ? "Скопировано" : "Не вышло";
      setTimeout(function () {
        b.textContent = "Скопировать";
      }, 1600);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(
        function () {
          done(true);
        },
        function () {
          done(false);
        }
      );
    } else {
      done(false);
    }
  });

  // Перезагрузили страницу посреди десятиминутного прогона — подхватываем его,
  // а не заставляем платить за второй.
  (function resume() {
    var saved = null;
    try {
      saved = JSON.parse(localStorage.getItem(STORE_KEY) || "null");
    } catch (e) {}
    if (!saved || !saved.id || Date.now() - saved.ts > RESUME_WINDOW_MS) return;
    fetch(API_RUN + "/" + encodeURIComponent(saved.id) + "?since=0", { cache: "no-store" })
      .then(function (r) {
        return r.ok ? r.json() : null;
      })
      .then(function (data) {
        if (!data || data.status !== "running") {
          try {
            localStorage.removeItem(STORE_KEY);
          } catch (e) {}
          return;
        }
        skeleton();
        lockButton();
        note("Прогон, запущенный до перезагрузки страницы, ещё идёт — продолжаю показывать его.", "info");
        attach(saved.id, { startedMs: Date.now() - (data.elapsed_sec || 0) * 1000 });
      })
      .catch(function () {});
  })();
})();
