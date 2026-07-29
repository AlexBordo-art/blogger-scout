/*
 * replay.js — проигрывает ЗАПИСАННЫЙ боевой прогон, без единого сетевого
 * вызова во время просмотра. Кнопка #replayBtn не запускает пайплайн:
 * живой запуск для каждого посетителя стоил бы денег Apify и означал бы
 * держать ключ Gemini доступным по HTTP — на статической странице так
 * делать нельзя. Вместо этого читаем один раз site/run-replay.json,
 * собранный офлайн scripts/build_replay.py из настоящего прогона, и
 * рисуем из него журнал, каналы поиска, кандидатов и черновики писем.
 *
 * Контракт run-replay.json (все поля не обязательны — верстка не падает
 * на отсутствующих):
 *   meta:     { run_started_at?, duration_sec?, dry_run?, platforms? }
 *   summary:  { seed_refs?, seed_quarantined?, proposed?, confirmed?,
 *               unverified?, rejected?, filtered?, channels_used?,
 *               channels_total?, apify_spent_usd?, apify_limit_usd?,
 *               apify_items_used?, apify_items_limit?, scored, corrected,
 *               offers }
 *   channels: [{ name, status: "ok"|"degraded"|"exhausted"|"skipped",
 *                found?, reason?, items_used? }]
 *   events:   [{ t, level: "info"|"success"|"warn"|"error", msg, logger? }]
 *   candidates: [{ handle, platform, url?, followers?, er?, source?,
 *                  code_total?, code_verdict?, model_verdict?, corrected }]
 *   offers:   [{ handle, platform, variant?, subject?, body, char_count?,
 *                limit?, attempts? }]
 *
 * app.js этот файл не трогает и им не затрагивается — разные обработчики,
 * разные элементы.
 */
(function () {
  "use strict";

  var DATA_URL = "run-replay.json";
  var btn = document.getElementById("replayBtn");
  var out = document.getElementById("replayOut");
  if (!btn || !out) return;

  var dataPromise = null;
  var rendered = false;

  function fetchData() {
    if (dataPromise) return dataPromise;
    dataPromise = fetch(DATA_URL, { cache: "no-store" })
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .catch(function (err) {
        console.warn("replay.js: run-replay.json не загрузился —", err);
        return null;
      });
    return dataPromise;
  }

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function num(v, fallback) {
    return typeof v === "number" && !isNaN(v) ? v : fallback;
  }

  // --- живые плейсхолдеры в блоке "Прогон" — заполняются сразу при
  // загрузке страницы, не дожидаясь клика по кнопке ---
  function fillLiveStats(data) {
    var s = (data && data.summary) || {};
    var set = function (id, text) {
      var el = document.getElementById(id);
      if (el && text !== undefined && text !== null && text !== "") el.textContent = text;
    };
    if (typeof s.confirmed === "number") set("lr-confirmed", s.confirmed);
    if (typeof s.offers === "number") set("lr-offers", s.offers);
    if (typeof s.apify_spent_usd === "number") {
      var limit = typeof s.apify_limit_usd === "number" ? " из $" + s.apify_limit_usd.toFixed(2) : "";
      set("lr-apify-spend", "$" + s.apify_spent_usd.toFixed(2) + limit);
    }
    if (typeof s.confirmed === "number") {
      set("lr-status", s.confirmed > 0 ? "проведён, кандидаты найдены" : "проведён, 0 подтверждено");
    }
  }

  // --- статус каналов: ok/degraded/exhausted/skipped -> текстовая метка + класс ---
  var STATUS_LABEL = { ok: "ok", degraded: "degraded", exhausted: "exhausted", skipped: "skipped" };
  var STATUS_CLASS = { ok: "sev-hi", degraded: "sev-mid", exhausted: "sev-mid", skipped: "sev-low" };

  function renderChannels(channels) {
    if (!channels || !channels.length) {
      return '<p class="replay-empty">Каналы поиска не зафиксированы в этом прогоне.</p>';
    }
    var rows = channels.map(function (c) {
      var status = c.status || "?";
      var cls = STATUS_CLASS[status] || "sev-mid";
      var label = STATUS_LABEL[status] || status;
      var found = typeof c.found === "number" ? c.found : "—";
      var reason = c.reason ? esc(c.reason) : "—";
      return (
        "<tr><td><code>" + esc(c.name || "?") + "</code></td>" +
        '<td><span class="sev ' + cls + '">' + esc(label) + "</span></td>" +
        '<td class="num">' + found + "</td>" +
        "<td>" + reason + "</td></tr>"
      );
    }).join("");
    return (
      '<div class="table-wrap"><table class="dtable">' +
      "<thead><tr><th>Канал</th><th>Статус</th><th>Найдено</th><th>Причина</th></tr></thead>" +
      "<tbody>" + rows + "</tbody></table></div>"
    );
  }

  function renderBudget(summary) {
    summary = summary || {};
    var spent = summary.apify_spent_usd;
    var limit = summary.apify_limit_usd;
    var items = summary.apify_items_used;
    var itemsLimit = summary.apify_items_limit;
    if (spent == null && items == null) {
      return '<p class="replay-empty">Бюджет Apify не зафиксирован в этом прогоне.</p>';
    }
    var parts = [];
    if (typeof spent === "number") {
      parts.push(
        "$" + spent.toFixed(3) + (typeof limit === "number" ? " из $" + limit.toFixed(2) : "") + " потрачено"
      );
    }
    if (typeof items === "number") {
      parts.push(items + (typeof itemsLimit === "number" ? " из " + itemsLimit : "") + " результатов Apify");
    }
    return '<p class="replay-note">' + esc(parts.join(" · ")) + "</p>";
  }

  var VERDICT_CLASS = { take: "sev-hi", maybe: "sev-mid", reject: "sev-low", quarantine: "sev-low" };

  function renderCandidates(candidates) {
    if (!candidates || !candidates.length) {
      return '<p class="replay-empty">Подтверждённых кандидатов в этом прогоне нет.</p>';
    }
    return candidates.map(function (c) {
      var verdict = c.code_verdict || c.model_verdict;
      var verdictHtml = verdict
        ? '<span class="sev ' + (VERDICT_CLASS[verdict] || "sev-mid") + '">' + esc(verdict) + "</span>"
        : "";
      var meta = [];
      if (c.platform) meta.push(esc(c.platform));
      if (typeof c.followers === "number") meta.push(c.followers.toLocaleString("ru-RU") + " подписчиков");
      if (c.source) meta.push("канал: " + esc(c.source));
      if (typeof c.code_total === "number") meta.push("балл " + c.code_total);
      return (
        '<div class="replay-card">' +
        '<div class="replay-card-head"><span class="replay-handle">' +
        esc(c.handle || "?") + "</span>" + verdictHtml + "</div>" +
        '<div class="replay-meta">' + meta.join(" · ") + "</div>" +
        "</div>"
      );
    }).join("");
  }

  function renderOffers(offers) {
    if (!offers || !offers.length) {
      return '<p class="replay-empty">Черновиков писем в этом прогоне нет.</p>';
    }
    return offers.map(function (o, i) {
      var body = o.body || "";
      var len = num(o.char_count, body.length);
      var limitText = typeof o.limit === "number" ? " / лимит " + o.limit : "";
      return (
        '<div class="replay-card">' +
        '<div class="replay-card-head"><span class="replay-handle">' + esc(o.handle || "?") +
        "</span><span class=\"replay-meta\">" + esc(o.platform || "") + "</span></div>" +
        '<div class="replay-actions">' +
        '<button type="button" class="replay-mini-btn" data-act="toggle-draft" data-i="' + i + '">Показать черновик</button>' +
        '<button type="button" class="replay-mini-btn" data-act="copy-draft" data-i="' + i + '">Скопировать</button>' +
        "</div>" +
        '<div class="replay-draft" id="replay-draft-' + i + '" hidden>' +
        esc(body) +
        '<span class="replay-draft-len">' + len + " символов" + esc(limitText) + "</span>" +
        "</div>" +
        "</div>"
      );
    }).join("");
  }

  var LEVEL_CLASS = { info: "rl-warn", success: "rl-ok", warn: "rl-warn", error: "rl-err" };

  function renderLog(events) {
    if (!events || !events.length) {
      return '<p class="replay-empty">Журнал прогона пуст.</p>';
    }
    var items = events.map(function (e) {
      var t = typeof e.t === "number" ? e.t.toFixed(1) + "с" : "";
      var cls = LEVEL_CLASS[e.level] || "rl-warn";
      return '<li class="rl ' + cls + '"><span class="lt">[' + esc(t) + "]</span> " + esc(e.msg) + "</li>";
    });
    return '<ul class="replay-log">' + items.join("") + "</ul>";
  }

  function render(data) {
    if (!data) {
      out.innerHTML =
        '<p class="replay-note">Журнал прогона (site/run-replay.json) не загрузился. ' +
        "Если страница открыта напрямую из файловой системы — поднимите локальный сервер " +
        "(например, <code>python3 -m http.server -d site 8080</code>) и обновите её.</p>";
      return;
    }
    var meta = data.meta || {};
    var summary = data.summary || {};

    var metaLine = [];
    if (meta.run_started_at) metaLine.push("начат " + esc(meta.run_started_at));
    if (typeof meta.duration_sec === "number") metaLine.push("длительность " + meta.duration_sec + " с");
    if (meta.dry_run) metaLine.push("dry-run");

    var html = "";
    html +=
      '<p class="replay-note"><strong>Это не живой запуск.</strong> Кнопка воспроизводит журнал ' +
      "настоящего прогона, записанный заранее: живой вызов на каждого посетителя страницы означал бы " +
      "тратить бюджет Apify и держать ключ Gemini доступным прямо из браузера. " +
      (metaLine.length ? esc(metaLine.join(" · ")) : "") +
      "</p>";

    html += "<h4>Журнал прогона</h4>" + renderLog(data.events);
    html += "<h4>Каналы поиска</h4>" + renderChannels(data.channels);
    html += "<h4>Бюджет Apify</h4>" + renderBudget(summary);
    html += "<h4>Кандидаты</h4>" + renderCandidates(data.candidates);
    html += "<h4>Черновики писем</h4>" + renderOffers(data.offers);

    out.innerHTML = html;
  }

  // Делегирование кликов внутри #replayOut — "Показать черновик" / "Скопировать".
  out.addEventListener("click", function (ev) {
    var b = ev.target.closest ? ev.target.closest(".replay-mini-btn") : null;
    if (!b) return;
    var i = b.getAttribute("data-i");
    var act = b.getAttribute("data-act");
    var draft = document.getElementById("replay-draft-" + i);
    if (act === "toggle-draft" && draft) {
      draft.hidden = !draft.hidden;
      b.textContent = draft.hidden ? "Показать черновик" : "Скрыть черновик";
      return;
    }
    if (act === "copy-draft" && draft) {
      var text = draft.textContent.replace(/\s*\d+\s*символов.*$/, "").trim();
      var done = function (ok) {
        b.setAttribute("data-copied", ok ? "1" : "0");
        var prev = b.textContent;
        b.textContent = ok ? "Скопировано" : "Не вышло";
        setTimeout(function () {
          b.textContent = prev === "Скопировано" || prev === "Не вышло" ? "Скопировать" : prev;
          b.removeAttribute("data-copied");
        }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(false); });
      } else {
        done(false);
      }
    }
  });

  btn.addEventListener("click", function () {
    var expanded = btn.getAttribute("aria-expanded") === "true";
    if (expanded) {
      out.hidden = true;
      btn.setAttribute("aria-expanded", "false");
      return;
    }
    btn.setAttribute("aria-expanded", "true");
    out.hidden = false;
    if (!rendered) {
      out.innerHTML = '<p class="replay-empty">Загрузка журнала…</p>';
      fetchData().then(function (data) {
        rendered = true;
        render(data);
      });
    }
  });

  // Живые плейсхолдеры в блоке "Прогон" — не ждут клика по кнопке.
  fetchData().then(fillLiveStats);
})();
