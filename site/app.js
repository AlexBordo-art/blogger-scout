(function () {
  var root = document.documentElement;
  var STORAGE_KEY = "bordo-theme";

  // Начальная тема — сохранённый выбор побеждает, иначе день
  try {
    var saved = localStorage.getItem(STORAGE_KEY);
    if (saved === "night" || saved === "day") {
      root.setAttribute("data-theme", saved);
    }
  } catch (e) {}

  var btn = document.getElementById("themeToggle");
  function syncBtn() {
    var isNight = root.getAttribute("data-theme") === "night";
    btn.setAttribute("aria-pressed", isNight ? "true" : "false");
  }
  syncBtn();

  btn.addEventListener("click", function () {
    var next = root.getAttribute("data-theme") === "night" ? "day" : "night";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem(STORAGE_KEY, next); } catch (e) {}
    syncBtn();
  });

  // Московские часы (Europe/Moscow, UTC+3, без перехода на летнее время)
  var clock = document.getElementById("clock");
  var fmt;
  try {
    fmt = new Intl.DateTimeFormat("ru-RU", {
      timeZone: "Europe/Moscow",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false
    });
  } catch (e) {}

  function pad(n) { return n < 10 ? "0" + n : "" + n; }

  function tick() {
    var hh, mm, ss;
    if (fmt) {
      var parts = fmt.formatToParts(new Date());
      var map = {};
      for (var i = 0; i < parts.length; i++) map[parts[i].type] = parts[i].value;
      hh = map.hour; mm = map.minute; ss = map.second;
    } else {
      var d = new Date(Date.now() + 3 * 3600 * 1000);
      hh = pad(d.getUTCHours()); mm = pad(d.getUTCMinutes()); ss = pad(d.getUTCSeconds());
    }
    clock.innerHTML = hh + '<span class="sep">:</span>' + mm + '<span class="sep">:</span>' + ss;
  }
  tick();
  setInterval(tick, 1000);
})();

(function () {
  // Раскрывающиеся блоки — прогрессивное улучшение поверх нативных
  // details/summary. Без этого скрипта страница всё равно работает:
  // ссылка на #id просто приводит к свёрнутому блоку, который открывается
  // кликом. Со скриптом — переход по навигации сразу открывает блок
  // и подскролливает к его заголовку.
  function openTarget() {
    var hash = window.location.hash;
    if (!hash || hash.length < 2) return;
    var el = document.getElementById(hash.slice(1));
    if (!el) return;
    var details = el.closest ? el.closest("details.disclose") : null;
    if (details && !details.open) {
      details.open = true;
    }
  }

  window.addEventListener("hashchange", openTarget);
  openTarget();

  document.addEventListener("click", function (ev) {
    var link = ev.target.closest ? ev.target.closest('a[href^="#"]') : null;
    if (!link) return;
    var id = link.getAttribute("href").slice(1);
    var el = document.getElementById(id);
    if (!el) return;
    var details = el.closest ? el.closest("details.disclose") : null;
    if (details && !details.open) {
      details.open = true;
    }
  });
})();
