// Light / dark switch shared by every page. Load it in <head> (no defer) so the saved theme applies before the
// page paints. The first visit follows the device setting; a click flips it and remembers it on this device.
(function () {
  var KEY = "ksa_theme", root = document.documentElement;
  function saved() { try { return localStorage.getItem(KEY); } catch (_) { return null; } }
  function current() {
    return root.dataset.theme || (window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  }
  var s = saved();
  if (s === "light" || s === "dark") root.dataset.theme = s;
  function label(btn) {
    var dark = current() === "dark";
    btn.textContent = dark ? "\u2600" : "\u263E";             // sun in dark mode, moon in light mode
    btn.title = dark ? "Light mode" : "Dark mode";
    btn.setAttribute("aria-label", btn.title);
  }
  document.addEventListener("DOMContentLoaded", function () {
    var btn = document.createElement("button");
    btn.type = "button"; btn.id = "theme"; btn.className = "ghost theme-btn";
    label(btn);
    btn.onclick = function () {
      root.dataset.theme = current() === "dark" ? "light" : "dark";
      try { localStorage.setItem(KEY, root.dataset.theme); } catch (_) {}
      label(btn);
    };
    var header = document.querySelector("header");
    if (header) (header.lastElementChild || header).appendChild(btn);
  });
})();
