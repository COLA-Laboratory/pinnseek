/* The reuse animation under the replay: predictions of the KF design retrained for five new conditions,
   t = 0 ... 0.75 in 76 frames played in step on every tile, neighbouring frames blended, looping while in view. */
(function () {
  var root = document.getElementById("pfh-rx");
  if (!root || !root.querySelector(".pfh-rx-tile canvas")) return;   // still fields: nothing to play
  var N = +root.getAttribute("data-frames"), COLS = +root.getAttribute("data-cols"), TS = JSON.parse(root.getAttribute("data-t"));
  var FRAME_MS = 90, HOLD_MS = 1400, reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  var tiles = [].map.call(root.querySelectorAll(".pfh-rx-tile"), function (d) {
    var c = d.querySelector("canvas"), img = new Image();
    var t = { c: c, g: c.getContext("2d"), img: img, ok: false };
    img.onload = function () { t.ok = true; draw(T); };
    if (d.getAttribute("data-src")) img.src = d.getAttribute("data-src");   // no source: a blank tile
    return t;
  });
  var tTxt = document.getElementById("pfh-rx-t"), fill = document.getElementById("pfh-rx-fill");
  var T = reduce ? (N - 1) * FRAME_MS : 0, last = null, inView = false, hold = 0;
  function draw(T) {
    var x = Math.min(T / FRAME_MS, N - 1), i = Math.floor(x), f = x - i, j = Math.min(i + 1, N - 1);
    tiles.forEach(function (t) {
      if (!t.ok) return;
      var w = t.c.width, s = t.img.width / COLS;
      t.g.globalAlpha = 1; t.g.drawImage(t.img, (i % COLS) * s, Math.floor(i / COLS) * s, s, s, 0, 0, w, w);
      if (f > 0.01) { t.g.globalAlpha = f; t.g.drawImage(t.img, (j % COLS) * s, Math.floor(j / COLS) * s, s, s, 0, 0, w, w); }
    });
    if (tTxt) tTxt.textContent = TS[f > 0.5 ? j : i].toFixed(2);   // the readout was removed from the panel
    fill.style.width = (100 * x / (N - 1)).toFixed(2) + "%";
  }
  function tick(now) {
    if (!inView) { last = null; return; }
    var dt = last == null ? 0 : Math.min(now - last, 100); last = now;
    var END = (N - 1) * FRAME_MS;
    if (T < END) T = Math.min(END, T + dt);
    else if ((hold += dt) > HOLD_MS) { T = 0; hold = 0; }
    draw(T);
    requestAnimationFrame(tick);
  }
  draw(T);
  window.kfReuse = { restart: function () { T = 0; hold = 0; draw(T); } };
  if (reduce) return;
  new IntersectionObserver(function (es) {
    var v = es[0].isIntersecting;
    if (v && !inView) { inView = true; requestAnimationFrame(tick); }
    inView = v;
  }, { threshold: 0.2 }).observe(root);
})();

/* Wide screens, scrolling down from the top: the replay stays pinned in view while the page scrolls on; its best solver
   flies out, forms the solver card, fans out to the five reuse fields, and the replay settles back above the panel. It plays
   once each time the page is opened, and once for certain: after it has been seen to its end the two stay stacked for good,
   as on narrow screens and with reduced motion; a play that was jumped over is still due from the top. */
(function () {
  var pin = document.getElementById("pfh-pin"), stage = document.getElementById("pfh-pin-stage");
  if (!pin || !stage) return;
  // every refresh starts from the top, so the play runs again as the page is scrolled down;
  // following a link to a section (#...) still lands on that section
  var nav = performance.getEntriesByType && performance.getEntriesByType("navigation")[0];
  var reload = nav ? nav.type === "reload" : (performance.navigation && performance.navigation.type === 1);
  if ("scrollRestoration" in history) history.scrollRestoration = "manual";
  if (reload || !location.hash) {
    if (reload && location.hash) history.replaceState(null, "", location.pathname + location.search);
    scrollTo(0, 0);
    var moved = false;                                       // a visitor who scrolls while the page still loads is not pulled back
    ["wheel", "touchstart", "pointerdown", "keydown"].forEach(function (e) { addEventListener(e, function () { moved = true; }, { passive: true, once: true }); });
    addEventListener("load", function () { if (!moved) scrollTo(0, 0); });
  }
  var loop = stage.querySelector(".pfh-hero-loop"), rx = stage.querySelector(".pfh-pin-rx");
  var mq = matchMedia("(min-width: 901px) and (min-height: 610px) and (prefers-reduced-motion: no-preference)");
  var DIST = 3, on = false, shown = false, done = false, played = false, began = 0, seenTop = false, lastP = 0, GAP = 16;                 // scroll distance of the pinned part, in viewport heights
  var panel = rx.querySelector(".pfh-rx"), solver = rx.querySelector(".pfh-rx-solver"), revealed = false;
  // the hand-over is drawn by four elements over the stage: the box of the incumbent (ghost), its title (w1, w2) and
  // the pill of the title. Each ends exactly on its counterpart in the solver card, which then takes over.
  function mk(cls, html) { var d = document.createElement("div"); d.className = cls; d.setAttribute("aria-hidden", "true"); d.innerHTML = html || ""; stage.appendChild(d); return d; }
  var ghost = mk("pfh-rx-ghost"), pill = mk("pfh-rx-gpill"), w1 = mk("pfh-rx-gword", "Best"),
      w2 = mk("pfh-rx-gword", "discovered PINN solver"), over4 = [ghost, pill, w1, w2];
  var svg = solver && solver.querySelector("svg"), sCard = svg && svg.querySelector(":scope > rect"),
      sPill = svg && svg.querySelector(".kfs-badge rect"), sText = svg && svg.querySelector(".kfs-badge text"), FS = 30;   // FS: font size of the words
  function clamp(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
  function ease(v) { return v * v * (3 - 2 * v); }
  function layout() {
    pin.classList.remove("on"); loop.style.cssText = ""; rx.style.cssText = "";
    GAP = panel.getBoundingClientRect().top - loop.getBoundingClientRect().bottom;   // the stacked layout the play ends in
    on = mq.matches && !done;
    pin.classList.toggle("on", on);
    if (!on) { pin.style.height = ""; stage.style.top = ""; loop.style.cssText = ""; rx.style.cssText = ""; if (panel) panel.style.cssText = "";
               over4.forEach(function (d) { d.style.cssText = ""; }); if (solver) solver.classList.remove("reveal", "fx"); return; }
    var h = stage.offsetHeight, vh = innerHeight, head = 64;
    pin.style.height = (h + DIST * vh) + "px";
    // centred, but never below the place the stage has at the top of the page: on a tall window the play would start scrolled past
    stage.style.top = Math.min(Math.max(head + 8, head + (vh - head - h) / 2), pin.getBoundingClientRect().top + scrollY) + "px";
    target = ps = clamp(progress()); frame(); if (on) render(ps);   // frame() may have ended the play
  }
  function mix(a, b, e) { return a + (b - a) * e; }
  function seg(p, a, b) { return clamp((p - a) / (b - a)); }
  function smooth(v) { return v * v * v * (v * (6 * v - 15) + 10); }
  function place(d, x, y, w, h) { d.style.width = w.toFixed(2) + "px"; d.style.height = h.toFixed(2) + "px"; d.style.transform = "translate(" + x.toFixed(2) + "px," + y.toFixed(2) + "px)"; }
  function word(d, x, yc, size, op, col) {                   // left edge, vertical centre, font size
    d.style.transform = "translate(" + x.toFixed(2) + "px," + yc.toFixed(2) + "px) scale(" + (size / FS).toFixed(4) + ") translateY(-50%)";
    d.style.opacity = op.toFixed(3); if (col) d.style.color = col;
  }
  /* g: the incumbent box flies to the middle; w: it opens to both sides, "Best" -> "Best discovered PINN solver";
     m: the line rises as it is and becomes the title pill, the box the solver card under it; o: the overlay gives way to the card */
  function morph(p, o) {
    var from = stage.querySelector(".ka-inc"), up = seg(p, 0.02, 0.05);
    if (!from || !svg || up <= 0 || o >= 1) { over4.forEach(function (d) { d.style.opacity = 0; }); return; }
    var g = smooth(seg(p, 0.035, 0.17)), w = smooth(seg(p, 0.12, 0.225)), m = smooth(seg(p, 0.27, 0.40));
    var S = stage.getBoundingClientRect(), A = from.getBoundingClientRect(), B = sCard.getBoundingClientRect(), R = panel.getBoundingClientRect();
    var gap = FS * 0.28, L1 = w1.offsetWidth, L2 = w2.offsetWidth;
    // 1. the hero box in the middle of the panel, as wide as its text
    var size = mix(22, FS, g), z = size / FS, text = (L1 + (gap + L2) * w) * z;
    var hw = mix(A.width, Math.max(text + 72, 190), g), hh = mix(A.height, 92, g);
    var cx = mix(A.left + A.width / 2, R.left + R.width / 2, g) - S.left;
    var cy = mix(A.top + A.height / 2, R.top + R.height * 0.44, g) - S.top - 26 * Math.sin(Math.PI * g);
    // 2. from there to the card
    var x = mix(cx - hw / 2, B.left - S.left, m), y = mix(cy - hh / 2, B.top - S.top, m);
    place(ghost, x, y, mix(hw, B.width, m), mix(hh, B.height, m));
    ghost.style.opacity = (up * (1 - o)).toFixed(3); ghost.style.setProperty("--glow", (g * (1 - m)).toFixed(3));
    ghost.style.borderRadius = mix(12, B.height * 0.08, m).toFixed(1) + "px";
    // the title: one line from the hero box to the pill, never taken apart
    var P = sPill.getBoundingClientRect(), T = sText.getBoundingClientRect(), r = 1 - Math.pow(1 - m, 1.6);
    var size2 = mix(size, FS * T.width / (L1 + gap + L2), m), z2 = size2 / FS, wide = (L1 + (gap + L2) * w) * z2;
    var tx = mix(cx, P.left + P.width / 2 - S.left, m), ty = mix(cy, P.top + P.height / 2 - S.top, r), left = tx - wide / 2;
    var col = seg(m, 0.04, 0.22), c = function (a) { return Math.round(mix(a, 255, col)); }, ink = "rgb(" + c(139) + "," + c(86) + "," + c(181) + ")";
    word(w1, left, ty, size2, up * (1 - o), ink);
    word(w2, left + (L1 + gap) * z2, ty, size2, seg(w, 0.15, 0.9) * (1 - o), ink);
    w2.style.clipPath = w < 1 ? "inset(-20% " + (100 * (1 - w)).toFixed(1) + "% -20% -2%)" : "";
    var ph = P.height * size2 / (FS * T.width / (L1 + gap + L2)), pw = wide + (P.width - T.width) * ph / P.height;
    place(pill, tx - pw / 2, ty - ph / 2, pw, ph);
    pill.style.opacity = (col * (1 - o)).toFixed(3);
  }
  function progress() { return (parseFloat(stage.style.top) - pin.getBoundingClientRect().top) / (DIST * innerHeight); }
  // the picture follows the scroll position with a short lag, so the steps of a mouse wheel do not show
  var target = 0, ps = 0, raf = 0, tl = 0;
  function frame() {
    if (!on) return;
    var raw = progress(), p = clamp(raw);                    // 0 when the stage reaches its pinned place, 1 when it leaves
    if (raw <= 0) seenTop = true;
    if (!seenTop || (raw > 1 && p - lastP > 0.5)) { finish(); return; }   // entered below the start, or a jump past the end
    lastP = target = p;
    if (p < 0.03) began = 0; else if (!began) began = performance.now();
    if (!raf && (ps !== target || raw >= 1)) { tl = 0; raf = requestAnimationFrame(step); }
  }
  function step(now) {
    raf = 0; if (!on) return;
    var dt = tl ? Math.min(now - tl, 50) : 16; tl = now;
    ps += (target - ps) * (1 - Math.exp(-dt / 110));
    if (Math.abs(target - ps) < 0.0004) ps = target;
    render(ps);
    if (ps !== target) raf = requestAnimationFrame(step); else if (progress() >= 1) {                           // at its end; rushed through in under a second it has not been seen
      played = performance.now() - began > 1000; finish();
    }
  }
  function render(p) {
    // the replay fades (k) while the box of its incumbent becomes the solver card (morph); the inside of the card appears
    // (c) and its network draws in (n), then it fans out (a) to the five cases (f)
    var k = ease(seg(p, 0.06, 0.17)), s = seg(p, 0.385, 0.40), o = seg(p, 0.398, 0.408), c = ease(seg(p, 0.40, 0.47)),
        n = seg(p, 0.41, 0.51), a = ease(seg(p, 0.51, 0.61)), f = ease(seg(p, 0.58, 0.72));
    if (panel) { var v = { s: s, o: o, c: c, n: n, a: a, f: f }; for (var i in v) panel.style.setProperty("--" + i, v[i].toFixed(3)); }
    if (solver) {
      if (n > 0.97 && !revealed) { revealed = true; solver.classList.add("reveal"); solver.classList.remove("fx"); void solver.offsetWidth; solver.classList.add("fx"); }
      if (s < 0.5 && revealed) { revealed = false; solver.classList.remove("reveal", "fx"); }
    }
    // the replay settles back (q) right above the panel, where the stacked layout has it, so the end of the play is seamless
    var q = ease(seg(p, 0.84, 0.97));
    var settle = panel.getBoundingClientRect().top - stage.getBoundingClientRect().top - loop.offsetHeight - GAP;
    rx.style.setProperty("--q", q.toFixed(3));
    loop.style.opacity = (1 - k + q).toFixed(3);
    loop.style.transform = "translateY(" + (-24 * k * (1 - q) + settle * q).toFixed(1) + "px) scale(" + (1 - 0.04 * k * (1 - q)).toFixed(4) + ")";
    loop.style.pointerEvents = k > 0.5 ? "none" : "";
    rx.style.opacity = k.toFixed(3);
    rx.style.transform = "translate(-50%, -50%) translateY(" + (40 * (1 - k)).toFixed(1) + "px) scale(" + (0.97 + 0.03 * k).toFixed(4) + ")";
    rx.style.pointerEvents = k > 0.5 ? "" : "none";
    morph(p, seg(p, 0.408, 0.42));                           // the card is complete before the overlay fades, so nothing dims
    if (f > 0.6 && !shown) { shown = true; if (window.kfReuse) window.kfReuse.restart(); }
    if (f < 0.2) shown = false;
  }
  function finish() {                                        // switch to the stacked layout, keeping the panel where it is
    var before = panel.getBoundingClientRect().top;
    done = true; layout();
    scrollTo({ top: panel.getBoundingClientRect().top + scrollY - before, behavior: "instant" });   // absolute, so scroll anchoring cannot add to it
  }
  // a link to a section below the play goes straight there: the play would change the layout under the moving page
  var hold = 0;
  function below(id) { var t = id && document.getElementById(id); return t && (pin.compareDocumentPosition(t) & 4) && !pin.contains(t) ? t : null; }
  function skip() { done = true; hold = performance.now() + 1500; layout(); }
  addEventListener("click", function (e) {
    var a = e.target.closest && e.target.closest('a[href*="#"]');
    if (a && a.pathname === location.pathname && a.host === location.host && below(a.hash.slice(1))) skip();
  }, true);
  var goal = !reload && below(location.hash.slice(1));
  if (goal) {
    done = true; hold = Infinity;
    addEventListener("load", function () {
      layout(); goal.scrollIntoView({ behavior: "instant" }); hold = performance.now() + 300;
    });
  }
  function rearm() {                                         // back at the top and not seen yet: play on the next way down
    if (played || !done || !mq.matches || performance.now() < hold) return;
    if (scrollY <= 0 || (pin.getBoundingClientRect().top > 0 && rx.getBoundingClientRect().top > innerHeight)) { done = false; seenTop = false; lastP = 0; began = 0; layout(); }
  }
  addEventListener("scroll", function () { requestAnimationFrame(on ? frame : rearm); }, { passive: true });
  addEventListener("resize", layout);
  if (mq.addEventListener) mq.addEventListener("change", layout);
  addEventListener("load", layout);
  layout();
})();
