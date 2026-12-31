/* Fig. 1a on the home page: the researcher's loop. A trial spins the three choices like the reels of a slot machine;
   they stop one after another, the options on the paylines light up and the couplings pulse, the solver is trained and evaluated, and its error returns to the researcher.
   Illustrative, no data. Runs only while the figure is in view; still for prefers-reduced-motion. */
(function () {
  var host = document.querySelector(".pfh-f1a");
  if (!host || !window.IntersectionObserver || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  var tok = host.querySelector(".pv-tok"), reels = {}, P = {};
  ["trial", "train", "error"].forEach(function (k) { P[k] = host.querySelector("#pv-p-" + k); });
  // the option of each choice a trial uses: sampling, network, training
  var trials = [[2, 1, 0], [1, 0, 2], [1, 1, 1], [2, 3, 1], [3, 1, 3], [0, 2, 3]];
  var inview = false, running = false, n = 0;
  function phase(p) { host.setAttribute("data-phase", p); }
  function wait(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  function along(path, ms) {
    return new Promise(function (res) {
      var L = path.getTotalLength(), t0 = null;
      function step(now) {
        if (t0 === null) t0 = now;
        var q = Math.min((now - t0) / ms, 1), e = q < .5 ? 2 * q * q : 1 - Math.pow(-2 * q + 2, 2) / 2, p = path.getPointAtLength(e * L);
        tok.setAttribute("cx", p.x); tok.setAttribute("cy", p.y); tok.classList.add("mv");
        if (q < 1) requestAnimationFrame(step); else { tok.classList.remove("mv"); res(); }
      }
      requestAnimationFrame(step);
    });
  }
  [].forEach.call(host.querySelectorAll(".pv-reel"), function (g) {
    var k = g.getAttribute("data-g");
    reels[k] = { g: g, at: 0, pitch: +g.getAttribute("data-pitch"), cells: g.querySelectorAll(".pv-chip"), strip: g.querySelector(".pv-strip"),
                 blur: g.querySelector("feGaussianBlur"), url: "url(#pv-blur-" + k + ")" };
  });
  function show(r, x) {                                     // x: the option on the payline, any real number
    r.cells.forEach(function (c, i) {
      var d = (((i - x + 2) % 4) + 4) % 4 - 2;
      c.setAttribute("transform", "translate(0 " + (d * r.pitch).toFixed(3) + ")");
    });
  }
  /* one reel turns downwards to option i: it speeds up (UP), runs at V options per second, slows down (DOWN) to VE and
     swings into place; run is the least time at full speed, so later reels stop later */
  var V = 13, VE = 4.5, UP = .22, DOWN = .5, W = 21, Z = 9, SWING = .42;
  function spin(r, i, run) {
    return new Promise(function (res) {
      var from = r.at, fixed = V * UP / 2 + (V + VE) / 2 * DOWN, need = (((from - i) % 4) + 4) % 4, D = need;
      while (D < fixed + V * run) D += 4;
      var tc = (D - fixed) / V, T = UP + tc + DOWN, t0 = null, won = false;
      r.g.classList.remove("won");
      function step(now) {
        if (t0 === null) t0 = now;
        var t = (now - t0) / 1000, x, v, u;
        if (t < UP) { v = V * t / UP; x = v * t / 2; }
        else if (t < UP + tc) { v = V; x = V * UP / 2 + V * (t - UP); }
        else if (t < T) { u = t - UP - tc; v = V + (VE - V) * u / DOWN; x = V * UP / 2 + V * tc + (V + v) / 2 * u; }
        else { u = t - T; v = 0; x = D + VE / W * Math.exp(-Z * u) * Math.sin(W * u); }
        if (t >= T && !won) { won = true; r.g.classList.add("won"); }
        if (t >= T + SWING) { r.at = i; show(r, i); r.strip.removeAttribute("filter"); res(); return; }
        show(r, from - x);
        if (v > 5) { r.blur.setAttribute("stdDeviation", "0 " + (v * .045).toFixed(2)); r.strip.setAttribute("filter", r.url); }
        else r.strip.removeAttribute("filter");
        requestAnimationFrame(step);
      }
      requestAnimationFrame(step);
    });
  }
  function choose(c) { return Promise.all(["s", "n", "t"].map(function (k, j) { return spin(reels[k], c[j], .3 + .5 * j); })); }
  async function loop() {
    if (running) return;
    running = true; host.classList.add("pv-run");
    while (inview) {
      phase("trial"); await along(P.trial, 700);
      phase("spin"); await choose(trials[n++ % trials.length]); phase("choose"); await wait(1500);
      phase("train"); await along(P.train, 500); await wait(1100);
      phase("eval"); await wait(900);
      phase("error"); await along(P.error, 1400);
    }
    host.classList.remove("pv-run"); phase("all"); running = false;
  }
  new IntersectionObserver(function (es) { inview = es[es.length - 1].isIntersecting; if (inview) loop(); }, { threshold: .35 }).observe(host);
})();
