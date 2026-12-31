/* Fig. 1b on the home page: one round of the agent, shown step by step. The agent takes its six actions one after another
   (the order changes from round to round), a candidate is trained and scored, the summary is written to the experience
   base and the best program is kept. A part in use is hit like a target in a game: the card jumps, light runs over it, a ring
   and sparks leave its frame (author 2026-12-31). Illustrative, no data. Runs only in view; still for prefers-reduced-motion. */
(function () {
  var host = document.querySelector(".pfh-f1b");
  if (!host || !window.IntersectionObserver || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  var toks = host.querySelectorAll(".fb-tok"), inview = false, running = false, n = 0;
  function q(s) { return host.querySelector(s); }
  function wait(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  /* ---- effects, all in the units of the drawing (mm) */
  var NS = "http://www.w3.org/2000/svg", ids = 0;
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); parent.appendChild(e); return e; }
  var fx = el("g", { "class": "fb-fx", "aria-hidden": "true" }, host);
  var defs = el("defs", {}, host);
  [["p", "#a874cf"], ["b", "#5b8fc7"]].forEach(function (c) {          // the light that runs over a card
    var g = el("linearGradient", { id: "fb-shine-" + c[0], x1: 0, x2: 1, y1: 0, y2: .35 }, defs);
    [[0, 0], [.5, .34], [1, 0]].forEach(function (s) { el("stop", { offset: s[0], "stop-color": c[1], "stop-opacity": s[1] }, g); });
  });
  function later(e, ms) { setTimeout(function () { e.remove(); }, ms); return e; }
  function geo(g) { var r = g.querySelector("rect"), v = function (k) { return +r.getAttribute(k); }; return { x: v("x"), y: v("y"), w: v("width"), h: v("height"), r: v("rx") }; }
  function spark(x, y, dx, dy, blue) {
    var s = later(el("circle", { cx: x, cy: y, r: (.2 + Math.random() * .22).toFixed(2), "class": "fb-spark" + (blue ? " k" : "") }, fx), 900);
    s.style.setProperty("--dx", dx.toFixed(2) + "px"); s.style.setProperty("--dy", dy.toFixed(2) + "px");
  }
  function puff(x, y, n, d, blue) {                         // sparks from a point
    for (var i = 0; i < n; i++) { var a = 2 * Math.PI * (i + Math.random() * .6) / n, l = d * (.6 + Math.random() * .7); spark(x, y, Math.cos(a) * l, Math.sin(a) * l, blue); }
  }
  function around(b, n, d, blue) {                          // sparks from the frame of a card
    for (var i = 0; i < n; i++) {
      var a = 2 * Math.PI * (i + Math.random() * .6) / n, c = Math.cos(a), s = Math.sin(a), k = Math.min(b.w / 2 / Math.abs(c), b.h / 2 / Math.abs(s)), l = d * (.6 + Math.random() * .7);
      spark(b.x + b.w / 2 + c * k, b.y + b.h / 2 + s * k, c * l, s * l, blue);
    }
  }
  function ring(b, grow, delay, blue) {
    var r = later(el("rect", { x: b.x, y: b.y, width: b.w, height: b.h, rx: b.r, "class": "fb-ring" + (blue ? " k" : "") }, fx), 900 + delay);
    r.style.setProperty("--sx", (1 + 2 * grow / b.w).toFixed(3)); r.style.setProperty("--sy", (1 + 2 * grow / b.h).toFixed(3)); r.style.animationDelay = delay + "ms";
  }
  function shine(g, b, blue) {
    var id = "fb-cl" + ids++, c = el("clipPath", { id: id }, g), w = el("g", { "clip-path": "url(#" + id + ")" }, g);
    el("rect", { x: b.x, y: b.y, width: b.w, height: b.h, rx: b.r }, c);
    var s = el("rect", { x: b.x - b.w * .7, y: b.y, width: b.w * .7, height: b.h, fill: "url(#fb-shine-" + (blue ? "b" : "p") + ")", "class": "fb-shine" }, w);
    s.style.setProperty("--w", (b.w * 1.75).toFixed(2) + "px"); later(c, 1000); later(w, 1000);
  }
  function hit(g, o) {
    var b = geo(g); o = o || {};
    g.style.transformOrigin = (b.x + b.w / 2) + "px " + (b.y + b.h / 2) + "px"; g.style.setProperty("--z", o.z || 1.06);
    g.classList.add("on"); shine(g, b, o.blue); ring(b, o.grow || 2.2, 0, o.blue); around(b, o.n || 14, o.d || 2.6, o.blue);
    if (o.big) { ring(b, 4, 170, o.blue); setTimeout(function () { around(b, 16, 4.2, false); shine(g, b, false); }, 260); }
  }
  var agent = q(".fb-agent circle"), A = { x: +agent.getAttribute("cx"), y: +agent.getAttribute("cy"), r: +agent.getAttribute("r") };
  function fire() {                                         // the agent before it takes an action
    later(el("circle", { cx: A.x, cy: A.y, r: A.r, "class": "fb-ring fb-core" }, fx), 900);
    agent.classList.remove("hit"); agent.getBoundingClientRect(); agent.classList.add("hit");
  }
  var LOOK = { lit: { z: 1.012, grow: 1.6, n: 18 }, exp: { z: 1.008, grow: 1.4, n: 22, blue: true }, train: {}, err: { z: 1.04 }, sol: { z: 1.07, big: true, n: 20, d: 3.4 } };
  function box(b, on) {
    var g = q('.fb-box[data-b="' + b + '"]');
    if (on) hit(g, LOOK[b]); else g.classList.remove("on");
  }
  // a token runs along an edge, which is lit meanwhile
  function go(name, ms, k, blue) {
    var e = q('.fb-e[data-e="' + name + '"]'), path = q("#fb-p-" + name), tok = toks[k || 0], L = path.getTotalLength(), t0 = null;
    return new Promise(function (res) {
      e.classList.add("on");
      function step(now) {
        if (t0 === null) t0 = now;
        var u = Math.min((now - t0) / ms, 1), v = u < .5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2, p = path.getPointAtLength(v * L);
        tok.setAttribute("cx", p.x); tok.setAttribute("cy", p.y); tok.classList.add("mv");
        if (u < 1) requestAnimationFrame(step); else { tok.classList.remove("mv"); e.classList.remove("on"); puff(p.x, p.y, 6, 1.5, blue); res(); }
      }
      requestAnimationFrame(step);
    });
  }
  // what happens outside the round while an action is taken
  var RETRIEVE = 0, EVALUATE = 4, DISTILL = 5;
  async function act(i) {
    var a = q('.fb-act[data-a="' + i + '"]'), s = q('.fb-e[data-e="a' + i + '"]');
    fire(); await go("a" + i, 240); s.classList.add("on");
    hit(a, { z: 1.07 });
    if (i === RETRIEVE) {
      await wait(250); box("lit", true); box("exp", true); await wait(350); await Promise.all([go("lit", 700, 0), go("read", 700, 1, true)]); box("lit", false); box("exp", false); await wait(300);
    } else if (i === EVALUATE) {
      await go("cand", 600); box("train", true); await wait(700); box("train", false);
      await go("train", 350); box("err", true); await wait(700); box("err", false); await go("score", 600);
    } else if (i === DISTILL) {
      await wait(400); await go("write", 500, 0, true); box("exp", true); q(".fb-mr").classList.add("on"); await wait(1000); box("exp", false); q(".fb-mr").classList.remove("on");
    } else await wait(1000);
    a.classList.remove("on"); s.classList.remove("on");
  }
  var orders = [[0, 1, 2, 3, 4, 5], [1, 0, 2, 3, 4, 5], [1, 2, 0, 3, 4, 5]];
  async function loop() {
    if (running) return;
    running = true;
    while (inview) {
      var o = orders[n++ % orders.length];
      for (var i = 0; i < o.length && inview; i++) { await act(o[i]); await wait(120); }
      if (!inview) break;
      await go("best", 450); box("sol", true); await wait(1900); box("sol", false); await wait(300);
    }
    running = false;
  }
  new IntersectionObserver(function (es) { inview = es[es.length - 1].isIntersecting; if (inview) loop(); }, { threshold: .4 }).observe(host);
})();
