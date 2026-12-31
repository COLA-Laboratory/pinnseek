/* The interactive figures of the Results on the landing page: generalization, applications, inside a
   discovery and the ablations. Data in assets/home/res (written by website/tools/results_web.py from the source
   data of the paper): charts drawn as SVG, fields on canvases from uint8 frames. Each figure starts when
   it comes near the viewport and keeps its paper image until then, or when a script fails. */
(function () {
  "use strict";
  var UI = '"Helvetica Web", Helvetica, Arial, sans-serif';
  var INK = "#1d1f2c", INK2 = "#454859", INK3 = "#6f7386", GRID = "#e8e5f1", LINE = "#e4e1ee";
  var EMBER = "#8b56b5", EMBER2 = "#7a45a5", EMBER3 = "#4f2a78", GLOW = "#b78fd6", STEEL = "#3f6a9e", SAND = "#8fb3d9",
      PALE = "#dccbee";
  var REDUCE = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  /* ---------------------------------------------------------------- helpers */
  function ready(fn) { if (document.readyState !== "loading") fn(); else document.addEventListener("DOMContentLoaded", fn); }
  function h(tag, attrs, kids) {
    var e = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      var v = attrs[k];
      if (k === "text") e.textContent = v; else if (k === "html") e.innerHTML = v; else e.setAttribute(k, v);
    });
    (kids || []).forEach(function (c) { if (c) e.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return e;
  }
  function sup(n) {
    var m = {"-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"};
    return String(n).split("").map(function (c) { return m[c] || c; }).join("");
  }
  function fmt(v) {
    if (v === null || v === undefined || v !== v) return "–";
    var a = Math.abs(v);
    if (a === 0) return "0";
    if (a >= 0.001 && a < 1000) return String(Number(v.toPrecision(3)));
    var e = Math.floor(Math.log10(a));
    return (v / Math.pow(10, e)).toPrecision(3) + "×10" + sup(e);
  }
  function minus(s) { return String(s).replace(/^-/, "−"); }
  // variables in italic, in HTML (<i>) and in ECharts rich text ({i|...}): Re, α, and t or L before " =" in the names of cases
  var VAR = /\bRe\b|α|\b[tL](?= =)/g;
  function vh(s) { return String(s).replace(VAR, function (m) { return "<i>" + m + "</i>"; }); }

  function seg(labels, onPick, aria, start, glide) {
    var box = h("div", {"class": "pfh-seg" + (glide ? " pfh-seg-glide" : ""), role: "group", "aria-label": aria});
    var thumb = glide ? h("span", {"class": "pfh-seg-thumb", "aria-hidden": "true"}) : null;
    if (thumb) box.appendChild(thumb);
    function slide() {                                         // the white pill glides to the pressed button
      var b = btns.filter(function (x) { return x.getAttribute("aria-pressed") === "true"; })[0];
      if (!b || !b.offsetWidth) return;
      thumb.style.width = b.offsetWidth + "px";
      thumb.style.height = b.offsetHeight + "px";
      thumb.style.transform = "translate(" + b.offsetLeft + "px, " + b.offsetTop + "px)";
    }
    var btns = labels.map(function (l, i) {
      var b = h("button", {type: "button", "aria-pressed": i === (start || 0) ? "true" : "false", html: l});
      b.addEventListener("click", function () {
        if (b.getAttribute("aria-pressed") === "true") return;
        btns.forEach(function (x) { x.setAttribute("aria-pressed", x === b ? "true" : "false"); });
        if (thumb) slide();
        onPick(i);
      });
      box.appendChild(b);
      return b;
    });
    if (thumb) {                                               // placed without motion first, after the fonts and on resizes
      requestAnimationFrame(function () { slide(); requestAnimationFrame(function () { box.classList.add("is-ready"); }); });
      if (window.ResizeObserver) new ResizeObserver(slide).observe(box);
    }
    box.pick = function (i) { btns[i].click(); };
    return box;
  }
  function legend(items) {
    return h("div", {"class": "pfh-fig-legend"}, items.map(function (it) {
      return h("span", {}, [h("i", {"class": it.kind || "", style: "--c:" + it.color}), it.label]);
    }));
  }
  function fade(el) { el.classList.remove("pfh-fade"); void el.offsetWidth; el.classList.add("pfh-fade"); }

  var cache = {};
  function getJSON(base, f) {
    return cache[f] || (cache[f] = fetch(base + f).then(function (r) { if (!r.ok) throw new Error(f); return r.json(); }));
  }
  function getBin(base, f) {
    return cache[f] || (cache[f] = fetch(base + f).then(function (r) { if (!r.ok) throw new Error(f); return r.arrayBuffer(); })
      .then(function (b) { return new Uint8Array(b); }));
  }

  /* ---------------------------------------------------------------- colour maps and fields */
  function ramp(stops) {
    var n = 1024, lut = new Uint8ClampedArray(n * 3);
    var s = stops.map(function (p) {
      return [p[0], parseInt(p[1].slice(1, 3), 16), parseInt(p[1].slice(3, 5), 16), parseInt(p[1].slice(5, 7), 16)];
    });
    for (var i = 0; i < n; i++) {
      var t = i / (n - 1), k = 1;
      while (k < s.length - 1 && t > s[k][0]) k++;
      var a = s[k - 1], b = s[k], f = Math.min(1, Math.max(0, (t - a[0]) / ((b[0] - a[0]) || 1)));
      for (var c = 1; c < 4; c++) lut[i * 3 + c - 1] = a[c] + (b[c] - a[c]) * f;
    }
    return {lut: lut, css: "linear-gradient(90deg," + stops.map(function (p) { return p[1] + " " + (p[0] * 100) + "%"; }).join(",") + ")"};
  }
  // diverging in the page's two field colours (the steel blue and the ember of the section backgrounds), paper in
  // the middle; sequential from paper to deep ember for errors; the smoke plume in ember over the map
  var DIV = ramp([[0, "#053061"], [0.18, "#2b73b3"], [0.36, "#92c5de"], [0.5, "#f7f7f7"], [0.64, "#f4a582"], [0.82, "#c53e3d"], [1, "#67001f"]]);
  var SEQ = ramp([[0, "#fff8f5"], [0.3, "#fcc5ae"], [0.6, "#ef6548"], [0.85, "#b2182b"], [1, "#67001f"]]);
  var SMOKE = ramp([[0, "#f4a582"], [0.5, "#c53e3d"], [1, "#67001f"]]);
  function lin(lo, hi) { return function (v) { return (v - lo) / (hi - lo); }; }
  function two(lo, c, hi) { return function (v) { return v < c ? 0.5 * (v - lo) / (c - lo) : 0.5 + 0.5 * (v - c) / (hi - c); }; }

  function table(e) {
    if (e.table) return e.table;
    var t = new Float32Array(256);
    for (var q = 0; q < 255; q++) { var f = q / 254; if (e.sqrt) f = f * f; t[q] = e.lo + f * (e.hi - e.lo); }
    t[255] = NaN;
    return (e.table = t);
  }
  function frame(buf, e, k) { var n = e.w * e.h; return buf.subarray(e.off + (k || 0) * n, e.off + ((k || 0) + 1) * n); }
  var W4 = [0, 0, 0, 0], V4 = [0, 0, 0, 0];
  function bil(q, T, a, b, c, d, tx, ty) {
    var va = T[q[a]], vb = T[q[b]], vc = T[q[c]], vd = T[q[d]];
    if (va !== va || vb !== vb || vc !== vc || vd !== vd) {            // next to a hole: the nearest value
      W4[0] = (1 - tx) * (1 - ty); W4[1] = tx * (1 - ty); W4[2] = (1 - tx) * ty; W4[3] = tx * ty;
      V4[0] = va; V4[1] = vb; V4[2] = vc; V4[3] = vd;
      var best = NaN, bw = -1;
      for (var k = 0; k < 4; k++) if (V4[k] === V4[k] && W4[k] > bw) { bw = W4[k]; best = V4[k]; }
      return best;
    }
    return (va * (1 - tx) + vb * tx) * (1 - ty) + (vc * (1 - tx) + vd * tx) * ty;
  }
  /* A field (w x h values, rows from the top, grid points on the edges of the extent) drawn over the whole canvas,
     sampled bilinearly in the values. o: {e, q, cm, norm, diff: {e, q} for |q - diff|, mask: {e, q} a signed
     distance with the solid where > 0, span: data units across, alpha: value -> 0..1, dpr, after(ctx, W, H)} */
  function drawField(canvas, o) {
    var r = canvas.getBoundingClientRect();
    if (!r.width) return;
    var dpr = Math.min(window.devicePixelRatio || 1, o.dpr || 2);
    var W = Math.max(2, Math.round(r.width * dpr)), H = Math.max(2, Math.round(r.height * dpr));
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    var ctx = canvas.getContext("2d"), img = ctx.createImageData(W, H), px = img.data;
    var e = o.e, w = e.w, hh = e.h, q = o.q, T = table(e), lut = o.cm.lut, norm = o.norm, alpha = o.alpha;
    var dq = o.diff && o.diff.q, DT = o.diff && table(o.diff.e);
    var mq = o.mask && o.mask.q, MT = o.mask && table(o.mask.e), edge = o.mask ? 1.3 * o.span / W : 1;
    var sx = (w - 1) / Math.max(1, W - 1), sy = (hh - 1) / Math.max(1, H - 1);
    for (var j = 0; j < H; j++) {
      var fy = j * sy, y0 = fy | 0, y1 = y0 + 1 < hh ? y0 + 1 : y0, ty = fy - y0, r0 = y0 * w, r1 = y1 * w;
      for (var i = 0; i < W; i++) {
        var fx = i * sx, x0 = fx | 0, x1 = x0 + 1 < w ? x0 + 1 : x0, tx = fx - x0, p = (j * W + i) * 4;
        var v = bil(q, T, r0 + x0, r0 + x1, r1 + x0, r1 + x1, tx, ty);
        if (dq) v = Math.abs(v - bil(dq, DT, r0 + x0, r0 + x1, r1 + x0, r1 + x1, tx, ty));
        if (v !== v) { px[p + 3] = 0; continue; }
        var a = 255;
        if (mq) {
          var s = 0.5 - bil(mq, MT, r0 + x0, r0 + x1, r1 + x0, r1 + x1, tx, ty) / edge;
          if (s <= 0) { px[p + 3] = 0; continue; }
          if (s < 1) a = 255 * s;
        }
        if (alpha) a *= alpha(v);
        var t = norm(v), li = ((t < 0 ? 0 : t > 1 ? 1 : t) * 1023 | 0) * 3;
        px[p] = lut[li]; px[p + 1] = lut[li + 1]; px[p + 2] = lut[li + 2]; px[p + 3] = a;
      }
    }
    ctx.putImageData(img, 0, 0);
    if (o.after) o.after(ctx, W, H);
  }
  function mapBox(label, ratio, cls) {
    var cv = h("canvas", {"aria-hidden": "true"});
    var box = h("div", {"class": "pfh-map" + (cls ? " " + cls : ""), style: "aspect-ratio:" + ratio}, [cv, label ? h("span", {"class": "pfh-map-tag", text: label}) : null]);
    box.cv = cv;
    return box;
  }
  function cbar(cm, lo, hi, title, mid) {
    return h("div", {"class": "pfh-cbar"}, [h("span", {"class": "t", html: title}), h("span", {text: lo}),
      h("i", {style: "background:" + cm.css}), mid ? h("span", {"class": "mid", text: mid}) : null, h("span", {text: hi})]);
  }
  function onResize(el, fn) {
    var last = 0;
    if (window.ResizeObserver) new ResizeObserver(function () {
      var w = el.getBoundingClientRect().width;
      if (Math.abs(w - last) > 2) { last = w; fn(); }
    }).observe(el);
  }
  // a time line with play and pause; plays while in view unless the reader prefers less motion
  function player(n, label, onFrame, ms, watch) {
    var playing = false, k = 0, timer = null;
    var btn = h("button", {type: "button", "class": "pfh-play", "aria-label": "Play"});
    var range = h("input", {type: "range", min: "0", max: String(n - 1), step: "1", value: "0", "aria-label": "Time"});
    var out = h("output", {text: label(0)});
    var box = h("div", {"class": "pfh-player"}, [btn, range, out]);
    function set(i) { k = i; range.value = String(i); out.textContent = label(i); onFrame(i); }
    function tick() { set((k + 1) % n); timer = setTimeout(tick, k === n - 1 ? ms * 6 : ms); }
    function play(on) {
      playing = on;
      btn.classList.toggle("on", on);
      btn.setAttribute("aria-label", on ? "Pause" : "Play");
      clearTimeout(timer);
      if (on) timer = setTimeout(tick, ms);
    }
    btn.addEventListener("click", function () { play(!playing); box.user = true; });
    range.addEventListener("input", function () { play(false); box.user = true; set(+range.value); });
    box.set = set;
    box.play = play;
    if (watch && window.IntersectionObserver) {
      new IntersectionObserver(function (es) {
        es.forEach(function (en) {
          if (!en.isIntersecting) play(false);
          else if (!REDUCE && !box.user && !playing) play(true);
        });
      }, {threshold: 0.35}).observe(watch);
    }
    return box;
  }

  /* ---------------------------------------------------------------- inside a discovery */
  // drawn in SVG at its real width, in the manner of the comparison above it (author, 2026-12-31)
  var CAT = {as_in_note: PALE, adapted: EMBER, no_note: INK2};
  var NS = "http://www.w3.org/2000/svg";
  function S(n, at, to, text) {
    var e = document.createElementNS(NS, n);
    for (var k in at) e.setAttribute(k, at[k]);
    if (text !== undefined) e.textContent = text;
    if (to) to.appendChild(e);
    return e;
  }
  function svgIn(host, W, H, label) {
    host.textContent = "";
    return S("svg", {width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": label}, host);
  }
  function grad(defs, id, at, stops) {
    var g = S("linearGradient", Object.assign({id: id}, at), defs);
    stops.forEach(function (s) { S("stop", {offset: s[0], "stop-color": s[1], "stop-opacity": s[2]}, g); });
  }
  function tick10(svg, x, y, e, anchor) {
    var t = S("text", {x: x, y: y, "class": "ov-tick", "text-anchor": anchor}, svg, e ? "10" : "1");
    if (e) S("tspan", {dy: -4.5, "class": "ov-sup"}, t, "−" + -e);
  }
  function errName(svg, at) {
    var t = S("text", Object.assign({"class": "ov-tick"}, at), svg, "Relative ");
    S("tspan", {"font-style": "italic"}, t, "L"); S("tspan", {dy: -4, "class": "ov-sup"}, t, "2"); S("tspan", {dy: 4}, t, " error");
  }
  function italic(t, s) {                                      // Re in italic, as in the other names
    s.split(/(\bRe\b)/).forEach(function (p) { if (p) S("tspan", p === "Re" ? {"font-style": "italic"} : {}, t, p); });
  }
  function square(g, x, y, q, id) { return S("rect", {x: x - q, y: y - q, width: 2 * q, height: 2 * q, rx: q * .55, fill: "url(#" + id + ")", "class": "dc-sq"}, g); }
  function dot(g, x, y, r, cats) {
    if (cats.length === 1) return S("circle", {cx: x, cy: y, r: r, fill: CAT[cats[0]], "class": "dc-node" + (cats[0] === "as_in_note" ? " pale" : "")}, g);
    S("path", {d: "M" + x + "," + (y - r) + "a" + r + "," + r + " 0 0 0 0," + 2 * r + "z", fill: CAT[cats[0]], "class": "dc-node pale"}, g);
    return S("path", {d: "M" + x + "," + (y - r) + "a" + r + "," + r + " 0 0 1 0," + 2 * r + "z", fill: CAT[cats[1]], "class": "dc-node"}, g);
  }
  function tipBox(root) {
    var tip = h("div", {"class": "ov-tip", hidden: ""});
    root.appendChild(tip);
    return function (on, html) {                               // shown under the mark, or above it near the lower edge
      on.addEventListener("mouseenter", function () {
        tip.innerHTML = html; tip.hidden = false;
        var a = on.getBoundingClientRect(), b = root.getBoundingClientRect(), up = a.bottom + tip.offsetHeight + 16 > window.innerHeight;
        tip.style.left = Math.max(0, Math.min(b.width - tip.offsetWidth, a.left + a.width / 2 - b.left - tip.offsetWidth / 2)) + "px";
        tip.style.top = (up ? a.top - b.top - tip.offsetHeight - 8 : a.bottom - b.top + 8) + "px";
      });
      on.addEventListener("mouseleave", function () { tip.hidden = true; });
    };
  }
  function tl(l, r, strong) { return "<div" + (strong ? " class='ours'" : "") + "><span>" + l + "</span><span>" + (r || "") + "</span></div>"; }
  function mark(c) { return "<i style='background:" + CAT[c] + (c === "as_in_note" ? ";box-shadow:inset 0 0 0 1px #a874cf" : "") + "'></i>"; }
  function once(el, fn) {                                      // the first time that a figure is in view
    if (REDUCE || !window.IntersectionObserver) return;
    el.classList.add("wait");
    var io = new IntersectionObserver(function (es) {
      if (!es.some(function (e) { return e.isIntersecting; })) return;
      io.disconnect(); el.classList.remove("wait"); el.classList.add("play");
      setTimeout(function () { el.classList.remove("play"); }, 3600);
    }, {rootMargin: "0px 0px -25% 0px"});
    io.observe(el);
  }
  function redraw(el, fn) {
    var w = 0;
    function go() { if (el.clientWidth && el.clientWidth !== w) { w = el.clientWidth; fn(w); } }
    go();
    window.addEventListener("resize", go);
    return function () { w = 0; go(); };
  }

  // the point of the section: what SPINN gains over the dense network with one and with ten time windows (Fig. 3g)
  function initPair(root, base) {
    return getJSON(base, "disc.json").then(function (D) {
      var P = D.pair, host = h("div", {}), tip;
      root.innerHTML = ""; root.appendChild(host); tip = tipBox(root);
      redraw(root, function (W) {
        var small = W < 420, H = 330, T = 16, B = H - 40, L = 50, x1 = L + (small ? 52 : 84), x2 = W - (small ? 92 : 138);
        var y = function (v) { return T + (Math.log10(1.2) - Math.log10(v)) / (Math.log10(1.2) - Math.log10(.004)) * (B - T); };
        var svg = svgIn(host, W, H, "Error of SPINN and of a dense network with one and with ten time windows"), defs = S("defs", {}, svg);
        grad(defs, "dc-a", {x1: 0, y1: 0, x2: 0, y2: 1}, [[0, "#a874cf", 1], [1, "#7a45a5", 1]]);
        grad(defs, "dc-gain", {x1: 0, y1: 0, x2: 1, y2: 0}, [[0, "#8b56b5", .05], [1, "#8b56b5", .2]]);
        [0, -1, -2].forEach(function (e) {
          S("line", {x1: L, x2: W, y1: y(Math.pow(10, e)), y2: y(Math.pow(10, e)), "class": "ov-grid"}, svg);
          tick10(svg, L - 8, y(Math.pow(10, e)) + 4, e, "end");
        });
        errName(svg, {transform: "translate(9," + (T + B) / 2 + ") rotate(-90)", "text-anchor": "middle"});
        [["1 time window", x1], ["10 time windows", x2]].forEach(function (c) {
          S("text", {x: c[1], y: B + 26, "class": "dc-col", "text-anchor": "middle"}, svg, c[0]);
        });
        var d1 = y(P.mlp_one.gm), d2 = y(P.mlp_win.gm), s1 = y(P.sp_one.gm), s2 = y(P.sp_win.gm);
        S("path", {d: "M" + x1 + "," + d1 + "L" + x2 + "," + d2 + "L" + x2 + "," + s2 + "L" + x1 + "," + s1 + "Z", fill: "url(#dc-gain)", "class": "dc-area"}, svg);
        S("line", {x1: x1, y1: d1, x2: x2, y2: d2, "class": "dc-line dense", pathLength: 1}, svg);
        S("line", {x1: x1, y1: s1, x2: x2, y2: s2, "class": "dc-line", pathLength: 1}, svg);
        var mx = (x1 + x2) / 2;
        S("text", {x: mx, y: (d1 + d2) / 2 - 11, "class": "dc-lab dense", "text-anchor": "middle"}, svg, "Dense network");
        S("text", {x: mx - 14, y: (s1 + s2) / 2 + 16, "class": "dc-lab", "text-anchor": "end"}, svg, "SPINN");
        [["mlp_one", x1], ["mlp_win", x2], ["sp_one", x1], ["sp_win", x2]].forEach(function (c) {
          var r = P[c[0]], sp = c[0].indexOf("sp") === 0, g = S("g", {"class": "dc-pt" + (c[1] === x2 ? " late" : "")}, svg);
          S("line", {x1: c[1], x2: c[1], y1: y(r.max), y2: y(r.min), stroke: sp ? "#8b56b5" : INK3, "class": "dc-range"}, g);
          if (sp) square(g, c[1], y(r.gm), 7, "dc-a"); else S("circle", {cx: c[1], cy: y(r.gm), r: 6, fill: INK3, "class": "dc-node"}, g);
          tip(g, "<b>" + (sp ? "SPINN" : "Dense network") + " <em>" + (c[1] === x1 ? "1 window" : "10 windows") + "</em></b>" +
            tl("Geometric mean error", fmt(r.gm), sp) + tl("Range", fmt(r.min) + " to " + fmt(r.max)) + tl("Steps per window", r.steps.toLocaleString("en")));
        });
        function bracket(x, a, b, dir) { S("path", {d: "M" + (x - dir * 5) + "," + a + "H" + x + "V" + b + "H" + (x - dir * 5), "class": "dc-br"}, svg); }
        bracket(x1 - 16, d1, s1, -1); bracket(x2 + 20, d2, s2, 1);
        S("text", {x: x1 - 24, y: (d1 + s1) / 2 + 5, "class": "dc-x small", "text-anchor": "end"}, svg, "1.62×");
        S("text", {x: x2 + 29, y: (d2 + s2) / 2 + 3, "class": "dc-x"}, svg, "49.5×");
        S("text", {x: x2 + 30, y: (d2 + s2) / 2 + 20, "class": "ov-tick dc-late"}, svg, "lower error");
      });
      once(root);
    });
  }

  function initDisc(root, base) {
    return getJSON(base, "disc.json").then(function (D) {
      root.innerHTML = "";
      var VIEW = [
        {key: "KS run 3", name: "KS, run 3", say: "L-BFGS and Gauss–Newton steps failed in round 2, and returned in rounds 6 and 7 after the exact window handoff."},
        {key: "LDC run 1", name: "LDC, run 1", say: "Pseudo-time stepping brought the largest drop, in round 1."},
        {key: null, name: "All six searches", say: "Of the 44 components in the six selected solvers, 30 follow or adapt techniques described in cited notes."}];
      // where the name of each labelled point goes: shift from the point, anchor of the text
      var PUT = {"KS run 3": [[14, -30, "start"], [-10, 30, "end"], [-12, 26, "end"], [-12, 24, "end"], [-14, 6, "end"]],
                 "LDC run 1": [[16, -30, "start"], [14, 40, "start"], [-10, 30, "end"]]};
      var cur = 0, say = h("p", {"class": "dc-say"}), host = h("div", {"class": "dc-host"}), part = h("div", {"class": "dc-host"}), tip;
      var head = h("div", {"class": "pfh-fig-sub dc-parts"}, [h("b", {text: "Mean error after replacing one component"})]);
      var cats = legend(Object.keys(D.categories).map(function (k) { return {label: D.categories[k], color: CAT[k], kind: k === "as_in_note" ? "pale" : ""}; }));
      root.appendChild(h("div", {"class": "pfh-fig-top"}, [h("b", {"class": "dc-title", text: "How the solvers were found"}),
        seg(VIEW.map(function (v) { return v.name; }), function (i) { cur = i; again(); fade(host); fade(part); fade(say); }, "Search", 0, true)]));
      root.appendChild(say); root.appendChild(cats); root.appendChild(host); root.appendChild(head); root.appendChild(part);
      tip = tipBox(root);
      var again = redraw(root, function (W) {
        var v = VIEW[cur];
        say.textContent = v.say;
        head.hidden = part.hidden = !v.key;
        if (v.key) { search(W, D.runs[v.key], PUT[v.key], v.key); parts(W, D.runs[v.key]); } else all(W);
      });
      once(root);

      function split(label) { return label.replace(/\s*\[[\d, ]+\]/g, ""); }
      function notes(label) { var m = label.match(/\d{3}/g); return m ? "<p>Notes " + m.join(", ") + "</p>" : ""; }

      function search(W, R, put, key) {
        var small = W < 640, L = small ? 46 : 50, X1 = W - (small ? 46 : 62), T = 14, B = T + (small ? 250 : 320), hi = Math.log10(2);
        var lo = Math.log10(Math.min.apply(null, R.best.map(function (b) { return b[1]; })) / 1.7), most = 0;
        var x = function (r) { return L + r / 10 * (X1 - L); }, y = function (e) { return T + (hi - Math.log10(Math.min(e, 2))) / (hi - lo) * (B - T); };
        var cell = (X1 - L) / 10, q = small ? 5 : 7, step = q + 2.5, per = Math.max(1, Math.floor((cell - 6) / step));
        R.notes.forEach(function (n) { most = Math.max(most, Math.ceil(n.cited / per)); });
        var N0 = B + 34, H = N0 + most * step + 14;
        var svg = svgIn(host, W, H, "Errors of all evaluations of " + key + " by round, with the lowest error so far"), defs = S("defs", {}, svg);
        grad(defs, "dc-under", {x1: 0, y1: 0, x2: 0, y2: 1}, [[0, "#8b56b5", .16], [1, "#8b56b5", 0]]);
        for (var e = 0; e >= Math.ceil(lo); e--) {
          S("line", {x1: L, x2: X1, y1: y(Math.pow(10, e)), y2: y(Math.pow(10, e)), "class": "ov-grid"}, svg);
          tick10(svg, L - 8, y(Math.pow(10, e)) + 4, e, "end");
        }
        for (var r = 0; r <= 10; r++) S("line", {x1: x(r), x2: x(r), y1: T, y2: B, "class": "ov-grid"}, svg);
        errName(svg, {transform: "translate(9," + (T + B) / 2 + ") rotate(-90)", "text-anchor": "middle"});
        for (r = 1; r <= 10; r++) S("text", {x: x(r - .5), y: B + 18, "class": "ov-tick", "text-anchor": "middle"}, svg, (small || r > 1 ? "" : "Round ") + r);
        var ev = S("g", {"class": "dc-evals"}, svg);
        R.evals.forEach(function (p) { if (p[1] > 0) S("circle", {cx: x(p[0]).toFixed(1), cy: y(p[1]).toFixed(1), r: small ? 1.7 : 2.3, style: "--d:" + Math.round(p[0] * 170) + "ms"}, ev); });
        var d = "", last = R.best[0][1];
        R.best.forEach(function (b, i) { d += i ? "H" + x(b[0]).toFixed(1) + "V" + y(b[1]).toFixed(1) : "M" + x(0) + "," + y(b[1]).toFixed(1); last = b[1]; });
        d += "H" + X1;
        S("path", {d: d + "V" + B + "H" + x(0) + "Z", fill: "url(#dc-under)", "class": "dc-area"}, svg);
        S("path", {d: d, "class": "dc-line step", pathLength: 1}, svg);
        S("text", {x: X1 + 8, y: y(last) + 1, "class": "dc-end"}, svg, D.paths[key].best);
        S("text", {x: X1 + 8, y: y(last) + 14, "class": "ov-tick dc-late"}, svg, "lowest");
        if (key === "KS run 3" && !small) {                    // the optimizers that failed at first and came back
          var ax = x(1.5), ay = y(.0062);
          var t = S("text", {x: ax, y: ay, "class": "dc-aside", "text-anchor": "middle"}, svg);
          S("tspan", {x: ax}, t, "Round 2: no gain from"); S("tspan", {x: ax, dy: 14}, t, "L-BFGS or Gauss–Newton");
          var a0 = ax + 74, a1 = x(3.62), yy = ay + 3;
          S("path", {d: "M" + a0 + "," + yy + "C" + (a0 + 34) + "," + (yy + 4) + " " + (a1 - 10) + "," + (yy + 4) + " " + a1 + "," + (yy - 15) + "m-6.2,3.4l6.2,-3.4l1.8,6.8", "class": "dc-back"}, svg);
        }
        var list = h("ol", {"class": "dc-list"});
        R.labels.forEach(function (l, i) {
          var g = S("g", {"class": "dc-mark", style: "--d:" + Math.round(200 + l.x * 170) + "ms"}, svg), px = x(l.x), py = y(l.y), name = split(l.label);
          if (!small) {
            var o = put[i], tx = px + o[0], ty = py + o[1];
            S("path", {d: "M" + px + "," + py + "L" + tx + "," + (ty + (o[1] < 0 ? 4 : o[1] > 12 ? -11 : -4)), "class": "dc-lead"}, g);
            S("text", {x: tx, y: ty, "class": "dc-name", "text-anchor": o[2]}, g, name);
          }
          dot(g, px, py, small ? 7.5 : 7, [l.cat]);
          if (small) {
            S("text", {x: px, y: py + 3.6, "class": "dc-num" + (l.cat === "as_in_note" ? " dark" : ""), "text-anchor": "middle"}, g, String(i + 1));
            list.appendChild(h("li", {text: name}));
          }
          tip(g, "<b>" + vh(name) + " <em>round " + Math.max(1, Math.ceil(l.x)) + "</em></b>" + tl(mark(l.cat) + D.categories[l.cat]) + tl("Error", fmt(l.y), true) + notes(l.label));
        });
        // one square for each note cited in the summary of a round
        S("text", {x: 0, y: N0 + q - .5, "class": "ov-tick"}, svg, "Notes");
        R.notes.forEach(function (n) {
          var g = S("g", {}, svg), w = Math.min(per, n.cited) * step - 2.5, x0 = x(n.round - .5) - w / 2;
          S("rect", {x: x(n.round - 1), y: N0 - 3, width: cell, height: most * step + 6, fill: "transparent"}, g);
          for (var k = 0; k < n.cited; k++)
            S("rect", {x: x0 + (k % per) * step, y: N0 + Math.floor(k / per) * step, width: q, height: q, rx: 1.8, "class": k < n.first ? "dc-new" : "dc-old"}, g);
          tip(g, "<b>Round " + n.round + "</b>" + tl("Notes cited for the first time", n.first, true) + tl("Cited before", n.cited - n.first));
        });
        if (small) host.appendChild(list);
        host.appendChild(h("div", {"class": "dc-key"}, [
          h("span", {html: "<i class='nw'></i>Note cited for the first time"}), h("span", {html: "<i class='od'></i>Cited before"})]));
      }

      function parts(W, R) {
        var small = W < 640, RH = small ? 28 : 30, T = 6, L = small ? 158 : 214, X1 = W - (small ? 48 : 76);
        var A = R.ablation, full = A[0], std = A[A.length - 1];
        var rows = [full].concat(A.slice(1, -1).sort(function (a, b) { return b.mean - a.mean; }), [std]);
        var ext = [Math.log10(full.min / 1.3), Math.log10(1.25)], x = function (v) { return L + (Math.log10(v) - ext[0]) / (ext[1] - ext[0]) * (X1 - L); };
        var B = T + rows.length * RH, svg = svgIn(part, W, B + 28, "Mean error after replacing each component"), defs = S("defs", {}, svg);
        grad(defs, "dc-b", {x1: 0, y1: 0, x2: 0, y2: 1}, [[0, "#a874cf", 1], [1, "#7a45a5", 1]]);
        for (var e = 0; e >= Math.ceil(ext[0]); e--) {
          S("line", {x1: x(Math.pow(10, e)), x2: x(Math.pow(10, e)), y1: T, y2: B, "class": "ov-grid"}, svg);
          tick10(svg, x(Math.pow(10, e)), B + 19, e, "middle");
        }
        var x0 = x(full.mean);
        S("line", {x1: x0, x2: x0, y1: T + RH / 2, y2: B, "class": "ov-ten"}, svg);
        rows.forEach(function (r, i) {
          var g = S("g", {"class": "ov-row dc-row", style: "--d:" + i * 60 + "ms"}, svg), y = T + i * RH + RH / 2, xm = x(r.mean), ours = r === full, base = r === std;
          var name = ours ? "Discovered solver" : r.label, col = base ? "#a5a8b8" : ours ? EMBER : r.cat === "as_in_note" ? "#b48ad6" : CAT[r.cat];
          S("rect", {x: -10, y: y - RH / 2, width: W + 20, height: RH, rx: 8, "class": "ov-bg"}, g);
          S("line", {x1: 0, x2: W, y1: y + RH / 2, y2: y + RH / 2, "class": "ov-rule"}, g);
          S("text", {x: 0, y: y + 4.5, "class": ours || base ? "ov-name" : "dc-comp"}, g, name);
          if (!ours) {
            grad(defs, "dc-g" + i, {gradientUnits: "userSpaceOnUse", x1: x0, y1: 0, x2: xm, y2: 0}, [[0, col, .1], [1, col, .6]]);
            S("rect", {x: x0, y: y - 2, width: Math.max(0, xm - x0), height: 4, rx: 2, fill: "url(#dc-g" + i + ")", "class": "ov-gap", style: "transform-origin:" + x0 + "px " + y + "px"}, g);
          }
          S("line", {x1: x(r.min), x2: x(r.max), y1: y, y2: y, stroke: col, "class": "dc-range"}, g);
          var m = S("g", {"class": "ov-ours", style: "--from:" + (x0 - xm) + "px"}, g);
          if (ours) square(m, xm, y, small ? 5.5 : 6.5, "dc-b");
          else S("circle", {cx: xm, cy: y, r: 5, fill: base ? col : CAT[r.cat], "class": "dc-node" + (r.cat === "as_in_note" ? " pale" : "")}, m);
          S("text", {x: W, y: y + 4.5, "class": ours ? "ov-ratio" : "dc-val", "text-anchor": "end"}, g, r.mean >= .1 ? r.mean.toFixed(2) : r.mean.toFixed(r.mean < .01 ? 4 : 3));
          tip(g, "<b>" + (r.component ? "Without " + r.component.charAt(0).toLowerCase() + r.component.slice(1) : name) + "</b>" + (r.cat ? tl(mark(r.cat) + D.categories[r.cat]) : "") +
            tl("Mean error", fmt(r.mean), true) + tl("Range", fmt(r.min) + " to " + fmt(r.max)));
        });
      }

      function all(W) {
        var small = W < 640, RH = small ? 40 : 58, T = 26, L = small ? 90 : 92, X1 = W - (small ? 50 : 70);
        var names = Object.keys(D.paths).sort(function (a, b) { return (b.indexOf("KS") === 0) - (a.indexOf("KS") === 0) || (a < b ? -1 : 1); });
        var x = function (r) { return L + (r - .5) / 10 * (X1 - L); }, B = T + names.length * RH;
        var svg = svgIn(host, W, B + 26, "The components of the six selected solvers by the round that introduced them");
        for (var r = 1; r <= 10; r++) S("text", {x: x(r), y: B + 19, "class": "ov-tick", "text-anchor": "middle"}, svg, (small || r > 1 ? "" : "Round ") + r);
        S("text", {x: W, y: T - 11, "class": "ov-head", "text-anchor": "end"}, svg, "Lowest error");
        names.forEach(function (n, k) {
          var P = D.paths[n], y = T + k * RH + RH / 2, g = S("g", {"class": "ov-row"}, svg), by = {};
          S("rect", {x: -10, y: y - RH / 2, width: W + 20, height: RH, rx: 8, "class": "ov-bg"}, g);
          S("line", {x1: 0, x2: W, y1: y + RH / 2, y2: y + RH / 2, "class": "ov-rule"}, g);
          S("text", {x: 0, y: y + 4.5, "class": "ov-name"}, g, n.replace(" run", ", run"));
          S("line", {x1: x(1), x2: x(10), y1: y, y2: y, "class": "dc-track"}, g);
          S("text", {x: W, y: y + 5, "class": "ov-ratio", "text-anchor": "end"}, g, P.best);
          P.dots.forEach(function (d) { (by[d.round] = by[d.round] || []).push(d); });
          Object.keys(by).forEach(function (q) {               // the other components beside the large point of the round
            var node = P.nodes.some(function (m) { return String(m.round) === q; }), gap = small ? 7 : 11;
            by[q].forEach(function (d, i) {
              var o = node ? (i % 2 ? -1 : 1) * (Math.floor(i / 2) * gap + gap + 3) : (i - (by[q].length - 1) / 2) * gap;
              var c = dot(g, x(d.round) + o, y, small ? 3 : 4, [d.category]);
              tip(c, "<b>" + vh(d.component) + " <em>round " + d.round + "</em></b>" + tl(mark(d.category) + D.categories[d.category]) + (d.notes ? "<p>Notes " + d.notes.split(" ").join(", ") + "</p>" : ""));
            });
          });
          P.nodes.forEach(function (d, i) {
            var m = S("g", {}, g), name = split(d.label), key = n.indexOf("KS") === 0 && /SPINN|marching/.test(d.label);
            dot(m, x(d.round), y, small ? 6 : 7, d.categories);
            if (!small) italic(S("text", {x: Math.max(x(d.round), L + 62), y: i % 2 ? y + 22 : y - 14, "class": "dc-name" + (key ? " key" : ""), "text-anchor": "middle"}, m), name);
            tip(m, "<b>" + vh(name) + " <em>round " + d.round + "</em></b>" + d.categories.map(function (c) { return tl(mark(c) + D.categories[c]); }).join("") + notes(d.label));
          });
        });
      }
    });
  }

  /* ---------------------------------------------------------------- ablations */
  // Fig. 4 of the paper: the three searches that carry the point as curves, then every condition as a row (2026-12-31)
  function initAbl(root, base) {
    var KN = "#4f82bd", PR = "#3a3d52";
    var NAME = {full: "PINNSeek", pdfkb: "Raw PDFs instead of notes", kbcore: "Cited notes removed", nokb1: "No literature base", v3: "Round summaries hidden",
                v1: "Parent chosen by rule", "1block": "Single round", dr: "Claude Code deep research", era: "ERA"};
    var GROUP = [["Knowledge", KN, ["pdfkb", "kbcore", "nokb1", "v3"]], ["Search procedure", PR, ["v1", "1block", "dr", "era"]]];
    var TASK = [["ldc", "LDC", 10], ["ks", "KS", 20]];
    var VIEW = [["search", "In the search", "Large marks are geometric means of the searches."],
                ["again", "Retrained", "Lines span five seeds."]];
    function two(v) { return v >= .1 ? v.toFixed(2) : v.toFixed(v < .01 ? 4 : 3); }
    return getJSON(base, "abl.json").then(function (D) {
      root.innerHTML = "";
      var view = 0, R = {}, tip, curves = h("div", {"class": "ab-curves"}), table = h("div", {"class": "dc-host"}), say = h("p", {"class": "dc-say"});
      D.rows.forEach(function (r) { R[r.key] = r; });
      TASK.forEach(function (t) { curves.appendChild(h("div", {})); });
      root.appendChild(curves);
      root.appendChild(h("div", {"class": "pfh-fig-top ab-top"}, [h("b", {"class": "dc-title", text: "All conditions"}),
        seg(VIEW.map(function (v) { return v[1]; }), function (i) { view = i; again(); fade(table); fade(say); }, "Errors", 0, true)]));
      root.appendChild(say); root.appendChild(table);
      tip = tipBox(root);
      TASK.forEach(function (t, i) { redraw(curves.children[i], function (W) { curve(curves.children[i], W, t); }); });
      var again = redraw(table, function (W) { say.textContent = VIEW[view][2]; rows(W); });
      once(root);

      function curve(host, W, t) {
        var C = D.curves[t[0]], H = 262, T = 30, B = H - 40, L = 50, X1 = W - 48, lo = Math.log10(t[0] === "ldc" ? .009 : .0027);
        var x = function (v) { return L + v / t[2] * (X1 - L); }, y = function (v) { return T + Math.log10(v) / lo * (B - T); };
        var svg = svgIn(host, W, H, "Lowest error against GPU time on " + t[1]), id = "ab-u-" + t[0];
        grad(S("defs", {}, svg), id, {x1: 0, y1: 0, x2: 0, y2: 1}, [[0, "#8b56b5", .2], [1, "#8b56b5", .1]]);
        for (var e = 0; e >= lo; e--) {
          S("line", {x1: L, x2: X1, y1: y(Math.pow(10, e)), y2: y(Math.pow(10, e)), "class": "ov-grid"}, svg);
          tick10(svg, L - 8, y(Math.pow(10, e)) + 4, e, "end");
        }
        for (var k = 0; k <= 5; k++) S("text", {x: x(t[2] / 5 * k), y: B + 18, "class": "ov-tick", "text-anchor": "middle"}, svg, String(t[2] / 5 * k));
        S("text", {x: (L + X1) / 2, y: B + 36, "class": "ov-tick", "text-anchor": "middle"}, svg, "GPU hours");
        S("text", {x: L, y: 14, "class": "dc-col"}, svg, t[1]);
        errName(svg, {transform: "translate(9," + (T + B) / 2 + ") rotate(-90)", "text-anchor": "middle"});
        [["nokb1", KN], ["1block", PR], ["full", EMBER]].forEach(function (c) {
          var q = C[c[0]], full = c[0] === "full";
          function step(v) { var d = ""; q.h.forEach(function (u, i) { d += i ? "H" + x(u).toFixed(1) + "V" + y(v[i]).toFixed(1) : "M" + x(u).toFixed(1) + "," + y(v[i]).toFixed(1); }); return d; }
          var back = ""; for (var i = q.h.length - 1; i > 0; i--) back += "V" + y(q.min[i]).toFixed(1) + "H" + x(q.h[i]).toFixed(1) + "V" + y(q.min[i - 1]).toFixed(1);
          S("path", {d: step(q.max) + back + "H" + x(q.h[0]) + "Z", fill: full ? "url(#" + id + ")" : c[1], "fill-opacity": full ? 1 : .09, "class": "dc-area"}, svg);
          S("path", {d: step(q.gm), "class": "dc-line step", style: "stroke:" + c[1] + (full ? ";stroke-width:2.8" : ";stroke-width:2"), pathLength: 1}, svg);
        });
        // the values at the end of the budget, kept apart where two curves end together
        var ends = [["nokb1", KN], ["1block", PR], ["full", EMBER2]].map(function (c) { var g = C[c[0]].gm; return {c: c[1], v: g[g.length - 1], y: y(g[g.length - 1]), k: c[0]}; }).sort(function (a, b) { return a.y - b.y; });
        if (ends[1].y - ends[0].y < 15) { var m = (ends[0].y + ends[1].y) / 2; ends[0].y = m - 7.5; ends[1].y = m + 7.5; }
        ends.forEach(function (o) { S("text", {x: X1 + 7, y: o.y + 4.5, "class": "ab-end", fill: o.c}, svg, two(o.v)); });
        var at = t[0] === "ldc" ? {nokb1: [.36, .55], "1block": [.56, .125], full: [.27, .0155]} : {nokb1: [.96, .175], "1block": [.96, .39], full: [.31, .016]};
        [["nokb1", KN, "No literature base"], ["1block", PR, "Single round"], ["full", EMBER2, "PINNSeek"]].forEach(function (c) {
          S("text", {x: L + at[c[0]][0] * (X1 - L), y: y(at[c[0]][1]) + 4, "class": "dc-name dc-late", style: "fill:" + c[1], "text-anchor": t[0] === "ks" ? "end" : "start"}, svg, c[2]);
        });
      }

      function rows(W) {
        var small = W < 640, key = VIEW[view][0], RH = small ? 28 : 31, GH = 30, name = small ? 172 : 190, val = 52, gap = 30;
        var lay = TASK.map(function (t, i) {
          var w = small ? W - name : (W - name - gap) / 2, x0 = small ? name : name + i * (w + gap);
          return {t: t, a: x0, b: x0 + w - val, end: x0 + w, top: 0};
        });
        var body = RH + GROUP.length * GH + 8 * RH, T = 26, block = T + body + 30;
        lay[1].top = small ? block + 10 : 0;
        var svg = svgIn(table, W, small ? 2 * block + 10 : block, "Errors of PINNSeek and eight other conditions on LDC and KS"), defs = S("defs", {}, svg);
        grad(defs, "ab-sq", {x1: 0, y1: 0, x2: 0, y2: 1}, [[0, "#a874cf", 1], [1, "#7a45a5", 1]]);
        var order = [{k: "full", c: EMBER}];
        GROUP.forEach(function (g) { order.push({head: g[0]}); g[2].forEach(function (k) { order.push({k: k, c: g[1]}); }); });
        (small ? lay.map(function (l) { return [l]; }) : [lay]).forEach(function (part) {
          var y0 = part[0].top + T;
          part.forEach(function (l) {
            var lo = Math.log10(l.t[0] === "ldc" ? .0095 : .0029), hi = Math.log10(key === "again" ? 4.6 : 1.25);
            l.x = function (v) { return l.a + (Math.log10(v) - lo) / (hi - lo) * (l.b - l.a - 8); };
            S("text", {x: l.a, y: y0 - 11, "class": "dc-col"}, svg, l.t[1]);
            for (var e = 0; e >= lo; e--) {
              S("line", {x1: l.x(Math.pow(10, e)), x2: l.x(Math.pow(10, e)), y1: y0, y2: y0 + body, "class": "ov-grid"}, svg);
              tick10(svg, l.x(Math.pow(10, e)), y0 + body + 19, e, "middle");
            }
            var x0 = l.x(R.full[l.t[0]][key].gm);
            S("line", {x1: x0, x2: x0, y1: y0 + RH / 2, y2: y0 + body, "class": "ov-ten"}, svg);
          });
          errName(svg, {x: 0, y: y0 + body + 19});
          var y1 = y0;
          order.forEach(function (o, n) {
            if (o.head) {
              S("text", {x: 0, y: y1 + GH - 9, "class": "ab-group"}, svg, o.head);
              S("line", {x1: 0, x2: W, y1: y1 + GH, y2: y1 + GH, "class": "ov-rule"}, svg);
              y1 += GH; return;
            }
            var g = S("g", {"class": "ov-row", style: "--d:" + n * 55 + "ms"}, svg), y = y1 + RH / 2, full = o.k === "full", main = full || o.k === "nokb1" || o.k === "1block";
            S("rect", {x: -10, y: y1, width: W + 20, height: RH, rx: 8, "class": "ov-bg"}, g);
            S("line", {x1: 0, x2: W, y1: y1 + RH, y2: y1 + RH, "class": "ov-rule"}, g);
            S("text", {x: 0, y: y + 4.5, "class": main ? "ov-name" : "dc-comp"}, g, small && o.k === "pdfkb" ? "Raw PDFs" : NAME[o.k]);
            part.forEach(function (l) {
              var d = R[o.k][l.t[0]][key], xm = l.x(d.gm), x0 = l.x(R.full[l.t[0]][key].gm), id = "ab-" + key + l.t[0] + n;
              var h0 = S("g", {"class": "ab-cell"}, g);
              if (!full) {
                grad(defs, id, {gradientUnits: "userSpaceOnUse", x1: x0, y1: 0, x2: xm + .01, y2: 0}, [[0, o.c, .08], [1, o.c, .5]]);
                S("rect", {x: Math.min(x0, xm), y: y - 2, width: Math.abs(xm - x0), height: 4, rx: 2, fill: "url(#" + id + ")", "class": "ov-gap", style: "transform-origin:" + x0 + "px " + y + "px"}, h0);
              }
              d.runs.forEach(function (v, i) {
                var dy = key === "again" ? (i - (d.runs.length - 1) / 2) * 7 : 0;
                if (d.range) S("line", {x1: l.x(d.range[i][0]), x2: l.x(d.range[i][1]), y1: y + dy, y2: y + dy, stroke: o.c, "class": "ab-range"}, h0);
                S("circle", {cx: l.x(v), cy: y + dy, r: d.range ? 2.2 : 3.2, "class": d.range ? "ab-run" : "ab-open", style: d.range ? "fill:" + o.c : "stroke:" + o.c}, h0);
              });
              var m = S("g", {"class": "ov-ours", style: "--from:" + (x0 - xm) + "px"}, h0);
              if (full) square(m, xm, y, small ? 5.5 : 6.5, "ab-sq"); else S("circle", {cx: xm, cy: y, r: 5, fill: o.c, "class": "dc-node"}, m);
              S("text", {x: l.end, y: y + 4.5, "class": full ? "ov-ratio" : main ? "dc-val main" : "dc-val", "text-anchor": "end"}, g, two(d.gm));
            });
            var q = part.map(function (l) {
              var r = R[o.k][l.t[0]], f = R.full[l.t[0]][key].gm, u = r[key].gm / f;
              return (part.length > 1 ? "<p class='ab-tip-h'>" + l.t[1] + "</p>" : "") + tl("Geometric mean error", fmt(r[key].gm) + (full ? "" : " <em>(" + (u < 9.95 ? u.toFixed(1) : Math.round(u)) + "× PINNSeek)</em>"), true) +
                tl(r[key].runs.length > 1 ? "Searches" : "One search", r[key].runs.slice().sort(function (a, b) { return a - b; }).map(two).join(", ")) +
                tl("Reported tokens", r.tokens.toFixed(1) + " million") + tl("Run time", r.hours + " h" + (o.k === "era" ? " on one GPU" : ""));
            }).join("");
            tip(g, "<b>" + NAME[o.k] + (part.length < 2 ? " <em>" + part[0].t[1] + "</em>" : "") + "</b>" + q);
            y1 += RH;
          });
        });
      }
    });
  }

  /* ---------------------------------------------------------------- reuse on new cases (Fig. 5 of the paper) */
  // every case in one picture: the columns follow the parameter that changes, with the original problem at its place among
  // them, so that the picture shows how far a design carries from the case it was selected on
  function initGen(root, base) {
    var COLS = {
      ldc: [["Reynolds number", "Re", [["400", "ldc_Re400"], ["1000", "ldc_Re1000"], ["1600", "ldc_Re1600"], ["3200"], ["5000", "ldc_Re5000"], ["7500", "ldc_Re7500"]]]],
      kf: [["Reynolds number", "Re", [["1000", "kf_Re1000_ic0"], ["2000"], ["4000", "kf_Re4000_ic0"]]], ["Initial field", "Initial field", [["1", "kf_Re2000_t2"], ["2", "kf_Re2000_t4"], ["3", "kf_Re2000_t6"]]]],
      naca: [["Angle of attack", "Angle of attack", [["0°", "naca_a0_Re1000"], ["2°", "naca_a2_Re1000"], ["4°", "naca_a4_Re1000"], ["6°", "naca_a6_Re1000"], ["7°"]]], ["Re", "Re", [["500", "naca_a7_Re500"]]], ["Airfoils", "Airfoils", [["2", "naca_two_a7_Re500"]]]],
      bfs: [["Reynolds number", "Re", [["100", "bfs_Re100"], ["200", "bfs_Re200"], ["400", "bfs_Re400"], ["600", "bfs_Re600"], ["800"]]]],
      ks: [["Random initial condition", "Random initial condition", [1, 2, 3, 4, 5, 6, 7, 8].map(function (k) { return [String(k), "ks_ic" + k]; })], ["Domain length", "Domain length", [["12", "ks_L12"], ["16"], ["20", "ks_L20"]]]]};
    var TITLE = {kf_Re2000_t2: "Initial field 1", kf_Re2000_t4: "Initial field 2", kf_Re2000_t6: "Initial field 3", naca_a7_Re500: "Re 500", naca_two_a7_Re500: "Two airfoils, Re 500"};
    var GREY = "#8d90a3", DARK = "#3a3d52", CUT = 0.02;
    return getJSON(base, "gen.json").then(function (D) {
      var P = {}, C = {}, all = [], tip;
      D.rows.forEach(function (r) { P[r.id] = r; r.cases.forEach(function (c) { C[c.id] = c; c.p = r; all.push(c); }); });
      function title(p, g, k) { return TITLE[k[1]] || (g[0] === "Reynolds number" ? "Re " + k[0] : g[0] === "Angle of attack" ? "Angle of attack " + k[0] : g[0] === "Domain length" ? "Domain length " + k[0] : "Initial condition " + k[0]); }
      Object.keys(COLS).forEach(function (p) { COLS[p].forEach(function (g) { g[2].forEach(function (k) { if (k[1]) C[k[1]].title = title(p, g, k); }); }); });
      root.innerHTML = "";

      // the count behind the headline, one mark per case; it is the legend of the chart as well
      function tally(name, key, cls) {
        var n = all.filter(function (c) { return c[key].mean < CUT; }).length, box = h("div", {"class": "ru-marks", "aria-hidden": "true"});
        for (var i = 0; i < all.length; i++) box.appendChild(h("i", {"class": i < n ? "on" : "", style: "--d:" + i * 28 + "ms"}));
        return h("div", {"class": "ru-tally " + cls}, [h("span", {"class": "ru-who", text: name}), box, h("b", {html: n + "<em> of " + all.length + "</em>"})]);
      }
      root.appendChild(h("div", {"class": "ru-count"}, [h("p", {"class": "dc-title", html: "New cases with a mean error below 2%<span class='ru-okey'><i></i>Original problem</span>"}),
        tally("Discovered solver, retrained", "ours", "ours"), tally("Scale-PINN", "scale", "scale")]));

      var main = h("div", {"class": "dc-host"});
      root.appendChild(main);
      root.appendChild(h("div", {"class": "ru-foils"}, [
        h("div", {}, [h("b", {"class": "dc-title", text: "From one airfoil to two"}),
          h("p", {"class": "dc-say", text: "The mean error in speed is 1.2%, compared with 6.1% for Scale-PINN."})]),
        h("div", {"class": "ru-maps"}, [["ref", "Reference"], ["pred", "Discovered PINN solver"]].map(function (m) {
          return h("div", {"class": "pfh-map"}, [h("img", {src: base + "foils_" + m[0] + ".webp", alt: "Speed around two airfoils, " + m[1].toLowerCase(), loading: "lazy", width: "1280", height: "260"}),
            h("span", {"class": "pfh-map-tag", text: m[1]})]);
        }))]));

      var more = [["warm", "Starting from the learned weights", "Significantly lower errors on 20 of 30 cases, at 30–75% of the time limit."],
                  ["round", "One more round on the new case", "Significantly lower errors on 8 of 30 cases, guided by the new reference solution."]];
      var pair = h("div", {"class": "ab-curves ru-more"}, more.map(function (m) {
        return h("div", {}, [h("b", {"class": "dc-title", text: m[1]}), h("p", {"class": "dc-say", text: m[2]}), h("div", {"class": "dc-host"})]);
      }));
      root.appendChild(pair);
      root.appendChild(h("div", {"class": "ov-legend ru-key"}, [["ours", "Significantly lower"], ["ns", "Not significant"], ["up", "Significantly higher"]].map(function (k) {
        return h("span", {}, [h("i", {"class": k[0]}), document.createTextNode(k[1])]);
      })));
      tip = tipBox(root);
      redraw(main, chart);
      more.forEach(function (m, i) { var host = pair.children[i].lastChild; redraw(host, function (W) { strip(host, W, m[0], m[1]); }); });
      once(root);

      function chart(W) {
        var small = W < 640, LINES = small ? [["ldc", "kf"], ["naca", "bfs"], ["ks"]] : [["ldc", "kf", "naca"], ["bfs", "ks"]];
        var L = small ? 34 : 46, GAP = small ? .7 : 1.1, T = 34, PH = small ? 168 : 186, FOOT = 60, H1 = T + PH + FOOT, lo = Math.log10(.0026), hi = Math.log10(14);
        var svg = svgIn(main, W, LINES.length * H1 - 8, "Errors of the retrained solvers and of Scale-PINN on 30 new cases of five problems"), defs = S("defs", {}, svg), n = 0;
        grad(defs, "ru-sq", {x1: 0, y1: 0, x2: 0, y2: 1}, [[0, "#a874cf", 1], [1, "#7a45a5", 1]]);
        grad(defs, "ru-gap", {x1: 0, y1: 0, x2: 0, y2: 1}, [[0, GREY, .5], [1, "#8b56b5", .12]]);
        grad(defs, "ru-band", {x1: 0, y1: 0, x2: 0, y2: 1}, [[0, "#8b56b5", .11], [1, "#8b56b5", .03]]);
        LINES.forEach(function (ids, li) {
          var y0 = li * H1 + T, y1 = y0 + PH, y = function (v) { return y1 - (Math.log10(v) - lo) / (hi - lo) * PH; };
          var units = ids.reduce(function (s, p) { return s + COLS[p].reduce(function (q, g) { return q + g[2].length; }, 0); }, 0) + (ids.length - 1) * GAP;
          var step = Math.min((W - L) / units, small ? 60 : 44), x = L;
          if (!small) step = (W - L) / units;
          for (var e = 1; e >= -2; e--) if (Math.pow(10, e) < 14) {
            S("line", {x1: L, x2: W, y1: y(Math.pow(10, e)), y2: y(Math.pow(10, e)), "class": "ov-grid"}, svg);
            if (e > 0) S("text", {x: L - 8, y: y(10) + 4, "class": "ov-tick", "text-anchor": "end"}, svg, "10"); else tick10(svg, L - 8, y(Math.pow(10, e)) + (e === -2 ? 7 : 4), e, "end");
          }
          if (!small) errName(svg, {transform: "translate(9," + (y0 + y1) / 2 + ") rotate(-90)", "text-anchor": "middle"});
          ids.forEach(function (p) {
            var cols = COLS[p].reduce(function (q, g) { return q + g[2].length; }, 0), x1 = x + cols * step, xa = x;
            S("rect", {x: x, y: y(CUT), width: x1 - x, height: y1 - y(CUT), fill: "url(#ru-band)"}, svg);
            S("line", {x1: x, x2: x1, y1: y(CUT), y2: y(CUT), "class": "ov-ten"}, svg);
            S("line", {x1: x, x2: x1, y1: y1, y2: y1, "class": "ru-axis"}, svg);
            var link = S("a", {href: root.getAttribute("data-res").replace(/assets\/home\/res\/.*$/, "") + "problems/" + p + ".html"}, svg);
            S("text", {x: x, y: y0 - 14, "class": "ov-name"}, link, P[p].name);
            COLS[p].forEach(function (g, gi) {
              var gx = xa + g[2].length * step / 2, wide = g[2].length > 1;
              S("line", {x1: xa + 4, x2: xa + g[2].length * step - 4, y1: y1 + 25, y2: y1 + 25, "class": "ru-br"}, svg);
              italicOf(S("text", {x: small && !wide && gi === 2 ? xa + 2 : gx, y: y1 + 40, "class": "ov-tick", "text-anchor": small && !wide && gi === 2 ? "start" : "middle"}, svg), small ? g[1] : g[0]);
              g[2].forEach(function (k) {
                var cx = xa + step / 2, q = small ? 4.6 : 6, c = C[k[1]];
                S("text", {x: cx, y: y1 + 17, "class": "ru-val" + (c ? "" : " orig"), "text-anchor": "middle"}, svg, k[0]);
                var gr = S("g", {"class": "ru-col", style: "--d:" + (n++) * 26 + "ms"}, svg);
                S("rect", {x: xa + 1, y: y0 - 4, width: step - 2, height: PH + 4, rx: 6, "class": "ru-hit"}, gr);
                if (!c) {
                  S("rect", {x: cx - q, y: y(P[p].original) - q, width: 2 * q, height: 2 * q, rx: q * .55, "class": "ru-orig"}, gr);
                  tip(gr, "<b>" + P[p].name + "</b>" + tl("Original problem", fmt(P[p].original), true));
                } else {
                  var ya = y(c.ours.mean), yb = y(c.scale.mean), near = ya - yb < 2 * q + 2, dx = near ? q + .5 : 0;
                  if (!near) S("rect", {x: cx - 2, y: yb, width: 4, height: ya - yb, rx: 2, fill: "url(#ru-gap)", "class": "ru-gap", style: "transform-origin:" + cx + "px " + yb + "px"}, gr);
                  [["scale", GREY, dx], ["ours", EMBER2, -dx]].forEach(function (m) {
                    var s = c[m[0]].seeds;
                    S("line", {x1: cx + m[2], x2: cx + m[2], y1: y(Math.min.apply(null, s)), y2: y(Math.max.apply(null, s)), stroke: m[1], "class": "ru-range"}, gr);
                  });
                  S("circle", {cx: cx + dx, cy: yb, r: small ? 3.8 : 4.8, fill: GREY, "class": "dc-node"}, gr);
                  var o = S("g", {"class": "ru-ours", style: "--from:" + (yb - ya) + "px"}, gr);
                  square(o, cx - dx, ya, q, "ru-sq");
                  var u = c.scale.mean / c.ours.mean;
                  tip(gr, "<b>" + P[p].name + " <em>" + vh(c.title) + "</em></b>" + tl("Discovered solver, retrained", fmt(c.ours.mean), true) + tl("Scale-PINN", fmt(c.scale.mean)) +
                    tl("Error ratio", (u < 9.95 ? u.toFixed(1) : Math.round(u)) + "×" + (c.ns ? " <em>(not significant)</em>" : "")));
                }
                xa += step;
              });
            });
            x = x1 + GAP * step;
          });
          S("text", {x: L - 8, y: y(CUT) + 2, "class": "ov-ten-t", "text-anchor": "end"}, svg, "2%");
        });
      }
      function italicOf(t, s) { italic(t, s); }

      function strip(host, W, key, name) {
        var L = 48, T = 24, RH = 32, X1 = W - 6, B = T + 5 * RH, lo = Math.log10(.028), hi = Math.log10(26), n = 0;
        var x = function (v) { return L + (Math.log10(v) - lo) / (hi - lo) * (X1 - L); };
        var svg = svgIn(host, W, B + 24, name + ": ratio of the error to that from scratch");
        S("rect", {x: L, y: T, width: x(1) - L, height: B - T, fill: "#8b56b5", "fill-opacity": .05}, svg);
        [[.1, "0.1×"], [1, "1×"], [10, "10×"]].forEach(function (k) {
          S("line", {x1: x(k[0]), x2: x(k[0]), y1: T, y2: B, "class": k[0] === 1 ? "ov-ten" : "ov-grid"}, svg);
          S("text", {x: x(k[0]), y: B + 18, "class": "ov-tick", "text-anchor": "middle"}, svg, k[1]);
        });
        S("text", {x: x(1) - 10, y: T - 9, "class": "ru-dir low", "text-anchor": "end"}, svg, "← lower error");
        S("text", {x: x(1) + 10, y: T - 9, "class": "ru-dir"}, svg, "higher error →");
        D.rows.forEach(function (r, ri) {
          var y = T + ri * RH + RH / 2, used = [];
          S("text", {x: 0, y: y + 4.5, "class": "ov-name"}, svg, r.name);
          S("line", {x1: 0, x2: X1, y1: T + (ri + 1) * RH, y2: T + (ri + 1) * RH, "class": "ov-rule"}, svg);
          r.cases.slice().sort(function (a, b) { return a[key][0] - b[key][0]; }).forEach(function (c) {
            var cx = x(c[key][0]), v = c[key][1], dy = 0, tryY = [0, -7.5, 7.5, -3.8, 3.8];
            for (var i = 0; i < tryY.length; i++) {
              dy = tryY[i];
              if (!used.some(function (u) { return Math.hypot(u[0] - cx, u[1] - dy) < 9; })) break;
            }
            used.push([cx, dy]);
            var g = S("g", {"class": "ru-dot", style: "--d:" + (n++) * 22 + "ms"}, svg);
            S("circle", {cx: cx, cy: y + dy, r: 9, fill: "transparent"}, g);
            S("circle", {cx: cx, cy: y + dy, r: 4.6, "class": v < 0 ? "low" : v > 0 ? "up" : "ns"}, g);
            tip(g, "<b>" + r.name + " <em>" + vh(c.title) + "</em></b>" + tl("Error relative to retraining from scratch", (c[key][0] < 9.95 ? c[key][0].toFixed(2) : Math.round(c[key][0])) + "×", true) +
              tl(v < 0 ? "Significantly lower" : v > 0 ? "Significantly higher" : "Not significant", key === "warm" ? "<em>" + Math.round(r.warm_share * 100) + "% of the time limit</em>" : ""));
          });
        });
      }
    });
  }

  /* ---------------------------------------------------------------- applications (Fig. 6 of the paper) */
  // three findings that open their evidence: the fields beside the reference, and the quantity of the application
  function initApps(root, base) {
    return Promise.all([getJSON(base, "apps.json"), getBin(base, "apps.bin")]).then(function (r) {
      var D = r[0], B = r[1];
      root.innerHTML = "";
      var tipEl = h("div", {"class": "ov-tip", hidden: ""}), views = [], now = 0;
      var KEYS = [["Smoke", "Quebec wildfires", "≤ 0.5 h", "difference in peak time at four cities"],
                  ["Cyl", "Cylinder wake", "0.472", "peak lift coefficient, 0.477 in FEATFLOW"],
                  ["Wing3D", "ONERA M6 wing", "< 3%", "difference in pressure lift at three sections"]];
      var tabs = h("div", {"class": "ap-tabs", role: "group", "aria-label": "Application"}, KEYS.map(function (k, i) {
        var b = h("button", {type: "button", "aria-pressed": i ? "false" : "true"}, [h("span", {"class": "ap-name", html: "<b>" + k[0] + "</b>" + k[1]}), h("strong", {text: k[2]}), h("span", {"class": "ap-what", text: k[3]})]);
        b.addEventListener("click", function () { if (now !== i) open(i); });
        return b;
      }));
      root.appendChild(tabs);
      [smokeView, cylView, wingView].forEach(function (f, i) {
        var v = f(D, B, base, plotHover);
        v.el.hidden = i > 0; views.push(v); root.appendChild(v.el);
      });
      root.appendChild(tipEl);
      function open(i) {
        views[now].stop(); views[now].el.hidden = true; tabs.children[now].setAttribute("aria-pressed", "false");
        now = i; tabs.children[i].setAttribute("aria-pressed", "true"); views[i].el.hidden = false; tipEl.hidden = true;
        views[i].show(); fade(views[i].el);
        if (!views[i].seen && !REDUCE) { views[i].el.classList.add("play"); setTimeout(function () { views[i].el.classList.remove("play"); }, 2600); }
        views[i].seen = true;
      }
      views[0].seen = true; views[0].show(); once(root);

      // the values under the pointer; a click moves the maps to that time
      function plotHover(svg, p, html, pick) {
        var hit = S("rect", {x: p.x0, y: p.y0, width: p.x1 - p.x0, height: p.y1 - p.y0, fill: "transparent", style: pick ? "cursor:pointer" : ""}, svg);
        function at(e) { var b = svg.getBoundingClientRect(); return p.lo + (p.hi - p.lo) * Math.min(1, Math.max(0, (e.clientX - b.left - p.x0) / (p.x1 - p.x0))); }
        hit.addEventListener("mousemove", function (e) {
          var R = root.getBoundingClientRect(), b = svg.getBoundingClientRect();
          tipEl.innerHTML = html(at(e), e.clientY - b.top); tipEl.hidden = false;
          var up = b.top + p.y1 + tipEl.offsetHeight + 30 > window.innerHeight;
          tipEl.style.left = Math.max(0, Math.min(R.width - tipEl.offsetWidth, e.clientX - R.left - tipEl.offsetWidth / 2)) + "px";
          tipEl.style.top = (up ? b.top - R.top - tipEl.offsetHeight - 4 : b.top - R.top + p.y1 + 24) + "px";
        });
        hit.addEventListener("mouseleave", function () { tipEl.hidden = true; });
        if (pick) hit.addEventListener("click", function (e) { pick(at(e)); });
      }
    });
  }
  function near(ts, t) { var k = 0; ts.forEach(function (v, i) { if (Math.abs(v - t) < Math.abs(ts[k] - t)) k = i; }); return k; }
  // the cells inside a body take the mean of their neighbours, so that the field reaches the outline drawn over it
  function whole(e, q) {
    var a = new Uint8Array(q), w = e.w, n = a.length;
    for (var pass = 0; pass < 2; pass++) {
      var b = new Uint8Array(a);
      for (var i = 0; i < n; i++) if (b[i] === 255) {
        var s = 0, m = 0, x = i % w;
        for (var dy = -w; dy <= w; dy += w) for (var dx = -1; dx <= 1; dx++) {
          var j = i + dy + dx;
          if (x + dx < 0 || x + dx >= w || j < 0 || j >= n || b[j] === 255) continue;
          s += b[j]; m++;
        }
        if (m) a[i] = Math.round(s / m);
      }
    }
    return a;
  }
  function trace(svg, xs, ys, x, y, cls) {
    var d = xs.map(function (v, i) { return (i ? "L" : "M") + x(v).toFixed(1) + "," + y(ys[i]).toFixed(1); }).join("");
    return S("path", {d: d, pathLength: 1, "class": cls}, svg);
  }
  function vars(t, s) {                                        // {C|l}: an italic C with a subscript; {v}: an italic v
    s.split(/(\{[^}]+\})/).forEach(function (p) {
      if (!p) return;
      if (p[0] !== "{") { S("tspan", {}, t, p); return; }
      var q = p.slice(1, -1).split("|");
      S("tspan", {"font-style": "italic"}, t, q[0]);
      if (q[1]) { S("tspan", {dy: 3, "class": "ov-sup", "font-style": "italic"}, t, q[1]); S("tspan", {dy: -3}, t, "\u200b"); }
    });
    return t;
  }
  function story(title, text, extra) {
    return h("div", {"class": "ap-story"}, [h("div", {}, [h("b", {"class": "dc-title", text: title}), h("p", {"class": "dc-say", html: text})]), extra || null]);
  }
  function keyRow(items) {
    return h("div", {"class": "ov-legend ap-key"}, items.map(function (k) { return h("span", {}, [h("i", {"class": k[0]}), document.createTextNode(k[1])]); }));
  }
  // a plot over time: axes, a grid, and the line at the time of the maps
  function timePlot(host, W, o) {
    var svg = svgIn(host, W, o.H, o.label), L = o.L, X1 = W - o.R, T = o.T, Bt = o.H - 20;
    var x = function (v) { return L + v / o.max * (X1 - L); }, y = function (v) { return Bt - (v - o.lo) / (o.hi - o.lo) * (Bt - T); };
    o.ys.forEach(function (v) {
      S("line", {x1: L, x2: X1, y1: y(v), y2: y(v), "class": v ? "ov-grid" : "ru-axis"}, svg);
      S("text", {x: L - 7, y: y(v) + 4, "class": "ov-tick", "text-anchor": "end"}, svg, minus(v));
    });
    o.xs.forEach(function (v) { S("text", {x: x(v), y: o.H - 4, "class": "ov-tick", "text-anchor": v === o.max ? "end" : v ? "middle" : "start"}, svg, o.tick ? o.tick(v) : String(v)); });
    var cur = S("line", {x1: 0, x2: 0, y1: T - 4, y2: Bt, "class": "ap-now"}, svg);
    host.now = function (t) { cur.setAttribute("transform", "translate(" + x(t) + ",0)"); };
    return {svg: svg, x: x, y: y, box: {x0: L, x1: X1, y0: T, y1: Bt, lo: 0, hi: o.max}, T: T, B: Bt};
  }

  function smokeView(D, B, base, hover) {
    var S0 = D.smoke, el = h("div", {"class": "ap-view"}), ratio = S0.base.w + " / " + S0.base.h, lon = S0.base.lon, lat = S0.base.lat, k0 = 0;
    function city(c, named) {
      var x = (c.lon - lon[0]) / (lon[1] - lon[0]) * 100, y = (lat[1] - c.lat) / (lat[1] - lat[0]) * 100;
      var west = c.name === "Ottawa" || c.name === "Toronto";
      return h("span", {"class": "pfh-city" + (west ? " west" : ""), style: "left:" + x + "%;top:" + y + "%"}, named ? [h("b", {text: c.name})] : []);
    }
    // parallels every 5° and meridians every 10°, named inside the right and lower edges
    function graticule(m) {
      [40, 45, 50, 55].forEach(function (a) {
        var y = (lat[1] - a) / (lat[1] - lat[0]) * 100;
        m.appendChild(h("i", {"class": "pfh-grat h", style: "top:" + y + "%"}));
        m.appendChild(h("span", {"class": "pfh-grat-l lat", style: "top:" + y + "%", text: a + "°N"}));
      });
      [85, 75, 65].forEach(function (o) {
        var x = (-o - lon[0]) / (lon[1] - lon[0]) * 100;
        m.appendChild(h("i", {"class": "pfh-grat v", style: "left:" + x + "%"}));
        m.appendChild(h("span", {"class": "pfh-grat-l lon", style: "left:" + x + "%", text: o + "°W"}));
      });
    }
    var maps = [mapBox("Finite-volume reference", ratio, "pfh-geo"), mapBox("Discovered PINN solver", ratio, "pfh-geo")];
    maps.forEach(function (m) {
      m.style.backgroundImage = "url('" + base + "smoke_base.webp')";
      graticule(m);
      S0.cities.forEach(function (c) { m.appendChild(city(c, true)); });
    });
    var grid = h("div", {"class": "pfh-maps-2 ap-fit"}, maps);
    function drawMaps(k) {
      [S0.ref, S0.pred].forEach(function (e, j) {
        drawField(maps[j].cv, {e: e, q: frame(B, e, k), cm: SMOKE, norm: function (v) { return Math.sqrt(Math.max(0, v) / 0.7); },
          alpha: function (v) { return Math.min(1, Math.sqrt(Math.max(0, v) / 0.7)) * 0.94; }, dpr: 1.5});
      });
    }
    var hosts = S0.cities.map(function () { return h("div", {"class": "dc-host"}); }), histo = h("div", {"class": "dc-host"});
    var pl = player(S0.hours.length, function (i) { return Math.round(S0.hours[i]) + " h"; }, function (i) { k0 = i; drawMaps(i); mark(); }, 170, grid);
    function mark() { hosts.forEach(function (o) { if (o.now) o.now(S0.hours[k0]); }); }
    function pick(t) { pl.play(false); pl.user = true; pl.set(near(S0.hours, t)); }
    el.appendChild(story("Smoke peaks agree with the reference in time at all four cities",
      "Smoke burden peaks in Montreal and Ottawa after about two days, and in Toronto and New York late on the third day. The rank correlation with aerosol optical depth (AOD) from the GOES-16 satellite is 0.72 for both the solver and the reference."));
    el.appendChild(grid);
    el.appendChild(h("div", {"class": "pfh-fig-row ap-fit"}, [pl, cbar(SMOKE, "0", "0.7", "Smoke burden")]));
    el.appendChild(h("div", {"class": "ap-smoke"}, [
      h("div", {}, [h("b", {"class": "dc-title", text: "Smoke burden over each city"}),
        keyRow([["ln", "Discovered PINN solver"], ["dot", "Finite-volume reference"], ["ring", "GOES-16 AOD, right axis"]]), h("div", {"class": "ap-cities"}, hosts)]),
      h("div", {}, [h("b", {"class": "dc-title", text: "Agreement at every point"}),
        h("p", {"class": "dc-say", text: "Relative error 6% above a burden of 0.1, 32% between 0.001 and 0.01."}), histo])]));
    var TICK = {Montreal: [.15, 2.5], Ottawa: [.3, 2.5], Toronto: [.4, 1.5], "New York": [.15, 1]};
    function peak(ts, v) { return ts[v.indexOf(Math.max.apply(null, v))]; }
    var again = S0.cities.map(function (c, i) {
      return redraw(hosts[i], function (W) {
        var top = 1.12 * Math.max.apply(null, c.ref.concat(c.pred)), at = 1.12 * Math.max.apply(null, c.aod.map(function (a) { return a[1]; })), tk = TICK[c.name];
        var p = timePlot(hosts[i], W, {H: 128, L: 32, R: 26, T: 26, lo: 0, hi: top, max: 72, ys: [0, tk[0]], xs: [0, 24, 48, 72], tick: function (v) { return v + " h"; }, label: "Smoke burden over " + c.name});
        S("text", {x: p.box.x0, y: 13, "class": "ov-name"}, p.svg, c.name);
        var tx = S("text", {x: p.box.x1, y: 13, "class": "ov-tick", "text-anchor": "end"}, p.svg, "Peak ");
        S("tspan", {"class": "ap-pk"}, tx, peak(S0.series_hours, c.pred) + " h"); S("tspan", {}, tx, ", reference " + peak(S0.hours, c.ref) + " h");
        var ya = function (v) { return p.B - v / at * (p.B - p.T); };
        S("text", {x: W, y: ya(tk[1]) + 4, "class": "ov-tick", "text-anchor": "end"}, p.svg, String(tk[1]));
        c.aod.forEach(function (a) { S("circle", {cx: p.x(a[0]), cy: ya(a[1]), r: 2.5, "class": "ap-ring"}, p.svg); });
        trace(p.svg, S0.series_hours, c.pred.map(function (v) { return Math.max(0, v); }), p.x, p.y, "dc-line ap-line");
        S0.hours.forEach(function (t, j) { S("circle", {cx: p.x(t), cy: p.y(c.ref[j]), r: 1.9, "class": "ap-ref"}, p.svg); });
        hover(p.svg, p.box, function (t) {
          var j = near(S0.hours, t), a = c.aod.filter(function (q) { return Math.abs(q[0] - S0.hours[j]) <= 1; })[0];
          return "<b>" + c.name + " <em>" + Math.round(S0.hours[j]) + " h</em></b>" + tl("Discovered PINN solver", c.pred[near(S0.series_hours, S0.hours[j])].toFixed(3).replace("-0.000", "0.000"), true) +
            tl("Finite-volume reference", c.ref[j].toFixed(3)) + (a ? tl("GOES-16 AOD", a[1].toFixed(2)) : "");
        }, pick);
        mark();
      });
    });
    again.push(redraw(histo, function (W) {
      W = Math.min(W, 300);
      var H = S0.hist, L = 44, T = 8, Z = W - L - 6, Bt = T + Z, svg = svgIn(histo, W, Bt + 40, "Predicted against reference smoke burden"), cv = h("canvas", {width: H.n, height: H.n});
      var ctx = cv.getContext("2d"), im = ctx.createImageData(H.n, H.n);
      for (var i = 0; i < H.level.length; i++) {
        var f = +H.level[i] / 9;                               // from a pale to a deep violet with the logarithm of the count
        im.data[4 * i] = 226 - f * 142; im.data[4 * i + 1] = 214 - f * 174; im.data[4 * i + 2] = 240 - f * 113; im.data[4 * i + 3] = f ? 255 : 0;
      }
      ctx.putImageData(im, 0, 0);
      [0, -1, -2, -3].forEach(function (e) {
        var q = Z * (e + 3) / 3;
        S("line", {x1: L, x2: L + Z, y1: Bt - q, y2: Bt - q, "class": e === -3 ? "ru-axis" : "ov-grid"}, svg);
        S("line", {x1: L + q, x2: L + q, y1: T, y2: Bt, "class": e === -3 ? "ru-axis" : "ov-grid"}, svg);
        tick10(svg, L - 7, Bt - q + 4, e, "end"); tick10(svg, L + q, Bt + 17, e, e ? "middle" : "end");
      });
      S("image", {x: L, y: T, width: Z, height: Z, href: cv.toDataURL(), style: "image-rendering:pixelated", "class": "ap-hist"}, svg);
      S("line", {x1: L, y1: Bt, x2: L + Z, y2: T, "class": "ap-one"}, svg);
      var r2 = S("text", {x: L + Z - 8, y: Bt - 28, "class": "dc-end", "text-anchor": "end"}, svg);
      S("tspan", {"font-style": "italic"}, r2, "R"); S("tspan", {dy: -5, "font-size": 10}, r2, "2"); S("tspan", {dy: 5}, r2, " = " + H.r2);
      S("text", {x: L + Z - 8, y: Bt - 11, "class": "ov-tick", "text-anchor": "end"}, svg, H.pairs.toLocaleString("en-US") + " pairs");
      S("text", {x: L + Z / 2, y: Bt + 35, "class": "ov-tick", "text-anchor": "middle"}, svg, "Finite-volume reference");
      S("text", {transform: "translate(10," + (T + Z / 2) + ") rotate(-90)", "class": "ov-tick", "text-anchor": "middle"}, svg, "Discovered PINN solver");
    }));
    onResize(grid, function () { drawMaps(k0); });
    return {el: el, show: function () { again.forEach(function (f) { f(); }); drawMaps(k0); }, stop: function () { pl.play(false); }};
  }

  function cylView(D, B, base, hover) {
    var C = D.cyl, el = h("div", {"class": "ap-view"}), k0 = 0, ratio = ((C.x[1] - C.x[0]) / (C.y[1] - C.y[0])).toFixed(3);
    var maps = [mapBox("CFD reference", ratio), mapBox("Discovered PINN solver", ratio)], grid = h("div", {"class": "pfh-maps-col ap-fit"}, maps);
    function after(ctx, W, H) {
      var sx = W / (C.x[1] - C.x[0]), sy = H / (C.y[1] - C.y[0]);
      ctx.beginPath(); ctx.arc((C.circle[0] - C.x[0]) * sx, H - (C.circle[1] - C.y[0]) * sy, C.circle[2] * sx, 0, 2 * Math.PI);
      ctx.fillStyle = "#fff"; ctx.fill(); ctx.lineWidth = Math.max(1, W / 700); ctx.strokeStyle = "#454859"; ctx.stroke();
      C.probes.forEach(function (p) {
        var x = (p.x - C.x[0]) * sx, y = H - (p.y - C.y[0]) * sy, d = W / 170;
        ctx.beginPath(); ctx.moveTo(x - d, y - d); ctx.lineTo(x + d, y + d); ctx.moveTo(x + d, y - d); ctx.lineTo(x - d, y + d);
        ctx.lineWidth = Math.max(1.5, W / 480); ctx.strokeStyle = "#1d1f2c"; ctx.stroke();
      });
    }
    function drawMaps(k) {
      [C.ref, C.pred].forEach(function (e, j) { drawField(maps[j].cv, {e: e, q: whole(e, frame(B, e, k)), cm: DIV, norm: lin(-45, 45), dpr: 1.5, after: after}); });
    }
    var hosts = [0, 1, 2].map(function () { return h("div", {"class": "dc-host"}); });
    var pl = player(C.t.length, function (i) { return "t = " + C.t[i].toFixed(2); }, function (i) { k0 = i; drawMaps(i); mark(); }, 200, grid);
    function mark() { hosts.forEach(function (o) { if (o.now) o.now(C.t[k0]); }); }
    function pick(t) { pl.play(false); pl.user = true; pl.set(near(C.t, t)); }
    el.appendChild(story("Three shedding cycles, with lift close to an independent computation",
      "All six extrema of the lift coefficient are within 5% of the FEATFLOW values. The kinks in the curve coincide with the boundaries of the 16 time windows."));
    el.appendChild(grid);
    el.appendChild(h("div", {"class": "pfh-fig-row ap-fit"}, [pl, cbar(DIV, "−45", "45", "Vorticity")]));
    el.appendChild(h("div", {"class": "ap-lift"}, [h("b", {"class": "dc-title", text: "Lift coefficient"}),
      keyRow([["ln", "Discovered PINN solver"], ["dot", "CFD reference"], ["ff", "FEATFLOW"]]), hosts[0]]));
    el.appendChild(h("div", {"class": "ap-lift"}, [h("b", {"class": "dc-title", html: "Cross-stream velocity at the marked points"}), h("div", {"class": "ab-curves ap-probes"}, [hosts[1], hosts[2]])]));
    var XS = [0, .2, .4, .6, .8, 1, 1.2], again = [redraw(hosts[0], function (W) {
      var p = timePlot(hosts[0], W, {H: 208, L: 34, R: 8, T: 26, lo: -.56, hi: .56, max: 1.2, ys: [-.5, 0, .5], xs: W < 480 ? [0, .4, .8, 1.2] : XS, label: "Lift coefficient over time"}), f = C.lift;
      trace(p.svg, f.featflow_t, f.featflow, p.x, p.y, "ap-ff");
      trace(p.svg, f.t, f.pred, p.x, p.y, "dc-line ap-line");
      C.t.forEach(function (t, i) { S("circle", {cx: p.x(t), cy: p.y(f.ref[i]), r: 2.3, "class": "ap-ref"}, p.svg); });
      var top = Math.max.apply(null, f.pred), tx = S("text", {x: p.x(f.t[f.pred.indexOf(top)]), y: p.y(top) - 11, "class": "ov-tick", "text-anchor": "middle"}, p.svg, "Peak ");
      S("tspan", {"class": "ap-pk"}, tx, top.toFixed(3)); S("tspan", {}, tx, ", FEATFLOW " + Math.max.apply(null, f.featflow).toFixed(3));
      hover(p.svg, p.box, function (t) {
        var j = near(C.t, t), q = C.t[j];
        return "<b>Lift coefficient <em><i>t</i> = " + q.toFixed(2) + "</em></b>" + tl("Discovered PINN solver", minus(f.pred[near(f.t, q)].toFixed(3)), true) + tl("CFD reference", minus(f.ref[j].toFixed(3))) + tl("FEATFLOW", minus(f.featflow[near(f.featflow_t, q)].toFixed(3)));
      }, pick);
      mark();
    })].concat(C.probes.map(function (b, n) {
      var x0 = b.x.toFixed(1);
      return redraw(hosts[n + 1], function (W) {
        var m = n ? .72 : .95, p = timePlot(hosts[n + 1], W, {H: 150, L: 34, R: 8, T: 26, lo: -m, hi: m, max: 1.2, ys: [-.5, 0, .5], xs: [0, .4, .8, 1.2], label: "Cross-stream velocity at x = " + x0});
        vars(S("text", {x: p.box.x0, y: 13, "class": "ov-axis"}, p.svg), "{v} at {x} = " + x0);
        S("text", {x: p.box.x1, y: 13, "class": "ov-tick", "text-anchor": "end"}, p.svg, "Relative error " + ["3.0%", "4.6%"][n]);
        trace(p.svg, C.probe_t, b.pred, p.x, p.y, "dc-line ap-line");
        C.t.forEach(function (t, i) { S("circle", {cx: p.x(t), cy: p.y(b.ref[i]), r: 2.3, "class": "ap-ref"}, p.svg); });
        hover(p.svg, p.box, function (t) {
          var j = near(C.t, t);
          return "<b><span><i>v</i> at <i>x</i> = " + x0 + "</span> <em><i>t</i> = " + C.t[j].toFixed(2) + "</em></b>" + tl("Discovered PINN solver", minus(b.pred[near(C.probe_t, C.t[j])].toFixed(3)), true) + tl("CFD reference", minus(b.ref[j].toFixed(3)));
        }, pick);
        mark();
      });
    }));
    onResize(grid, function () { drawMaps(k0); });
    return {el: el, show: function () { again.forEach(function (f) { f(); }); drawMaps(k0); }, stop: function () { pl.play(false); }};
  }

  function wingView(D, B, base, hover) {
    var Wd = D.wing, el = h("div", {"class": "ap-view"}), X = Wd.x, Y = Wd.y, SX = X[1] - X[0], SY = Y[1] - Y[0], wing = h("div", {"class": "dc-host ap-wing"});
    // windows of the paper: from 0.2 ahead of the leading edge, 1.6 long, |y| <= 0.3
    var cols = Wd.sections.map(function (s) {
      var lead = Math.min.apply(null, s.outline.map(function (p) { return p[0]; })), x0 = lead - .2;
      var maps = [mapBox("CFD reference", "1.6 / .6"), mapBox("Discovered PINN solver", "1.6 / .6")];
      maps.forEach(function (m) { m.cv.style.cssText = "inset:auto;width:" + SX / 1.6 * 100 + "%;height:" + SY / .6 * 100 + "%;left:" + (X[0] - x0) / 1.6 * 100 + "%;top:" + (.3 - Y[1]) / .6 * 100 + "%"; });
      return {s: s, maps: maps, host: h("div", {"class": "dc-host"})};
    });
    var grid = h("div", {"class": "ap-secs"}, cols.map(function (c) {
      return h("div", {}, [h("p", {"class": "ap-z", html: "<i>z</i> = " + c.s.z}), c.maps[0], c.maps[1], c.host]);
    }));
    el.appendChild(story("Lift close to the reference, although the suction peak is too weak",
      "The solver underestimates suction near the leading edge by up to 15%, yet the pressure contribution to lift differs from the finite-volume result by less than 3% at all three sections.", wing));
    el.appendChild(grid);
    var bar = cbar(DIV, "0", "1.2", "Speed");
    el.appendChild(h("div", {"class": "pfh-fig-row ap-wkey"}, [keyRow([["ln", "Discovered PINN solver"], ["dot", "CFD reference"]]), bar]));
    function drawMaps() {
      cols.forEach(function (c) {
        function after(ctx, W, H) {
          ctx.beginPath();
          c.s.outline.forEach(function (p, i) { var x = (p[0] - X[0]) / SX * W, y = H - (p[1] - Y[0]) / SY * H; if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
          ctx.closePath(); ctx.fillStyle = "#fff"; ctx.fill(); ctx.lineWidth = Math.max(1, W / 600); ctx.strokeStyle = "#454859"; ctx.stroke();
        }
        [c.s.ref, c.s.pred].forEach(function (e, j) { drawField(c.maps[j].cv, {e: e, q: whole(e, frame(B, e)), cm: DIV, norm: two(0, 1, 1.2), after: after}); });
      });
    }
    var again = cols.map(function (c) {
      var s = c.s, low = s.cp_ref_xc[s.cp_ref.indexOf(Math.min.apply(null, s.cp_ref))];
      return redraw(c.host, function (W) {
        var H = 196, L = 34, T = 12, Bt = H - 34, X1 = W - 6, svg = svgIn(c.host, W, H, "Pressure coefficient around the section at z = " + s.z);
        var x = function (v) { return L + (v + .02) / 1.02 * (X1 - L); }, y = function (v) { return Bt - (v + .95) / 1.85 * (Bt - T); };
        [.5, 0, -.5].forEach(function (v) {
          S("line", {x1: L, x2: X1, y1: y(v), y2: y(v), "class": v ? "ov-grid" : "ru-axis"}, svg);
          S("text", {x: L - 7, y: y(v) + 4, "class": "ov-tick", "text-anchor": "end"}, svg, minus(v));
        });
        [0, .5, 1].forEach(function (v) { S("text", {x: x(v), y: Bt + 16, "class": "ov-tick", "text-anchor": v === 1 ? "end" : "middle"}, svg, String(v)); });
        vars(S("text", {x: (L + X1) / 2, y: Bt + 31, "class": "ov-tick", "text-anchor": "middle"}, svg), "{x}/{c}");
        vars(S("text", {x: X1, y: T + 6, "class": "ov-axis", "text-anchor": "end"}, svg), "Pressure coefficient {C|p}");
        trace(svg, s.cp_xc, s.cp_pred, x, y, "dc-line ap-line");
        s.cp_ref_xc.forEach(function (v, i) { S("circle", {cx: x(v), cy: y(s.cp_ref[i]), r: 2.1, "class": "ap-ref"}, svg); });
        S("text", {x: x(low) + 12, y: y(Math.min.apply(null, s.cp_ref)) + 9, "class": "ov-tick"}, svg, "Suction peak");
      });
    });
    // the wing cut open at the section nearest its root, whose outline would lie on that section: every station is interpolated between the three sections, whose edges are straight
    again.push(redraw(wing, function (W) {
      W = Math.min(W, 420);
      var a = Wd.sections[0], b = Wd.sections[2], k = (W - 104) / 1.92, H = .97 * k, svg = svgIn(wing, W, H, "The wing and its three sections");
      function at(z, close) {
        var f = (z - .1) / 1.2;
        return a.outline.map(function (p, i) {
          var q = b.outline[i], px = p[0] + (q[0] - p[0]) * f, py = p[1] + (q[1] - p[1]) * f;
          return (i ? "L" : "M") + (52 + (px + z * .36) * k).toFixed(1) + "," + (H - .09 * k - (py + z * .5) * k).toFixed(1);
        }).join("") + "Z";
      }
      for (var i = 192; i >= 0; i--) { var g = 236 - i * .14; S("path", {d: at(.1 + i / 192 * 1.37), fill: "rgb(" + [g - 6, g - 7, g + 4].map(Math.round).join(",") + ")"}, svg); }
      Wd.sections.slice().reverse().forEach(function (s) {
        S("path", {d: at(s.z), "class": "ap-sec"}, svg);
        var te = s.outline[0];
        vars(S("text", {x: 52 + (te[0] + s.z * .36) * k + 9, y: H - .09 * k - (te[1] + s.z * .5) * k + 5, "class": "ov-axis"}, svg), "{z} = " + s.z);
      });
      [.25, .7, 1.15].forEach(function (z) {
        var f = (z - .1) / 1.2, m = Infinity, my = 0;
        a.outline.forEach(function (p, i) { var q = b.outline[i], px = p[0] + (q[0] - p[0]) * f; if (px < m) { m = px; my = p[1] + (q[1] - p[1]) * f; } });
        var ex = 52 + (m + z * .36) * k - 9, ey = H - .09 * k - (my + z * .5) * k;
        S("path", {d: "M" + (ex - 38) + "," + ey + "H" + ex + "m-5,-3.5l5,3.5l-5,3.5", "class": "ap-flow"}, svg);
        if (z === 1.15) S("text", {x: ex - 38, y: ey - 9, "class": "ov-tick"}, svg, "Flow");
      });
    }));
    onResize(grid, drawMaps);
    return {el: el, show: function () { again.forEach(function (f) { f(); }); drawMaps(); }, stop: function () {}};
  }

  /* ---------------------------------------------------------------- start */
  ready(function () {
    var FIGS = {"fig-gen": initGen, "fig-apps": initApps, "fig-pair": initPair, "fig-disc": initDisc, "fig-abl": initAbl};
    function start(el) {
      if (el.dataset.started) return;
      el.dataset.started = "1";
      if (!window.fetch) return;
      var keep = el.innerHTML;
      el.classList.add("pfh-fig-live");
      FIGS[el.id](el, el.getAttribute("data-res")).catch(function (err) {
        el.classList.remove("pfh-fig-live");
        el.innerHTML = keep;                                   // the paper's figure stays
        if (window.console) console.warn("figure", el.id, err);
      });
    }
    var els = Object.keys(FIGS).map(function (id) { return document.getElementById(id); }).filter(Boolean);
    if (!window.IntersectionObserver) { els.forEach(start); return; }
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (en) { if (en.isIntersecting) { io.unobserve(en.target); start(en.target); } });
    }, {rootMargin: "400px 0px"});
    els.forEach(function (el) { io.observe(el); });
  });
})();
