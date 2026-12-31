/* PINNSeek review site: equations, charts and the figure lightbox. No storage; visits are counted by GoatCounter,
   without cookies (overrides/partials/integrations/analytics/goatcounter.html). */
(function () {
  "use strict";

  var MACROS = {
    "\\pd": "\\frac{\\partial #1}{\\partial #2}",
    "\\pdn": "\\frac{\\partial^{#1} #2}{\\partial #3^{#1}}"
  };
  // the charts of the case pages in the palette of the landing page (assets/home/results.js; author, 2026-10-23)
  var FONT = '"Helvetica Web", Helvetica, Arial, sans-serif';
  var INK = "#1d1f2c", INK2 = "#454859", INK3 = "#6f7386", GRID = "#e9e6f1", AXIS = "#cfcadd";
  var VIOLET = "#8b56b5", PALE = "#dcc8ec", PALE_EDGE = "#a874cf", DARK = "#3a3d52";
  var TIP = {backgroundColor: "#ffffff", borderColor: "#e4e1ee", borderWidth: 1, padding: [9, 12],
             textStyle: {fontFamily: FONT, fontSize: 12.5, color: INK},
             extraCssText: "border-radius: 10px; box-shadow: 0 12px 30px rgba(44, 38, 96, .14);"};
  // axis titles with an italic L (ECharts rich text)
  var L2_RICH = {fontFamily: FONT, fontSize: 12, color: INK2, rich: {i: {fontStyle: "italic", fontFamily: FONT, fontSize: 12, color: INK2}}};

  function onReady(fn) {
    if (document.readyState !== "loading") fn(); else document.addEventListener("DOMContentLoaded", fn);
  }

  function readJSON(id) {
    var el = document.getElementById(id);
    return el ? JSON.parse(el.textContent) : null;
  }

  function sup(n) {
    var map = {"-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
               "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"};
    return String(n).split("").map(function (c) { return map[c] || c; }).join("");
  }
  function logLabel(v) {
    var e = Math.round(Math.log10(v));
    if (Math.abs(Math.log10(v) - e) > 1e-6) return "";
    if (e === 0) return "1";
    if (e === 1) return "10";
    return "10" + sup(e);
  }
  function fmt(v) {
    if (v === null || v === undefined) return "";
    if (v >= 0.001 && v < 1000) return v.toPrecision(3);                  // three digits, as the tables of the paper
    var e = Math.floor(Math.log10(v)), m = v / Math.pow(10, e);
    return m.toPrecision(3) + "×10" + sup(e);
  }

  /* ---------------------------------------------------------------- equations */
  function renderMath() {
    if (!window.renderMathInElement) return;
    window.renderMathInElement(document.body, {
      delimiters: [
        {left: "\\[", right: "\\]", display: true},
        {left: "$", right: "$", display: false}
      ],
      macros: MACROS,
      throwOnError: false,
      ignoredClasses: ["chart", "md5"]
    });
  }

  /* ---------------------------------------------------------------- lightbox */
  function lightbox() {
    var box = document.getElementById("lightbox");
    if (!box) return;
    var img = box.querySelector("img");
    document.querySelectorAll("img.zoom").forEach(function (el) {
      var link = el.closest("a");
      (link || el).addEventListener("click", function (ev) {
        ev.preventDefault();
        img.src = link ? link.getAttribute("href") : el.src;
        img.alt = el.alt;
        box.classList.add("open");
      });
    });
    box.addEventListener("click", function () { box.classList.remove("open"); img.src = ""; });
    document.addEventListener("keydown", function (ev) { if (ev.key === "Escape") box.click(); });
  }

  /* ---------------------------------------------------------------- overview chart (home) */
  function overviewChart() {
    // drawn in SVG at its real width (author 2026-12-31): the discovered solver, the four methods and the gap to the best of them
    var el = document.getElementById("overview-chart");
    var data = readJSON("overview-data");
    if (!el || !data) return;
    var OURS = "Discovered PINN solver", NS = "http://www.w3.org/2000/svg";
    var others = Object.keys(data.colors).slice(1);
    var COLOR = {"Discovered PINN solver": "#8b56b5", "Scale-PINN": "#3a3d52", "APTS": "#4f82bd", "SPINN": "#9cc0e6", "DSGNAR": "#a5a8b8"};
    var NOTRUN = {"no-setup": "setup exceeds the training time", "OOM": "out of GPU memory", "time": "exceeds the training time"};
    var NOTSIG = {heatlt: 1};   // the best of the four does not differ significantly (Results 2.1 of the paper)
    var rows = data.problems.map(function (p) {
      var ran = others.filter(function (m) { return p.methods[m].status === "ok"; })
                      .sort(function (a, b) { return p.methods[a].mean - p.methods[b].mean; });
      return {p: p, ran: ran, best: ran[0], ratio: p.methods[ran[0]].mean / p.methods[OURS].mean};
    }).sort(function (a, b) { return b.ratio - a.ratio; });
    function ratioText(r) {
      return r < 10 ? r.toFixed(1) : r < 1000 ? String(Math.round(r)) : (Math.round(r / 1000) * 1000).toLocaleString("en");
    }
    function add(n, at, to, text) {
      var e = document.createElementNS(NS, n);
      for (var k in at) e.setAttribute(k, at[k]);
      if (text !== undefined) e.textContent = text;
      if (to) to.appendChild(e);
      return e;
    }
    el.setAttribute("role", "group");
    el.innerHTML = "<div class='ov-legend'></div><div class='ov-plot'></div><div class='ov-tip' hidden></div>";
    var legend = el.children[0], plot = el.children[1], tip = el.children[2];
    [OURS].concat(others).forEach(function (m) {
      var s = document.createElement("span");
      s.className = m === OURS ? "ours" : "";
      s.innerHTML = "<i style='background:" + COLOR[m] + "'></i>" + (m === OURS ? "PINNSeek, discovered solver" : m);
      s.addEventListener("mouseenter", function () { el.setAttribute("data-m", m); });
      s.addEventListener("mouseleave", function () { el.removeAttribute("data-m"); });
      legend.appendChild(s);
    });

    function tipFor(r) {
      var lines = [OURS].concat(r.ran, others.filter(function (m) { return r.ran.indexOf(m) < 0; })).map(function (m) {
        var c = r.p.methods[m];
        return "<div class='" + (m === OURS ? "ours" : "") + "'><span><i style='background:" + COLOR[m] + "'></i>" + (m === OURS ? "PINNSeek" : m) + "</span><span>" +
               (c.status === "ok" ? fmt(c.mean) + " <em>± " + fmt(c.std) + "</em>" : "<em>" + NOTRUN[c.status] + "</em>") + "</span></div>";
      }).join("");
      return "<b>" + esc(r.p.name) + " <em>" + r.p.time + " s</em></b>" + lines + (NOTSIG[r.p.id] ? "<p>Difference from " + r.best + " not significant</p>" : "");
    }

    var W = 0;
    function draw() {
      if (el.clientWidth === W) return;
      W = el.clientWidth;
      var small = W < 640, RH = small ? 30 : 32, TOP = 40, H = TOP + rows.length * RH + 46;
      var L = small ? 78 : 146, R = W - (small ? 56 : 104), NR = small ? 34 : 58, Q = small ? 5 : 6.5;   // the plot, and the strip of the methods without a result
      var X1 = R - NR, lo = -7, hi = Math.log10(3.2);
      var x = function (v) { return L + (Math.log10(v) - lo) / (hi - lo) * (X1 - L); };
      plot.textContent = "";
      var svg = add("svg", {width: W, height: H, viewBox: "0 0 " + W + " " + H, "aria-label": "Mean relative L2 error of five methods on 18 problems"}, plot);
      var defs = add("defs", {}, svg), base = TOP + rows.length * RH;
      var g1 = add("linearGradient", {id: "ov-sq", x1: 0, y1: 0, x2: 0, y2: 1}, defs);
      add("stop", {offset: 0, "stop-color": "#a874cf"}, g1); add("stop", {offset: 1, "stop-color": "#7a45a5"}, g1);
      var g3 = add("linearGradient", {id: "ov-low", x1: 0, y1: 0, x2: 1, y2: 0}, defs);
      add("stop", {offset: 0, "stop-color": "#8b56b5", "stop-opacity": 0}, g3); add("stop", {offset: 1, "stop-color": "#8b56b5", "stop-opacity": .085}, g3);
      // below 10% error
      var x10 = x(.1);
      add("rect", {x: L, y: TOP - 4, width: x10 - L, height: base - TOP + 4, fill: "url(#ov-low)"}, svg);
      for (var e = -7; e <= 0; e++) {
        var gx = x(Math.pow(10, e));
        if (e !== -1) add("line", {x1: gx, x2: gx, y1: TOP, y2: base, "class": "ov-grid"}, svg);
        if (small && (e + 7) % 2) continue;
        var t = add("text", {x: gx, y: base + 19, "class": "ov-tick", "text-anchor": "middle"}, svg, e ? "10" : "1");
        if (e) add("tspan", {dy: -4.5, "class": "ov-sup"}, t, "−" + -e);
      }
      add("line", {x1: x10, x2: x10, y1: TOP - 4, y2: base, "class": "ov-ten"}, svg);
      add("text", {x: x10, y: TOP - 11, "class": "ov-ten-t", "text-anchor": "middle"}, svg, "10% error");
      add("text", {x: 0, y: TOP - 11, "class": "ov-head"}, svg, "Problem");
      if (!small) add("text", {x: L - 18, y: TOP - 11, "class": "ov-head", "text-anchor": "end"}, svg, "Time limit");
      add("text", {x: W, y: TOP - 11, "class": "ov-head", "text-anchor": "end"}, svg, small ? "Ratio" : "Best of four / ours");
      if (NR) add("text", {x: X1 + NR / 2 + 4, y: base + 19, "class": "ov-tick", "text-anchor": "middle"}, svg, "No result");
      var ax = add("text", {x: (L + X1) / 2, y: base + 40, "class": "ov-axis", "text-anchor": "middle"}, svg, "Mean relative ");
      add("tspan", {"font-style": "italic"}, ax, "L"); add("tspan", {dy: -4, "class": "ov-sup"}, ax, "2"); add("tspan", {dy: 4}, ax, " error");

      rows.forEach(function (r, i) {
        var g = add("g", {"class": "ov-row" + (NOTSIG[r.p.id] ? " ns" : ""), style: "--d:" + i * 40 + "ms"}, svg);
        var top = TOP + i * RH, y = top + RH / 2, xo = x(r.p.methods[OURS].mean), xb = x(r.p.methods[r.best].mean);
        add("rect", {x: -10, y: top, width: W + 20, height: RH, rx: 8, "class": "ov-bg"}, g);
        add("line", {x1: 0, x2: W, y1: top + RH, y2: top + RH, "class": "ov-rule"}, g);
        var a = add("a", {href: "problems/" + r.p.id + ".html"}, g);
        add("text", {x: 0, y: y + 4.5, "class": "ov-name"}, a, r.p.name);
        if (!small) add("text", {x: L - 18, y: y + 4.5, "class": "ov-time", "text-anchor": "end"}, g, r.p.time + " s");
        var gid = "ov-g" + i, gr = add("linearGradient", {id: gid, gradientUnits: "userSpaceOnUse", x1: xo, y1: 0, x2: xb, y2: 0}, defs);
        add("stop", {offset: 0, "stop-color": "#8b56b5", "stop-opacity": .75}, gr); add("stop", {offset: 1, "stop-color": "#8b56b5", "stop-opacity": .14}, gr);
        add("rect", {x: xo, y: y - 2, width: Math.max(0, xb - xo), height: 4, rx: 2, fill: "url(#" + gid + ")", "class": "ov-gap", style: "transform-origin:" + xb + "px " + y + "px"}, g);
        // the four methods: marks that would cover each other step above or below the line; the best stays on it
        var put = [{x: xo, y: 0}], D = small ? 7 : 9.5;
        var marks = r.ran.map(function (m) {
          var cx = x(r.p.methods[m].mean), cy = 0;
          [0, -7, 7, -11, 11].some(function (o) {
            cy = o;
            return put.every(function (q, n) { return Math.hypot(q.x - cx, q.y - o) >= (n ? D : Q + 2); });   // the first is the discovered solver
          });
          put.push({x: cx, y: cy});
          return {m: m, x: cx, y: y + cy};
        });
        marks.reverse().forEach(function (k) {
          var c = add("circle", {cx: k.x, cy: k.y, r: (k.m === r.best ? 5 : 4.2) - (small ? .8 : 0), fill: COLOR[k.m], "class": "ov-dot" + (k.m === r.best ? " best" : ""), "data-m": k.m}, g);
          c.addEventListener("click", function () {
            showDriver("", k.m, r.p.id, r.p.name, data.dirs[k.m], (data.files[r.p.id] || {})[k.m] || [], "run.py");
          });
        });
        if (NR) others.filter(function (m) { return r.ran.indexOf(m) < 0; }).forEach(function (m, j, all) {
          add("circle", {cx: X1 + NR / 2 + 4 + (j - (all.length - 1) / 2) * (small ? 11 : 15), cy: y, r: small ? 3.1 : 3.7, "class": "ov-none", stroke: COLOR[m], "data-m": m}, g);
        });
        var o = add("a", {href: "problems/" + r.p.id + ".html", tabindex: -1, "class": "ov-ours", style: "--from:" + (xb - xo) + "px"}, g);
        add("rect", {x: xo - Q, y: y - Q, width: 2 * Q, height: 2 * Q, rx: Q * .55, fill: "url(#ov-sq)"}, o);
        var rt = add("text", {x: W, y: y + 5, "class": "ov-ratio", "text-anchor": "end"}, g, ratioText(r.ratio));
        add("tspan", {"class": "ov-x", dx: 1}, rt, "×");
        g.addEventListener("mouseenter", function () {
          tip.innerHTML = tipFor(r); tip.hidden = false;
          var below = i < rows.length - 6, h = tip.offsetHeight, w = tip.offsetWidth;
          tip.style.left = Math.max(0, Math.min(W - w, Math.max(L + 8, Math.min(xo, x10 - w - 24)))) + "px";
          tip.style.top = plot.offsetTop + (below ? top + RH + 8 : top - h - 8) + "px";
        });
        g.addEventListener("mouseleave", function () { tip.hidden = true; });
      });
    }
    draw();
    window.addEventListener("resize", draw);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { W = 0; draw(); });
    // once, when the chart comes into view: each solver leaves the best of the four and moves to its own error
    if (!("IntersectionObserver" in window) || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    el.classList.add("wait");
    var io = new IntersectionObserver(function (es) {
      if (!es.some(function (q) { return q.isIntersecting; })) return;
      io.disconnect(); el.classList.remove("wait"); el.classList.add("play");
      setTimeout(function () { el.classList.remove("play"); }, 2200);
    }, {rootMargin: "0px 0px -30% 0px"});
    io.observe(el);
  }

  /* ---------------------------------------------------------------- per-problem chart (Extended Data Fig. 1 panel) */
  function problemChart() {
    var el = document.getElementById("problem-chart");
    var data = readJSON("problem-data");
    if (!el || !data || !window.echarts) return;
    var chart = echarts.init(el, null, {renderer: "svg"});
    var bars = data.bars;
    var LABEL = {"Discovery run": "Discovery\nrun", "Discovered solver, five seeds": "Discovered\n" + (bars[0].seeds.length === 10 ? "ten" : "five") + " seeds"};
    var cats = bars.map(function (b) {
      if (LABEL[b.slot]) return LABEL[b.slot];
      var m = b.slot.split(" ");
      return m[0] + "\n" + (m[1] === "1x" ? data.time : 2 * data.time) + " s";
    });
    // the colours of the comparison on the home page
    var COLOR = {"Discovery run": PALE, "Discovered solver, five seeds": VIOLET, "Scale-PINN": DARK, "APTS": "#4f82bd",
                 "SPINN": "#9cc0e6", "DSGNAR": "#a5a8b8"};
    function color(b) {
      var m = b.slot.replace(/ [12]x$/, "");
      return COLOR[b.slot] || COLOR[m] || data.colors[b.slot] || data.colors[m];
    }
    // ten bars leave a two-line label about 30 px on a phone, where the labels ran into each other: below 560 px
    // each label is one line, turned to end under its bar
    var slim = null;
    function xLabel() {
      slim = el.clientWidth < 560;
      return slim ? {color: INK, interval: 0, fontSize: 10.5, rotate: 50, margin: 6, formatter: function (v) { return v.replace("\n", " "); }}
                  : {color: INK, interval: 0, fontSize: 11.5, lineHeight: 15, rotate: 0, margin: 8, formatter: function (v) { return v; }};
    }
    var ok = bars.filter(function (b) { return b.mean != null; });
    var lo = Math.pow(10, Math.floor(Math.log10(Math.min.apply(null, ok.map(function (b) { return b.min; })))));
    var hi = Math.pow(10, Math.ceil(Math.log10(Math.max.apply(null, ok.map(function (b) { return b.max; })) * 1.05)));
    chart.setOption({
      textStyle: {fontFamily: FONT, color: INK},
      animation: false,
      grid: {left: 26, right: 12, top: 26, bottom: 8, containLabel: true},
      tooltip: Object.assign({}, TIP, {
        trigger: "item",
        formatter: function (p) {
          var b = bars[p.dataIndex];
          var name = cats[p.dataIndex].replace("\n", LABEL[b.slot] ? " " : ", ");
          if (b.mean == null) return name + ": " + (b.not_run === "OOM" ? "out of GPU memory" : "every configuration exceeds the training time");
          var hint = "<br><span style='color:" + INK3 + "'>Click to read the code</span>";
          if (b.seeds.length === 1) return "<b>" + name + "</b><br>" + fmt(b.mean) + " (single training)" + hint;
          return "<b>" + name + "</b><br>mean " + fmt(b.mean) + "<br>range " + fmt(b.min) + " to " + fmt(b.max) +
                 "<br>seeds: " + b.seeds.map(fmt).join(", ") + hint;
        }
      }),
      xAxis: {type: "category", data: cats, axisLabel: xLabel(),
              axisTick: {show: false}, axisLine: {lineStyle: {color: AXIS}}},
      yAxis: {type: "log", logBase: 10, min: lo, max: hi, axisLabel: {formatter: logLabel, color: INK3, fontSize: 11.5},
              name: "Relative {i|L}² error", nameTextStyle: L2_RICH, nameLocation: "middle", nameGap: 40,
              splitLine: {lineStyle: {color: GRID}}, axisLine: {show: false},
              axisTick: {show: false}},
      series: [{
        /* as the reuse chart of the home page: a mark at the mean on a fading stem, the range of the seeds as a thin
           line, open marks for twice the training time, and the level of the discovered solver across all methods */
        type: "custom", z: 10,
        renderItem: function (params, api) {
          var b = bars[params.dataIndex], ours = !!LABEL[b.slot], c = color(b), cs = params.coordSys;
          var p0 = api.coord([params.dataIndex, lo]), x = p0[0], yBase = p0[1];
          if (b.mean == null) {
            return {type: "text", rotation: Math.PI / 2, x: x, y: yBase - 6,
                    style: {text: b.not_run === "OOM" ? "Out of memory" : "Over time limit", textAlign: "left", textVerticalAlign: "middle",
                            fill: INK3, fontSize: 11}};
          }
          function Y(v) { return api.coord([params.dataIndex, v])[1]; }
          var y = Y(b.mean), w = api.size([1, 0])[0], r = ours ? 7 : 5.5, two = / 2x$/.test(b.slot);
          var kids = [{type: "rect", shape: {x: x - w / 2, y: cs.y, width: w, height: cs.height}, style: {fill: "rgba(255,255,255,0)"}}];
          if (ours) kids.push({type: "line", silent: true, shape: {x1: x, y1: y, x2: cs.x + cs.width, y2: y}, style: {stroke: "rgba(139,86,181,.4)", lineWidth: 1}});
          kids.push({type: "rect", silent: true, shape: {x: x - 3, y: y, width: 6, height: Math.max(0, yBase - y), r: 3},
                     style: {opacity: .5, fill: {type: "linear", x: 0, y: 0, x2: 0, y2: 1, colorStops: [{offset: 0, color: c}, {offset: 1, color: "rgba(255,255,255,0)"}]}}});
          if (b.seeds.length > 1) kids.push({type: "line", silent: true, shape: {x1: x, y1: Y(b.min), x2: x, y2: Y(b.max)}, style: {stroke: c, lineWidth: 1.4}});
          var st = two ? {fill: "#fff", stroke: c, lineWidth: 2} : {fill: c, stroke: "#fff", lineWidth: 1.5};
          kids.push(ours ? {type: "rect", silent: true, shape: {x: x - r, y: y - r, width: 2 * r, height: 2 * r, r: 4}, style: st}
                         : {type: "circle", silent: true, shape: {cx: x, cy: y, r: two ? r - .5 : r}, style: st});
          kids.push({type: "text", silent: true, style: {text: w >= 40 ? fmt(b.mean) : b.mean < 0.001 ? fmt(b.mean).replace("×", "\n×") : ours ? fmt(b.mean) : b.mean.toPrecision(2), x: x, y: Math.min(Y(b.max), y - r) - 5, textAlign: "center", textVerticalAlign: "bottom",
                     fill: ours ? "#7a45a5" : INK2, font: (ours ? (w < 40 ? "700 12px " : "700 15px ") : (w < 40 ? "400 9.5px " : "400 12px ")) + FONT}});
          return {type: "group", children: kids};
        },
        encode: {x: 0, y: 1},
        data: bars.map(function (b, i) { return [i, b.mean != null ? b.mean : lo]; })
      }]
    });
    // every bar opens its code: the discovered solver, or the driver of the method
    chart.on("click", function (p) {
      var b = bars[p.dataIndex];
      if (!b) return;
      if (LABEL[b.slot]) {
        openFile("../files/solvers/" + data.case + ".py", "Discovered PINN solver for " + data.name + " / " + data.case + ".py",
                 "The solver PINNSeek discovered, as trained for " + data.time + " s per seed.", true);
        return;
      }
      var m = b.slot.replace(/ [12]x$/, "");
      if (!data.dirs[m] || !(data.files[m] || []).length) return;
      showDriver("../", m, data.case, data.name, data.dirs[m], data.files[m], "run.py");
    });
    chart.getZr().on("mousemove", function (e) { chart.getZr().setCursorStyle(e.target ? "pointer" : "default"); });
    window.addEventListener("resize", function () {
      if ((el.clientWidth < 560) !== slim) chart.setOption({xAxis: {axisLabel: xLabel()}});
      chart.resize();
    });
  }

  /* driver of a comparison method, with links to the other files of its folder */
  function showDriver(root, method, id, problem, dir, names, file) {
    var base = root + "files/sota/" + id + "/" + dir + "/";
    var links = names.map(function (n) {
      return n === file ? "<b>" + esc(n) + "</b>" : "<a href='#' data-f='" + esc(n) + "'>" + esc(n) + "</a>";
    }).join(" · ");
    openFile(base + file, method + " on " + problem + " / " + file,
             "Driver of " + method + " for Extended Data Table 3. Files: " + links, true);
    document.querySelectorAll("#viewer .viewer-meta [data-f]").forEach(function (a) {
      a.addEventListener("click", function (ev) {
        ev.preventDefault();
        showDriver(root, method, id, problem, dir, names, a.getAttribute("data-f"));
      });
    });
  }

  /* ---------------------------------------------------------------- file viewer */
  var viewer = null;
  function openFile(url, title, meta, isCode) {
    var dlg = document.getElementById("viewer");
    if (!dlg) return;
    var body = dlg.querySelector(".viewer-body"), code = body.querySelector("code");
    dlg.querySelector(".viewer-title").textContent = title;
    dlg.querySelector(".viewer-meta").innerHTML = meta || "";
    body.classList.toggle("prose", !isCode);
    code.className = "";
    code.textContent = "Loading…";
    if (!viewer) {
      viewer = dlg;
      dlg.querySelector(".viewer-close").addEventListener("click", function () { dlg.close(); });
      var copy = dlg.querySelector(".viewer-copy");
      if (copy) copy.addEventListener("click", function () {
        var text = dlg.querySelector(".viewer-body code").textContent;
        var done = function () { copy.textContent = "Copied"; setTimeout(function () { copy.textContent = "Copy"; }, 1500); };
        if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done);
        else {
          var ta = document.createElement("textarea");
          ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
          dlg.appendChild(ta); ta.select(); document.execCommand("copy"); dlg.removeChild(ta); done();
        }
      });
      dlg.addEventListener("click", function (ev) { if (ev.target === dlg) dlg.close(); });
    }
    if (dlg.showModal) dlg.showModal(); else dlg.setAttribute("open", "");
    body.scrollTop = 0;
    fetch(url).then(function (r) {
      if (!r.ok) throw new Error(r.status === 404 ? "This file is not in the run archive." : "HTTP " + r.status);
      return r.text();
    }).then(function (text) {
      if (isCode && window.hljs) {
        code.innerHTML = window.hljs.highlight(text, {language: "python", ignoreIllegals: true}).value;
        code.className = "hljs language-python";
      } else {
        code.textContent = text;
      }
      body.scrollTop = 0;   // every file opens at its first line
    }).catch(function (err) { code.textContent = String(err.message || err); });
  }

  /* ---------------------------------------------------------------- discovery process */
  var CAT_COLOR = {as_in_note: PALE, adapted: VIOLET, no_note: DARK};   // as on the home page
  var CAT_TEXT = {as_in_note: "from the literature base", adapted: "adapted from the literature base",
                  no_note: "no note cited"};
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]; }); }

  function discovery() {
    var el = document.getElementById("discovery-chart");
    var data = readJSON("discovery-data");
    if (!el || !data || !window.echarts) return;
    // the chart sits in a stage that also holds the band of the chosen round and, beside the chart, its fields
    var stage = document.createElement("div");
    stage.className = "disc-stage";
    el.parentNode.insertBefore(stage, el);
    var plot = document.createElement("div");
    plot.className = "disc-plot";
    stage.appendChild(plot);
    plot.appendChild(el);
    var hl = document.createElement("div"), pop = document.createElement("div");
    hl.className = "disc-hl";
    pop.className = "disc-side";
    plot.appendChild(hl);
    stage.appendChild(pop);
    var chart = echarts.init(el, null, {renderer: "svg"});
    var current = null, span = null, incR = [], hover = -1;

    // the code of every plotted candidate, as on the review site (files/runs there; a folder named runs is ignored
    // by the repository's .gitignore, so here files/candidates; author, 2026-10-23)
    function base(run) { return "../files/candidates/" + data.case + "/" + run.run + "/"; }
    function meta(p) {
      return "Round " + p.r + " · seed " + p.s + " · relative <i>L</i>² error <b>" + fmt(p.e) + "</b>" +
             (p.n != null ? " · " + p.n.toLocaleString("en") + " steps" : "") +
             (p.t != null ? " · " + p.t + " s of training" : "");
    }
    function showCode(run, p) { openFile(base(run) + p.c, run.run + " / " + p.c, meta(p), true); }

    function draw(k) {
      var run = data.runs[k];
      current = run;
      var pts = run.points;
      var es = pts.map(function (p) { return p.e; });
      // error axis of the paper's figures; evaluations above its top (diverged solvers) are not drawn
      var lo = run.ylim ? run.ylim[0] : Math.pow(10, Math.floor(Math.log10(Math.min.apply(null, es))));
      var hi = run.ylim ? run.ylim[1] : Math.pow(10, Math.ceil(Math.log10(Math.max.apply(null, es) * 1.01)));
      var shown = pts.filter(function (p) { return p.e <= hi; });
      var R = run.rounds;
      // running best along the round axis
      var sorted = pts.slice().sort(function (a, b) { return a.x - b.x; });
      var best = Infinity, line = [];
      sorted.forEach(function (p) { if (p.e < best) { if (line.length) line.push([p.x, best]); best = p.e; line.push([p.x, best]); } });
      line.push([R, best]);
      span = {lo: lo, hi: hi, R: R};
      incR = [];                                              // the incumbent after each round
      for (var q = 0, upTo = Infinity; q <= R; q++) {
        for (var i = 0; i < pts.length; i++) if (pts[i].r === q && pts[i].e < upTo) upTo = pts[i].e;
        incR.push(upTo);
      }
      buildPop(run);
      // the techniques are numbered as in the list under the chart
      var nodeData = run.nodes.map(function (n, i) {
        var p = pts.filter(function (q) { return q.c === n.c && q.e === n.e; })[0] || {c: n.c, e: n.e, x: n.x};
        var cat = n.categories[0];
        return {value: [n.x, n.e], node: n, p: p,
                label: {formatter: String(i + 1), color: cat === "as_in_note" ? "#5f3486" : "#fff"},
                itemStyle: {color: CAT_COLOR[cat] || INK2, borderColor: cat === "as_in_note" ? PALE_EDGE : "#ffffff"}};
      });
      chart.setOption({
        textStyle: {fontFamily: FONT, color: INK},
        animation: false,
        grid: {left: 26, right: 16, top: 24, bottom: 40, containLabel: true},
        tooltip: Object.assign({}, TIP, {
          trigger: "item", confine: true,
          extraCssText: TIP.extraCssText,
          formatter: function (q) {
            var p = q.data && q.data.p;
            if (!p) return "";
            var n = q.data.node;
            return (n ? "<b>" + esc(n.label.replace(/\$/g, "")) + "</b><br>" + n.categories.map(function (c) { return CAT_TEXT[c]; }).join("; ") + "<br>" : "") +
                   esc(p.c) + "<br>" + meta(p) + "<br><span style='color:" + INK3 + "'>" + (p.lost ? "Code not kept" : "Click to read the code") + "</span>";
          }
        }),
        // a line between rounds; each round's number sits in the middle of its span
        xAxis: [{type: "value", min: 0, max: R, interval: 1, name: "Round", nameLocation: "middle", nameGap: 26,
                 nameTextStyle: {fontFamily: FONT, fontSize: 12, color: INK2},
                 axisLabel: {show: false}, axisLine: {lineStyle: {color: AXIS}}, axisTick: {show: false},
                 splitLine: {lineStyle: {color: GRID}}},
                {type: "value", min: 0, max: R, interval: 0.5, position: "bottom", silent: true,
                 axisLine: {show: false}, axisTick: {show: false}, splitLine: {show: false},
                 axisLabel: {color: INK3, fontSize: 11.5, showMinLabel: false, showMaxLabel: false,
                             formatter: function (v) { return Math.abs(v % 1 - 0.5) < 1e-9 ? String(v + 0.5) : ""; }}}],
        yAxis: {type: "log", logBase: 10, min: lo, max: hi, name: "Relative {i|L}² error", nameTextStyle: L2_RICH, nameLocation: "middle", nameGap: 44,
                axisLabel: {formatter: logLabel, color: INK3, fontSize: 11.5}, axisLine: {show: false},
                axisTick: {show: false}, splitLine: {lineStyle: {color: GRID}}},
        series: [
          {type: "scatter", name: "evaluated", symbolSize: 6, z: 2, cursor: "pointer",
           itemStyle: {color: "#c9c6d8", opacity: 0.85},
           emphasis: {scale: 1.8, itemStyle: {color: INK3, opacity: 1}},
           data: shown.map(function (p) { return {value: [p.x, p.e], p: p}; })},
          {type: "line", name: "best", data: line, step: "end", symbol: "none", silent: true, z: 3,
           lineStyle: {color: VIOLET, width: 2.4},
           areaStyle: {origin: "start", color: {type: "linear", x: 0, y: 0, x2: 0, y2: 1, colorStops: [{offset: 0, color: "rgba(139,86,181,.16)"}, {offset: 1, color: "rgba(139,86,181,.02)"}]}}},
          {type: "scatter", name: "nodes", symbol: "circle", symbolSize: 20, z: 5, cursor: "pointer",
           itemStyle: {borderWidth: 1.5, opacity: 1},
           label: {show: true, position: "inside", fontFamily: FONT, fontSize: 11, fontWeight: 700},
           data: nodeData}
        ]
      }, true);
      enter(R);
      document.getElementById("run-stats").textContent = pts.length + " evaluations in " + R + " rounds · best " + fmt(Math.min.apply(null, es)) +
        (pts.length > shown.length ? " · " + (pts.length - shown.length) + " diverged solver" + (pts.length - shown.length > 1 ? "s" : "") +
         " with errors above " + Number(hi.toPrecision(3)) + " not drawn (listed in the table)" : "") +
        (run.failed ? " · " + run.failed + (run.failed > 1 ? " failed evaluations" : " failed evaluation") + " not drawn" : "");
      var rn = document.getElementById("round-nodes");
      function row(n, round, k) {
        return "<li><i class='node " + n.categories[0] + "'>" + (k || "") + "</i><span class='r'>Round " + round + "</span><span class='l'>" + esc(n.label) +
               "</span><span class='c'>" + n.categories.map(function (c) { return CAT_TEXT[c]; }).join("; ") + "</span>" +
               (k ? "<button type='button' class='linklike' data-node='" + (k - 1) + "'>" + esc(n.c.split("/").pop()) + "</button>" : "") + "</li>";
      }
      if (nodeData.length) {
        rn.innerHTML = "<ol class='techs'>" + nodeData.map(function (d, i) { return row(d.node, d.p.r, i + 1); }).join("") + "</ol>";
        rn.querySelectorAll("[data-node]").forEach(function (b) {
          b.addEventListener("click", function () { showCode(run, nodeData[+b.getAttribute("data-node")].p); });
        });
      } else if (run.round_nodes && run.round_nodes.length) {
        rn.innerHTML = "<ol class='techs'>" + run.round_nodes.map(function (n) { return row(n, n.round, 0); }).join("") + "</ol>";
      } else {
        rn.innerHTML = "";
      }
      if (window.renderMathInElement) {
        window.renderMathInElement(rn, {delimiters: [{left: "$", right: "$", display: false}], throwOnError: false});
      }
      var rows = pts.slice().sort(function (a, b) { return a.x - b.x; });
      var tb = document.getElementById("eval-rows");
      tb.innerHTML = rows.map(function (p, i) {
        return "<tr" + (p.b ? " class='best'" : "") + "><td>" + p.r + "</td><td>" + (p.lost ? esc(p.c) + " <span class='muted'>(code not kept)</span>"
                 : "<button type='button' data-i='" + pts.indexOf(p) + "'>" + esc(p.c) + "</button>") + "</td><td>" + (p.s == null ? "" : p.s) + "</td><td>" + fmt(p.e) + (p.e > hi ? " <span class='muted'>(not drawn)</span>" : "") +
               "</td><td>" + (p.n == null ? "" : p.n) +
               "</td><td>" + (p.t == null ? "" : p.t) + "</td></tr>";
      }).join("");
      tb.querySelectorAll("button").forEach(function (b) {
        b.addEventListener("click", function () { showCode(run, pts[+b.getAttribute("data-i")]); });
      });
    }
    /* the round under the cursor takes the band, and the predicted field and the error field after that round show in
       the column beside the chart (round_frames.py: the same view and colour scales for every round of a run), so
       moving across the rounds plays them as frames; the last round chosen stays, at first the final one */
    function signed(v) { return v === 0 ? "0" : (v < 0 ? "−" : "") + (Math.abs(v) < 0.001 ? fmt(Math.abs(v)) : Number(Math.abs(v).toPrecision(3))); }
    function decade(v) { var e = Math.round(Math.log10(v)); return e === 0 ? "1" : "10" + sup(e); }
    function bar(stops, a, b) {
      return "<div class='cb'><span>" + a + "</span><i style='background:linear-gradient(90deg," + stops.join(",") + ")'></i><span>" + b + "</span></div>";
    }
    function buildPop(run) {
      var F = run.frames;
      hover = -1;
      hl.classList.remove("on");
      pop.innerHTML = "";
      pop.hidden = !F;
      if (F) {
        // flat fields wide, square ones about as tall together as the plot, tall ones (RT) side by side
        var ar = F.w / F.h, pair = ar < .8;
        pop.style.width = (ar > 3 ? 280 : ar > 1.6 ? 250 : pair ? 230 : 162) + "px";
        var size = "alt='' width='" + F.w + "' height='" + F.h + "'";
        pop.innerHTML = "<div class='dp-head'><b></b><span></span></div><div class='dp-q'>" + esc(F.label).replace(/ = /g, "\u00a0=\u00a0").replace(/\b([utxzvTA])\b/g, "<i>$1</i>") +
          "</div><div class='dp-imgs" + (pair ? " pair" : "") + "'>" +
          "<figure><figcaption>Prediction</figcaption><img " + size + ">" + bar(F.pc, signed(F.p[0]), signed(F.p[1])) + "</figure>" +
          "<figure><figcaption>Absolute error</figcaption><img " + size + ">" + bar(F.ec, decade(F.e[0]), decade(F.e[1])) + "</figure></div><div class='dp-note'></div>";
        Object.keys(F.img).forEach(function (k) { F.img[k].forEach(function (src) { new Image().src = src; }); });   // ready to play
      }
      chart.resize();
    }
    function place(r) {
      var x0 = chart.convertToPixel({xAxisIndex: 0}, r === 0 ? 0 : r - 1);
      var x1 = chart.convertToPixel({xAxisIndex: 0}, r === 0 ? 0.08 : r);
      var yt = chart.convertToPixel({yAxisIndex: 0}, span.hi), yb = chart.convertToPixel({yAxisIndex: 0}, span.lo);
      hl.style.transform = "translate(" + x0 + "px," + yt + "px)";
      hl.style.width = Math.max(8, x1 - x0) + "px";
      hl.style.height = (yb - yt) + "px";
    }
    function enter(r) {
      var F = current.frames;
      if (!F || r === hover) return;
      hover = r;
      place(r);
      hl.classList.add("on");
      var k = F.of[r], info = F.info[k], imgs = pop.querySelectorAll("img"), j = +k.slice(1);
      imgs[0].src = F.img[k][0];
      imgs[1].src = F.img[k][1];
      imgs[0].alt = "Predicted field after round " + r;
      imgs[1].alt = "Absolute error after round " + r;
      pop.querySelector(".dp-head b").textContent = "Round " + r;
      pop.querySelector(".dp-head span").textContent = "best " + fmt(incR[r]);
      // a round that was not drawn is unchanged since the round drawn, or within 1% of it (round_fields.setting_rounds);
      // where the weights of the round's best evaluation were not kept, the fields of another one are shown with its error
      pop.querySelector(".dp-note").textContent = info.e > incR[j] * 1.01 ? "Fields shown have error " + fmt(info.e)
        : j === r ? "" : incR[r] < incR[j] ? "Fields of round " + j + ", error " + fmt(info.e) : "Unchanged since round " + j;
    }
    function track(e) {
      if (!current || !current.frames || !chart.containPixel("grid", [e.offsetX, e.offsetY])) return;
      var x = chart.convertFromPixel({xAxisIndex: 0}, e.offsetX);
      enter(Math.max(0, Math.min(span.R, x <= 0.08 ? 0 : Math.ceil(x))));
    }
    chart.getZr().on("mousemove", track);
    chart.getZr().on("click", track);                                   // a tap on a touch screen

    chart.on("click", function (q) { if (q.data && q.data.p && !q.data.p.lost) showCode(current, q.data.p); });
    document.querySelectorAll("[data-run]").forEach(function (b) {
      b.addEventListener("click", function () {
        document.querySelectorAll("[data-run]").forEach(function (o) { o.setAttribute("aria-pressed", o === b ? "true" : "false"); });
        draw(+b.getAttribute("data-run"));
      });
    });
    var m = /run=(\d)/.exec(location.hash);
    var k0 = m && data.runs[+m[1]] ? +m[1] : (data.initial || 0);
    document.querySelectorAll("[data-run]").forEach(function (o) { o.setAttribute("aria-pressed", +o.getAttribute("data-run") === k0 ? "true" : "false"); });
    draw(k0);
    // also when the page alone changes its width, as when its scroll bar appears
    new ResizeObserver(function () { chart.resize(); if (hover >= 0) place(hover); }).observe(el);
  }

  /* the animations: they play while they are on screen, and the controls sit under the film, so that nothing covers it
     (without scripts the controls of the browser stay) */
  function films() {
    var still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    document.querySelectorAll(".pf.case figure.panel video").forEach(function (v) {
      var bar = document.createElement("div"), held = still;
      bar.className = "film-bar";
      bar.innerHTML = "<button type='button'><svg viewBox='0 0 16 16' aria-hidden='true'><path class='play' d='M5 3l8 5-8 5z'/><path class='pause' d='M4.5 3h2.4v10H4.5zM9.1 3h2.4v10H9.1z'/></svg></button>" +
                      "<input type='range' min='0' max='1000' value='0' aria-label='Position in the animation'>";
      v.removeAttribute("controls");
      v.insertAdjacentElement("afterend", bar);
      var btn = bar.querySelector("button"), pos = bar.querySelector("input"), seek = false;
      function state() { bar.classList.toggle("on", !v.paused); btn.setAttribute("aria-label", v.paused ? "Play" : "Pause"); }
      function level() { pos.style.setProperty("--p", pos.value / 10 + "%"); }
      function play() { var q = v.play(); if (q && q.catch) q.catch(function () {}); }
      function toggle() { held = !v.paused; if (v.paused) play(); else v.pause(); }
      // a server that sends no parts of a file lets no film be moved: then the whole film (under 1 MB) is read first
      var whole = null;
      function goTo(x) {
        if (!v.duration) return;
        if (v.seekable.length && v.seekable.end(v.seekable.length - 1) > .9 * v.duration) { v.currentTime = x * v.duration; return; }
        if (!whole) whole = fetch(v.currentSrc).then(function (r) { return r.blob(); }).then(function (b) {
          return new Promise(function (ok) { v.addEventListener("loadedmetadata", ok, {once: true}); v.src = URL.createObjectURL(b); });
        });
        whole.then(function () { v.currentTime = pos.value / 1000 * v.duration; if (!held) play(); });
      }
      function tick() {
        if (!seek && v.duration) { pos.value = 1000 * v.currentTime / v.duration; level(); }
        if (!v.paused) requestAnimationFrame(tick);
      }
      v.addEventListener("play", function () { state(); tick(); });
      v.addEventListener("pause", state);
      v.addEventListener("seeked", tick);
      v.addEventListener("click", toggle);
      btn.addEventListener("click", toggle);
      pos.addEventListener("input", function () { seek = true; level(); goTo(pos.value / 1000); });
      pos.addEventListener("change", function () { seek = false; });
      state(); level();
      new IntersectionObserver(function (es) {
        if (es[es.length - 1].isIntersecting) { if (!held) play(); } else if (!v.paused) v.pause();
      }, {threshold: .35}).observe(v);
    });
  }

  onReady(function () {
    films();
    lightbox();
    renderMath();
    overviewChart();
    problemChart();
    discovery();
  });
})();
