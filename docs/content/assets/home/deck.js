/* the benchmark cards of the home page: the card under the pointer tilts towards it (styles: home.css, .pfh-deck2) */
(function () {
  var deck = document.querySelector(".pfh-deck2");
  if (!deck || !matchMedia("(hover: hover)").matches || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  [].forEach.call(deck.querySelectorAll(".pfh-case"), function (c) {
    c.addEventListener("pointermove", function (e) {
      var r = c.getBoundingClientRect(), x = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1), y = Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1);
      c.style.setProperty("--ry", ((x - .5) * 10).toFixed(2) + "deg"); c.style.setProperty("--rx", ((.5 - y) * 8).toFixed(2) + "deg");
      c.style.setProperty("--mx", (x * 100).toFixed(1) + "%"); c.style.setProperty("--my", (y * 100).toFixed(1) + "%");
    });
    c.addEventListener("pointerleave", function () { ["--rx", "--ry"].forEach(function (k) { c.style.removeProperty(k); }); });
  });
})();
