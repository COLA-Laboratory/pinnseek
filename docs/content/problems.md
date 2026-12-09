---
title: Benchmark
template: pf.html
hide:
  - navigation
  - toc
pf_libs: [math]
---

<div class="pf case">
<section class="hero"><div class="wrap">
<h1>18 PDE problems</h1>
<p class="lede">From incompressible flows and nonlinear waves to chaotic dynamics, pattern formation and atmospheric transport. Each card opens the definition of the problem, the fields of the discovered PINN solver against the reference solution, and its error against four expert-designed methods.</p>
</div></section>
<section><div class="wrap">
<div class="grid"><a class="card" href="problems/poissoncg.html">
<div class="thumb"><img src="assets/img/covers/poissoncg.webp?v=cb663bb8" alt="Poisson, complex geometry" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Poisson-CG <span class="pill time">60 s</span> </div><div class="long">Poisson, complex geometry</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.00102 ± 0.00002</b></dd><dt>APTS</dt><dd>0.00485 ± 0.00309</dd></dl>
</div></a><a class="card" href="problems/ib.html">
<div class="thumb"><img src="assets/img/covers/ib.webp?v=3ecfbbbc" alt="Inviscid Burgers" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">IB <span class="pill time">100 s</span> <span class="pill anim">animation</span></div><div class="long">Inviscid Burgers</div>
<dl class="mini"><dt>Discovered</dt><dd><b>(2.28 ± 0.34) × 10<sup>−5</sup></b></dd><dt>Scale-PINN</dt><dd>0.177 ± 0.081</dd></dl>
</div></a><a class="card" href="problems/kdv.html">
<div class="thumb"><img src="assets/img/covers/kdv.webp?v=b459ee54" alt="Korteweg–de Vries" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">KdV <span class="pill time">100 s</span> <span class="pill anim">animation</span></div><div class="long">Korteweg–de Vries</div>
<dl class="mini"><dt>Discovered</dt><dd>0.00208 ± 0.00039</dd><dt>Scale-PINN</dt><dd><b>0.00121 ± 0.00054</b></dd></dl>
</div></a><a class="card" href="problems/wavems.html">
<div class="thumb"><img src="assets/img/covers/wavems.webp?v=4f3d0a09" alt="Wave, heterogeneous media" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Wave-HM <span class="pill time">100 s</span> <span class="pill anim">animation</span></div><div class="long">Wave, heterogeneous media</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0497 ± 0.0043</b></dd><dt>SPINN</dt><dd>0.858 ± 0.047</dd></dl>
</div></a><a class="card" href="problems/ldc.html">
<div class="thumb"><img src="assets/img/covers/ldc.webp?v=36a6841c" alt="Lid-driven cavity flow" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">LDC <span class="pill time">150 s</span> </div><div class="long">Lid-driven cavity flow</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0340 ± 0.0109</b></dd><dt>Scale-PINN</dt><dd>0.0831 ± 0.0288</dd></dl>
</div></a><a class="card" href="problems/bfs.html">
<div class="thumb"><img src="assets/img/covers/bfs.webp?v=587b2174" alt="Backward-facing step flow" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">BFS <span class="pill time">180 s</span> </div><div class="long">Backward-facing step flow</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0209 ± 0.0063</b></dd><dt>DSGNAR</dt><dd>0.218 ± 0.083</dd></dl>
</div></a><a class="card" href="problems/heatlt.html">
<div class="thumb"><img src="assets/img/covers/heatlt.webp?v=1cba9f35" alt="Long-time heat equation" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Heat-LT <span class="pill time">180 s</span> <span class="pill anim">animation</span></div><div class="long">Long-time heat equation</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.200 ± 0.228</b></dd><dt>Scale-PINN</dt><dd>0.227 ± 0.014</dd></dl>
</div></a><a class="card" href="problems/naca.html">
<div class="thumb"><img src="assets/img/covers/naca.webp?v=2963f3ea" alt="NACA0012 airfoil flow" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">NACA <span class="pill time">180 s</span> </div><div class="long">NACA0012 airfoil flow</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.00965 ± 0.00244</b></dd><dt>Scale-PINN</dt><dd>0.0219 ± 0.0031</dd></dl>
</div></a><a class="card" href="problems/smoke.html">
<div class="thumb"><img src="assets/img/covers/smoke.webp?v=85125fa0" alt="Wildfire smoke transport" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Smoke <span class="pill time">180 s</span> <span class="pill anim">animation</span></div><div class="long">Wildfire smoke transport</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0642 ± 0.0007</b></dd><dt>Scale-PINN</dt><dd>0.270 ± 0.011</dd></dl>
</div></a><a class="card" href="problems/cyl.html">
<div class="thumb"><img src="assets/img/covers/cyl.webp?v=4821afa5" alt="Cylinder vortex street" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Cyl <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">Cylinder vortex street</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0229 ± 0.0022</b></dd><dt>Scale-PINN</dt><dd>0.428 ± 0.133</dd></dl>
</div></a><a class="card" href="problems/gl.html">
<div class="thumb"><img src="assets/img/covers/gl.webp?v=4123e2dc" alt="Ginzburg–Landau" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">GL <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">Ginzburg–Landau</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.00443 ± 0.00108</b></dd><dt>DSGNAR</dt><dd>0.338 ± 0.323</dd></dl>
</div></a><a class="card" href="problems/gs.html">
<div class="thumb"><img src="assets/img/covers/gs.webp?v=9052a5e1" alt="Gray–Scott" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">GS <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">Gray–Scott</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.00344 ± 0.00013</b></dd><dt>Scale-PINN</dt><dd>0.0265 ± 0.0074</dd></dl>
</div></a><a class="card" href="problems/kf.html">
<div class="thumb"><img src="assets/img/covers/kf.webp?v=931f5e8a" alt="Kolmogorov flow" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">KF <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">Kolmogorov flow</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0163 ± 0.0023</b></dd><dt>APTS</dt><dd>0.710 ± 0.052</dd></dl>
</div></a><a class="card" href="problems/ks.html">
<div class="thumb"><img src="assets/img/covers/ks.webp?v=ea3b69f4" alt="Kuramoto–Sivashinsky" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">KS <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">Kuramoto–Sivashinsky</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0155 ± 0.0055</b></dd><dt>Scale-PINN</dt><dd>0.0569 ± 0.0301</dd></dl>
</div></a><a class="card" href="problems/ns4d.html">
<div class="thumb"><img src="assets/img/covers/ns4d.webp?v=0270dd7a" alt="3D unsteady Navier–Stokes" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">NS4D <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">3D unsteady Navier–Stokes</div>
<dl class="mini"><dt>Discovered</dt><dd><b>(2.72 ± 0.04) × 10<sup>−7</sup></b></dd><dt>SPINN</dt><dd>0.0154 ± 0.0161</dd></dl>
</div></a><a class="card" href="problems/cyl2.html">
<div class="thumb"><img src="assets/img/covers/cyl2.webp?v=6425c9ff" alt="Long-time vortex street" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Cyl-LT <span class="pill time">480 s</span> <span class="pill anim">animation</span></div><div class="long">Long-time vortex street</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.102 ± 0.001</b></dd><dt>Scale-PINN</dt><dd>0.198 ± 0.012</dd></dl>
</div></a><a class="card" href="problems/rt.html">
<div class="thumb"><img src="assets/img/covers/rt.webp?v=d0923a79" alt="Rayleigh–Taylor instability" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">RT <span class="pill time">480 s</span> <span class="pill anim">animation</span></div><div class="long">Rayleigh–Taylor instability</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.00605 ± 0.00092</b></dd><dt>APTS</dt><dd>0.142 ± 0.037</dd></dl>
</div></a><a class="card" href="problems/wing3d.html">
<div class="thumb"><img src="assets/img/covers/wing3d.webp?v=25dd621b" alt="Flow over a 3D wing" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Wing3D <span class="pill time">480 s</span> </div><div class="long">Flow over a 3D wing</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0289 ± 0.0009</b></dd><dt>Scale-PINN</dt><dd>0.0383 ± 0.0038</dd></dl>
</div></a></div>
</div></section>
</div>
