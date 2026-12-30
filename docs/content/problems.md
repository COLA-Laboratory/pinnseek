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
<dl class="mini"><dt>Discovered</dt><dd><b>(9.94 ± 0.17) × 10<sup>−4</sup></b></dd><dt>APTS</dt><dd>0.00315 ± 0.00034</dd></dl>
</div></a><a class="card" href="problems/ib.html">
<div class="thumb"><img src="assets/img/covers/ib.webp?v=3ecfbbbc" alt="Inviscid Burgers" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">IB <span class="pill time">100 s</span> <span class="pill anim">animation</span></div><div class="long">Inviscid Burgers</div>
<dl class="mini"><dt>Discovered</dt><dd><b>(1.77 ± 0.37) × 10<sup>−5</sup></b></dd><dt>APTS</dt><dd>0.156 ± 0.013</dd></dl>
</div></a><a class="card" href="problems/kdv.html">
<div class="thumb"><img src="assets/img/covers/kdv.webp?v=b459ee54" alt="Korteweg–de Vries" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">KdV <span class="pill time">100 s</span> <span class="pill anim">animation</span></div><div class="long">Korteweg–de Vries</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.00209 ± 0.00032</b></dd><dt>Scale-PINN</dt><dd>0.00286 ± 0.00036</dd></dl>
</div></a><a class="card" href="problems/wavems.html">
<div class="thumb"><img src="assets/img/covers/wavems.webp?v=4f3d0a09" alt="Wave, heterogeneous media" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Wave-HM <span class="pill time">100 s</span> <span class="pill anim">animation</span></div><div class="long">Wave, heterogeneous media</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.361 ± 0.311</b></dd><dt>SPINN</dt><dd>0.838 ± 0.057</dd></dl>
</div></a><a class="card" href="problems/ldc.html">
<div class="thumb"><img src="assets/img/covers/ldc.webp?v=36a6841c" alt="Lid-driven cavity flow" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">LDC <span class="pill time">150 s</span> </div><div class="long">Lid-driven cavity flow</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0268 ± 0.0109</b></dd><dt>Scale-PINN</dt><dd>0.217 ± 0.309</dd></dl>
</div></a><a class="card" href="problems/bfs.html">
<div class="thumb"><img src="assets/img/covers/bfs.webp?v=587b2174" alt="Backward-facing step flow" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">BFS <span class="pill time">180 s</span> </div><div class="long">Backward-facing step flow</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0231 ± 0.0059</b></dd><dt>DSGNAR</dt><dd>0.321 ± 0.105</dd></dl>
</div></a><a class="card" href="problems/heatlt.html">
<div class="thumb"><img src="assets/img/covers/heatlt.webp?v=1cba9f35" alt="Long-time heat equation" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Heat-LT <span class="pill time">180 s</span> <span class="pill anim">animation</span></div><div class="long">Long-time heat equation</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.129 ± 0.210</b></dd><dt>Scale-PINN</dt><dd>0.246 ± 0.008</dd></dl>
</div></a><a class="card" href="problems/naca.html">
<div class="thumb"><img src="assets/img/covers/naca.webp?v=2963f3ea" alt="NACA0012 airfoil flow" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">NACA <span class="pill time">180 s</span> </div><div class="long">NACA0012 airfoil flow</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.00983 ± 0.00170</b></dd><dt>Scale-PINN</dt><dd>0.0332 ± 0.0259</dd></dl>
</div></a><a class="card" href="problems/smoke.html">
<div class="thumb"><img src="assets/img/covers/smoke.webp?v=85125fa0" alt="Wildfire smoke transport" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Smoke <span class="pill time">180 s</span> <span class="pill anim">animation</span></div><div class="long">Wildfire smoke transport</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0636 ± 0.0002</b></dd><dt>Scale-PINN</dt><dd>0.475 ± 0.073</dd></dl>
</div></a><a class="card" href="problems/cyl.html">
<div class="thumb"><img src="assets/img/covers/cyl.webp?v=4821afa5" alt="Cylinder vortex street" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Cyl <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">Cylinder vortex street</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0217 ± 0.0051</b></dd><dt>Scale-PINN</dt><dd>0.434 ± 0.141</dd></dl>
</div></a><a class="card" href="problems/gl.html">
<div class="thumb"><img src="assets/img/covers/gl.webp?v=4123e2dc" alt="Ginzburg–Landau" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">GL <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">Ginzburg–Landau</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.00622 ± 0.00086</b></dd><dt>APTS</dt><dd>0.825 ± 0.219</dd></dl>
</div></a><a class="card" href="problems/gs.html">
<div class="thumb"><img src="assets/img/covers/gs.webp?v=9052a5e1" alt="Gray–Scott" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">GS <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">Gray–Scott</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.00161 ± 0.00009</b></dd><dt>Scale-PINN</dt><dd>0.0316 ± 0.0095</dd></dl>
</div></a><a class="card" href="problems/kf.html">
<div class="thumb"><img src="assets/img/covers/kf.webp?v=931f5e8a" alt="Kolmogorov flow" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">KF <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">Kolmogorov flow</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0153 ± 0.0002</b></dd><dt>APTS</dt><dd>0.746 ± 0.038</dd></dl>
</div></a><a class="card" href="problems/ks.html">
<div class="thumb"><img src="assets/img/covers/ks.webp?v=ea3b69f4" alt="Kuramoto–Sivashinsky" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">KS <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">Kuramoto–Sivashinsky</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0103 ± 0.0037</b></dd><dt>Scale-PINN</dt><dd>0.0787 ± 0.0240</dd></dl>
</div></a><a class="card" href="problems/ns4d.html">
<div class="thumb"><img src="assets/img/covers/ns4d.webp?v=0270dd7a" alt="3D unsteady Navier–Stokes" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">NS4D <span class="pill time">300 s</span> <span class="pill anim">animation</span></div><div class="long">3D unsteady Navier–Stokes</div>
<dl class="mini"><dt>Discovered</dt><dd><b>(2.88 ± 0.12) × 10<sup>−7</sup></b></dd><dt>SPINN</dt><dd>0.0166 ± 0.0163</dd></dl>
</div></a><a class="card" href="problems/cyl2.html">
<div class="thumb"><img src="assets/img/covers/cyl2.webp?v=6425c9ff" alt="Long-time vortex street" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Cyl-LT <span class="pill time">480 s</span> <span class="pill anim">animation</span></div><div class="long">Long-time vortex street</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.101 ± 0.001</b></dd><dt>Scale-PINN</dt><dd>0.220 ± 0.024</dd></dl>
</div></a><a class="card" href="problems/rt.html">
<div class="thumb"><img src="assets/img/covers/rt.webp?v=d0923a79" alt="Rayleigh–Taylor instability" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">RT <span class="pill time">480 s</span> <span class="pill anim">animation</span></div><div class="long">Rayleigh–Taylor instability</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.00576 ± 0.00095</b></dd><dt>APTS</dt><dd>0.194 ± 0.030</dd></dl>
</div></a><a class="card" href="problems/wing3d.html">
<div class="thumb"><img src="assets/img/covers/wing3d.webp?v=25dd621b" alt="Flow over a 3D wing" width="720" height="405" loading="lazy"></div>
<div class="body"><div class="name">Wing3D <span class="pill time">480 s</span> </div><div class="long">Flow over a 3D wing</div>
<dl class="mini"><dt>Discovered</dt><dd><b>0.0317 ± 0.0041</b></dd><dt>Scale-PINN</dt><dd>0.0467 ± 0.0051</dd></dl>
</div></a></div>
</div></section>
</div>
