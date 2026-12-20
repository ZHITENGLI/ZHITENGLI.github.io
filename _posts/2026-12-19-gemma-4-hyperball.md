---
layout: blog-post
title: "nGemma: Recovering the Hyperball Geometry of Gemma 4"
description: "Why do E4B’s o_proj and 31B’s gate_proj match so closely after normalization?"
date: 2026-12-19 13:52:00 +0800
author: Zhiteng Li
lang: en
ngemma: true
code_url: https://github.com/ZHITENGLI/nGemma
home_figure: ngemma
home_summary: "Five Gemma 4 models share the same random multipliers. Undoing them reveals a norm constraint across all 967 projection groups."
og_image: https://zhitengli.github.io/assets/img/blog/ngemma/share-en.png
og_image_alt: "Gemma 4 31B projection radii approach one as the shared random multipliers are removed. Counts above the chart cover all five Base models."
og_image_width: 1496
og_image_height: 748
og_locale: en_US
x_username: ZhitengLee
translation_only: false
permalink: /blog/2026/gemma-4-hyperball/
other_version: /blog/2026/gemma-4-hyperball/zh/
sections:
  - { id: radius, title: "Why do weight radii stray up to 5% from one?", short: "The 5% variation" }
  - { id: seed, title: "From a shared pattern to a reproducible random sequence", short: "Replaying the sequence" }
  - { id: gains, title: "Where else does Gemma 4 use this sequence?", short: "Where it recurs" }
  - { id: undo, title: "Removing the random sequence to get nGemma", short: "Recovering nGemma" }
  - { id: skip, title: "How else does Gemma 4 control scale?", short: "Other scale controls" }
  - { id: family, title: "Can we replay the scales in Gemma 3 and 3n?", short: "Gemma 3 and 3n" }
  - { id: map, title: "What nGemma reveals about Gemma 4’s norm constraints", short: "Norm constraints" }
  - { id: notes, title: "References and notes", short: "References and notes" }
  - { id: cite, title: "Cite this post", short: "Cite this post" }
---

<p class="ng-disclosure">This analysis draws exclusively on publicly released Gemma checkpoints, code and technical reports. It uses no internal information from any model developer.</p>

<blockquote class="ng-tldr"><strong>TL;DR</strong> <strong>Gemma 4’s weights show the signature of a Hyperball constraint.</strong> The norm is fixed per matrix in the backbone and per row in the embedding table. All five Base models share a sequence of random multipliers. Replaying the sequence and dividing out the multipliers gives <strong>nGemma</strong>. The fraction of projection groups within 0.05% of unit radius jumps from <strong>9/967 to 967/967</strong>.</blockquote>

<p id="weightnorm">Start with two weight matrices. To compare projections of different widths, divide each matrix norm by the square root of its output width. Call this ratio the <strong>radius</strong>. In layer 1, E4B’s <code>o_proj</code> has radius <strong>0.964546</strong>. In the same layer of 31B, <code>gate_proj</code> has radius <strong>0.964328</strong>.</p>

One projection writes the attention output. The other gates the feed-forward network. Both fall about 3.6% short of one. Across all five models, **each model’s median radius is close to one**, with individual radii spread roughly 5% to either side. Suppose training held each radius at one and the matrices were rescaled afterwards. Did these two projections happen to get the same multiplier?

<p><strong>Hyperball</strong> normalizes the update direction, then projects the updated matrix V back onto a sphere of radius R via <span class="ng-inline-math">W = R V / ‖V‖<sub>F</sub></span>. Think of the whole matrix as one vector. Each step can turn it, but its length stays at R. With that length fixed, the learning rate sets the relative step size before projection. <a href="https://arxiv.org/html/2608.27370#S3.SS3">Puro-2B</a>, <a href="https://marin.community/blog/2026/11/09/marin-535b-architecture/">Marin Mochi 535B</a> and <a href="https://reflection.ai/blog/pretraining-beam2">Beam 2.0</a> use this constraint on backbone matrices.<sup class="ng-ref" id="back-1"><a href="#note-1" role="doc-noteref" aria-label="Note 1">1</a></sup></p>

If Gemma 4 held each matrix norm at the square root of its output width, the radii should cluster tightly around one. Let’s use a ±0.05% band, a hundred times narrower than the ±5% spread we observed. Counting projections that share a multiplier as one group, **only nine of 967 groups in the five Base releases fall inside that band.**

<figure class="ng-hero" id="shell" aria-label="How projection radii change from the five Gemma 4 Base releases to nGemma">
  <div class="ng-orbit" data-slots="{% include ngemma-slots.liquid %}"><img class="ng-poster" src="/assets/img/blog/ngemma/shell-en.svg" alt="2 of 240 positions in 31B start within 0.05% of unit radius. All 240 finish in this band." width="840" height="420"></div>
  <figcaption><strong>From 9/967 to 967/967.</strong> Each dot represents a projection group. Orange shows the Gemma 4 release. Green shows nGemma after removing the random multipliers. Directions are illustrative. Radial deviations on the sphere are magnified 7×. The plot uses actual radii. Select a model or drag the slider to step through the sequence.<sup class="ng-ref" id="back-2"><a href="#note-2" role="doc-noteref" aria-label="Note 2">2</a></sup></figcaption>
</figure>

If the two matrices share a multiplier, can we recover it from the weights? Following that clue leads to a single random sequence that also appears in attention gains, the router and expert weights. Removing the multipliers reveals how Gemma 4 controls scale.

<ul class="ng-findings">
<li><a href="#text-qk">Q and K</a> reduce to gain-free RMSNorm with a fixed multiplier. Both local and global attention score a pair at about <strong>32 cos θ</strong>.</li>
<li>Fold the channel gains into the <a href="#experts">26B router matrix</a> and the vector entering that projection has length at most <strong>32</strong>.</li>
<li><a href="#skip-scale">Skip scale</a> rescales the <strong>entire residual stream</strong> so the direct and branch coefficients have a sum of squares near one.</li>
<li><a href="#family">Gemma 3 and 3n</a> share a different sequence. We can replay their multipliers too.</li>
</ul>

<h2 id="radius">Why do weight radii stray up to 5% from one?</h2>

A community analysis of Gemma 4 31B found that multiplying the standard deviation of a projection’s weights by the square root of its input width usually gives a number between 0.95 and 1.05.<sup class="ng-ref" id="back-3"><a href="#note-3" role="doc-noteref" aria-label="Note 3">3</a></sup> Does the same narrow band show up in the other four models?

For a projection matrix W with m rows and n columns, each row represents one output. Define the **radius** r(W) as the root mean square of the m row lengths.

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/radius.svg" alt="Radius r(W) = ‖W‖F / √m = √(Σᵢ ‖Wᵢ‖₂² / m) = √n RMS(W)" width="477" height="81"></div>

RMS(W) averages over all mn entries. Since the weights have near-zero mean, their RMS is close to their standard deviation. Multiplying by √n recovers the quantity measured above, with n equal to the input width. A matrix with ‖W‖<sub>F</sub> = √m has radius one.

Figure 1 summarizes the released BF16 text backbones of five Gemma 4 Base models.<sup class="ng-ref" id="back-4"><a href="#note-4" role="doc-noteref" aria-label="Note 4">4</a></sup> Projections that share a multiplier count once. For instance, the QKV group in a layer contributes the median radius of the available Q, K and V matrices.

<figure class="ng-fig ng-radii" id="fig-distribution">
<table aria-label="Projection count, radius distribution, mean, median and standard deviation">
<thead><tr><th scope="col">Base</th><th scope="col">N</th><th class="ng-strip" scope="col"><span>0.95</span><span>1</span><span>1.05</span></th><th scope="col">Mean</th><th scope="col">Median</th><th scope="col">Std. dev.</th></tr></thead>
<tbody>{% include ngemma-radii.liquid %}</tbody>
</table>
  <img src="/assets/img/blog/ngemma/distribution-en.svg" alt="The radii of 967 projection groups in the five models occupy a narrow band around one." width="840" height="452" loading="lazy">
<figcaption>Figure 1. Each dot represents one of 967 projection groups. Dots stack by bin. The dark tick marks the median. Four open circles at the left mark radii just below 0.95. The smallest is 0.949884.</figcaption>
</figure>

**All five models have medians close to one and nearly identical standard deviations.** A uniform draw between 0.95 and 1.05 has a standard deviation of 0.1 / √12 ≈ 0.028868, close to the values in the last column. Starting with unit radii and multiplying each group by a nearly uniform random number would produce a distribution like this.

<p id="shift">Similar histograms alone cannot distinguish rescaling from variation left by training. If all five models share a sequence of multipliers, even the order of the fluctuations should match. The key to testing this prediction is <strong>one extra projection</strong> in every layer of E2B and E4B.</p>

<p id="scales">Each layer in 12B and 31B has four groups of projections in order, QKV, O, gate/up and down. Each group shares a multiplier. E2B and E4B also have per-layer embeddings (PLE). A matrix named <code>per_layer_projection</code> maps the gated 256-dimensional embedding back to model width. The layer normalizes the result and adds it to the residual stream. <strong>Let’s put this write-back matrix right after down as the fifth group in each layer.</strong></p>

Figure 2 first lines up projections by layer and name. Then it restores the model-specific projections and counts across layer boundaries, starting both layers and positions at zero. E4B’s layer 1 O lands at 5 × 1 + 1 = 6. In 31B, layer 1 gate/up lands at 4 × 1 + 2 = 6. **All five dips now line up at position 6.**

<figure class="ng-fig ng-sequence" id="fig-sequence">
  <img src="/assets/img/blog/ngemma/sequence-en.svg" alt="In index order, squares mark PLE write-back at the end of each layer in E2B and E4B. The five radius curves nearly coincide." width="840" height="523" loading="eager">
  <figcaption>Figure 2. Shading alternates by layer. In the “By index” view, squares mark PLE write-back in E2B and E4B. O is attention output, G/U is gate/up and D is down. In 26B, ◇R and ◇D reserve positions for the router input and expert down scale vectors.</figcaption>
</figure>

Return to E4B’s `o_proj` in layer 1. Its radius is 0.964546. In 31B L1, `o_proj` measures 1.028225. The next group, `gate_proj` with `up_proj`, has radii 0.964328 and 0.964334, with a median of **0.964331**. Using unrounded values, the five radii at position 6 span just **0.000218**.

E4B spends five positions per layer where 31B spends four, so the offset grows by one with each layer. Layer 2 should therefore be out by two, and it is, with E4B's QKV at **0.950120** and 31B's gate/up at **0.949902**. By layer 20 the QKV of E4B has reached position 100, which 31B reaches at layer 25.

Counting gaps of at most 0.0005, E4B and 31B match **3/164** times by layer and name, and **164/164** by index. Require the largest and smallest radii across all five models to be that close, and the result goes from **0/84** to **84/84**.

<details class="ng-proof">
<summary>Where do the 164 pairs and 84 columns come from?</summary>
<p>E4B has 42 layers of five positions each. All 210 positions fit within the 240 in 31B. Label QKV, O, gate/up and down with j = 0, 1, 2, 3. PLE advances the count but has no counterpart in 31B. The two rules agree in layer 0, leaving 41 × 4 = 164 pairs in layers 1 through 41.</p>
<p>Group j in layer ℓ of E4B falls at <strong>5ℓ + j</strong>. Matching by layer and name pairs it with <strong>4ℓ + j</strong> in 31B. Matching by index pairs it with <strong>5ℓ + j</strong>. The median absolute gap falls from 0.03219 to 0.000190.</p>
<figure class="ng-fig" id="fig-alignment">
  <img src="/assets/img/blog/ngemma/alignment-en.svg" alt="E4B layer 1 O pairs with 31B layer 1 O on the left and with gate/up at position 6 on the right. The two rules give 3 and 164 matches." width="840" height="636" loading="lazy">
  <figcaption>Figure 3. Both rings mark the E4B output projection in layer 1. Its x coordinate stays fixed. Changing its partner takes y from 1.028225 to 0.964331, almost exactly on the diagonal. The correlation across all 164 pairs rises from −0.062 to 0.9999992.</figcaption>
</figure>
<p>The shallowest of the five models has 30 layers. Take the four groups in layers 1 through 29 of E4B. In 26B, two positions in each block of seven hold vectors. Of the 116 indices, 32 have remainder 3 or 4 when divided by seven and so land on those vectors. Exclude the same 32 from both tests, leaving 84. Use the shared feed-forward network in 26B for the comparison by name. The median range across all five models falls from 0.048219 to 0.000217. Even the worst column by index is tighter than the best column by name.</p>
</details>

<h2 id="seed">From a shared pattern to a reproducible random sequence</h2>

The ordering explains why the two projections dip together. What sets the depth of the dip at 3.6%?

A shared sequence of random multipliers applied after training would explain that pattern. The strongest test is to **recover the rule that generates the sequence**. Given only an index, without reading any weights, can the rule predict the depth of the dip at position 6 and the size of the rebound at 7?

The first six radii already give a clue. Rank them from smallest to largest and both E4B and 31B put the same index in each rank slot, **2, 1, 0, 3, 5, 4**. Any strictly increasing map from a uniform draw to a multiplier preserves that ordering. So a candidate stream can be screened on order alone, before we know what the map is. Once a stream matches, the values check it one by one over a much longer run.

The Gemma 4 technical report mentions JAX.<sup class="ng-ref" id="back-5"><a href="#note-5" role="doc-noteref" aria-label="Note 5">5</a></sup> In JAX, partitionable Threefry2x32 with seed 42 reproduces the ordering under the following rule. Split the key at each step. Carry the first child forward and use the second to draw a uniform FP32 number uₜ in &#91;0, 1). The index t starts at zero.

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/keys.svg" alt="k₀ = PRNGKey(42). At each step (kₜ₊₁, bₜ) = split(kₜ) and uₜ = uniform(bₜ) in the interval from 0 inclusive to 1 exclusive." width="311" height="95"></div>

A linear map from uₜ to &#91;0.95, 1.05&#93; already captures the nearly flat histogram in Figure 1. Comparing the values individually reveals a slight slope. **The multipliers follow a standard normal distribution truncated to &#91;0.95, 1.05&#93;.** This interval lies on the right side of the bell curve, where the density is slightly higher at 0.95.

Let Φ be the standard normal CDF and δ the half-width of the interval around one. Interpolating between the two cumulative probabilities and taking the quantile produces one multiplier per uniform draw.

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/truncation.svg" alt="For Z standard normal, sₜ follows the law of Z conditioned on 0.95 ≤ Z ≤ 1.05. With a = Φ(1−δ), b = Φ(1+δ), Tδ(u) = Φ⁻¹((1−u)a + ub) and sₜ = T₀.₀₅(uₜ)." width="436" height="159"></div>

Using **the same uniform draws** for all 210 radii in E4B, the linear map 0.95 + 0.10u gives a median absolute error of **938 ppm**. The quantile map reduces it to **1.58 ppm**. One part per million here means a difference of 0.000001 in radius. Both runs use seed 42. Reproducing the sequence requires the generator, the key schedule and the map from draws to multipliers.

This short implementation uses only JAX and the Python standard library. It never reads the model weights.

```python
from statistics import NormalDist
import jax
from jax import random

jax.config.update("jax_threefry_partitionable", True)
key = random.PRNGKey(42, impl="threefry2x32")
normal = NormalDist()
lo, hi = normal.cdf(0.95), normal.cdf(1.05)

def draw(key):
    key, child = random.split(key)
    u = float(random.uniform(child, (), dtype="float32"))
    return key, normal.inv_cdf(lo + u * (hi - lo))

for i in range(240):
    key, s = draw(key)
    if 5 <= i <= 9 or i in (210, 239):
        print(i, f"{s:.6f}")
```

The dip in Figure 2 occurs at position 6. The table compares five generated multipliers at positions 5–9 with 25 radii measured across the five models. Each observation includes the layer and projection that produced it.

<div class="ng-aligned" id="positions">
<table aria-label="Predicted multipliers and measured radii in five Base models, with the layer and projection below each measurement">
<thead><tr><th scope="col">Index</th><th scope="col" class="ng-pred">Predicted</th><th scope="col">E2B</th><th scope="col">E4B</th><th scope="col">12B</th><th scope="col">26B-A4B</th><th scope="col">31B</th></tr></thead>
<tbody>
<tr><th scope="row">#5</th>
<td class="ng-pred" data-label="Predicted multiplier">1.028438</td>
<td data-model="E2B">1.028436<small><span>L1</span> QKV</small></td>
<td data-model="E4B">1.028437<small><span>L1</span> QKV</small></td>
<td data-model="12B">1.028302<small><span>L1</span> O</small></td>
<td data-model="26B-A4B">1.028337<small><span>L0</span> shared down</small></td>
<td data-model="31B">1.028225<small><span>L1</span> O</small></td>
</tr>
<tr class="ng-highlight"><th scope="row">#6</th>
<td class="ng-pred" data-label="Predicted multiplier">0.964549</td>
<td data-model="E2B">0.964548<small><span>L1</span> O</small></td>
<td data-model="E4B">0.964546<small><span>L1</span> O</small></td>
<td data-model="12B">0.964392<small><span>L1</span> gate/up</small></td>
<td data-model="26B-A4B">0.964434<small><span>L0</span> shared gate/up</small></td>
<td data-model="31B">0.964331<small><span>L1</span> gate/up</small></td>
</tr>
<tr><th scope="row">#7</th>
<td class="ng-pred" data-label="Predicted multiplier">0.981247</td>
<td data-model="E2B">0.981246<small><span>L1</span> gate/up</small></td>
<td data-model="E4B">0.981247<small><span>L1</span> gate/up</small></td>
<td data-model="12B">0.981125<small><span>L1</span> down</small></td>
<td data-model="26B-A4B">0.981122<small><span>L1</span> QKV</small></td>
<td data-model="31B">0.981029<small><span>L1</span> down</small></td>
</tr>
<tr><th scope="row">#8</th>
<td class="ng-pred" data-label="Predicted multiplier">1.022357</td>
<td data-model="E2B">1.022353<small><span>L1</span> down</small></td>
<td data-model="E4B">1.022357<small><span>L1</span> down</small></td>
<td data-model="12B">1.022164<small><span>L2</span> QKV</small></td>
<td data-model="26B-A4B">1.022247<small><span>L1</span> O</small></td>
<td data-model="31B">1.022117<small><span>L2</span> QKV</small></td>
</tr>
<tr><th scope="row">#9</th>
<td class="ng-pred" data-label="Predicted multiplier">1.004940</td>
<td data-model="E2B">1.004934<small><span>L1</span> PLE</small></td>
<td data-model="E4B">1.004947<small><span>L1</span> PLE</small></td>
<td data-model="12B">1.004838<small><span>L2</span> O</small></td>
<td data-model="26B-A4B">1.004812<small><span>L1</span> expert gate/up</small></td>
<td data-model="31B">1.004724<small><span>L2</span> O</small></td>
</tr>
</tbody>
</table>
</div>

**The predicted multiplier at position 6 is 0.964549.** The predictions reproduce both the depth of the dip and the rebound at position 7. The largest absolute discrepancy across the 25 measurements is approximately **0.000240**.

A further test lies beyond the overlap between the models. With 42 layers of five positions each, E4B ends at 209. With 60 layers of four positions each, 31B has another 30 positions. At 210, the first position absent from E4B, the program predicts **0.976592**. The observed radius in 31B is **0.976436**.

<figure class="ng-fig" id="fig-prediction">
  <img src="/assets/img/blog/ngemma/prediction-en.svg" alt="The last 30 radii of 31B follow the predicted line, with a small systematic negative offset." width="840" height="476" loading="lazy">
  <figcaption>Figure 4. The upper panel uses the short program above. The bars show measured minus predicted radius in ppm. Each measured point comes from the public 31B checkpoint.</figcaption>
</figure>

Across positions 210–239, where E4B has no corresponding matrices, the maximum absolute error in 31B is **0.000181**.

The radii at position 6 are close, but how can we tell whether the multipliers were identical?

Position 6 offers evidence beyond the measured radius. The shared gate/up pair in 26B-A4B has radius 0.964434 and the gate/up pair in 31B has radius 0.964331. **The multipliers recovered from the low bits of the two FP32 gate matrices agree bit for bit.** Matching the floating-point approximation to the quantile and the order of rounding gives exactly the same value in the generator.

<details class="ng-proof" id="multiplier-check">
<summary>How can the last bit of a weight identify a multiplier?</summary>
<p>Multiplication followed by rounding can send two neighboring floats to the same value or skip a value altogether. That changes how often the last bit is zero. Divide a subset of the native FP32 weights by each candidate multiplier. For each candidate, count the fraction of FP32 quotients whose least significant fraction bit is zero. A sharp peak identifies a candidate to test on held-out weights.</p>
<p>The check covers Q, O, gate and down in both models, using the shared dense branch in 26B-A4B. The fraction of trailing zero bits on held-out entries is summarized by the median over layers for each of eight model and projection pairs. These medians range from 73.2% to 73.6%. Pairing matrices with mismatched multipliers gives 49.9%–50.1%.</p>
<p>The short Python example uses the standard library for quantiles. Bitwise replay also requires the floating-point approximation to the quantile and the rounding order. With the approximation calibrated on router data from 26B-A4B, position 6 gives <code>0.964548409</code>, or <code>0x3f76eca5</code> in FP32. Replay matches the recovered multipliers bit for bit in <strong>120/120</strong> groups in 26B-A4B and <strong>240/240</strong> in 31B. The models reuse positions, covering 240 distinct indices in total.</p>
</details>

<h2 id="gains">Where else does Gemma 4 use this sequence?</h2>

One uniform draw can set several scales. Draw 0 gives the multiplier for the first group of projections. It also determines the Q and K gains in layer 0 of 31B.

<h3 id="text-qk">1. Q and K reduce to gain-free RMSNorm</h3>

In layer 0 of 31B, every channel of `q_norm.weight` has the same FP32 value, **1.02276635**. It is close to the first matrix multiplier, 1.021754. The difference comes from how the uniform draw is transformed.

Take u₀ = 0.72766423 from the JAX example, just before the inverse normal CDF. The matrix multiplier uses the quantile function. The gain uses a linear map.

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/dual.svg" alt="s₀ = T₀.₀₅(u₀) ≈ 1.021754 and γq,0 ≈ 0.95 + 0.10u₀ ≈ 1.022766." width="331" height="69"></div>

The corresponding K gain is about **0.122218**. Their product is close to 1/8 for a sliding-window head of width 256. Global attention doubles the head width to 512 and halves the product to 1/16. In both cases **γq γk ≈ 32/d**.

Infinitely many pairs of gains have that product. The sequence gives a stronger test. Given only a model and a layer number, can we predict the two gains separately?

Matching the observed Q gains to draws reveals the same pattern in 12B, 26B-A4B and 31B. Write the L layer numbers into a grid six to a row. Number the cells down each column, starting at zero. Layer ℓ takes the draw at its cell’s index t<sub>ℓ</sub>. A linear map gives the Q gain, then Q and the head width determine K.

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/gains.svg" alt="For the three larger models, t = (ℓ mod 6)(L/6) + floor(ℓ/6). The Q gain is about 0.95 + 0.10uₜ. The K gain is about 32/(dγq)." width="264" height="166"></div>

In 31B, the first six layers use draws 0, 10, 20, 30, 40 and 50. Layer 6 goes back to draw 1. In layer 1, u₁₀ ≈ 0.001263 gives γq ≈ 0.950126 and γk ≈ 0.131561. Rounded separately to BF16, these are **0.94921875 and 0.1318359375**, exactly the two values stored in the release.

E2B and E4B reserve draws 0 and 1 for global and sliding-window attention with shared K/V, respectively. The first 13 layers of E2B take draws 2 through 14 in order. For the first 22 layers of E4B, fill a four-by-six grid by row and number it down the columns starting at 2. The last two cells of the bottom row are empty but still count, leaving draws 21 and 25 unused. Layers that supply or reuse shared K/V take draw 0 or 1 according to attention type.

Across the five Base models, the 215 layers contribute two gains each. **All 430 BF16 values match.** With the calibrated reciprocal and rounding order, both gains also match bit for bit in all 167 layers of the four models available in native FP32.

**The gains vary across layers, yet their combined effect on attention scores stays the same.**<sup class="ng-ref" id="back-6"><a href="#note-6" role="doc-noteref" aria-label="Note 6">6</a></sup> Each gain is constant across channels, so it can move outside the dot product. Let q̂ and k̂ be the vectors after gain-free RMSNorm and rotary embeddings, and let θ be their angle. Before masking, the score is

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/attention.svg" alt="The gain product is about 32/d. Multiply the dot product of the rotated, gain-free RMS-normalized vectors by 32/d. For negligible epsilon the result is about 32 cos θ." width="345" height="109"></div>

When ε is negligible, both vectors have length close to √d. Their dot product is about d cos θ, so multiplying by 32/d leaves 32 cos θ regardless of head width. **Q and K can use gain-free RMSNorm with one fixed factor, 32/d, outside the dot product.**

<h3 id="experts">2. The same 32 appears in the 26B router</h3>

In Figure 2, each 26B-A4B layer takes seven positions. QKV and O come first, followed by expert gate/up, router inputs, expert down, shared down and shared gate/up. Each of the two vector markers stands for a whole group of values.

Child key 7ℓ+3 in layer ℓ draws a vector of 2,816 uniforms in one call. Apply the quantile map with δ = 0.05 to each entry to get one multiplier per router input column. Key 7ℓ+4 draws 128 uniforms, one per expert down projection. Here δ = 0.02, so the interval narrows to &#91;0.98, 1.02&#93;. Each vector takes up a single position, whatever its length.

The stored `router.scale` is approximately 32/s. The stored `per_expert_scale` is approximately 1/s. Even-numbered router layers supplied the calibration data for the reciprocal. Excluding all previously seen values of s from the odd layers left **39,766 entries**, all reproduced bit for bit. The full replay covers all 84,480 router gains and 3,840 expert gains, including data used in calibration.

**The same constant, 32, bounds the length of the input to the router projection.** Let x be the hidden state, d = 2,816 and g the released `router.scale`. Since g ≈ 32/s, multiplying each column of R by its corresponding g/32 cancels the column multiplier. Moving the remaining 32 and the implementation’s 1/√d to the input gives the following logits before softmax.<sup class="ng-ref" id="back-7"><a href="#note-7" role="doc-noteref" aria-label="Note 7">7</a></sup>

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/router.svg" alt="R* = R_release diag(g/32), z = 32x / √(‖x‖₂² + dε). The router logits are R* z, with ‖z‖₂ ≤ 32." width="412" height="120"></div>

The bound holds for any x in this parameterization. Each of the **3,840 rows** of R<sub>∗</sub> across layers corresponds to one expert. Every row is just shy of unit length. In this form the router, too, scores directions. Multiplying x by ten barely changes its scores once the original mean square is large compared with ε.

<h3 id="vision">3. The vision tower</h3>

The 31B text model has 60 layers. The Q gain in the first layer of its vision tower picks up at draw **60**. The 26B-A4B model has 30 text layers, and its vision tower picks up at draw **30**. Both read 27 consecutive draws using 0.95 + 0.10u.

E2B and E4B have identical vision Q and K gains. Both start at position **15**, take 16 draws and use (0.9 + 0.3u) / √8 for Q. So counting the text layers only predicts the starting position for the two larger models.

The vision K gain again varies inversely with Q. The product is close to 32/d, where the head dimension d is 72 for the larger towers and 64 for the E series. Counting the identical E sequences once gives 27 + 27 + 16 = 70 positions. A fixed rounding rule matches **70/70** Q gains and **67/70** K gains bit for bit across four native FP32 Base checkpoints. The other three K values are all in the E series, each off by one FP32 step.

<h3 id="streams">What does one sequence of keys generate?</h3>

The index t makes the reuse explicit. **The backbone projections and PLE write-back take consecutive positions. Q and K gains can revisit those same positions.** In 26B a single key can generate a vector of uniform draws. Let u<sub>t,j</sub> be draw j from key t, counting from zero. Its first draw u<sub>t,0</sub> is the scalar uₜ used above. The table omits floating-point rounding.

| Sequence | Key positions | What the values control |
| --- | --- | --- |
| T₀.₀₅(uₜ) | Start at 0 in Figure 2 order. Skip the two vector positions per layer in 26B | Text projection scales, including PLE write-back at 5ℓ+4 in E2B and E4B |
| 0.95 + 0.10uₜ | Text reorders or reuses positions from 0. Vision continues at 30–56 in 26B and 60–86 in 31B | Text Q gains in all five models and vision Q gains in 26B and 31B |
| (0.9 + 0.3uₜ) / √8 | Take positions 15–30 in both models | Vision Q gains in E2B and E4B |
| 32 / T₀.₀₅(u<sub>t,j</sub>) | Use t = 7ℓ+3 and draw 2,816 values per key | 26B router input gains, one per column |
| 1 / T₀.₀₂(u<sub>t,j</sub>) | Use t = 7ℓ+4 and draw 128 values per key | 26B down gains, one per expert |

The K gain follows from the Q gain at the same position, γ<sub>k</sub> ≈ 32/(dγ<sub>q</sub>), without another random draw.

The offsets across five models, the FP32 matrix multipliers and the layer-by-layer variation in Q and K gains all point to one sequence. **The weights of Gemma 4 very likely underwent a deliberate, systematic rescaling between training and release.**

<h2 id="undo">Removing the random sequence to get nGemma</h2>

We can now test the original hypothesis. If training kept the radii at one, removing these multipliers should bring them all back close to one.

Dividing a nonzero matrix by its measured radius would always give a radius of one. **In nGemma, the sequence position t alone determines the divisor.** Generate sₜ and compute W / sₜ. Both matrices in the opening example use the same divisor at position 6.

**Why does removing the multipliers barely change the forward pass?** The two projections we started with illustrate two different cancellations.

- In E4B, RMSNorm follows `o_proj`. Scaling the output by a positive s scales its root mean square by s as well. Ignoring ε, RMSNorm(sx) = RMSNorm(x). The same holds for `down_proj` and the PLE output projection.
- In 31B, `gate_proj` and `up_proj` share the output of the same preceding RMSNorm. Divide both matrices by s and multiply that gain by s. Since (W/s)(sx) = Wx, both projections recover their original outputs before the nonlinearity. The same compensation works for Q, K and V.

Together, these cancellations and the Q/K gain product explain why **nGemma’s text forward pass is approximately equivalent to that of the release**. We keep the original ε and sampling temperature and set the Q/K gain product to 32/d. The embedding table, tied output head and vision tower stay unchanged.

For the two vectors in 26B-A4B, multiply column j of the router matrix by `router.scale[j] / 32` and the down matrix of expert e by `per_expert_scale[e]`. The explicit gains are then 32 and one, respectively.

Let rₜ denote the released radius at position t and 𝒯 the set of all scalar positions in a model. Figure 5 plots signed deviations from one. The mean distance D uses their absolute values to prevent cancellation.

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/deviation.svg" alt="The signed deviation is rₜ − 1 for the release and rₜ / sₜ − 1 for nGemma. D averages the absolute values over all scalar positions." width="376" height="122"></div>

<figure class="ng-fig" id="fig-spread">
  <img src="/assets/img/blog/ngemma/spread-en.svg" alt="Each line tracks a signed deviation from one, from Gemma 4 Release to nGemma. The E models nearly reach zero. Mean distances in the other three models fall by more than a factor of 100." width="840" height="674" loading="lazy">
  <figcaption>Figure 5. Each line follows one group on a common ±5% scale. The green panel magnifies nGemma’s deviations 125× and orders them by index. Rings mark the four groups that moved slightly farther from one. The right column shows mean absolute deviation D. We divide radii measured from the BF16 release without rounding the quotient back to BF16.</figcaption>
</figure>

**E2B goes from 24,794 ppm to 3.87 ppm. E4B goes from 25,022 ppm to 2.89 ppm.** Even magnified 125×, both traces hug the zero line. This includes all **77 PLE write-back matrices**, each within 0.01% of unit radius. Mean distance falls by factors of 137, 294 and 133 for 12B, 26B-A4B and 31B. Across the five models, **963 of 967** positions move closer to one.

The four exceptions are positions 66 and 92 in both 12B and 31B. Their multipliers sit just above one and partly offset a small downward shift. **All 967/967 fall inside the band, and 963/967 end up closer to one.**

**Could a group median hide an outlier?** Split the 967 groups into individual matrices. Just 15 of 9,239 start within the band. After removing the multipliers, **all 9,239 fall inside it**. Even the largest deviation, in the Q projection of 12B layer 15, is just 0.0329%.

Small differences between models survive. Normalizing each matrix to unit radius would erase them.

The [nGemma repository](https://github.com/ZHITENGLI/nGemma) includes the measured radii of all 9,239 matrices. Run `python -m ngemma reproduce` from the repository root to check these counts with NumPy alone, without downloading any weights.

The n in **nGemma** stands for normalize. The architecture and parameter count stay the same.

<h2 id="skip">How else does Gemma 4 control scale?</h2>

In attention, 32 sets the score scale. In the router, it bounds the input norm. At the end of a block, Gemma 4 applies a scalar S that varies from layer to layer. What does it constrain?

<h3 id="skip-scale">Skip scale balances the direct path and the branch outputs</h3>

Let x be the block input and bⱼ the contribution of each module to the residual stream. The block returns **S(x + Σⱼ bⱼ)**. The direct path carries x with coefficient S. Each attention, FFN or PLE branch also passes through its own RMSNorm with a gain before the addition. Google calls S `skip_scale`. Transformers calls it `layer_scalar`.<sup class="ng-ref" id="back-8"><a href="#note-8" role="doc-noteref" aria-label="Note 8">8</a></sup>

How can we compare the scales of these branches with the coefficient of the direct path? For each branch b, take the largest absolute gain M<sub>b</sub> of its final RMSNorm. If the gain peaked at two before absorbing the branch coefficient, **M<sub>b</sub>/2** estimates that coefficient. In 26B-A4B, the shared and expert FFNs merge before the final normalization, so they contribute one peak between them.

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/residual.svg" alt="Mᵦ is the absolute peak of the final RMSNorm gain in branch b. Set aᵦ = Mᵦ/2. X is S on the direct path and Y is the L2 norm of the branch coefficients S aᵦ." width="341" height="135"></div>

<figure class="ng-fig" id="fig-ellipse">
  <img src="/assets/img/blog/ngemma/skip-en.svg" alt="The direct path coefficient S on the horizontal axis and the combined length of the branch coefficients S Mᵦ/2 on the vertical axis trace a unit arc across 334 points. Layer 8 of 26B-A4B sits near (0.748, 0.664)." width="840" height="550" loading="lazy">
  <figcaption id="fig-skip">Figure 6. X is the direct coefficient S. For Y, halve each branch’s peak gain, multiply by S and take the length of the resulting vector. Each point represents one layer. Both coordinates come from the weights alone, with no token sampling.</figcaption>
</figure>

**The larger the coefficient of the direct path, the less room remains for the branches.** The 334 observations from Base and IT versions of four native FP32 models trace a quarter of the unit circle. Skip scale keeps the vector of direct and branch coefficients at nearly unit length.

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/circle.svg" alt="The direct and branch coefficients have a sum of squares near one. S² + Σᵦ (S Mᵦ/2)² ≈ 1." width="314" height="68"></div>

In layer 8 of 26B-A4B Base, the direct coefficient is **0.748**. Attention and the FFN contribute about **0.291 and 0.597**, giving a combined length of **0.664**. Using the unrounded values, the three squared coefficients sum to **0.9999998**.<sup class="ng-ref" id="back-9"><a href="#note-9" role="doc-noteref" aria-label="Note 9">9</a></sup>

<strong id="mixing">Why divide by two?</strong> Suppose the gains start as 1 + tanh(z). A few saturated channels would put the peak near two. If the gain vector absorbs a branch coefficient, half the peak estimates that coefficient. Mixing the paths with a unit vector of coefficients would explain the sum of squares.

<h3 id="ple-gate">A similar scale appears inside the PLE input gate</h3>

In E2B and E4B, the PLE input gate reads the residual stream after attention and the FFN, just before PLE writes to it. Applying the same rule at that point gives a cumulative scale G with only two branches. Let A, F and P denote the respective peaks of attention, the FFN and PLE.

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/prefixes.svg" alt="At the PLE gate, G⁻² ≈ 1 + (A/2)² + (F/2)². The final block also includes PLE, giving S⁻² ≈ G⁻² + (P/2)²." width="246" height="132"></div>

**The input gate matrix can absorb G** because W<sub>g</sub>(Gx) = (G W<sub>g</sub>)x. A gate matrix of radius one should then have radius G. In layer 13 of E2B Base, both G and the measured radius of the gate matrix are **0.119839**. Including PLE brings the final S to **0.073618**. An FP32 rounding check on **154** gate matrices from the Base and IT versions of both E models supports the earlier scale G in every case. None admits the final S in its place.

<h2 id="family">Can we replay the scales in Gemma 3 and 3n?</h2>

**Gemma 3 and 3n also share a sequence across model sizes.** The generator is simpler this time. Each position t serves as its own seed, and we take just the first Python draw, `u = random.Random(t).random()`.

At position 83, u ≈ 0.496156. Let B round to BF16 and read down the first column in Figure 7.

- Both **Gemma 3** matrices use B(0.5 + 0.5u) = **0.75**. The measured radii of 1B L11 `o_proj` and 4B L0 `q_proj` are 0.749992 and 0.749990.
- **Gemma 3n** turns the same draw into B(0.8 + 0.2u) = **0.8984375**. E4B L21 `down_proj` has a measured radius of 0.898375.

<figure class="ng-fig ng-family" id="fig-family" data-replay="{% include ngemma-family.liquid %}">
  <img src="/assets/img/blog/ngemma/family-en.svg" alt="Gemma 3 and 3n scales move together on one axis. The rows below identify which layers of 1B, 4B and 3n E4B use each draw from 83 through 105." width="840" height="448" loading="lazy">
  <figcaption>Figure 7. 23 draws, 69 matrices. Each column follows one draw. Gemma 3 sorts layer numbers as strings. Gemma 3n takes every fifth layer. Pause or drag the slider to compare the three layers and their measured radii.<sup class="ng-ref" id="back-10"><a href="#note-10" role="doc-noteref" aria-label="Note 10">10</a></sup></figcaption>
</figure>

The draws also predict which fraction codes disappear after BF16 rounding. The predictions match **716/716** projections across five Gemma 3 sizes and **140/140** in 3n E4B. For the 572 matrices with full norm measurements, the median absolute deviation from a radius of one after removing the scales is just **0.0051%**.

After reproducing the sequence, we came across [qflen’s independent analysis of Gemma 3](https://github.com/qflen/gemma3-weight-forensics/blob/fb8232dc29b7109ad9df4dea49a43d1c6176dffd/README.md#L7-L9). That work inferred multipliers from gaps in BF16 fraction codes. **We also recovered the random draws that generated those multipliers.**

<h2 id="map">What nGemma reveals about Gemma 4’s norm constraints</h2>

**Two patterns emerge in nGemma. Gemma 4’s backbone projections show a norm constraint on the whole matrix, and the embedding table shows one per row.** The radius of a projection can be close to one even when its rows differ widely in length. Each ordinary token embedding, by contrast, has a length close to one.

Consider the first Q matrix of E2B after removing the multiplier. In a sample of 192 rows, the 1st and 99th percentiles of row length are 0.43 and 1.43. Even allowing for BF16 rounding, only 536 of 21,120 sampled rows across the five models are consistent with a length of one. In the native FP32 embedding table of E2B, the standard deviation of row length across 255,893 ordinary tokens is just 0.052 ppm.

The table covers Base text matrices with evidence of a norm constraint. Measurements exclude the identified multipliers, including G for PLE gates. **Row** measures L2 per row and **Blk** per 256-dimensional token–layer block. **Mat** measures r(W) per matrix and **Exp** measures r(W) per matrix within each expert. A dash means the module is absent.<sup class="ng-ref" id="back-11"><a href="#note-11" role="doc-noteref" aria-label="Note 11">11</a></sup>

<div class="ng-matrix" id="matrix-grid">
<table aria-label="Matrices with a fixed-norm signature in five Gemma 4 Base text backbones">
<thead><tr><th scope="col">Matrix</th><th scope="col">E2B</th><th scope="col">E4B</th><th scope="col">12B</th><th scope="col">26B-<wbr>A4B</th><th scope="col">31B</th></tr></thead>
<tbody>
<tr><th scope="row">Tied embedding</th><td class="ng-uR"><span aria-hidden="true">Row</span><span class="ng-sr">Row L2 norm</span></td><td class="ng-uR"><span aria-hidden="true">Row</span><span class="ng-sr">Row L2 norm</span></td><td class="ng-uR"><span aria-hidden="true">Row</span><span class="ng-sr">Row L2 norm</span></td><td class="ng-uR"><span aria-hidden="true">Row</span><span class="ng-sr">Row L2 norm</span></td><td class="ng-uR"><span aria-hidden="true">Row</span><span class="ng-sr">Row L2 norm</span></td></tr>
<tr><th scope="row">Q, K, V, O</th><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td></tr>
<tr><th scope="row">Dense FFN</th><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td></tr>
<tr class="ng-section-line"><th scope="row">Shared FFN</th><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td></tr>
<tr><th scope="row">Router</th><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-uR"><span aria-hidden="true">Row</span><span class="ng-sr">Row L2 norm</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td></tr>
<tr><th scope="row">Expert FFN</th><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-uE"><span aria-hidden="true">Exp</span><span class="ng-sr">Per matrix per expert</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td></tr>
<tr class="ng-section-line"><th scope="row">PLE embedding</th><td class="ng-uB"><span aria-hidden="true">Blk</span><span class="ng-sr">One L2 norm per token and layer</span></td><td class="ng-uB"><span aria-hidden="true">Blk</span><span class="ng-sr">One L2 norm per token and layer</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td></tr>
<tr><th scope="row">PLE input projection</th><td class="ng-uR"><span aria-hidden="true">Row</span><span class="ng-sr">Row L2 norm</span></td><td class="ng-uR"><span aria-hidden="true">Row</span><span class="ng-sr">Row L2 norm</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td></tr>
<tr><th scope="row">PLE input gate</th><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td></tr>
<tr><th scope="row">PLE output</th><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-uM"><span aria-hidden="true">Mat</span><span class="ng-sr">Whole matrix radius</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">Module absent</span></td></tr>
</tbody>
</table>
</div>

The token embedding and LM head share weights. The PLE input projection serves all layers. This table covers matrices used in the forward pass. In the E models, shared K/V counts at its source layer. Global attention in 12B, 26B-A4B and 31B uses a single K/V projection. We measure gate, up and down separately.

Return to the two matrices we started with. Dividing the attention output in E4B and the feed-forward gate in 31B by the same number brings both radii close to one. **One generation rule works for all 967 projection groups across five models.** This fixed-norm geometry is what we mean by Hyperball here. WeightNorm with a fixed scale produces the same geometry.

<h3 id="gap">A little short</h3>

In Figure 4, all 30 measured radii in 31B lie just below their predictions. Across all 240 groups, the mean radius after removing the multipliers falls **185.52 ppm** short of one. In the untouched embedding table, the mean length of an ordinary token vector falls **186.05 ppm** short. The two differ by about half a part per million. In E4B the corresponding offsets are −0.91 and −1.22 ppm.

Could BF16 rounding explain the gap? Check the native FP32 weights. Measuring each matrix separately, including those that share a multiplier, gives 205 dense projections in 26B-A4B and 410 in 31B. After removing the multipliers, **all 615 fall short of unit radius**. The 3,840 experts in 26B-A4B each contribute a gate, up and down matrix. **All 11,520 fall short as well.**

The size of the shortfall varies, but its sign is the same across all these matrices, even before conversion to BF16.

At what point did all these matrices get shorter? **In the next post, we’ll use the lowest bits of the FP32 weights to trace that step.** If we can follow the trail all the way back to a matrix’s initial direction, we can ask a second question. After trillions of training tokens, how many degrees has it turned?

<div class="ng-endmatter">
<section class="ng-references" role="doc-endnotes">
<h2 id="notes">References and notes</h2>
<ol>
<li id="note-1"><a class="ng-reverse" href="#back-1" role="doc-backlink" aria-label="Back to note 1">1<span aria-hidden="true">↩</span></a><div><a href="https://openai.com/index/weight-normalization/">Weight Normalization</a> (Salimans and Kingma, 2016), g is learnable. <a href="https://arxiv.org/html/2606.16899">Hyperball</a> (Wen et al., 2026, Algorithm 1) projects back to the initial radius R = ‖W₀‖<sub>F</sub>. Here N(x) = x / ‖x‖, with the Frobenius norm for matrices.<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/weights.svg" alt="WeightNorm writes w = g N(v). Hyperball updates the matrix as Wₜ₊₁ = R N(Wₜ − ηₜ R N(Uₜ))." width="425" height="74"></div>Uₜ comes from the optimizer. The step before projection has length ηₜ R. Muon with Hyperball is called MuonH. Both <a href="https://huggingface.co/thu-pacman/Puro-2B-Base/tree/main">Puro-2B</a> and <a href="https://marin.community/blog/2026/11/17/marin-mochi-pretraining-checkpoints/">Marin Mochi 535B-A23B</a> use it for attention and feed-forward matrices. For embeddings they use AdamW and Adam respectively.</div></li>
<li id="note-2"><a class="ng-reverse" href="#back-2" role="doc-backlink" aria-label="Back to note 2">2<span aria-hidden="true">↩</span></a><div>We use the median radius of the matrices sharing each scalar. The counts for E2B, E4B, 12B, 26B-A4B and 31B are 280, 336, 328, 7,885 and 410 matrices, totaling 9,239. Each 26B-A4B expert contributes a gate and an up projection. Expert down projections use a separate vector of multipliers. Excluding 76 unused K/V matrices in the E models leaves 9,163/9,163 inside the 0.05% band. For 26B-A4B and 31B, count Q, K, O, gate, up and down in every layer, plus 25 and 50 separate V matrices, respectively. That gives 30 × 6 + 25 = 205 and 60 × 6 + 50 = 410 dense projections.</div></li>
<li id="note-3"><a class="ng-reverse" href="#back-3" role="doc-backlink" aria-label="Back to note 3">3<span aria-hidden="true">↩</span></a><div><a href="https://imoz.jp/scraps/202610_plamo3_architecture.en.html#:~:text=Projection%20weights%20and%20normalization%20gains">imos laboratory, §10.6</a> reported the 0.95–1.05 band for the standard deviation of Gemma 4 31B projection weights times √fan_in. The RMS used here retains the contribution of the mean. Sections 10.4 and 10.5 of the same analysis also describe constant Q and K gains across channels, their product as an inverse temperature, and the residual scalar in each layer.</div></li>
<li id="note-4"><a class="ng-reverse" href="#back-4" role="doc-backlink" aria-label="Back to note 4">4<span aria-hidden="true">↩</span></a><div>Google DeepMind’s Gemma 4 Base checkpoints and the revisions measured here are <a href="https://huggingface.co/google/gemma-4-E2B">E2B</a> <code>433813a</code>, <a href="https://huggingface.co/google/gemma-4-E4B">E4B</a> <code>11b8250</code>, <a href="https://huggingface.co/google/gemma-4-12B">12B</a> <code>1a2c772</code>, <a href="https://huggingface.co/google/gemma-4-26B-A4B">26B-A4B</a> <code>24548b6</code>, <a href="https://huggingface.co/google/gemma-4-31B">31B</a> <code>5bbc2fb</code>. The <a href="https://github.com/google-deepmind/gemma/blob/main/gemma/gm/ckpts/_paths.py#L61-L70">JAX checkpoint list</a> identifies the native releases. Native FP32 comparisons are available for all four models other than 12B.</div></li>
<li id="note-5"><a class="ng-reverse" href="#back-5" role="doc-backlink" aria-label="Back to note 5">5<span aria-hidden="true">↩</span></a><div>The Gemma Team’s <a href="https://arxiv.org/html/2607.02770v2">Gemma 4 Technical Report</a> mentions JAX. See <a href="https://docs.jax.dev/en/latest/jax.random.html">JAX random numbers</a>, <a href="https://docs.jax.dev/en/latest/_autosummary/jax.random.split.html">split</a> and <a href="https://docs.jax.dev/en/latest/_autosummary/jax.random.truncated_normal.html">truncated normal sampling</a>. The seed, subkey assignments and intervals are inferences from the weights.</div></li>
<li id="note-6"><a class="ng-reverse" href="#back-6" role="doc-backlink" aria-label="Back to note 6">6<span aria-hidden="true">↩</span></a><div><a href="https://github.com/huggingface/transformers/blob/v5.5.3/src/transformers/models/gemma4/modeling_gemma4.py#L1018-L1119">Text attention in Transformers v5.5.3</a> normalizes Q and K before RoPE and uses a score multiplier of one. The 215 BF16 values of dγqγk fall between 31.8652 and 32.1241. The 167 native FP32 values are within 0.000017 of 32.</div></li>
<li id="note-7"><a class="ng-reverse" href="#back-7" role="doc-backlink" aria-label="Back to note 7">7<span aria-hidden="true">↩</span></a><div>The <a href="https://github.com/huggingface/transformers/blob/v5.5.3/src/transformers/models/gemma4/modeling_gemma4.py#L1160-L1189">26B-A4B router</a> applies gain-free RMSNorm, then channel scales and 1/√d. Softmax and top-k follow the projection. Per-expert scales act after selection and renormalization.</div></li>
<li id="note-8"><a class="ng-reverse" href="#back-8" role="doc-backlink" aria-label="Back to note 8">8<span aria-hidden="true">↩</span></a><div>Compare the residual blocks in <a href="https://github.com/google-deepmind/gemma/blob/main/gemma/gm/nn/gemma4/_modules.py#L607-L623">Google’s implementation</a> and <a href="https://github.com/huggingface/transformers/blob/v5.5.3/src/transformers/models/gemma4/modeling_gemma4.py#L1199-L1268">Transformers</a>. The <a href="https://arxiv.org/html/2607.02770v2#S2.SS5">technical report, §2.5</a> associates block scaling with the FP16 activation range. The peak formula is an empirical result here.</div></li>
<li id="note-9"><a class="ng-reverse" href="#back-9" role="doc-backlink" aria-label="Back to note 9">9<span aria-hidden="true">↩</span></a><div>For each layer, take ρ = √(X² + Y²). Across 167 Base measurements, the median of |ρ − 1| is 0.0465 ppm and the maximum is 0.245 ppm. The maximum over 167 IT measurements is 0.205 ppm. We can also keep the full peak gains and write Y₀ = S√(Σᵦ Mᵦ²). Solving S² + (Y₀/c)² = 1 separately for each layer gives c = Y₀/√(1 − S²). The 334 values have a median of 1.99999996 and range from 1.99999206 to 2.00000327. For each PLE gate, consider 13 adjacent FP32 values centered on the estimate of G. Test which can produce every observed weight in a slice with a single FP32 multiplication. Two separate slices leave the same sole candidate in 154/154 cases. Substituting S passes in 0/154 cases.</div></li>
<li id="note-10"><a class="ng-reverse" href="#back-10" role="doc-backlink" aria-label="Back to note 10">10<span aria-hidden="true">↩</span></a><div>The starting positions are 80 for <a href="https://github.com/google-deepmind/gemma/blob/main/gemma/gm/ckpts/_paths.py#L42-L56">Gemma 3</a> 1B O, 83 for 4B Q and 72 for 3n E4B down. The first column reads 80 + 3, 83 + 0 and 72 + 11. The <a href="https://github.com/google-deepmind/gemma/blob/main/gemma/gm/nn/_gemma.py#L157-L216">projection widths</a> give divisors of √1024 for O and √2048 for Q. The first two rows alone allow 12 pairings. Fraction codes from other projections give a unique ordering for all 223 layers across six models under the stated rules. The 856 checks use the first 32,768 weights of each rescaled Q, O, down and gate matrix. Gate and up share the divisor B(0.95 + 0.10u).</div></li>
<li id="note-11"><a class="ng-reverse" href="#back-11" role="doc-backlink" aria-label="Back to note 11">11<span aria-hidden="true">↩</span></a><div>The median 12B embedding norm is 0.999772. The image and audio end tokens are conspicuous outliers. The PLE sample covers 6,110 tokens near the end of each E model’s table. All 19,712 shared PLE input rows are compatible with rounding from unit length to BF16. For Q, the median within-layer coefficient of variation of per-head norms is 3.94% in 31B and 7.86% in E2B.</div></li>
</ol>
</section>
<section class="ng-citation">
<div class="ng-copyline"><h2 id="cite">Cite this post</h2></div>
{% if site.show_drafts %}<div class="ng-cite-hint">This draft uses the planned URL. It will go live on publication.</div>{% endif %}
<pre class="ng-bib"><code>@misc{li2026ngemma,
  author       = {Li, Zhiteng},
  title        = { {nGemma}: Recovering the {Hyperball} Geometry of {Gemma 4} },
  year         = {2026},
  howpublished = {Blog post},
  url          = {https://zhitengli.github.io/blog/2026/gemma-4-hyperball/}
}</code></pre>
</section>
</div>
