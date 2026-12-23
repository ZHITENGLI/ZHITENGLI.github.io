---
layout: blog-post
title: "Is Gemma 4’s Norm Deficit a Sign of Model Merging?"
description: "All 12,135 matrices fell short of their target norms. Why did the last bit of the weights change, too?"
date: 2026-12-24 02:30:00 +0800
author: Zhiteng Li
lang: en
ngemma: true
averaging: true
translation_only: false
home_figure: /assets/img/blog/averaging/preview.svg
home_figure_alt: "The last bit is zero about half the time in the E2B and E4B embeddings, and three quarters of the time in 26B-A4B and 31B."
home_summary: "In 12,135 projections, every norm falls short. The last bit of the FP32 weights gives a clue to what happened."
og_image: https://zhitengli.github.io/assets/img/blog/averaging/share-en.png
og_image_alt: "Gemma 4 Base embedding weights. The fraction of FP32 values ending in a zero bit clusters near 50% in E2B and E4B, and near 75% in 26B-A4B and 31B."
og_locale: en_US
og_image_width: 1500
og_image_height: 750
x_username: ZhitengLee
permalink: /blog/2026/gemma-4-averaging/
other_version: /blog/2026/gemma-4-averaging/zh/
code_url: https://github.com/ZHITENGLI/nGemma/tree/main/analysis/averaging
sections:
  - { id: last, title: "One vocabulary, two patterns", short: "50% and 75%" }
  - { id: rounding, title: "Why does averaging favor zero?", short: "Rounding to even" }
  - { id: predict, title: "Can one operation explain both clues?", short: "Two clues" }
  - { id: distance, title: "How far apart were the two checkpoints?", short: "Before the merge" }
  - { id: turn, title: "Recovering a starting direction", short: "Initialization" }
  - { id: modules, title: "Which projections stayed closest to initialization?", short: "Layers and projections" }
  - { id: ranks, title: "Which tokens turned the least?", short: "All 255,893 tokens" }
  - { id: frequency, title: "Do common tokens stay closer to initialization?", short: "Token frequency" }
  - { id: coverage, title: "A thousand occurrences in how many documents?", short: "Document coverage" }
  - { id: notes, title: "Notes and references", short: "Notes" }
  - { id: cite, title: "Cite this post", short: "Citation" }
---

<blockquote class="ng-tldr"><strong>TL;DR</strong> Gemma 4’s 26B-A4B and 31B Base models show signs of a late model merge. Averaging checkpoints would explain two observations at once. The weights fall slightly short of their target norms, and the fraction of FP32 values ending in a zero bit rises from the usual <strong>50%</strong> to <strong>75%</strong>.<br><br>Replaying the initial embeddings led to a surprise. <strong>Many of the tokens closest to their starting directions are common words.</strong> For the most frequent tokens, like <code>▁the</code>, the angle grows again.</blockquote>

<p class="ng-disclosure">This analysis draws on public checkpoints, code, technical reports and corpora. We used no internal information from the model developers.</p>

In [the last post](/blog/2026/gemma-4-hyperball/#gap), we found evidence that Gemma 4 used Hyperball. Each update ends by rescaling the weights to a target norm. Once we removed the random multipliers in the released weights, most matrices landed close to their targets.

If the remaining error came from rounding alone, why would it always have the same sign?

We checked 615 dense projections across 26B-A4B and 31B Base, plus 11,520 expert projections in 26B-A4B. **All 12,135 matrices fell short.**

Draw two vectors of equal length from the same origin. As long as they point in different directions, their midpoint lies inside the sphere. Averaging checkpoints would leave precisely this kind of **norm deficit**. There’s a precedent in the [Glimmer report](https://arxiv.org/html/2610.24628v1#S4.SS2.SSS0.Px2). Meta averaged four checkpoints spaced 600 steps apart at the end of pretraining, then used the result to start mid-training.

Relaxing the norm constraint in the last few steps could also leave shorter weights. **What else would averaging leave behind?**

<h2 id="last">One vocabulary, two patterns</h2>

Start with the input embeddings. The scale factors in the last post left them untouched, so we can read Google's native FP32 weights directly.

Pick a token. Its embedding contains a few thousand numbers. Look at the last bit of each one and count how often it's zero. For now, skip the places where the spacing between adjacent floats changes.

If zeros and ones are equally likely, we should get about 50%. That's what we see in E2B and E4B. In 26B-A4B and 31B, we get **75%**.

<figure class="um-chart ng-fig av-figure" id="fig-vocab" data-plot="vocab">
<div class="av-draw"></div>
<figcaption><strong>Fig. 1</strong>　The same 255,893 ordinary tokens in each model. The height of each curve shows how many tokens fall near a given rate. The numbers on the right pool all selected coordinates. The orange band marks the gap between the two groups.</figcaption>
</figure>

Even the tails don't overlap. The highest rate for any token in the two smaller models was **62.42%**. The lowest in the two larger models was **64.71%**.

The 615 dense projections we started with tell the same story. We used the multipliers from the last post to reverse the scaling wherever the original FP32 value was uniquely recoverable. The dense projections in 26B-A4B and 31B gave us **75.003% and 74.998%**, respectively.

<h2 id="rounding">Why does averaging favor zero?</h2>

Picture a stretch of evenly spaced floats as tick marks on a ruler. Number the ticks. An even tick ends in a binary zero, an odd tick in a one.

The average of ticks 4 and 6 lands exactly on tick 5. Now average 4 and 7. The midpoint is 5.5, halfway between 5 and 6. The usual FP32 rounding rule says **pick the even tick in a tie**. So 5.5 rounds to 6.

Assume the low bits of the two inputs are independent and uniform. About half the midpoints land exactly on a tick, and half of those ticks are even. The other half land between ticks and all round to even. That gives us **¼ + ½ = ¾**.

**How long would this pattern last?** The rounding in a final addition can favor even results. A subsequent update can undo that bias. In a controlled experiment, **74.93%** of weights ended in zero when averaging came last. After a single AdamW step, the rate was **50.04%**.

<details class="um-note ng-proof">
<summary>Change the last operation while keeping the norms almost identical</summary>
<p>We kept the weights and AdamW updates fixed and switched the order of averaging and updating. The calculations agree in exact arithmetic. The deficit below measures the fractional shortfall in the squared norm. One ppm is one part per million.</p>
<table><thead><tr><th>Order of operations</th><th>Last bit zero</th><th>Squared norm deficit</th></tr></thead>
<tbody><tr><td>Update each, then average</td><td>74.93%</td><td>358.777 ppm</td></tr>
<tr><td>Average weights and updates separately, then add</td><td>50.01%</td><td>358.777 ppm</td></tr></tbody></table>
<p>The two mean deficits differ by just 0.00016 ppm. Both round to 358.777 ppm. The 50.04% result above comes from a separate control where we recomputed the gradient at the averaged weights and took an AdamW step.</p>
</details>

That points us toward the end of training. But many computations end in an addition. The 75% rate alone doesn’t explain why the weights are shorter.

<h2 id="predict">Can one operation explain both clues?</h2>

We can measure exactly how far each matrix fell short by taking its norm. Now hide those measurements. **Can we tell which matrices shrank more just by looking at where the fraction of zero bits dips below 75%, and by how much?**

For two equal-length inputs, the farther apart they are, the shorter their average. In one particular region of the number line, the distance between the inputs also affects how their average rounds.

That happens at each power of two. Figure 2 puts the boundary at 8. To its right, the midpoint of 8 and 14 is 11, a tie between 10 and 12. Round to the even tick and we get 12. Now move the left endpoint to 7. The midpoint is 10.5, closer to 10, so it rounds to 10.

<figure class="um-chart ng-fig av-figure" id="fig-ticks" data-plot="ticks">
<div class="av-draw"></div>
<figcaption><strong>Fig. 2</strong>　A toy format with twice the spacing above 8. Move the left input from 8 to 7 and watch where the midpoint rounds.</figcaption>
</figure>

One input now has access to half-steps on the other side of the boundary. The midpoint can land a quarter or three-quarters of the way between coarse ticks. **Fewer ties mean less of an advantage for even ticks. The share ending in zero dips below 75%.**

How far from the boundary can we see that effect? If the midpoint lies three coarse ticks to the right, the inputs must be more than six ticks apart to straddle the boundary. **The farther apart the weights, the wider the dip.**

Now take the same matrix from two checkpoints and flatten each copy into a vector, <i>A</i> or <i>B</i>, of length <i>R</i>. Call the midpoint <i>M</i>. Drawing a line from the origin to <i>M</i> splits the isosceles triangle into two right triangles. Pythagoras gives us

<div class="av-equation" role="math" aria-label="The squared norm deficit d equals one minus the squared norm of M over R squared, which equals the squared distance between A and B over four R squared."><i>d</i> = 1 − ‖<i>M</i>‖² / <i>R</i>² <span>= ‖<i>A</i> − <i>B</i>‖² / (4<i>R</i>²)</span></div>

On the left is the **squared norm deficit** <i>d</i> we can measure directly. On the right, doubling the distance between the inputs quadruples the deficit.

Plot the fraction of zero bits in each bin. A deeper dip below 75% suggests that more coordinates straddle the boundary. A wider dip suggests that they span a greater distance. We use the area of the dip as a proxy for distance and its square to predict <i>d</i>. We calibrated one coefficient on the 205 dense projections in 26B-A4B and kept it fixed for 31B.

<figure class="um-chart ng-fig av-figure" id="fig-transfer" data-plot="transfer">
<div class="av-draw"></div>
<figcaption><strong>Fig. 3</strong>　All 410 dense projections in 31B. Pick a matrix to see its curve on the coarse side of the boundary and its prediction. Points on the diagonal are exact.</figcaption>
</figure>

Take `gate_proj` in the last layer of 31B. Given just the counts of zeros and ones in bins near the boundary, we get **280 ppm**. Now measure the norm of the whole matrix. The answer is **282 ppm**. Across all 410 dense projections in 31B, the median relative error is **3.54%**.

Slide the counting window away from the boundary. The rank correlation between the drop in the share of zeros and the measured deficit goes from **0.991** to **−0.067**.

**Where the agreement occurs is the clue.** Relaxing the norm constraint could explain shorter matrices. It would still leave us to explain why the shortfall in each matrix shows up precisely where the spacing of floats doubles. Averaging accounts for both observations.

<details class="um-note ng-proof">
<summary>How we measured the dip and handled the release multipliers</summary>
<p>We invert the <a href="/blog/2026/gemma-4-hyperball/">multipliers from the first post</a>. We use only uniquely recoverable FP32 values. Where scaling maps multiple values to the same float, we require both ticks in a neighboring even–odd pair to have unique inverses to avoid favoring either parity.</p>
<p>Write the target root mean square as 1/√H. Let c be the largest power of two at or below |w|. We use 0.32 ≤ c√H ≤ 2.8 and measure distance as z = (|w| − c)√H. We skip the first eight coarse ticks at the boundary. In bins of width 0.002, let pⱼ be the fraction ending in zero.</p>
<p>Over the first 25 bins, the signed area is S = 0.002 ∑ⱼ (0.75 − pⱼ). We predict K S², where K = ∑d / ∑S² ≈ 316.34 on 26B-A4B. This empirical factor translates a local measurement into a whole-matrix deficit. We kept it fixed for 31B. This is a reanalysis of existing measurements. We had already seen some 31B data during exploration.</p>
<p>Relative error is |K S² − d| / d. For the control, we averaged the drop across bins in two equally wide windows, z in [0, 0.02) and [0.06, 0.08), and computed each window’s Spearman correlation with d. After removing additive effects of layer and projection type from both variables, the correlations are 0.934 near the boundary and −0.122 farther away.</p>
</details>

<h2 id="distance">How far apart were the two checkpoints?</h2>

Return to the isosceles triangle above. For a 50–50 merge of two equal-norm inputs, the deficit <i>d</i> determines their relative distance and the angle between them.

<div class="av-equation av-pair" role="math" aria-label="The distance divided by R is twice the square root of d. The angle is twice the arcsine of the square root of d.">‖<i>A</i> − <i>B</i>‖ / <i>R</i> = 2√<i>d</i> <span>θ = 2 arcsin(√<i>d</i>)</span></div>

Take the main embedding table in 31B. Concatenate the rows for all ordinary tokens and the squared norm deficit comes to 368.93 ppm. Under this assumption, **the embedding tables in the two checkpoints were 2.20° apart**, a distance of **3.84%** of their reference norm. The two 26B-A4B tables were closer, at **1.59°** and **2.78%**. Many pairs of endpoints could still give the same midpoint and distance.

Repeat this calculation for all 615 dense projections. **In every one of the 90 layers, the gap between checkpoints is larger for Q than for O, and larger for Gate than for Up.** In all 75 layers with a separate V projection, the angle is larger for K than for V.

<figure class="um-chart ng-fig av-figure" id="fig-layers" data-plot="layers">
<div class="av-draw"></div>
<figcaption><strong>Fig. 4</strong>　Each cell shows the angle θ between the same projection in two equal-norm checkpoints, assuming a 50–50 merge. Stronger color means a wider gap. Columns are layers, starting at zero. Dots mark full attention, where K and V share a projection. Select a column for exact values or switch to distance divided by R.</figcaption>
</figure>

Look at K. A pale stripe appears about every sixth layer. Both [26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B/blob/main/config.json) and [31B](https://huggingface.co/google/gemma-4-31B/blob/main/config.json) follow five sliding-window layers with one full-attention layer. **In 14 of 15 groups, K has its smallest angle in that full-attention layer.** The exception is L53 in 31B. There is a longer trend too. In both models, all seven projections have a smaller median angle in the last third of the network than in the first. For Q in 31B it falls from 2.50° to 2.13°.

**What if more than two checkpoints went into the merge?** The earlier control that gave 74.93% used six. One contributed half the weight and the other five a tenth each. Each input to the last addition could itself be an average, so the 75% rate alone cannot tell us the number of checkpoints.

For any weighted average of inputs of norm <i>R</i>, the weighted root mean square distance to the mean is <i>R</i>√<i>d</i>. For the 31B embeddings that’s **1.92%** of the reference norm. If the inputs had already shrunk, attributing the whole deficit to the merge would overstate the distance.

<h2 id="turn">Recovering a starting direction</h2>

The 2.20° measures how far the two tables had diverged late in training. Change the reference point and we can ask another question. **How far has a matrix turned since initialization?**

Start with the main embedding table. In the previous post we used seed 42 to replay the release multipliers. Here we need the direction of a row of weights at the very start of training. Even with the same seed, starting at a different place in the random stream changes the entire row.

[Gemma’s public implementation](https://github.com/google-deepmind/gemma/blob/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/gm/nn/gemma4/_modules.py#L66-L72) gives us two clues. The main embedding table is the first parameter requested by `embedder`, and it uses a normal initializer. [Flax](https://flax.readthedocs.io/en/latest/guides/flax_fundamentals/rng_guide.html) incorporates the module path and the call number into its random streams. We tried different paths, call numbers and sampling rules and found one recipe that works across model sizes.

Take `▁water` in 31B. Its token ID is 1,813 and the embedding width is 5,376. Lay out the table one row at a time, starting at zero, and this row begins at **1,813 × 5,376 = 9,746,688**. Starting there in the stream for the embedding table, draw 5,376 normal samples and normalize the result. This gives us a candidate starting direction. Its original length cancels when we measure the angle.

**How do we test it? Pick tokens using half of each row and check the other half.** On even-numbered channels, select rows with a strong alignment between the candidate and released directions. If that alignment were just a lucky match on the even channels, the dot product on the odd channels should be positive about half the time.

We selected **3,283 rows** in 26B-A4B and **2,372** in 31B. On the held-out odd channels, **every single dot product was positive**. Keep those rows fixed and switch to seed 43. The number of positive odd-channel dot products falls to 1,648 and 1,178, about half in each case.

<details class="um-note ng-proof">
<summary>Replaying the stream and testing it on held-out channels</summary>
<p>With Threefry2×32, start at (0, 42) and fold in 1, then 0, then the hash of the module path <code>transformer</code>, <code>embedder</code> and call number 1. The resulting key is (112088366, 1326519432). This is a reconstruction from public weights. See <a href="https://github.com/ZHITENGLI/nGemma/blob/main/analysis/averaging/replay.py">replay.py</a> for the byte order.</p>
<p>For zero-based row i and column j in a table of width H, take the high 23 bits b of the random word at iH + j. Use the standard normal quantile Φ⁻¹((b + ½)/2²³) for that coordinate. We select rows with an even-channel cosine above 5/√(H/2). On the held-out odd channels, an ordinary normal draw was closer to the release than a normal truncated at ±2 in 62.7% and 61.6% of selected rows, using the same underlying random numbers.</p>
</details>

<h2 id="modules">Which projections stayed closest to initialization?</h2>

We can also replay parts of the backbone. Divide the layer index by six. The quotient gives the group and the remainder gives the position within it. Together with the module path, these identify a candidate random stream for each parameter. We use normal samples truncated at ±2 and split fused K/V and Gate/Up arrays in their original order. Flatten a matrix and measure the angle <i>α</i> between its candidate starting direction and its released direction. **This angle α compares the start and end of training without assuming a merge.** The angle θ in Figure 4 compares two late checkpoints under the assumption of equal norms and a 50–50 merge.

We have readings for both V and O in 25 sliding-window layers of 26B-A4B and 21 of 31B. **V is closer than O to initialization in all 46.** Swap adjacent coordinates in each candidate initial vector and the count falls to **22/46**. In Figure 4, the angle between checkpoints is smaller for V than for O in just **27/46**. A projection can retain more of its initial direction and still differ more between two late checkpoints.

<figure class="um-chart ng-fig av-figure" id="fig-initial" data-plot="initial">
<div class="av-draw"></div>
<figcaption><strong>Fig. 5</strong>　Each cell shows the net turn α of one flattened matrix from its candidate initial direction to the release. Stronger color means closer alignment. Select cos α to read the component along the initial direction. Gray cells are unresolved. A slash means there is no separate V.</figcaption>
</figure>

Select L17 in 26B-A4B and step one layer to the right. The shared K/V in L17 turned **86.93°**. In L18, K turned **89.66°** and V turned **87.52°**. How much do those few degrees matter? The component of the released unit vector along its starting direction is cos <i>α</i>. In L18 it’s **4.32%** for V and only **0.59%** for K.

The six-layer pattern is especially clear in 26B-A4B. The shared K/V projections in full attention turned a median **87.81°**, compared with **89.79°** for the separate K projections in sliding-window layers.

We included only matrices with prior evidence for their individual starting directions. That covers **176/205** in 26B-A4B and **152/410** in 31B. The Q row in 31B is empty. Its only K readings are in full attention. The two models cover different layers, so comparing the overall averages would be misleading.

<h2 id="ranks">Which tokens turned the least?</h2>

Apply that recipe to every row. Let <i>α</i> be the angle between its candidate starting direction and the released embedding. Sort tokens from the largest angle to the smallest. The ones that retain the most of their starting direction are on the right.

<figure class="um-chart ng-fig av-figure" id="fig-turn" data-plot="turn">
<div class="av-draw"></div>
<figcaption><strong>Fig. 6</strong>　All 255,893 ordinary tokens in each model, sorted by angle, independently of token ID. The dashed line uses starting directions from seed 43 and ranks them independently. Zoom in on the last 1% to see the low-angle tail.</figcaption>
</figure>

**Most embeddings end up almost perpendicular to their candidate starting directions.** The median angles are **89.56°** in 26B-A4B and **89.75°** in 31B. In 31B, 97.3% of tokens fall between 87° and 93°. An angle near 90° gives us little evidence for the initial direction of any individual row.

The difference shows up at the right edge. In 26B-A4B, **1,853 tokens** turned less than 80°. In 31B, **384** did. With seed 43, the count is **zero in both models**.

The three smallest angles in 31B belong to `▁off`, `▁power` and `▁water`. Their turns are unusually small. Something else about them stands out, too. **They all look like common words.**

<h2 id="frequency">Do common tokens stay closer to initialization?</h2>

We ran Gemma’s tokenizer over 356,317 documents from [English C4](https://huggingface.co/datasets/allenai/c4), for a total of 168,426,137 tokens. Of the 63 tokens in 26B-A4B that turned less than 70°, **62 occurred at least 10,000 times**. C4 gives us a proxy for how common a token is. Its actual pretraining count remains unknown.

<figure class="um-chart ng-fig av-figure" id="fig-frequency" data-plot="frequency">
<div class="av-draw"></div>
<figcaption><strong>Fig. 7</strong>　The same tokens grouped by occurrences per million C4 tokens. The two panels show median angle and median squared norm deficit. Each token type counts once. Switch to lowercase English with a leading space to exclude punctuation and digits.</figcaption>
</figure>

As we go from rare tokens to common ones, the angle falls. **For the few dozen most frequent tokens, it turns back up.** In 26B-A4B the 180 tokens that occur 300 to 1,000 times per million have a median angle of **73.85°**. For the 39 tokens that occur at least 3,000 times per million, it rises to **81.81°**. The median squared norm deficit keeps falling, from **84.4 ppm** to **50.2 ppm**.

Consider `▁water` and `▁the` in 31B. The first occurs about 57,000 times and turned **75.18°**. The second occurs nearly 5.9 million times and turned **88.59°**, yet has the smaller deficit. The `▁` marks a leading space. `▁water` and `water` occupy different rows.

The same upturn shows up in E2B and E4B. Their embeddings have almost no norm deficit, yet the median angle rises by **1.84°** and **2.72°**, respectively. That suggests looking for an explanation earlier in training.

**Why can a frequent token stay closer to its starting point?** First, <i>α</i> compares two endpoints. Two long steps in opposite directions can bring you right back to the start. Second, Gemma [shares its input embeddings with the output layer](https://github.com/google-deepmind/gemma/blob/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/gm/nn/gemma4/_modules.py#L111-L126). Even when the target is `▁water`, other output rows also receive gradients through the softmax. A token’s occurrence count and the number of updates to its row can differ substantially.

Muse Spark keeps separate input and output tables. Compare the same English words across the two frequency groups above. The angle for Spark’s output rows rises from **81.70°** to **87.17°**, while the input angle falls from **88.59°** to **86.92°**. Gemma’s curve looks more like the output side. Pinning the upturn on specific gradients would require observing training.

<details class="um-note ng-proof">
<summary>Could the final merge itself cause the upturn?</summary>
<p>Take <code>▁water</code> in 31B. An equal average of two unit vectors implies 1.73° between them, so the midpoint direction is just 0.87° from either one. Both must already have turned between <strong>74.31° and 76.05°</strong> from a common starting direction. With four equal inputs, the interval widens to <strong>73.68° to 76.68°</strong>.</p>
<p>For an equal average of k vectors of norm R, pick one input A. The other k − 1 vectors sum to kM − A, so ‖kM − A‖ ≤ (k − 1)R. Squaring gives cos ∠(A,M) ≥ (1 − kd/2)/√(1 − d). This bounds each token’s pre-merge angle, ignoring the last FP32 rounding.</p>
<p>Return to the two groups in Figure 7. Take the lower bound for each of the 39 most frequent tokens and the upper bound for each of the 180 tokens in the 300–1,000 per million group. Then take the median in each group. Even with four equal inputs, the median pre-merge angle in the highest-frequency group is larger by at least <strong>6.31°</strong> in 26B-A4B and <strong>1.41°</strong> in 31B. Under either the two- or four-input assumption, the upturn predates the merge.</p>
</details>

<h2 id="coverage">A thousand occurrences in how many documents?</h2>

Two words each occur a thousand times. One appears across hundreds of articles. The other comes up repeatedly in just a few. Which has the smaller deficit?

We paired lowercase English tokens with a leading space, matching length, token ID range and total occurrences. We required one word to appear in at least 25% more documents. That gave us **2,165 pairs**.

<div class="av-evidence">
<table>
<thead><tr><th>Token in more documents</th><th>26B-A4B</th><th>31B</th></tr></thead>
<tbody><tr><td>Smaller squared norm deficit</td><td><strong>71.8%</strong></td><td><strong>80.5%</strong></td></tr>
<tr><td>Closer to initialization</td><td>42.0%</td><td>44.2%</td></tr></tbody>
</table>
</div>

**At similar frequencies, words that appear in more documents tend to have smaller deficits and slightly larger turns.** Narrow the comparison to 837 pairs where the more widely distributed word occurs no more often in total. It still has the smaller deficit in **72.3%** and **80.6%** of pairs.

In the two-checkpoint picture, a token can end up far from its starting direction while pointing almost exactly the same way in the two final checkpoints.

<details class="um-note ng-proof">
<summary>After matching frequency, what carries over from one Gemma model to the other?</summary>
<p>Drop the document-count requirement and match 10,397 pairs on form and frequency. Ask each model which token in a pair has the smaller deficit. Their answers agree <strong>75.4%</strong> of the time. Pick the smaller angle in 26B-A4B to predict the smaller deficit in 31B and agreement falls to <strong>48.4%</strong>.</p>
<p>We also used the even channels of 26B-A4B to select tokens retaining their initial direction. Of 2,229 original pairs of adjacent IDs, that test picked the more common token in 2,031 pairs. After matching length and frequency, the selected token still turned less in 31B in 786 of 906 pairs (86.8%). It had the smaller deficit in just 451 (49.8%).</p>
<p>The main table uses lowercase English tokens of 3 to 12 letters with a leading space. Each pair shares a length and a 4,096-ID block. Both counts are at least 1,000, with a ratio at most 1.10. We prefer ratios closest to 1 and never reuse a token within a comparison. The order by document count held in 2,155 pairs on the C4 validation shard. For the 10,397 pairs we lowered the minimum to 100 and removed the document-count filter. For the 906 pairs, both counts are at least 100 with a ratio at most 1.25, the IDs differ by at most 4,096, and exactly one row passes the alignment test.</p>
</details>

We started with the last bit of a float and ended up with two ways to measure change. **For equal-norm inputs to a merge, the norm deficit measures how far apart the inputs were at the merge. The angle from initialization measures how far the direction changed over training.** Even for the same token, those measurements can tell very different stories.

In the next post we’ll look at the input and output tables separately in Muse. If every coordinate of an embedding still matches its initial value, does that mean the model never saw the token?

<h2 id="notes">Notes and references</h2>

1. We use [Google's native FP32 Gemma 4 Base checkpoints](https://github.com/google-deepmind/gemma/blob/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/gm/ckpts/_paths.py#L61-L65). See [nGemma](/blog/2026/gemma-4-hyperball/) for reference norms and release multipliers. Layers are zero-indexed. We exclude special and unused tokens and use a unit target for each embedding row. Let H be the embedding dimension and c the largest power of two at or below the weight magnitude. Figure 1 counts coordinates with 0.38 ≤ c√H ≤ 1.7 and 1.25c ≤ ∣w∣ &lt; 1.75c.
2. The order experiment covered 297 projections across nine training runs. Let F be the same weighted average in each calculation. With weights W, decay multiplier r and additive AdamW update u, we compare F(rW + u) with rF(W) + F(u) using identical W, r and u.
3. The [Glimmer report, §4.2](https://arxiv.org/html/2610.24628v1#S4.SS2.SSS0.Px2), calls this checkpoint averaging procedure *souping*. [SWA](https://arxiv.org/abs/1803.05407) studies weight averaging along one training trajectory. [Model Soups](https://arxiv.org/abs/2203.05482) studies averaging models fine-tuned with different hyperparameters.

4. [Checkpoint Forensics](https://unemploymentlabs.com/checkpoint-forensics) and [Bojie Li’s replication](https://01.me/en/2026/11/checkpoint-forensics/) show how weights can reveal initialization. The [backbone replay](https://github.com/ZHITENGLI/nGemma/blob/main/analysis/averaging/backbone.py) specifies the groups of six, module paths and call number 2 used to generate each candidate. Figure 5 includes only matrices with earlier individual evidence for the direction. We rank embedding rows by the angle from the signed cosine, then round the curve to 0.01° for display.
5. For evidence that tied embeddings resemble the output side, see [Press and Wolf](https://aclanthology.org/E17-2025/) and [Lopardo et al.](https://arxiv.org/abs/2603.26663). The Spark comparison keeps identical, single-token, lowercase English strings with a leading space, with C4 counts differing by a factor of at most 1.25. Grouping by Gemma frequency leaves 140 and 24 shared tokens.
6. Figure 7 uses the first English C4 training shard. Bins include the lower edge and exclude the upper one. The high-frequency upturn in both large models also appears with counts from the first English C4 validation shard and the WikiText test set. These checks change the groups while keeping the weights fixed.

<section class="ng-citation">
<div class="ng-copyline"><h2 id="cite">Cite this post</h2></div>
<pre class="ng-bib"><code>@misc{li2026gemma4averaging,
  author       = {Li, Zhiteng},
  title        = {Is {Gemma 4}'s Norm Deficit a Sign of Model Merging?},
  year         = {2026},
  month        = dec,
  howpublished = {Blog post},
  url          = {https://zhitengli.github.io/blog/2026/gemma-4-averaging/}
}</code></pre>
</section>
