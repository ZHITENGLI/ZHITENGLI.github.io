---
layout: blog-post
title: "nGemma：还原 Gemma 4 的 Hyperball 几何"
description: "为什么 E4B 的 o_proj 和 31B 的 gate_proj 在第 1 层的归一化范数几乎相同？"
date: 2026-12-19 13:52:00 +0800
author: Zhiteng Li
lang: zh-CN
ngemma: true
code_url: https://github.com/ZHITENGLI/nGemma
og_image: https://zhitengli.github.io/assets/img/blog/ngemma/share-zh.png
og_image_alt: "逐项消去共同的随机倍率后，Gemma 4 31B 的投影半径收拢到 1 附近。上方同步显示五款 Base 模型的计数。"
og_image_width: 1496
og_image_height: 748
og_locale: zh_CN
x_username: ZhitengLee
translation_only: true
permalink: /blog/2026/gemma-4-hyperball/zh/
other_version: /blog/2026/gemma-4-hyperball/
sections:
  - { id: radius, title: "权重半径为什么会有 ±5% 的波动？", short: "权重半径的 5% 波动" }
  - { id: seed, title: "从共同的偏移到可复现的随机序列", short: "复现随机序列" }
  - { id: gains, title: "同一条随机序列还出现在 Gemma 4 的哪些地方？", short: "序列还用在了哪里？" }
  - { id: undo, title: "把随机序列拿掉，得到 nGemma", short: "还原 nGemma" }
  - { id: skip, title: "Gemma 4 的其他尺度控制", short: "其他尺度控制" }
  - { id: family, title: "Gemma 3 和 3n 的倍率也能重放吗？", short: "Gemma 3 和 3n" }
  - { id: map, title: "从 nGemma 看 Gemma 4 的定范数约束", short: "定范数约束一览" }
  - { id: notes, title: "参考与注释", short: "参考与注释" }
  - { id: cite, title: "引用本文", short: "引用本文" }
---

<p class="ng-disclosure">本文只分析公开的 Gemma 系列权重、代码和技术报告，不涉及任何模型厂商的内部信息。</p>

<blockquote class="ng-tldr"><strong>TL;DR</strong> <strong>Gemma 4 的公开权重呈现出 Hyperball 式的定范数约束。</strong>主干投影按整张矩阵固定范数，词表按行固定范数。五款 Base 共用一串随机倍率。重放这串数，消去倍率，就得到了 <strong>nGemma</strong>。归一化范数落在 1 ± 0.05% 以内的投影组，从 <strong>9/967 增至 967/967</strong>。</blockquote>

<p id="weightnorm">先看两张权重矩阵。为了比较不同宽度的投影，把每张矩阵的范数除以输出维度的平方根，称这个比值为<strong>半径</strong>。在第 1 层，E4B 的 <code>o_proj</code> 半径是 <strong>0.964546</strong>，31B 的 <code>gate_proj</code> 是 <strong>0.964328</strong>。</p>

一张负责注意力输出，一张负责前馈网络的门控，半径却都比 1 小了约 3.6%。把范围扩大到五款模型，**每款的半径中位数都接近 1**，单张矩阵的半径则在 1 上下波动约 5%。如果训练时半径固定为 1，后来又给不同矩阵乘了倍率，开头这两张会不会恰好乘到了同一个数？

<p><strong>Hyperball</strong> 先归一化更新方向，再把更新后的矩阵 V 投回半径为 R 的球面，即 <span class="ng-inline-math">W = R V / ‖V‖<sub>F</sub></span>。把整张矩阵看作一个向量，每次更新都可以改变它的方向，长度始终是 R。这样，学习率就能直接控制投影前的相对步长。<a href="https://arxiv.org/html/2608.27370#S3.SS3">Puro-2B</a>、<a href="https://marin.community/blog/2026/11/09/marin-535b-architecture/">Marin Mochi 535B</a> 和 <a href="https://reflection.ai/blog/pretraining-beam2">Beam 2.0</a> 都对主干矩阵用了这种约束。<sup class="ng-ref" id="back-1"><a href="#note-1" role="doc-noteref" aria-label="注释 1">1</a></sup></p>

如果 Gemma 4 把矩阵范数固定为输出维度的平方根，半径就该紧贴 1。取 1 ± 0.05% 作为检验区间，宽度是前面观察到的 ±5% 的百分之一。把共用一个倍率的投影算作一组，五款 Base 发布版的 **967 组投影中，只有 9 组落在这个区间里**。

<figure class="ng-hero" id="shell" aria-label="五款 Base 模型的投影半径从 Gemma 4 发布版到 nGemma 的变化">
  <div class="ng-orbit" data-slots="{% include ngemma-slots.liquid %}"><img class="ng-poster" src="/assets/img/blog/ngemma/shell-zh.svg" alt="Gemma 4 发布版 31B 有 2/240 个位置距单位半径不超过 0.05%，还原后有 240/240 个。" width="840" height="420"></div>
  <figcaption><strong>从 9/967 到 967/967。</strong> 每个点代表一组投影。橙色是 Gemma 4 发布版，绿色是消去随机倍率后的 nGemma。球面方向仅作示意，半径偏差放大 7 倍。散点图按序号显示实际半径。切换模型或拖动进度条，可以逐项查看。<sup class="ng-ref" id="back-2"><a href="#note-2" role="doc-noteref" aria-label="注释 2">2</a></sup></figcaption>
</figure>

开头两张矩阵如果真的乘了同一个数，能从权重里把它找出来吗？沿着这条线索，还能在注意力增益、路由器和专家矩阵里找到同一条随机序列。消去这些倍率后，Gemma 4 控制尺度的方式也更清楚了。

<ul class="ng-findings">
<li><a href="#text-qk">Q、K</a> 可以写成无增益 RMSNorm。滑窗和全局注意力的打分都近似为 <strong>32 cos θ</strong>。</li>
<li>把通道增益并入 <a href="#experts">26B 的路由矩阵</a>后，送入投影的向量长度最多为 <strong>32</strong>。</li>
<li><a href="#skip-scale">Skip scale</a> 缩放<strong>整条残差流</strong>，使直连路径与各分支的系数平方和接近 1。</li>
<li>在 <a href="#family">Gemma 3 和 3n</a> 中，也能重放主干倍率。这两代共用另一条随机序列，取值范围不同。</li>
</ul>

<h2 id="radius">权重半径为什么会有 ±5% 的波动？</h2>

社区此前已经观察到，Gemma 4 31B 投影矩阵的权重标准差乘上输入维度的平方根后，大多落在 0.95–1.05 之间。<sup class="ng-ref" id="back-3"><a href="#note-3" role="doc-noteref" aria-label="注释 3">3</a></sup> 这一范围是否也适用于其他四款模型？

为比较宽度不同的投影，设权重矩阵 W 有 m 行、n 列，每行对应一个输出。定义矩阵的**半径** r(W) 为这 m 个行向量长度的均方根。

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/radius.svg" alt="半径 r(W) = ‖W‖F / √m = √(Σᵢ ‖Wᵢ‖₂² / m) = √n RMS(W)" width="477" height="81"></div>

这里 RMS(W) 对矩阵的全部 mn 个元素计算。权重均值接近零时，RMS 近似等于标准差，乘上 √n 就是上面社区观察到的量。若 ‖W‖<sub>F</sub> = √m，则 r(W) = 1。

图 1 汇总了五款 Gemma 4 Base 文本主干的 BF16 发布权重。<sup class="ng-ref" id="back-4"><a href="#note-4" role="doc-noteref" aria-label="注释 4">4</a></sup> 共享同一倍率的投影只计一次。例如，同一层的 Q、K、V 取可用矩阵半径的中位数。

<figure class="ng-fig ng-radii" id="fig-distribution">
<table aria-label="五款模型的投影组数、半径分布、均值、中位数和标准差">
<thead><tr><th scope="col">Base</th><th scope="col">组数</th><th class="ng-strip" scope="col"><span>0.95</span><span>1</span><span>1.05</span></th><th scope="col">均值</th><th scope="col">中位数</th><th scope="col">标准差</th></tr></thead>
<tbody>{% include ngemma-radii.liquid %}</tbody>
</table>
  <img src="/assets/img/blog/ngemma/distribution-zh.svg" alt="五款模型的半径分布在 0.95 到 1.05 附近形成边界清楚的窄带。" width="840" height="452" loading="lazy">
<figcaption>图 1　每个点代表一组投影，共 967 组。同一小区间的点竖向叠放，短竖线标出中位数。左端的空心点表示略低于 0.95 的四组，最小值为 0.949884。</figcaption>
</figure>

**五款模型的中位数都接近 1，连标准差也几乎相同。** 在 0.95 至 1.05 之间均匀采样，标准差为 0.1 / √12 ≈ 0.028868，和表中最后一列很接近。如果原来的半径都是 1，给每组投影乘上一个近似均匀的随机数，就能得到这样的分布。

<p id="shift">分布相似，还不足以区分训练留下的波动和额外的缩放。如果五款模型共用一串倍率，连半径起伏的次序也应该相同。检验这一点的关键，在于 E2B 和 E4B 每层<strong>多出来的一格</strong>。</p>

<p id="scales">12B 和 31B 每层依次有 QKV、O、gate/up 和 down 四组投影，每组共用一个倍率。E2B 和 E4B 还有逐层嵌入（Per-Layer Embedding，PLE）。每层用 <code>per_layer_projection</code> 把经过门控的 256 维向量投影回主干宽度，归一化后加到残差流里。<strong>试着把这张写回矩阵排在 down 之后，作为每层的第五组。</strong></p>

图 2 先按层号和模块名对齐，再放回各模型特有的投影，跨层连续编号。层号和序号均从 0 开始。E4B 第 1 层的 O 排在 5 × 1 + 1 = 6，31B 第 1 层的 gate/up 排在 4 × 1 + 2 = 6。**换成这个序号，五款模型的低谷都对齐在第 6 号。**

<figure class="ng-fig ng-sequence" id="fig-sequence">
  <img src="/assets/img/blog/ngemma/sequence-zh.svg" alt="按全局序号排列时，E2B 和 E4B 每层末尾的方点是 PLE 写回。五款模型的半径曲线几乎重合。" width="840" height="523" loading="eager">
  <figcaption>图 2　灰底交替标出各层。「全局序号」中的方点标出 E2B、E4B 的 PLE 写回。O 是注意力输出，G/U 和 D 分别是 gate/up 和 down。26B 的 ◇R 和 ◇D 分别为路由输入和专家 down 的向量倍率留位。</figcaption>
</figure>

回到 E4B L1 的 `o_proj`。它的半径是 0.964546。31B 同层的 `o_proj` 却是 1.028225。再往后一组，`gate_proj` 和 `up_proj` 的半径分别为 0.964328 和 0.964334，中位数是 **0.964331**。按全局序号对齐，用舍入前的数计算，五款模型在第 6 号的半径最大只差 **0.000218**。

E4B 每层占五个位置，31B 只占四个，所以每往下一层就多错开一格。到第 2 层应该错开两格，实测正是如此，E4B 的 QKV 是 **0.950120**，31B 的 gate/up 是 **0.949902**。到 E4B 第 20 层，QKV 已经排到第 100 号，31B 走到这一号时在第 25 层。

以半径之差不超过 0.0005 为匹配标准，E4B 和 31B 按同层同名配对时只有 **3/164** 对匹配，按全局序号配对则有 **164/164** 对匹配。再要求五款模型在同一位置的最大、最小半径之差也不超过 0.0005，匹配数从 **0/84** 升至 **84/84**。

<details class="ng-proof">
<summary>164 对和 84 列是怎么算的？</summary>
<p>E4B 有 42 层，每层 5 个位置，共 210 个，31B 的 240 个位置足以全部覆盖。令 QKV、O、gate/up、down 分别对应 j = 0、1、2、3。PLE 占一个位置，但在 31B 没有同名项。第 0 层两种排法相同，取其余 41 层，共 41 × 4 = 164 对。</p>
<p>第 ℓ 层第 j 组在 E4B 的序号是 <strong>5ℓ + j</strong>。按同层同名配对，取 31B 的 <strong>4ℓ + j</strong>。按全局序号配对，则取 <strong>5ℓ + j</strong>。两种配法的绝对差中位数分别是 0.03219 和 0.000190。</p>
<figure class="ng-fig" id="fig-alignment">
  <img src="/assets/img/blog/ngemma/alignment-zh.svg" alt="E4B 第 1 层的 O 在左图配 31B 同层的 O，在右图配同为第 6 号的 gate/up。两种规则分别命中 3 和 164 个位置。" width="840" height="636" loading="lazy">
  <figcaption>图 3　两个圆圈都标出 E4B 第 1 层的 O。它的横坐标不变，换一个配对对象，纵坐标就从 1.028225 降到 0.964331，几乎落在对角线上。全部 164 对的相关系数从 −0.062 升到 0.9999992。</figcaption>
</figure>
<p>五款模型里最浅的有 30 层。固定 E4B 第 1 到 29 层的四组投影，得到 116 列。26B 每层七格，序号除以 7 余 3 或 4 的位置放的是向量。这 116 列里有 32 列落在这两格，两种配法都去掉它们，剩 84 列。同名比较时，26B 取共享前馈网络。五款半径的极差中位数从 0.048219 降到 0.000217。按序号排得最差的一列，仍比按名字排得最好的一列更接近。</p>
</details>

<h2 id="seed">从共同的偏移到可复现的随机序列</h2>

按序号重排，解释了为什么开头的两张矩阵一起变小。为什么偏偏小了约 3.6%？

一种解释是，五款模型在训练结束后都按这个次序乘上了同一串随机数。要验证这个猜想，关键是**找出这串数的生成规则**。如果不读取任何权重，只给出序号，能否算出第 6 号的低谷有多深，以及第 7 号会回升多少？

把前六个半径从小到大排，E4B 和 31B 得到的序号都是 **2、1、0、3、5、4**。只要从均匀数到倍率的映射严格递增，这个次序就不会变。因此，即使还不知道映射是什么，也可以先按次序筛选候选随机流，再用更长的序列逐项核对数值。

Gemma 4 技术报告提到了 JAX。<sup class="ng-ref" id="back-5"><a href="#note-5" role="doc-noteref" aria-label="注释 5">5</a></sup> 在 JAX 中，采用 partitionable Threefry2x32、初始种子 42 和下述取数规则，可以重现这个次序。每一步将 key 一分为二，第一支用于下一步，第二支在 &#91;0, 1) 上抽取一个 FP32 均匀数 uₜ。序号 t 从 0 开始。

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/keys.svg" alt="初始 k₀ = PRNGKey(42)。每一步 (kₜ₊₁, bₜ) = split(kₜ)，uₜ = uniform(bₜ)，范围为大于等于 0 且小于 1。" width="311" height="95"></div>

接下来要确定 uₜ 如何变成倍率。线性映射到 0.95 至 1.05，已经能重现图 1 中近乎平坦的分布。逐项比较却能辨认出一处细微的倾斜。**主干投影的倍率符合截断在 &#91;0.95, 1.05&#93; 的标准正态分布。** 这个区间位于标准正态曲线的右侧，靠近 0.95 处的概率密度略高。

设 Φ 为标准正态分布的累积分布函数，δ 为区间相对 1 的半宽。用 uₜ 在两个端点对应的累计概率之间做线性插值，再取分位数，即可用一个均匀数生成一个倍率。

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/truncation.svg" alt="Z 服从标准正态分布。sₜ 取 Z 在 0.95 到 1.05 的条件分布。令 a = Φ(1−δ)，b = Φ(1+δ)，Tδ(u) = Φ⁻¹((1−u)a + ub)，sₜ = T₀.₀₅(uₜ)。" width="436" height="159"></div>

用**同一串** u 预测 E4B 的 210 个半径，线性映射 0.95 + 0.10u 的绝对误差中位数为 **938 ppm**，换成上述分位数映射后降至 **1.58 ppm**。这里 1 ppm 表示半径相差百万分之一。两种结果的种子都是 42。复现倍率还取决于随机数生成器、子 key 的分配和分位数映射。

以下简化实现只依赖 JAX 和 Python 标准库，不读取模型权重。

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

图 2 中的低谷对应第 6 号。以下用程序生成的 5 个倍率，对照五款模型在第 5 至 9 号的 25 个实测半径。各半径下方标明对应的层和模块。

<div class="ng-aligned" id="positions">
<table aria-label="简化程序预测的倍率与五款 Base 模型的实测半径，实测值下方标注对应的层和投影">
<thead><tr><th scope="col">序号</th><th scope="col" class="ng-pred">预测倍率</th><th scope="col">E2B</th><th scope="col">E4B</th><th scope="col">12B</th><th scope="col">26B-A4B</th><th scope="col">31B</th></tr></thead>
<tbody>
<tr><th scope="row">#5</th>
<td class="ng-pred" data-label="预测倍率">1.028438</td>
<td data-model="E2B">1.028436<small><span>L1</span> QKV</small></td>
<td data-model="E4B">1.028437<small><span>L1</span> QKV</small></td>
<td data-model="12B">1.028302<small><span>L1</span> O</small></td>
<td data-model="26B-A4B">1.028337<small><span>L0</span> 共享 down</small></td>
<td data-model="31B">1.028225<small><span>L1</span> O</small></td>
</tr>
<tr class="ng-highlight"><th scope="row">#6</th>
<td class="ng-pred" data-label="预测倍率">0.964549</td>
<td data-model="E2B">0.964548<small><span>L1</span> O</small></td>
<td data-model="E4B">0.964546<small><span>L1</span> O</small></td>
<td data-model="12B">0.964392<small><span>L1</span> gate/up</small></td>
<td data-model="26B-A4B">0.964434<small><span>L0</span> 共享 gate/up</small></td>
<td data-model="31B">0.964331<small><span>L1</span> gate/up</small></td>
</tr>
<tr><th scope="row">#7</th>
<td class="ng-pred" data-label="预测倍率">0.981247</td>
<td data-model="E2B">0.981246<small><span>L1</span> gate/up</small></td>
<td data-model="E4B">0.981247<small><span>L1</span> gate/up</small></td>
<td data-model="12B">0.981125<small><span>L1</span> down</small></td>
<td data-model="26B-A4B">0.981122<small><span>L1</span> QKV</small></td>
<td data-model="31B">0.981029<small><span>L1</span> down</small></td>
</tr>
<tr><th scope="row">#8</th>
<td class="ng-pred" data-label="预测倍率">1.022357</td>
<td data-model="E2B">1.022353<small><span>L1</span> down</small></td>
<td data-model="E4B">1.022357<small><span>L1</span> down</small></td>
<td data-model="12B">1.022164<small><span>L2</span> QKV</small></td>
<td data-model="26B-A4B">1.022247<small><span>L1</span> O</small></td>
<td data-model="31B">1.022117<small><span>L2</span> QKV</small></td>
</tr>
<tr><th scope="row">#9</th>
<td class="ng-pred" data-label="预测倍率">1.004940</td>
<td data-model="E2B">1.004934<small><span>L1</span> PLE</small></td>
<td data-model="E4B">1.004947<small><span>L1</span> PLE</small></td>
<td data-model="12B">1.004838<small><span>L2</span> O</small></td>
<td data-model="26B-A4B">1.004812<small><span>L1</span> 专家 gate/up</small></td>
<td data-model="31B">1.004724<small><span>L2</span> O</small></td>
</tr>
</tbody>
</table>
</div>

**第 6 号的预测倍率为 0.964549。** 从第 5 号到第 7 号，程序同时重现了低谷的深度和随后的回升。表中 25 个实测半径与对应预测值的最大绝对误差约为 **0.000240**。

更直接的检验在两款模型重叠的范围之外。E4B 有 42 层，每层五个位置，到第 209 号为止。31B 有 60 层，每层四个位置，还多出 30 项。第一个无法从 E4B 查到的数是第 210 号，程序预测 **0.976592**，31B 实测 **0.976436**。

<figure class="ng-fig" id="fig-prediction">
  <img src="/assets/img/blog/ngemma/prediction-zh.svg" alt="31B 最后 30 个半径与代码预测几乎重合，放大后仍有稳定负偏差。" width="840" height="476" loading="lazy">
  <figcaption>图 4　上图比较简化程序的预测值与 31B 的实测半径。下图表示实测值减去预测值，单位为 ppm。</figcaption>
</figure>

在 E4B 已经没有对应矩阵的第 210 至 239 号，程序和 31B 实测半径的最大绝对误差为 **0.000181**。

第 6 号留下一个更细的问题。两张矩阵的半径只是接近，怎么知道它们乘过的数完全相同？

第 6 号给出了比半径更直接的证据。26B-A4B 的共享 gate/up 和 31B 的 gate/up 半径分别为 0.964434 和 0.964331。**从两张 gate 矩阵的 FP32 尾数反推，乘数却逐位相同。** 进一步复现分位数的浮点近似和舍入顺序，生成程序也给出完全相同的乘数。

<details class="ng-proof" id="multiplier-check">
<summary>怎样从 FP32 的低位认出同一个乘数？</summary>
<p>两个相邻的浮点数乘以同一个数再舍入，可能落到同一个值上，也可能跳过一个可表示的值。这会改变尾数最低位的奇偶分布。取一部分原生 FP32 权重，分别除以候选倍率，统计所得 FP32 商的尾数最低位为 0 的比例。这个比例在哪个倍率上出现尖峰，就用另一批留出的权重检验那个倍率。</p>
<p>检验覆盖 26B-A4B 和 31B 的 Q、O、gate、down，26B-A4B 取共享稠密分支。按模型和模块分成八组，分别计算留出权重中末位为 0 的比例，再跨层取中位数。八个中位数落在 73.2%–73.6%。将乘数错位配对后，范围降至 49.9%–50.1%。</p>
<p>上面的 Python 示例用标准库计算分位数。逐位复现另需匹配浮点近似和每一步舍入。用 26B-A4B 的路由数据校准近似后，第 6 号的乘数为 <code>0.964548409</code>，FP32 位型为 <code>0x3f76eca5</code>。按层核对，26B-A4B 的 <strong>120/120</strong> 组和 31B 的 <strong>240/240</strong> 组都与从矩阵反推的乘数逐位相同。两款模型复用序号，合起来覆盖 240 个不同位置。</p>
</details>

<h2 id="gains">同一条随机序列还出现在 Gemma 4 的哪些地方？</h2>

同一个均匀数 uₜ 可以生成几种不同的倍率。第 0 号既决定第一组投影的倍率，也决定 31B 第 0 层 Q、K 的增益。

<h3 id="text-qk">1　Q、K 可以写成无增益 RMSNorm</h3>

31B 第 0 层的 `q_norm.weight` 是一条常数向量。原生 FP32 权重的每个通道都写着 **1.02276635**。它与第 0 号矩阵倍率 1.021754 十分接近。差别在于从均匀数到增益只需要一次线性映射。

取前面 JAX 程序里的第一个均匀数 u₀ = 0.72766423。在正态分位数变换之前把它取出，分别走两条路径。

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/dual.svg" alt="s₀ = T₀.₀₅(u₀) ≈ 1.021754，γq,0 ≈ 0.95 + 0.10u₀ ≈ 1.022766。" width="331" height="69"></div>

同层的 K 增益约为 **0.122218**，两者乘积接近 1/8。滑窗注意力的头宽 d 为 256，全局注意力的头宽为 512，后者的增益乘积接近 1/16。两种情况都满足 **γq γk ≈ 32/d**。

满足这个乘积的增益有无穷多组。随机序列给出的检验更严格。只给定模型和层号，能否把 Q、K 两个增益分别算出来？

从逐层的 Q 增益反查随机数序号，12B、26B-A4B 和 31B 呈现出同一个规律。把 L 个层号按行填入六列，再逐列从上到下编号，得到第 ℓ 层的序号 t<sub>ℓ</sub>。取出对应的均匀数，先线性映射得到 Q 的增益，再用头宽和 Q 算出 K。

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/gains.svg" alt="三款模型中，第 ℓ 层使用的序号为 (ℓ mod 6) × (L/6) + ⌊ℓ/6⌋。γq ≈ 0.95 + 0.10uₜ，γk ≈ 32/(dγq)。" width="264" height="166"></div>

以 31B 为例，第 0 至 5 层依次读第 0、10、20、30、40、50 号，第 6 层回到第 1 号。第 1 层读到 u₁₀ ≈ 0.001263，由此算得 γq ≈ 0.950126、γk ≈ 0.131561。将两者分别舍入到 BF16，得到 **0.94921875 和 0.1318359375**，恰好是发布权重中的两个数。

E2B 和 E4B 把第 0、1 号分别留给共享 K/V 的全局和滑窗注意力。E2B 的前 13 层顺序读第 2 至 14 号。E4B 的前 22 层沿用每行六层的排法，在四行六列的表格中从第 2 号起按列编号，末行的两个空格也占号，因此跳过第 21 和 25 号。提供共享 K/V 的层和复用它们的深层，都按注意力类型取第 0 或第 1 号。

把这套规则用于五款 Base 的 215 层，每层分别读出 Q、K 两个增益，**430 个 BF16 值全部匹配**。在有原生 FP32 对照的四款模型上，按校准过的倒数和舍入顺序计算，167 层的两项增益也都逐位一致。

**这些看似随层变化的增益，合起来却给出了相同的打分尺度。**<sup class="ng-ref" id="back-6"><a href="#note-6" role="doc-noteref" aria-label="注释 6">6</a></sup> 由于每个向量的通道增益相同，可以把它提到点积之外。记无增益 RMSNorm 和 RoPE 旋转后的向量为 q̂、k̂，夹角为 θ。加掩码之前的分数为

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/attention.svg" alt="d 为注意力头维度，γq γk ≈ 32/d。无增益 RMSNorm 和旋转后的 q 与 k 做点积，再乘 32/d。在 ε 可忽略时，分数约等于 32 cos θ。" width="345" height="109"></div>

当 ε 可忽略时，两个向量的长度都接近 √d，点积约为 d cos θ。乘上 32/d，头宽刚好约掉，剩下 32 cos θ。**Q、K 可以直接用无增益 RMSNorm，点积外只需保留 32/d。**

<h3 id="experts">2　26B 的路由输入也有一个 32</h3>

图 2 中，26B-A4B 每层有七个位置。依次是 QKV、O、专家 gate/up、路由输入、专家 down、共享 down、共享 gate/up。中间两个向量标记各对应一整组数。

第 ℓ 层用第 7ℓ+3 号子 key 生成 2,816 个均匀数，逐个代入半宽 δ = 0.05 的分位数公式，得到路由输入每一列的倍率。第 7ℓ+4 号子 key 生成 128 个数，取 δ = 0.02，给每个专家的 down 投影分一个倍率。后者的截断区间收窄到了 &#91;0.98, 1.02&#93;。无论向量多长，都只占一个序号。

路由的 `router.scale` 近似为 32/s。专家的 `per_expert_scale` 近似为 1/s。用偶数层路由列校准倒数近似后，从奇数层剔除校准时出现过的 s，剩余 **39,766 个**位置均逐位匹配。全部 84,480 个路由增益与 3,840 个专家增益也都通过了重放。总数里包含校准时用过的读数。

**同一个常数 32 还限制了路由投影前的输入长度。** 设 x 为隐状态，d = 2,816，g 是发布版的 `router.scale`。因为 g ≈ 32/s，把投影矩阵 R 的各列分别乘以对应的 g/32，就抵消了各列的倍率。把剩下的 32 和实现中的 1/√d 放到输入端，得到 softmax 前的分数。<sup class="ng-ref" id="back-7"><a href="#note-7" role="doc-noteref" aria-label="注释 7">7</a></sup>

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/router.svg" alt="R* = R发布版 diag(g/32)，z = 32x / √(‖x‖₂² + dε)。路由分数为 R* z，且 ‖z‖₂ ≤ 32。" width="412" height="120"></div>

这一上界对任意 x 都成立。折叠列倍率后，路由矩阵 R<sub>∗</sub> 的 **3,840 行**分别对应各层的专家，行长均略小于 1。此时路由分数也近似由夹角决定。只要 x 的均方远大于 ε，将 x 放大十倍，得分几乎不变。

<h3 id="vision">3　视觉塔也读这条序列</h3>

31B 有 60 层文本模块，第一层视觉注意力的 Q 增益恰好从第 **60** 号均匀数开始。26B-A4B 有 30 层，视觉 Q 从第 **30** 号开始。两款模型的视觉塔都连续取 27 个数，仍用线性映射 0.95 + 0.10u。

E2B 和 E4B 的视觉 Q、K 则完全相同。两款模型都从第 **15** 号开始，连续取 16 个数，Q 的映射为 (0.9 + 0.3u) / √8。视觉序列紧接文本层数这一规律只适用于前两款模型。

视觉 K 仍然和 Q 成反比，乘积接近 32/d，d 是每个头的维度，前两款为 72，E 系列为 64。两款 E 的相同序列只算一次，共 27 + 27 + 16 = 70 个位置。在四款原生 FP32 Base 上固定舍入规则后，Q 逐位命中 **70/70**，K 命中 **67/70**。剩下三个 K 都来自 E 系列，各差一个 FP32 间隔。

<h3 id="streams">同一串子 key 生成了什么？</h3>

从序号 t 出发，能看清哪些数是重复使用的。**主干投影和 PLE 写回连续取数，Q、K 增益可以复用已经取过的位置。** 26B 还会用一个子 key 生成一整行均匀数。记第 t 个子 key 生成的第 j 个数为 u<sub>t,j</sub>，从 0 开始计数。第一个数 u<sub>t,0</sub> 就是前文的 uₜ。下表省略浮点舍入。

| 生成的序列 | 取数位置 | 作用对象 |
| --- | --- | --- |
| T₀.₀₅(uₜ) | 按图 2 的顺序从 0 读起，在 26B 跳过每层的两个向量位置 | 文本投影倍率。E2B、E4B 的 PLE 写回在 5ℓ+4 |
| 0.95 + 0.10uₜ | 文本侧从 0 起按层重排或复用。26B 的视觉侧续取 30–56，31B 续取 60–86 | 五款模型的文本 Q 增益，以及 26B、31B 的视觉 Q 增益 |
| (0.9 + 0.3uₜ) / √8 | 两款都取 15–30 | E2B、E4B 的视觉 Q 增益 |
| 32 / T₀.₀₅(u<sub>t,j</sub>) | t = 7ℓ+3，每个位置展开 2,816 个数 | 26B 的路由输入增益，每列一个 |
| 1 / T₀.₀₂(u<sub>t,j</sub>) | t = 7ℓ+4，每个位置展开 128 个数 | 26B 的 down 增益，每个专家一个 |

K 的增益由同一位置的 Q 增益换算，γ<sub>k</sub> ≈ 32/(dγ<sub>q</sub>)，无需再取一个随机数。

五款模型的错位、FP32 矩阵的乘数、Q 和 K 逐层变化的增益，都指向同一条随机序列。**Gemma 4 的权重很可能在训练结束后、模型发布前，经过了一轮人为设计的系统性缩放。**

<h2 id="undo">把随机序列拿掉，得到 nGemma</h2>

现在可以直接检验最初的猜想了。如果训练时半径固定为 1，除掉这串倍率，剩下的半径应该都接近 1。

逐张除以实测半径，任何非零矩阵都能得到单位半径。**nGemma 的除数只由全局序号 t 决定。** 给定 t，先生成 sₜ，再计算 W / sₜ。开头那两张矩阵都用第 6 号倍率。

**去掉随机倍率，为什么前向输出几乎不变？** 看开头那两组投影，恰好各有一种抵消方式。

- E4B 的 `o_proj` 后面紧跟 RMSNorm。输出放大 s 倍，均方根也放大 s 倍。对正数 s，忽略 ε 就有 RMSNorm(sx) = RMSNorm(x)。`down_proj` 和 PLE 写回也一样。
- 31B 的 `gate_proj` 和 `up_proj` 共用同一个前置 RMSNorm 的输出。将两张矩阵同时除以 s，把这次归一化的增益乘以 s，就有 (W/s)(sx) = Wx。两路输入在进入非线性运算之前已经恢复，Q、K、V 也用同样的补偿。

两处抵消加上 Q、K 的增益乘积，解释了为什么 **nGemma 和 Gemma 4 发布版的文本前向近似等价**。nGemma 保留原始 ε 和采样温度，把 Q、K 的增益乘积统一为 32/d。词表、共享的输出头和视觉塔保持原样。

26B-A4B 另有两组向量倍率。路由矩阵的第 j 列乘上 `router.scale[j] / 32`，专家 e 的 down 矩阵乘上 `per_expert_scale[e]`。两组增益由此分别并入对应矩阵，显式增益分别恢复为 32 和 1。

记 rₜ 为发布版第 t 号位置的半径，𝒯 为一款模型的全部标量位置。图 5 保留各点相对 1 的有符号偏差，计算平均距离 D 时对每个偏差取绝对值，避免正负抵消。

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/deviation.svg" alt="发布版的偏差为 rₜ − 1，nGemma 的偏差为 rₜ / sₜ − 1。D 是所有标量位置的偏差绝对值的平均。" width="376" height="122"></div>

<figure class="ng-fig" id="fig-spread">
  <img src="/assets/img/blog/ngemma/spread-zh.svg" alt="Gemma 4 发布版到 nGemma，每个位置相对 1 的偏差在同一刻度上收拢。E2B 和 E4B 残差接近零，12B、26B-A4B 与 31B 的平均距离也缩小了上百倍。" width="840" height="674" loading="lazy">
  <figcaption>图 5　每条线连接同一组投影，左右共用 ±5% 的刻度。绿色区域按全局序号排列，把 nGemma 的偏差放大 125 倍。圈出的是离 1 稍远了的四组。最右列给出平均绝对偏差 D。用 BF16 发布权重的半径做除法，商保留高精度。</figcaption>
</figure>

**E2B 从 24,794 ppm 降到 3.87 ppm，E4B 从 25,022 ppm 降到 2.89 ppm。** 即使将偏差放大 125 倍，两款 E 系列模型的点仍几乎贴在零线上。两款模型合计 **77 张 PLE 写回矩阵**也包含在内，半径与 1 相差都不到 0.01%。12B、26B-A4B 和 31B 的平均距离也分别缩小了 137、294 和 133 倍。五款模型的 967 个位置里，有 **963 个**更接近 1。

四个例外是 12B 和 31B 的第 66、92 号。两处倍率都略大于 1，原本抵消了一点负偏差。除掉后它们离 1 略远，但仍在 0.05% 以内。**最终 967/967 都在范围内，其中 963/967 比原来更接近 1。**

**同组的中位数会不会掩盖例外？** 把 967 组拆开，逐张计算。发布版里，9,239 张矩阵只有 15 张落在这个范围内。消去倍率后，**9,239 张全部进入范围**，离 1 最远的是 12B 第 15 层的 Q，偏差也只有 0.0329%。

模型之间原有的细微差别仍然保留着。直接把每张矩阵归一化到 1，就会把这部分信息一并抹去。

[nGemma 复现仓库](https://github.com/ZHITENGLI/nGemma/blob/main/README.zh-CN.md)附有这 9,239 张矩阵的实测半径。在仓库根目录运行 `python -m ngemma reproduce`，只用 NumPy 就能重算上面的结果，无需下载权重。

**nGemma** 的 n 取自 normalize。整个变换保留原有的模型结构和参数量。

<h2 id="skip">Gemma 4 的其他尺度控制</h2>

注意力里的 32 控制打分尺度，路由器里的 32 限制输入长度。到了层末，Gemma 4 还有一个随层变化的标量 S。它控制的又是什么？

<h3 id="skip-scale">Skip scale 约束直连与分支写回的相对尺度</h3>

把一层的输入记作 x，各个模块写回的结果记作 bⱼ。层末输出是 **S(x + Σⱼ bⱼ)**。沿着直连路径，x 的系数是 S。经过注意力、FFN 或 PLE 的信号，在写回前还各自经过一次带增益的 RMSNorm。Google 把 S 叫作 `skip_scale`，Transformers 叫它 `layer_scalar`。<sup class="ng-ref" id="back-8"><a href="#note-8" role="doc-noteref" aria-label="注释 8">8</a></sup>

怎样把各条分支的尺度与直连系数放在同一张图上？对每个写回分支 b，取最后一个 RMSNorm 增益向量的绝对值峰值 M<sub>b</sub>。如果增益原本的峰值是 2，乘上分支系数后，**M<sub>b</sub>/2** 就能估计这个系数。26B-A4B 的共享 FFN 和专家 FFN 先合流，只取合流后的增益。

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/residual.svg" alt="Mᵦ 为分支 b 最后一次 RMSNorm 的增益绝对值峰值，aᵦ = Mᵦ/2。横轴 X 为直连系数 S，纵轴 Y 为所有分支 S aᵦ 的平方和开根。" width="341" height="135"></div>

<figure class="ng-fig" id="fig-ellipse">
  <img src="/assets/img/blog/ngemma/skip-zh.svg" alt="横轴是直连路径的系数 S，纵轴是各分支写回系数 S Mᵦ/2 合成的长度。334 个观测点落在单位圆弧上。26B-A4B 第 8 层的坐标约为 (0.748, 0.664)。" width="840" height="550" loading="lazy">
  <figcaption id="fig-skip">图 6　横轴是直连系数 S。纵轴把各分支的增益峰值除以 2，再乘以 S，取所得系数向量的长度。每个点代表一层，坐标直接从权重计算。</figcaption>
</figure>

**直连占得越多，留给各模块写回的尺度就越小。** 四款原生 FP32 模型的 Base 和 IT 共 334 个点，都紧贴同一段单位圆弧。换句话说，skip scale 使直连与写回系数组成的向量长度接近 1。

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/circle.svg" alt="直连系数的平方加上各分支写回系数的平方和约为 1，即 S² + Σᵦ (S Mᵦ/2)² ≈ 1。" width="314" height="68"></div>

以 26B-A4B Base 第 8 层为例，直连系数为 **0.748**，注意力和 FFN 的写回系数分别约为 **0.291、0.597**，合成长度为 **0.664**。按未截短的数值计算，三个系数的平方和约为 **0.9999998**。<sup class="ng-ref" id="back-9"><a href="#note-9" role="doc-noteref" aria-label="注释 9">9</a></sup>

<strong id="mixing">为什么是 2？</strong> 一种可能是增益原本写作 1 + tanh(z)。只要几个通道接近饱和，峰值就接近 2。若分支系数乘进了增益，峰值的一半就近似这个系数。直连与各分支按单位长度的系数向量混合，则解释了平方和。

<h3 id="ple-gate">PLE 输入门里还有一次类似的缩放</h3>

在 E2B 和 E4B 中，PLE 输入门读到的残差已经经过注意力和 FFN，还没加上 PLE 自己。若沿用同一条归一化规则，门前的累计缩放 G 就只计前两项。记三个分支的峰值为 A、F、P。

<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/prefixes.svg" alt="在 PLE 输入门前，G⁻² ≈ 1 + (A/2)² + (F/2)²。再加入 PLE 写回项，层末有 S⁻² ≈ G⁻² + (P/2)²。" width="246" height="132"></div>

**门前的缩放可以直接吸收到输入门矩阵里**，因为 W<sub>g</sub>(Gx) = (G W<sub>g</sub>)x。原本半径为 1 的门矩阵，吸收 G 后半径就应等于 G。E2B Base 第 13 层，G 约为 **0.119839**，门矩阵的实测半径也是 **0.119839**。计入 PLE 写回后，层末的 S 则是 **0.073618**。两款 E 的 Base 和 IT 共 **154** 组门矩阵，FP32 舍入检验全部支持门前的 G，没有一组支持用层末的 S 代替。

<h2 id="family">Gemma 3 和 3n 的倍率也能重放吗？</h2>

**Gemma 3 和 3n 也有一条跨模型复用的随机序列。** 这次生成方式更简单。序号 t 本身就是种子，每次只取 Python 生成器的第一个数 `u = random.Random(t).random()`。

看第 83 号，u ≈ 0.496156。记 B 为舍入到 BF16，沿着图 7 的第一列往下读。

- 图中的两张 **Gemma 3** 矩阵共用倍率 B(0.5 + 0.5u) = **0.75**。1B 的 L11 `o_proj` 和 4B 的 L0 `q_proj` 都用了它，实测半径分别为 0.749992 和 0.749990。
- **Gemma 3n** 用同一个 u 算出 B(0.8 + 0.2u) = **0.8984375**。E4B 的 L21 `down_proj` 实测半径为 0.898375。

<figure class="ng-fig ng-family" id="fig-family" data-replay="{% include ngemma-family.liquid %}">
  <img src="/assets/img/blog/ngemma/family-zh.svg" alt="同一坐标系中，Gemma 3 和 3n 的倍率同步起伏。下方逐列标出 1B、4B 和 3n E4B 用到第 83 至 105 号随机数的层号。" width="840" height="448" loading="lazy">
  <figcaption>图 7　23 个随机数，69 张矩阵。每列对应一个随机数。Gemma 3 按层号的字符串排序，3n 每隔五层取一张。暂停或拖动滑块，可以核对同一列的三个层号和实测半径。<sup class="ng-ref" id="back-10"><a href="#note-10" role="doc-noteref" aria-label="注释 10">10</a></sup></figcaption>
</figure>

随机数还能预测 BF16 舍入后哪些尾数编码会消失。五款 Gemma 3 的 **716/716** 张投影和 3n E4B 的 **140/140** 张投影全部吻合。对有完整范数记录的 572 张矩阵，消去倍率后，半径与 1 的绝对偏差中位数只有 **0.0051%**。

复现倍率序列后，我们才注意到 [qflen 关于 Gemma 3 的独立工作](https://github.com/qflen/gemma3-weight-forensics/blob/fb8232dc29b7109ad9df4dea49a43d1c6176dffd/README.md#L7-L9)。该工作从 BF16 尾数缺口反推出倍率，**我们则进一步还原了生成这些倍率的随机数序列。**

<h2 id="map">从 nGemma 看 Gemma 4 的定范数约束</h2>

**消去共同的随机倍率后，Gemma 4 的定范数特征有两种主要形式。主干投影按整张矩阵归一化，词表按行归一化。** 在 nGemma 中，投影矩阵的半径接近 1，单行长度却可以相差很大。词表中每个普通词元的向量则各自接近单位长度。

E2B 第 0 层的 Q 去掉共同倍率后，抽样的 192 行里，行长的第 1 和第 99 百分位分别是 0.43 和 1.43。五款模型抽查的 21,120 行里，即使考虑 BF16 舍入，也只有 536 行可能恰好是单位长度。而在 E2B 的原生 FP32 词表中，255,893 个普通词元的行长标准差仅为 0.052 ppm。

下表只列五款 Base 文本主干里有定范数证据的矩阵。先消去已识别的倍率，PLE 输入门另除以 G。**行**和**分块**分别计算每一行、每个词元在每层的 256 维向量的 L2 范数。**矩阵**计算整张的 r(W)，**专家**对每个专家的每张矩阵分别计算 r(W)。横杆表示没有这个模块。<sup class="ng-ref" id="back-11"><a href="#note-11" role="doc-noteref" aria-label="注释 11">11</a></sup>

<div class="ng-matrix" id="matrix-grid">
<table aria-label="五款 Gemma 4 Base 文本主干中呈现定范数特征的矩阵">
<thead><tr><th scope="col">矩阵</th><th scope="col">E2B</th><th scope="col">E4B</th><th scope="col">12B</th><th scope="col">26B-<wbr>A4B</th><th scope="col">31B</th></tr></thead>
<tbody>
<tr><th scope="row">词表 / LM head</th><td class="ng-uR"><span aria-hidden="true">行</span><span class="ng-sr">逐行 L2</span></td><td class="ng-uR"><span aria-hidden="true">行</span><span class="ng-sr">逐行 L2</span></td><td class="ng-uR"><span aria-hidden="true">行</span><span class="ng-sr">逐行 L2</span></td><td class="ng-uR"><span aria-hidden="true">行</span><span class="ng-sr">逐行 L2</span></td><td class="ng-uR"><span aria-hidden="true">行</span><span class="ng-sr">逐行 L2</span></td></tr>
<tr><th scope="row">Q、K、V、O</th><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td></tr>
<tr><th scope="row">稠密 FFN</th><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td></tr>
<tr class="ng-section-line"><th scope="row">共享 FFN</th><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td></tr>
<tr><th scope="row">路由矩阵</th><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-uR"><span aria-hidden="true">行</span><span class="ng-sr">逐行 L2</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td></tr>
<tr><th scope="row">专家 FFN</th><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-uE"><span aria-hidden="true">专家</span><span class="ng-sr">每个专家的每张矩阵</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td></tr>
<tr class="ng-section-line"><th scope="row">PLE 词表</th><td class="ng-uB"><span aria-hidden="true">分块</span><span class="ng-sr">逐词元逐层分块 L2</span></td><td class="ng-uB"><span aria-hidden="true">分块</span><span class="ng-sr">逐词元逐层分块 L2</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td></tr>
<tr><th scope="row">PLE 输入投影</th><td class="ng-uR"><span aria-hidden="true">行</span><span class="ng-sr">逐行 L2</span></td><td class="ng-uR"><span aria-hidden="true">行</span><span class="ng-sr">逐行 L2</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td></tr>
<tr><th scope="row">PLE 输入门</th><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td></tr>
<tr><th scope="row">PLE 写回投影</th><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-uM"><span aria-hidden="true">矩阵</span><span class="ng-sr">整张矩阵的半径</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td><td class="ng-ux"><span aria-hidden="true">—</span><span class="ng-sr">模型无此模块</span></td></tr>
</tbody>
</table>
</div>

词表和 LM head 共用权重，PLE 输入投影由各层共享。这里按前向实际使用的矩阵列出约束。E 系列复用 K、V 时只计来源层。12B、26B-A4B 和 31B 的全局注意力共用 K、V 投影。FFN 的 gate、up、down 分别计算。

再看开头的两张矩阵。给 E4B 的注意力输出和 31B 的前馈门控除以同一个数，两张矩阵的半径就都回到 1 附近。**同一套生成规则适用于五款模型的 967 组投影。** 这种固定范数的球面结构，就是这里所说的 Hyperball 几何。固定尺度的 WeightNorm 也会得到相同的几何结构。

<h3 id="gap">还差的那一点</h3>

图 4 中，31B 的 30 个实测半径全都略低于预测值。看完整的 240 组，消去倍率后的平均半径比 1 小 **185.52 ppm**。再看从未改动的词表，普通词元的平均行长比 1 小 **186.05 ppm**。两者只差约半个 ppm。E4B 的相应偏差为 −0.91 和 −1.22 ppm。

这是 BF16 舍入造成的吗？看原生 FP32 权重。将共享倍率的矩阵拆开，分别测量 26B-A4B 的 205 张和 31B 的 410 张稠密投影。去掉倍率后，**615 张矩阵的半径全部小于 1**。将 26B-A4B 的 3,840 个专家拆成 gate、up、down，**11,520 张矩阵的半径也全部小于 1。**

这些矩阵变短的幅度各不相同，方向却完全一致，而且在转成 BF16 之前就已经如此。

**下一篇，我们会从 FP32 权重的最低几位入手，追溯这些矩阵是在哪一步变短的。** 如果能再往前追，找回初始化时的方向，便有机会算出每张矩阵经过数万亿个 token 的训练，究竟转过了多少度。

<div class="ng-endmatter">
<section class="ng-references" role="doc-endnotes">
<h2 id="notes">参考与注释</h2>
<ol>
<li id="note-1"><a class="ng-reverse" href="#back-1" role="doc-backlink" aria-label="返回正文注释 1">1<span aria-hidden="true">↩</span></a><div><a href="https://openai.com/index/weight-normalization/">Weight Normalization</a>（Salimans 与 Kingma，2016）让尺度 g 可学习。<a href="https://arxiv.org/html/2606.16899">Hyperball</a>（Wen 等，2026，算法 1）把权重投回初始半径 R = ‖W₀‖<sub>F</sub>。N(x) = x / ‖x‖，矩阵用 Frobenius 范数。<div class="ng-equation"><img class="ng-formula" src="/assets/img/blog/ngemma/math/weights.svg" alt="WeightNorm 将权重写成 w = g N(v)。Hyperball 用 Wₜ₊₁ = R N(Wₜ − ηₜ R N(Uₜ)) 更新矩阵。" width="425" height="74"></div>优化器给出 Uₜ，投影前走 ηₜ R。Hyperball 配合 Muon 就是 MuonH。<a href="https://huggingface.co/thu-pacman/Puro-2B-Base/tree/main">Puro-2B</a> 和 <a href="https://marin.community/blog/2026/11/17/marin-mochi-pretraining-checkpoints/">Marin Mochi 535B-A23B</a> 都用它训练注意力和前馈矩阵，词嵌入分别用 AdamW 和 Adam。</div></li>
<li id="note-2"><a class="ng-reverse" href="#back-2" role="doc-backlink" aria-label="返回正文注释 2">2<span aria-hidden="true">↩</span></a><div>每组取共用倍率的各张矩阵的半径中位数。E2B、E4B、12B、26B-A4B、31B 分别计 280、336、328、7,885、410 张，共 9,239 张。26B-A4B 的专家 gate 和 up 分专家计，专家 down 另用向量倍率。排除两款 E 中因复用 K/V 而未参与前向的 76 张矩阵，仍有 9,163/9,163 落在 1 ± 0.05% 以内。26B-A4B 和 31B 的稠密投影每层各有 Q、K、O、gate、up、down 六张，另有 25 和 50 张独立的 V，共 30 × 6 + 25 = 205 张和 60 × 6 + 50 = 410 张。</div></li>
<li id="note-3"><a class="ng-reverse" href="#back-3" role="doc-backlink" aria-label="返回正文注释 3">3<span aria-hidden="true">↩</span></a><div><a href="https://imoz.jp/scraps/202610_plamo3_architecture.en.html#:~:text=Projection%20weights%20and%20normalization%20gains">imos laboratory，§10.6</a> 已报告 Gemma 4 31B 投影权重的标准差乘 √fan_in 约为 0.95–1.05。这里改用均方根，保留权重的均值项。同文 §10.4 和 §10.5 还记录了 Q、K 增益在通道上恒定、两者的乘积决定注意力温度，以及各层的残差系数。</div></li>
<li id="note-4"><a class="ng-reverse" href="#back-4" role="doc-backlink" aria-label="返回正文注释 4">4<span aria-hidden="true">↩</span></a><div>Gemma 4 Base 的公开检查点和本次测量的版本号为 <a href="https://huggingface.co/google/gemma-4-E2B">E2B</a> <code>433813a</code>、<a href="https://huggingface.co/google/gemma-4-E4B">E4B</a> <code>11b8250</code>、<a href="https://huggingface.co/google/gemma-4-12B">12B</a> <code>1a2c772</code>、<a href="https://huggingface.co/google/gemma-4-26B-A4B">26B-A4B</a> <code>24548b6</code>、<a href="https://huggingface.co/google/gemma-4-31B">31B</a> <code>5bbc2fb</code>。另见 <a href="https://github.com/google-deepmind/gemma/blob/main/gemma/gm/ckpts/_paths.py#L61-L70">原生 JAX 检查点清单</a>。本文的原生 FP32 对照覆盖其中四款，缺少 12B。</div></li>
<li id="note-5"><a class="ng-reverse" href="#back-5" role="doc-backlink" aria-label="返回正文注释 5">5<span aria-hidden="true">↩</span></a><div>Gemma Team 的 <a href="https://arxiv.org/html/2607.02770v2">Gemma 4 技术报告</a> 提到 JAX。重放用到 <a href="https://docs.jax.dev/en/latest/jax.random.html">JAX 随机数接口</a>、<a href="https://docs.jax.dev/en/latest/_autosummary/jax.random.split.html">split</a> 和<a href="https://docs.jax.dev/en/latest/_autosummary/jax.random.truncated_normal.html">截断正态分布</a>。seed、子 key 的分配和区间是从权重推断的。</div></li>
<li id="note-6"><a class="ng-reverse" href="#back-6" role="doc-backlink" aria-label="返回正文注释 6">6<span aria-hidden="true">↩</span></a><div><a href="https://github.com/huggingface/transformers/blob/v5.5.3/src/transformers/models/gemma4/modeling_gemma4.py#L1018-L1119">Transformers v5.5.3 的文本注意力</a> 在 RoPE 前归一化 Q、K，点积的额外倍率为 1。用发布的 BF16 增益计算，215 层的 dγqγk 落在 31.8652–32.1241 之间。四款原生 FP32 的 167 层，距 32 最多 0.000017。</div></li>
<li id="note-7"><a class="ng-reverse" href="#back-7" role="doc-backlink" aria-label="返回正文注释 7">7<span aria-hidden="true">↩</span></a><div><a href="https://github.com/huggingface/transformers/blob/v5.5.3/src/transformers/models/gemma4/modeling_gemma4.py#L1160-L1189">26B-A4B 的路由器</a> 先做无增益 RMSNorm，再乘通道增益和 1/√d。投影之后才有 softmax 和 top-k。每个专家单独的增益在选出专家、重新归一化后才乘进去。</div></li>
<li id="note-8"><a class="ng-reverse" href="#back-8" role="doc-backlink" aria-label="返回正文注释 8">8<span aria-hidden="true">↩</span></a><div>对照 <a href="https://github.com/google-deepmind/gemma/blob/main/gemma/gm/nn/gemma4/_modules.py#L607-L623">Google 的残差块</a> 和 <a href="https://github.com/huggingface/transformers/blob/v5.5.3/src/transformers/models/gemma4/modeling_gemma4.py#L1199-L1268">Transformers 的残差块</a>。<a href="https://arxiv.org/html/2607.02770v2#S2.SS5">技术报告 §2.5</a> 说明逐层缩放用于控制 FP16 激活范围。下面的峰值公式来自权重测量。</div></li>
<li id="note-9"><a class="ng-reverse" href="#back-9" role="doc-backlink" aria-label="返回正文注释 9">9<span aria-hidden="true">↩</span></a><div>每层直接计算 ρ = √(X² + Y²)。以百万分之一为单位，167 个 Base 观测中，|ρ − 1| 的中位数为 0.0465 ppm，最大值为 0.245 ppm。167 个 IT 观测的最大值为 0.205 ppm。也可以先保留未经折半的峰值，记 Y₀ = S√(Σᵦ Mᵦ²)。让每层单独满足 S² + (Y₀/c)² = 1，得到 c = Y₀/√(1 − S²)。334 个 c 的中位数为 1.99999996，最小值为 1.99999206，最大值为 2.00000327。PLE 门矩阵另取 G 附近的 13 个相邻 FP32 候选。每组取两段权重，分别检查单次 FP32 乘法能否产生其中的所有值。两段都只留下同一个候选，共 154/154 组。换成 S 则为 0/154。</div></li>
<li id="note-10"><a class="ng-reverse" href="#back-10" role="doc-backlink" aria-label="返回正文注释 10">10<span aria-hidden="true">↩</span></a><div>在 <a href="https://github.com/google-deepmind/gemma/blob/main/gemma/gm/ckpts/_paths.py#L42-L56">Gemma 3 Base</a> 中，1B O、4B Q 从 80、83 开始，3n E4B down 从 72 开始。按各自的顺序，第 83 号就是 80 + 3、83 + 0 和 72 + 11。按<a href="https://github.com/google-deepmind/gemma/blob/main/gemma/gm/nn/_gemma.py#L157-L216">投影维度</a>，这里的 O、Q 分别除以 √1024 和 √2048。只看前两行的半径会留下 12 种配对，加入其他投影的尾数约束后，六款模型的 223 层只有一种共同排序。856 张检验覆盖发生缩放的 Q、O、down 和 gate，每张取前 32,768 个权重。gate 与 up 共用除数 B(0.95 + 0.10u)。</div></li>
<li id="note-11"><a class="ng-reverse" href="#back-11" role="doc-backlink" aria-label="返回正文注释 11">11<span aria-hidden="true">↩</span></a><div>12B 词表的行长中位数为 0.999772。图像和音频结束符是两个明显例外。两款 E 的 PLE 词表各抽查 6,110 个尾部词元。共享输入投影的 19,712 行都与单位长度的 BF16 舍入相容。同层不同 Q 头的范数并不相等，变异系数的跨层中位数在 31B 和 E2B 分别为 3.94% 和 7.86%。</div></li>
</ol>
</section>
<section class="ng-citation">
<div class="ng-copyline"><h2 id="cite">引用本文</h2></div>
{% if site.show_drafts %}<div class="ng-cite-hint">草稿中的网址是预留地址，发布后生效。</div>{% endif %}
<pre class="ng-bib"><code>@misc{li2026ngemma,
  author       = {Li, Zhiteng},
  title        = { {nGemma}: Recovering the {Hyperball} Geometry of {Gemma 4} },
  year         = {2026},
  howpublished = {Blog post},
  url          = {https://zhitengli.github.io/blog/2026/gemma-4-hyperball/}
}</code></pre>
</section>
</div>
