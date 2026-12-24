# Optimization

<span class="badge">70 minutes</span>
<span class="badge">Needs: Deep learning with Keras</span>

On the last page you called `compile(optimizer="adam")` and `fit`, and the
network trained. This page is about what that word hides, and about the handful
of numbers that decide whether a network learns well, learns slowly, or does not
learn at all.

Everything here is measured on Fashion-MNIST with the same 784-128-10 network,
so the comparisons are real rather than illustrative. Where a technique did not
help, the page says so.

## The learning rate comes first

Of every number you will set, the learning rate matters most. It is worth
settling before momentum, before the choice of optimizer, before anything else
on this page.

Here is the same network and the same data, trained with plain gradient descent
for eight epochs, changing nothing but the learning rate.

<svg viewBox="0 0 680 266" role="img" aria-labelledby="d1-title d1-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d1-title">Training loss at four learning rates</title>
<desc id="d1-desc">Four measured curves over eight epochs. At 0.1 the loss falls fast and lowest. At 0.01 it falls more slowly. At 0.001 it is still high after eight epochs. At 1.0 the loss sits flat near 2.3 and never falls, because training has diverged.</desc>
<line x1="70" y1="200" x2="640" y2="200" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="70" y1="40" x2="70" y2="208" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="70" y1="138" x2="640" y2="138" stroke="var(--h-surface-line)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="70" y1="76" x2="640" y2="76" stroke="var(--h-surface-line)" stroke-width="1" stroke-dasharray="3 4"/>
<text x="62" y="204" text-anchor="end" font-size="11" fill="var(--h-space)">0</text>
<text x="62" y="142" text-anchor="end" font-size="11" fill="var(--h-space)">1.0</text>
<text x="62" y="80" text-anchor="end" font-size="11" fill="var(--h-space)">2.0</text>
<text x="34" y="124" font-size="11" font-weight="700" fill="var(--h-space)">loss</text>
<polyline points="70.0,68.3 148.6,62.4 227.1,58.8 305.7,57.2 384.3,57.3 462.9,57.1 541.4,60.1 620.0,57.1" fill="none" stroke="var(--h-cherry)" stroke-width="2.6"/>
<polyline points="70.0,82.3 148.6,110.4 227.1,124.7 305.7,132.9 384.3,138.3 462.9,142.0 541.4,144.9 620.0,147.2" fill="none" stroke="var(--h-steel)" stroke-width="2.2"/>
<polyline points="70.0,132.0 148.6,155.9 227.1,161.5 305.7,164.5 384.3,166.4 462.9,167.8 541.4,168.8 620.0,169.6" fill="none" stroke="var(--h-space)" stroke-width="2.2"/>
<polyline points="70.0,158.7 148.6,170.6 227.1,173.6 305.7,175.3 384.3,176.6 462.9,177.5 541.4,178.4 620.0,179.0" fill="none" stroke="var(--md-default-fg-color)" stroke-width="2.8"/>
<text x="628" y="57" font-size="11" font-weight="700" fill="var(--h-cherry)">lr 1.0</text>
<text x="628" y="147" font-size="11" fill="var(--h-space)">lr 0.001</text>
<text x="628" y="170" font-size="11" fill="var(--h-space)">lr 0.01</text>
<text x="628" y="182" font-size="11" font-weight="700" fill="var(--md-default-fg-color)">lr 0.1</text>
<text x="70" y="222" text-anchor="middle" font-size="11" fill="var(--h-space)">1</text>
<text x="355" y="222" text-anchor="middle" font-size="11" fill="var(--h-space)">4</text>
<text x="620" y="222" text-anchor="middle" font-size="11" fill="var(--h-space)">8</text>
<text x="355" y="244" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-space)">epoch</text>
<text x="355" y="262" text-anchor="middle" font-size="11" fill="var(--h-space)">at lr 1.0 the loss never leaves 2.3, which is log(10): the network is guessing</text>
</svg>

| Learning rate | Final training loss | Test accuracy |
| --- | --- | --- |
| 0.001 | 0.8522 | 0.7199 |
| 0.01 | 0.4899 | 0.8242 |
| 0.1 | 0.3381 | **0.8633** |
| 1.0 | 2.3047 | 0.1002 |
| 10.0 | 2.3402 | 0.1000 |

Three behaviours, and you should learn to recognise all three on sight.

**Too small**, at 0.001. The loss falls, just not far enough in the time you
gave it. Nothing looks broken. This is the dangerous one, because the fix is
obvious only once you suspect it.

**About right**, at 0.1. Fast early progress that flattens into steady
improvement.

**Too large**, at 1.0 and above. The loss sits at 2.30 and never moves. That
number is not arbitrary: $\log 10 = 2.303$, which page three told you is where
a ten-class network starts when it is guessing uniformly. The steps overshoot
so badly that the weights are thrown about at random, and accuracy of 0.1002 is
exactly chance on ten classes.

!!! tip "How to find a learning rate"

    Try 0.1, 0.01 and 0.001 for two or three epochs each and look at the loss.
    That is thirty seconds of work and it will do better than any default.
    Tenfold steps are the right granularity: the difference between 0.1 and
    0.09 is noise, the difference between 0.1 and 0.01 is visible above.

## How big a batch

Your NumPy training loop used the whole training set for every update. Keras
cuts the data into batches instead, and the size changes three things at once.

| Batch size | Steps per epoch | Seconds per epoch | Test accuracy |
| --- | --- | --- | --- |
| 32 | 1688 | 4.9 | 0.8692 |
| 128 | 422 | 1.9 | 0.8656 |
| 1024 | 53 | 0.6 | 0.8444 |

Larger batches are faster per epoch, because the work happens in fewer, bigger
matrix multiplications, which is the vectorization argument from page two
again. But each epoch contains fewer updates, so the model improves less per
epoch, and the result after a fixed number of epochs is worse.

Small batches also carry useful noise. Each batch gives a slightly wrong
estimate of the gradient, and that wobble helps the model escape poor regions
rather than settling into the first one it meets.

The names you will see: **batch gradient descent** uses everything at once,
**stochastic gradient descent** uses one example at a time, and **mini-batch**
is anything in between. In practice everyone uses mini-batch and still calls
it SGD. Start at 32 or 64, and raise it only if training is too slow.

## Where plain gradient descent struggles

Picture a loss surface shaped like a long narrow valley: steep across, almost
flat along. Plain gradient descent always steps straight downhill, so it
bounces between the steep walls while crawling along the floor, which is the
direction it actually needs to travel.

<svg viewBox="0 0 680 236" role="img" aria-labelledby="d2-title d2-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d2-title">Gradient descent and momentum on a narrow valley</title>
<desc id="d2-desc">Two paths across the same stretched bowl from the same start. Plain gradient descent zigzags sharply between the steep sides and makes slow progress along the valley floor. Momentum swings more widely at first but travels much further along the valley in the same number of steps.</desc>
<ellipse cx="350" cy="120" rx="290" ry="68" fill="none" stroke="var(--h-surface-line)" stroke-width="1.2"/>
<ellipse cx="350" cy="120" rx="215" ry="50" fill="none" stroke="var(--h-surface-line)" stroke-width="1.2"/>
<ellipse cx="350" cy="120" rx="140" ry="33" fill="none" stroke="var(--h-surface-line)" stroke-width="1.2"/>
<ellipse cx="350" cy="120" rx="68" ry="16" fill="none" stroke="var(--h-surface-line)" stroke-width="1.2"/>
<circle cx="350" cy="120" r="4" fill="var(--h-steel)"/>
<text x="350" y="108" text-anchor="middle" font-size="10" fill="var(--h-space)">minimum</text>
<polyline points="97.5,69.7 104.4,154.2 111.2,96.7 117.7,135.8 124.1,109.2 130.3,127.3 136.3,115.0 142.1,123.4 147.8,117.7 153.3,121.6 158.7,118.9 163.9,120.7 169.0,119.5 173.9,120.3 178.7,119.8 183.4,120.2 187.9,119.9 192.3,120.1 196.6,120.0 200.7,120.0 204.8,120.0 208.7,120.0 212.5,120.0 216.2,120.0 219.8,120.0 223.3,120.0 226.7,120.0 230.0,120.0 233.3,120.0 236.4,120.0 239.4,120.0 242.4,120.0 245.3,120.0 248.0,120.0 250.8,120.0" fill="none" stroke="var(--md-default-fg-color)" stroke-width="2"/>
<polyline points="97.5,69.7 98.9,86.3 101.4,112.4 105.1,138.3 109.7,155.7 115.2,159.5 121.3,149.9 128.1,131.4 135.4,111.0 143.1,95.6 151.2,89.8 159.5,94.5 168.0,107.2 176.6,122.8 185.3,136.0 194.0,142.5 202.7,141.0 211.3,132.7 219.7,121.0 228.0,110.2 236.1,103.7 244.0,103.2 251.7,108.3 259.1,116.8 266.2,125.5 273.1,131.5 279.7,133.1 286.0,130.2 291.9,124.3 297.6,117.5 302.9,112.2 308.0,110.1 312.8,111.4 317.2,115.4 321.4,120.5" fill="none" stroke="var(--h-cherry)" stroke-width="2.2"/>
<circle cx="97.5" cy="69.7" r="5" fill="var(--h-space)"/>
<text x="97.5" y="58" text-anchor="middle" font-size="10" fill="var(--h-space)">start</text>
<circle cx="250.8" cy="120" r="4.5" fill="var(--md-default-fg-color)"/>
<circle cx="321.4" cy="120.5" r="4.5" fill="var(--h-cherry)"/>
<text x="110" y="200" font-size="11" font-weight="700" fill="var(--md-default-fg-color)">plain gradient descent</text>
<text x="110" y="216" font-size="11" fill="var(--h-space)">zigzags, then crawls</text>
<text x="420" y="200" font-size="11" font-weight="700" fill="var(--h-cherry)">with momentum</text>
<text x="420" y="216" font-size="11" fill="var(--h-space)">swings wider, travels much further in the same 34 steps</text>
</svg>

Both paths above take 34 steps from the same starting point. The plain one
spends its early steps bouncing across the valley and ends barely a third of
the way. Momentum overshoots more at first and finishes far closer.

## Momentum

Momentum keeps a running average of recent gradients and steps along that
instead of along the current gradient alone.

$$v \leftarrow \beta v + \nabla J, \qquad w \leftarrow w - \alpha v$$

With $\beta = 0.9$, each step carries about 90 percent of the previous
direction. Repeated bouncing cancels itself out, because consecutive gradients
point opposite ways. Consistent downhill motion accumulates.

```python
keras.optimizers.SGD(learning_rate=0.1, momentum=0.9)
```

!!! warning "Momentum is not free, and the default learning rate will mislead you"

    Adding momentum to the Fashion-MNIST network, changing nothing else, made
    it **worse**: test accuracy fell from 0.8633 to 0.8518.

    That is not a mistake in the experiment. Accumulating 90 percent of the
    previous step makes the effective step roughly ten times larger, so
    `lr=0.1` with `momentum=0.9` behaves closer to `lr=1.0` without, and the
    table at the top of this page shows what `lr=1.0` does to this network.

    When you add momentum, lower the learning rate. This is the single most
    common way people make a model worse while believing they improved it.

## Adaptive methods

Momentum applies the same learning rate to every weight. Adaptive optimizers
give each weight its own, based on how large its gradients have recently been.
A weight with consistently large gradients gets smaller steps, a weight that
rarely moves gets larger ones.

**RMSProp** divides each step by the square root of a running average of that
weight's recent squared gradients.

**Adam** is RMSProp plus momentum. It keeps a running average of gradients, as
momentum does, and a running average of squared gradients, as RMSProp does, and
uses both. It is the default almost everywhere for good reason.

| Optimizer | Final loss | Test accuracy |
| --- | --- | --- |
| SGD, lr 0.1 | 0.3381 | 0.8633 |
| SGD with momentum 0.9 | 0.3074 | 0.8518 |
| RMSProp, lr 0.001 | 0.2790 | 0.8709 |
| Adam, lr 0.001 | 0.2865 | **0.8761** |

Adam wins here, and it wins at its default learning rate without any tuning,
which is exactly its appeal. Note that the SGD row needed `lr=0.1` while Adam
and RMSProp want `lr=0.001`. Adaptive optimizers rescale the steps internally,
so their learning rates are not comparable to SGD's. Carrying a learning rate
across from one optimizer to another is another reliable way to break a model.

### So, Adam or SGD?

Start with Adam at its default. It gets a working model fast, it is forgiving
about the learning rate, and on most problems it is good enough.

Switch to SGD with momentum when you are tuning a model for its last fraction
of a percent. Well tuned SGD often generalises slightly better than Adam on
large vision problems, which is why published results frequently use it. That
is a real effect and also a small one, and it costs you a tuning budget you
probably want to spend elsewhere first.

## Learning rate schedules

A rate that is good early is often too big later: large steps help you cross
the landscape quickly, and small steps help you settle. A **schedule** lowers
the rate as training proceeds.

<svg viewBox="0 0 680 248" role="img" aria-labelledby="d3-title d3-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d3-title">Three learning rate schedules</title>
<desc id="d3-desc">Learning rate against epoch for three schedules. Step decay holds a constant value then halves at fixed intervals, producing a staircase. Exponential decay falls smoothly and quickly at first. Cosine decay stays high for longer and then falls away towards zero.</desc>
<line x1="60" y1="190" x2="640" y2="190" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="60" y1="40" x2="60" y2="198" stroke="var(--h-steel)" stroke-width="1.4"/>
<text x="52" y="194" text-anchor="end" font-size="11" fill="var(--h-space)">0</text>
<text x="52" y="54" text-anchor="end" font-size="11" fill="var(--h-space)">0.1</text>
<text x="26" y="120" font-size="11" font-weight="700" fill="var(--h-space)">rate</text>
<polyline points="60.0,50.0 74.4,50.0 88.7,50.0 103.1,50.0 117.4,50.0 131.8,50.0 146.2,50.0 160.5,50.0 174.9,50.0 189.2,50.0 203.6,120.0 217.9,120.0 232.3,120.0 246.7,120.0 261.0,120.0 275.4,120.0 289.7,120.0 304.1,120.0 318.5,120.0 332.8,120.0 347.2,155.0 361.5,155.0 375.9,155.0 390.3,155.0 404.6,155.0 419.0,155.0 433.3,155.0 447.7,155.0 462.1,155.0 476.4,155.0 490.8,172.5 505.1,172.5 519.5,172.5 533.8,172.5 548.2,172.5 562.6,172.5 576.9,172.5 591.3,172.5 605.6,172.5 620.0,172.5" fill="none" stroke="var(--md-default-fg-color)" stroke-width="2.2"/>
<polyline points="60.0,50.0 74.4,57.0 88.7,63.7 103.1,70.0 117.4,76.0 131.8,81.7 146.2,87.1 160.5,92.2 174.9,97.1 189.2,101.8 203.6,106.2 217.9,110.4 232.3,114.3 246.7,118.1 261.0,121.7 275.4,125.1 289.7,128.4 304.1,131.5 318.5,134.4 332.8,137.2 347.2,139.8 361.5,142.3 375.9,144.7 390.3,147.0 404.6,149.1 419.0,151.2 433.3,153.1 447.7,155.0 462.1,156.7 476.4,158.4 490.8,160.0 505.1,161.5 519.5,162.9 533.8,164.2 548.2,165.5 562.6,166.7 576.9,167.9 591.3,169.0 605.6,170.1 620.0,171.1" fill="none" stroke="var(--h-space)" stroke-width="2.2"/>
<polyline points="60.0,50.0 74.4,50.2 88.7,50.9 103.1,51.9 117.4,53.4 131.8,55.3 146.2,57.6 160.5,60.3 174.9,63.4 189.2,66.8 203.6,70.5 217.9,74.5 232.3,78.9 246.7,83.4 261.0,88.2 275.4,93.2 289.7,98.4 304.1,103.7 318.5,109.0 332.8,114.5 347.2,120.0 361.5,125.5 375.9,131.0 390.3,136.3 404.6,141.6 419.0,146.8 433.3,151.8 447.7,156.6 462.1,161.1 476.4,165.5 490.8,169.5 505.1,173.2 519.5,176.6 533.8,179.7 548.2,182.4 562.6,184.7 576.9,186.6 591.3,188.1 605.6,189.1 620.0,189.8" fill="none" stroke="var(--h-cherry)" stroke-width="2.4"/>
<text x="628" y="175" font-size="11" font-weight="700" fill="var(--md-default-fg-color)">step</text>
<text x="628" y="158" font-size="11" fill="var(--h-space)">exp</text>
<text x="628" y="193" font-size="11" font-weight="700" fill="var(--h-cherry)">cosine</text>
<text x="350" y="218" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-space)">epoch</text>
<text x="350" y="240" text-anchor="middle" font-size="11" fill="var(--h-space)">cosine keeps the rate high longest, which is why it is the common default now</text>
</svg>

```python
schedule = keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=0.1, decay_steps=422, decay_rate=0.85)

model.compile(optimizer=keras.optimizers.SGD(schedule), ...)
```

!!! note "An honest result"

    On this network and this dataset, over twelve epochs, a constant rate
    reached 0.8710 and exponential decay reached 0.8717. That difference is
    noise.

    Schedules earn their keep on long training runs with large models, where
    the final percent matters and training lasts hours. On a small problem
    that converges in a minute, they are not worth the extra argument. Reach
    for a schedule when you have already fixed the learning rate itself and
    still want more.

## Starting weights, properly

Page three showed that identical starting weights leave every unit computing
the same thing forever. Here is the same demonstration on a real dataset,
alongside what a sensible scheme buys you.

| Initialization | Final training loss | Test accuracy |
| --- | --- | --- |
| All zeros | 2.3029 | 0.1000 |
| Normal, standard deviation 1.0 | 0.7284 | 0.7591 |
| Glorot (Xavier) | 0.3777 | 0.8526 |
| He | 0.3799 | **0.8550** |

The zeros row is the symmetry argument from page three, playing out exactly as
predicted: 0.1000 is chance on ten classes, and the loss never leaves
$\log 10$.

The second row is the more interesting failure. Those weights are random, so
symmetry is broken and the network does learn. It just learns badly, because
weights that large push the weighted sums far from zero, where activations
saturate and gradients are tiny. Random is necessary and not sufficient.

The fix is to scale the random values by the number of inputs feeding each
unit, so that the sums arriving at a layer have roughly the same spread no
matter how wide the previous layer was.

**Glorot**, also called Xavier, scales by the number of inputs and outputs
together, and suits tanh and sigmoid. **He** scales by the number of inputs
alone and compensates for ReLU discarding half its range, so it suits ReLU.
Keras defaults to Glorot, and the two land within a whisker of each other here.

```python
layers.Dense(128, activation="relu", kernel_initializer="he_normal")
```

Use He with ReLU, Glorot with tanh, and do not lose sleep over the difference.
Use neither and you get the second row.

## Batch normalization

Batch normalization sits between a layer and its activation and rescales the
values passing through, so each one has roughly zero mean and unit variance
across the batch. Two learnable parameters let the network undo that if it
wants to.

```python
layers.Dense(128),
layers.BatchNormalization(),
layers.Activation("relu"),
```

Note the ordering: the activation comes after the normalization, which means
the layer itself must be declared without one.

What does it buy? On a two hidden layer network at a learning rate that already
worked, almost nothing. Its real value shows when the learning rate does not
already work.

| Setup | Test accuracy |
| --- | --- |
| No batch norm, lr 0.1 | 0.8625 |
| Batch norm, lr 0.1 | 0.8500 |
| No batch norm, lr 1.0 | 0.2001 |
| Batch norm, lr 1.0 | **0.8204** |

At `lr=1.0` the plain network collapses to 20 percent. The same network with
batch normalization reaches 82 percent at that same destructive rate.

That is the point of it. Batch normalization does not usually make a
well-tuned network better. It widens the range of settings under which a
network trains at all, which matters enormously once networks get deep. Every
architecture in the computer vision block uses it.

## Reading a loss curve

Most of this page can be applied by looking at one plot.

<svg viewBox="0 0 680 220" role="img" aria-labelledby="d4-title d4-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d4-title">Four loss curve shapes and what each one means</title>
<desc id="d4-desc">Four small panels. A healthy curve falls steeply then flattens. A curve that stays high and jagged means the learning rate is too large. A curve that falls only slightly means the learning rate is too small. A curve that drops then goes completely flat means training has stalled.</desc>
<rect x="24" y="48" width="142" height="116" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<polyline points="38,72 62,110 86,132 110,143 134,149 154,152" fill="none" stroke="var(--h-cherry)" stroke-width="2.2"/>
<text x="95" y="38" text-anchor="middle" font-size="12" font-weight="700" fill="var(--md-default-fg-color)">healthy</text>
<text x="95" y="182" text-anchor="middle" font-size="10.5" fill="var(--h-space)">steep, then flattens.</text>
<text x="95" y="196" text-anchor="middle" font-size="10.5" fill="var(--h-space)">carry on</text>
<rect x="190" y="48" width="142" height="116" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<polyline points="202,88 222,70 242,94 262,68 282,92 302,74 320,86" fill="none" stroke="var(--h-cherry)" stroke-width="2.2"/>
<text x="261" y="38" text-anchor="middle" font-size="12" font-weight="700" fill="var(--md-default-fg-color)">high and jagged</text>
<text x="261" y="182" text-anchor="middle" font-size="10.5" fill="var(--h-space)">learning rate too large.</text>
<text x="261" y="196" text-anchor="middle" font-size="10.5" fill="var(--h-space)">divide it by ten</text>
<rect x="356" y="48" width="142" height="116" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<polyline points="368,80 392,90 416,98 440,104 464,109 486,113" fill="none" stroke="var(--h-cherry)" stroke-width="2.2"/>
<text x="427" y="38" text-anchor="middle" font-size="12" font-weight="700" fill="var(--md-default-fg-color)">barely moving</text>
<text x="427" y="182" text-anchor="middle" font-size="10.5" fill="var(--h-space)">learning rate too small.</text>
<text x="427" y="196" text-anchor="middle" font-size="10.5" fill="var(--h-space)">multiply it by ten</text>
<rect x="522" y="48" width="142" height="116" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<polyline points="534,76 554,108 574,130 594,138 614,139 634,139 652,139" fill="none" stroke="var(--h-cherry)" stroke-width="2.2"/>
<text x="593" y="38" text-anchor="middle" font-size="12" font-weight="700" fill="var(--md-default-fg-color)">flat too early</text>
<text x="593" y="182" text-anchor="middle" font-size="10.5" fill="var(--h-space)">stalled. more capacity,</text>
<text x="593" y="196" text-anchor="middle" font-size="10.5" fill="var(--h-space)">or a schedule</text>
</svg>

One shape is missing from that row on purpose: training loss falling while
validation loss rises. That is not an optimization problem. The model is
learning the training set too well, and the whole of the next page is about it.

## What to take from this page

Set the learning rate before anything else, by trying 0.1, 0.01 and 0.001 for a
couple of epochs. It is worth more than every other choice here combined.

Adam at its default is the right starting point. If you add momentum to SGD,
lower the learning rate, because momentum multiplies the effective step. Never
carry a learning rate across from one optimizer to another.

Small batches learn more per epoch and run slower. Start around 32 or 64.

Initialize with He for ReLU, Glorot for tanh, never with a constant, and never
with values so large that activations saturate.

Batch normalization rarely improves a well-tuned network. It makes training
work under settings that would otherwise fail, which is why deep architectures
depend on it.

<div class="grid cards" markdown>

-   **Next**

    ---

    When training loss falls and validation loss climbs, this is what to do
    about it.

    [Regularization](regularization.md)

-   **Back one step**

    ---

    Where `compile` and `fit` came from, and what they replaced.

    [Deep learning with Keras](keras.md)

-   **Worth re-reading**

    ---

    Why identical starting weights never separate, and the gradients behind
    every step on this page.

    [How a network learns](backprop.md)

</div>
