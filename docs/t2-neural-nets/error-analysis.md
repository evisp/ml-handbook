# When a model will not learn

<span class="badge">60 minutes</span>
<span class="badge">Needs: Hyperparameter tuning</span>

This page introduces no new technique. Everything in it has already appeared
somewhere in the last seven pages. What it adds is an order.

You have a model that underperforms. There are perhaps twenty things you could
change, and most of them will make no difference. The skill worth having is not
knowing more techniques. It is working out which of the twenty is the one that
matters today, and the previous three pages each produced a result that
punishes guessing.

## Before you change anything

Four checks, in this order, every time. Together they take two minutes and
catch most of what goes wrong.

### 1. Does the starting loss equal log k?

An untrained network with $k$ classes should output roughly $1/k$ for
everything, giving a loss near $\log k$. Measure it before training.

```python
model.evaluate(X_train[:5000], y_train[:5000], verbose=0)
```

On ten-class Fashion-MNIST, $\log 10 = 2.3026$ and an untrained network
measures 2.3902. Close enough.

If your starting loss is far from $\log k$, stop. Something is wrong with your
output layer, your loss function, or your labels, and no amount of training
will fix it.

### 2. Can it memorise twenty examples?

Take twenty training examples and fit them for a few hundred epochs with no
regularization. A working network should reach a training accuracy of exactly
1.000.

```python
model.fit(X_train[:20], y_train[:20], epochs=200, batch_size=20)
```

It reaches 1.000 with a loss of 0.002. If yours cannot memorise twenty
examples, you do not have a tuning problem, you have a bug, and no learning
rate will rescue it.

!!! warning "This check tests your plumbing, not your data"

    Running the same check with the twenty labels **shuffled at random** also
    reaches a training accuracy of 1.000, at a loss of 0.002.

    A network with enough capacity will memorise nonsense just as happily as
    signal. So passing this check means your gradients flow and your shapes
    line up. It says nothing whatsoever about whether your data contains
    anything worth learning. Check 4 is for that.

### 3. Did you normalise the inputs?

The same network and the same 10,000 images, trained for eight epochs, with
pixels left as integers from 0 to 255 and with pixels divided by 255:

| Inputs | Training loss | Test accuracy |
| --- | --- | --- |
| 0 to 255 | 2.0329 | 0.7097 |
| 0 to 1 | 0.3729 | **0.8412** |

Thirteen percentage points, from one division. Large inputs produce large
weighted sums, which land in the flat regions page one warned about and page
five measured.

### 4. Do the labels still match the images?

Shuffle the labels against the images and train normally. On 10,000 Fashion
images that gives a training loss of 2.2665, a training accuracy of 0.1494 and
a test accuracy of 0.0686.

That is the signature of no signal: loss stuck near $\log 10$, accuracy near
chance. If your real run looks like that, your labels and your inputs have come
apart somewhere, which happens most often after a sort, a merge, or a shuffle
applied to one array and not the other.

## The symptom table

Once the four checks pass, read your curves and look this up.

| What you see | What it usually means | What to change |
| --- | --- | --- |
| Loss flat at log k from the start | Learning rate far too large, or the labels carry no signal | Divide the rate by ten; re-run check 4 |
| Loss jagged, stays high | Learning rate too large | Divide by ten |
| Loss falling but very slowly | Learning rate too small | Multiply by ten |
| Loss falls then stalls high | Not enough capacity, or the rate needs to drop | Wider or deeper, or add a schedule |
| Training loss low, validation loss rising | Overfitting | More data, dropout, early stopping, smaller model |
| Training loss will not go low | Underfitting | More capacity, train longer, less regularization |
| Both losses good, test much worse | You tuned against validation too hard | Bigger validation set, fewer trials |
| Loss becomes `nan` | Overflow, usually in softmax or a log | Subtract the max before `exp`; lower the rate |

## The four questions

Everything above collapses into one decision, asked in this order.

<svg viewBox="0 0 680 350" role="img" aria-labelledby="d2-title d2-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d2-title">A decision tree for a model that underperforms</title>
<desc id="d2-desc">Three questions asked in order. Can it fit the training data: if no, it is underfitting. Does validation match training: if no, it is overfitting. Is that good enough for the job: if no, the limit is the data or the question itself. If all three pass, ship it.</desc>
<rect x="24" y="40" width="268" height="54" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="158" y="60" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">1. Can it fit the training set?</text>
<text x="158" y="80" text-anchor="middle" font-size="11" fill="var(--h-space)">train it with no regularization</text>
<line x1="292" y1="67" x2="348" y2="67" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="356,67 344,61 344,73" fill="var(--h-steel)"/>
<text x="320" y="58" text-anchor="middle" font-size="10" font-weight="700" fill="var(--h-cherry)">no</text>
<rect x="358" y="40" width="298" height="54" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="507" y="60" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--h-cherry)">Underfitting</text>
<text x="507" y="80" text-anchor="middle" font-size="11" fill="var(--h-space)">more capacity, longer training, less dropout</text>
<line x1="158" y1="94" x2="158" y2="128" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="158,136 152,124 164,124" fill="var(--h-steel)"/>
<text x="172" y="116" font-size="10" font-weight="700" fill="var(--h-space)">yes</text>
<rect x="24" y="138" width="268" height="54" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="158" y="158" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">2. Does validation match it?</text>
<text x="158" y="178" text-anchor="middle" font-size="11" fill="var(--h-space)">compare the two curves</text>
<line x1="292" y1="165" x2="348" y2="165" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="356,165 344,159 344,171" fill="var(--h-steel)"/>
<text x="320" y="156" text-anchor="middle" font-size="10" font-weight="700" fill="var(--h-cherry)">no</text>
<rect x="358" y="138" width="298" height="54" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="507" y="158" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--h-cherry)">Overfitting</text>
<text x="507" y="178" text-anchor="middle" font-size="11" fill="var(--h-space)">more data, then dropout, then early stopping</text>
<line x1="158" y1="192" x2="158" y2="226" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="158,234 152,222 164,222" fill="var(--h-steel)"/>
<text x="172" y="214" font-size="10" font-weight="700" fill="var(--h-space)">yes</text>
<rect x="24" y="236" width="268" height="54" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="158" y="256" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">3. Is that good enough?</text>
<text x="158" y="276" text-anchor="middle" font-size="11" fill="var(--h-space)">against a baseline, not against hope</text>
<line x1="292" y1="263" x2="348" y2="263" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="356,263 344,257 344,269" fill="var(--h-steel)"/>
<text x="320" y="254" text-anchor="middle" font-size="10" font-weight="700" fill="var(--h-cherry)">no</text>
<rect x="358" y="236" width="298" height="54" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="507" y="256" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--h-cherry)">The limit is the data or the question</text>
<text x="507" y="276" text-anchor="middle" font-size="11" fill="var(--h-space)">better inputs, better labels, or a different task</text>
<line x1="158" y1="290" x2="158" y2="312" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="158,320 152,308 164,308" fill="var(--h-steel)"/>
<text x="172" y="306" font-size="10" font-weight="700" fill="var(--h-space)">yes</text>
<text x="158" y="338" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--h-cherry)">stop and write it up</text>
</svg>

Question one is deliberately first. A model that cannot fit its own training
data has nothing to gain from regularization, and reaching for dropout at that
point makes it worse. Only once it can overfit do you have something to control.

## Look at the errors, not the score

A single accuracy number hides almost everything. The best dense network from
this block scores 0.8863 on Fashion-MNIST, which sounds uniform and is not.

<svg viewBox="0 0 680 362" role="img" aria-labelledby="d1-title d1-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d1-title">Per-class accuracy of the dense network on Fashion-MNIST</title>
<desc id="d1-desc">Ten bars sorted from worst to best. Shirt is correct only 64 percent of the time, while Bag, Sandal, Trouser and Sneaker are all above 96 percent. The four weakest classes are all upper-body garments.</desc>
<line x1="507.8" y1="42" x2="507.8" y2="318" stroke="var(--h-steel)" stroke-width="1.4" stroke-dasharray="4 4"/>
<text x="507.8" y="34" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--h-space)">overall 0.8863</text>
<text x="192" y="61" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">Shirt</text>
<rect x="200" y="52" width="47.3" height="18" rx="2" fill="var(--h-cherry)" opacity="0.9"/>
<text x="255.3" y="61" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.644</text>
<text x="192" y="87" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">Coat</text>
<rect x="200" y="78" width="223.6" height="18" rx="2" fill="var(--h-cherry)" opacity="0.9"/>
<text x="431.6" y="87" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.808</text>
<text x="192" y="113" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">Pullover</text>
<rect x="200" y="104" width="238.6" height="18" rx="2" fill="var(--h-cherry)" opacity="0.9"/>
<text x="446.6" y="113" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.822</text>
<text x="192" y="139" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">T-shirt/top</text>
<rect x="200" y="130" width="261.2" height="18" rx="2" fill="var(--h-cherry)" opacity="0.9"/>
<text x="469.2" y="139" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.843</text>
<text x="192" y="165" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">Ankle boot</text>
<rect x="200" y="156" width="344.0" height="18" rx="2" fill="var(--h-steel)" opacity="0.45"/>
<text x="552.0" y="165" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.920</text>
<text x="192" y="191" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">Dress</text>
<rect x="200" y="182" width="347.2" height="18" rx="2" fill="var(--h-steel)" opacity="0.45"/>
<text x="555.2" y="191" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.923</text>
<text x="192" y="217" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">Sneaker</text>
<rect x="200" y="208" width="396.7" height="18" rx="2" fill="var(--h-steel)" opacity="0.45"/>
<text x="604.7" y="217" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.969</text>
<text x="192" y="243" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">Trouser</text>
<rect x="200" y="234" width="402.0" height="18" rx="2" fill="var(--h-steel)" opacity="0.45"/>
<text x="610.0" y="243" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.974</text>
<text x="192" y="269" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">Sandal</text>
<rect x="200" y="260" width="407.4" height="18" rx="2" fill="var(--h-steel)" opacity="0.45"/>
<text x="615.4" y="269" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.979</text>
<text x="192" y="295" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">Bag</text>
<rect x="200" y="286" width="409.6" height="18" rx="2" fill="var(--h-steel)" opacity="0.45"/>
<text x="617.6" y="295" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.981</text>
<line x1="200" y1="318" x2="630" y2="318" stroke="var(--h-steel)" stroke-width="1.4"/>
<text x="200" y="334" text-anchor="middle" font-size="10.5" fill="var(--h-space)">0.6</text>
<text x="415" y="334" text-anchor="middle" font-size="10.5" fill="var(--h-space)">0.8</text>
<text x="630" y="334" text-anchor="middle" font-size="10.5" fill="var(--h-space)">1.0</text>
<text x="415" y="356" text-anchor="middle" font-size="11" fill="var(--h-space)">the model is not 88.63 percent at everything. it is excellent at six things and poor at one.</text>
</svg>

Shirt is right 64.4 percent of the time. Bag is right 98.1 percent. The single
number is an average over two very different situations.

Now look at where the mistakes go:

| True class | Predicted T-shirt | Pullover | Coat | Shirt |
| --- | --- | --- | --- | --- |
| **T-shirt/top** | 843 | 8 | 5 | 104 |
| **Pullover** | 17 | 822 | 79 | 67 |
| **Coat** | 0 | 92 | 808 | 45 |
| **Shirt** | 145 | 84 | 76 | 644 |

Of 1137 total errors across all ten classes, **722 of them, 64 percent, happen
inside this four by four square.** The model confuses upper-body garments with
each other and is close to flawless on everything else. Trouser is never
mistaken for a bag.

That changes what to do next. Making "the model" better is the wrong goal.
Separating shirts from T-shirts is the right one, and the techniques that serve
it are different: more examples of those four classes, features that capture
sleeve length or collar shape, or a model that can see spatial structure at all.
Flattening the image to 784 numbers destroyed every fact about which pixels
were adjacent, which is exactly the information that separates a shirt from a
T-shirt.

!!! tip "Do this on twenty examples by hand"

    Print the twenty images your model got most confidently wrong and look at
    them. Ten minutes of that will tell you more than another day of tuning,
    and sometimes it tells you the label was wrong rather than the model.

## What counts as good enough

You cannot answer question three without something to compare against. Build
the ladder before you build the model.

<svg viewBox="0 0 680 236" role="img" aria-labelledby="d3-title d3-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d3-title">A ladder of baselines on Fashion-MNIST</title>
<desc id="d3-desc">Predicting the most common class gives 10 percent. Logistic regression alone gives 84.63 percent. One hidden layer gives 88.15 percent. Two hidden layers with dropout give 88.63 percent. Most of the distance is covered before any deep network appears.</desc>
<rect x="250" y="60" width="38.0" height="24" rx="3" fill="var(--h-steel)" opacity="0.45"/>
<text x="242" y="72" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">most common class</text>
<text x="296.0" y="72" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.1000</text>
<rect x="250" y="98" width="321.6" height="24" rx="3" fill="var(--h-cherry)" opacity="0.9"/>
<text x="242" y="110" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">logistic regression</text>
<text x="579.6" y="110" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.8463</text>
<rect x="250" y="136" width="335.0" height="24" rx="3" fill="var(--h-cherry)" opacity="0.9"/>
<text x="242" y="148" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">one hidden layer</text>
<text x="593.0" y="148" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.8815</text>
<rect x="250" y="174" width="336.8" height="24" rx="3" fill="var(--h-cherry)" opacity="0.9"/>
<text x="242" y="186" dy="0.36em" text-anchor="end" font-size="11" fill="var(--md-default-fg-color)">two hidden + dropout</text>
<text x="594.8" y="186" dy="0.36em" font-size="11" font-weight="700" fill="var(--h-space)">0.8863</text>
<line x1="250" y1="46" x2="250" y2="212" stroke="var(--h-steel)" stroke-width="1.4"/>
<text x="340" y="36" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-space)">test accuracy on Fashion-MNIST</text>
<text x="420" y="226" text-anchor="middle" font-size="11" fill="var(--h-space)">logistic regression gets 84.6 of the available 88.6. everything in this block bought the last 4 points.</text>
</svg>

That ladder is uncomfortable and worth sitting with. A single softmax layer,
which is trimester one material, reaches 0.8463. Everything in this block, the
hidden layers, the activations, the optimizer, the dropout, the tuning, bought
four more points.

That is not an argument against deep learning. It is an argument for always
building the simple baseline first, because without it you have no idea whether
your 0.8863 is impressive or embarrassing. It is the same lesson as the
baseline on the trimester one projects, and it does not stop applying when the
models get bigger.

A **human** looking at these 28 by 28 images also confuses shirts with
T-shirts. When your model's errors start to look like the errors a careful
person would make, you are near the ceiling of what this data can support, and
more tuning is the wrong place to spend your time.

## What to fix first

In order, and the order is not what most people reach for.

1. **The bugs.** The four checks at the top. Nothing else matters until they
   pass.
2. **The data.** More of it, cleaner labels, or inputs that carry the
   information you need. This beats everything below it and is almost always
   skipped because it is the least interesting.
3. **The learning rate.** Page five: the single most valuable number.
4. **The capacity.** Wider or deeper if it underfits, narrower if it overfits.
5. **The regularization.** One technique at a time, measured each time, as
   page six showed when stacking two made things worse.
6. **The architecture.** Last. This is the one everybody tries first.

## The block in one page

Eight pages, and this is what they add up to.

A neuron is logistic regression. A layer is several of them. A network is
layers feeding layers, and it needs a non-linear activation or it collapses
into a single layer.

Training means measuring how wrong you are with cross-entropy, finding each
weight's share of the blame with the chain rule, and stepping downhill. Keras
does this in eight lines and every one of them maps to something you wrote
yourself.

The learning rate matters most, Adam is a good default, and momentum changes
the effective step so the rate must come down with it. Random initialization is
load-bearing, not cosmetic.

Overfitting is a gap between two curves, not a number. Add one regularizer at a
time. Validation loss and validation accuracy can peak at different epochs, so
monitor the one you care about.

A validation score carries an error bar. Work it out before you trust a
ranking, and never tune against the test set.

And when a model disappoints, read the errors rather than the average, check
the bugs before the architecture, and compare against a baseline you built
first.

The next block takes the one thing this block could not do. Every network here
flattened its images and threw away which pixels were next to each other, which
is precisely the information that separates a shirt from a T-shirt. Convolution
is what gets it back.

<div class="grid cards" markdown>

-   **Next block**

    ---

    Why flattening fails on real images, and the architecture that replaced
    it.

    [Computer vision](../t2-vision/index.md)

-   **Back one step**

    ---

    Why the top row of a search table is usually not the best model.

    [Hyperparameter tuning](tuning.md)

-   **Worth re-reading**

    ---

    Bias, variance, and the baseline habit, from trimester one.

    [Bias, variance and tuning](../t1-models/bias-variance.md)

</div>
