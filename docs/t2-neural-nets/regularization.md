# Regularization

<span class="badge">70 minutes</span>
<span class="badge">Needs: Optimization</span>

Everything on the last page was about getting the training loss down. This page
is about the moment that stops being the goal.

A network with enough capacity can memorise its training set completely,
reaching a loss near zero while getting steadily worse at everything it has not
seen. Regularization is the set of techniques that stop it, and the first job
is learning to see the problem on a plot.

Every number here comes from the same experiment: a 784-512-512-10 network
trained on 2000 Fashion-MNIST images, which is deliberately too much model for
too little data, so the effect is unmistakable.

## What overfitting looks like

<svg viewBox="0 0 680 286" role="img" aria-labelledby="d1-title d1-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d1-title">Training loss and validation loss diverging over forty epochs</title>
<desc id="d1-desc">Training loss falls steadily from 1.14 towards 0.09. Validation loss falls only until epoch five, reaching 0.53, and then climbs back to 0.84 while the training loss keeps improving. A marker at epoch five shows where validation loss is lowest and a second marker at epoch twelve shows where validation accuracy is highest.</desc>
<line x1="70" y1="200" x2="640" y2="200" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="70" y1="40" x2="70" y2="208" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="70" y1="139.5" x2="640" y2="139.5" stroke="var(--h-surface-line)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="70" y1="79" x2="640" y2="79" stroke="var(--h-surface-line)" stroke-width="1" stroke-dasharray="3 4"/>
<text x="62" y="204" text-anchor="end" font-size="11" fill="var(--h-space)">0</text>
<text x="62" y="143" text-anchor="end" font-size="11" fill="var(--h-space)">0.5</text>
<text x="62" y="83" text-anchor="end" font-size="11" fill="var(--h-space)">1.0</text>
<text x="32" y="124" font-size="11" font-weight="700" fill="var(--h-space)">loss</text>
<rect x="127.4" y="40" width="100.5" height="160" fill="var(--h-cherry)" opacity="0.05"/>
<polyline points="70.0,61.5 84.4,126.6 98.7,140.4 113.1,149.2 127.4,156.3 141.8,161.9 156.2,166.4 170.5,169.2 184.9,173.3 199.2,176.1 213.6,177.7 227.9,180.5 242.3,181.5 256.7,183.2 271.0,181.9 285.4,180.3 299.7,180.2 314.1,178.3 328.5,180.0 342.8,178.5 357.2,183.6 371.5,184.8 385.9,184.2 400.3,190.9 414.6,191.8 429.0,192.9 443.3,194.2 457.7,195.0 472.1,194.4 486.4,194.2 500.8,193.0 515.1,192.9 529.5,194.5 543.8,194.2 558.2,192.5 572.6,190.7 586.9,194.1 601.3,192.7 615.6,191.0 630.0,189.0" fill="none" stroke="var(--h-steel)" stroke-width="2.4"/>
<polyline points="70.0,122.3 84.4,129.5 98.7,132.0 113.1,133.8 127.4,136.0 141.8,135.0 156.2,133.2 170.5,134.2 184.9,132.8 199.2,130.9 213.6,133.9 227.9,131.7 242.3,127.5 256.7,127.4 271.0,122.5 285.4,115.6 299.7,113.2 314.1,115.1 328.5,117.5 342.8,115.0 357.2,118.9 371.5,123.3 385.9,121.3 400.3,112.8 414.6,107.8 429.0,102.6 443.3,101.3 457.7,91.6 472.1,98.8 486.4,97.9 500.8,98.1 515.1,99.8 529.5,95.4 543.8,94.1 558.2,106.5 572.6,103.5 586.9,96.8 601.3,100.7 615.6,89.3 630.0,98.3" fill="none" stroke="var(--h-cherry)" stroke-width="2.6"/>
<circle cx="127.4" cy="136.0" r="5" fill="var(--h-cherry)"/>
<line x1="127.4" y1="142" x2="127.4" y2="214" stroke="var(--h-cherry)" stroke-width="1.2" stroke-dasharray="3 3"/>
<text x="127.4" y="230" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--h-cherry)">epoch 5</text>
<text x="127.4" y="244" text-anchor="middle" font-size="10.5" fill="var(--h-space)">lowest val loss</text>
<line x1="227.9" y1="40" x2="227.9" y2="214" stroke="var(--h-steel)" stroke-width="1.2" stroke-dasharray="3 3"/>
<text x="238" y="230" font-size="10.5" font-weight="700" fill="var(--md-default-fg-color)">epoch 12</text>
<text x="238" y="244" font-size="10.5" fill="var(--h-space)">highest val accuracy</text>
<text x="648" y="192" text-anchor="end" font-size="11" font-weight="700" fill="var(--h-steel)">training</text>
<text x="648" y="90" text-anchor="end" font-size="11" font-weight="700" fill="var(--h-cherry)">validation</text>
<text x="355" y="268" text-anchor="middle" font-size="11" fill="var(--h-space)">after epoch 5 the model is still improving on data it has seen, and getting worse on data it has not</text>
</svg>

Training loss falls from 1.1389 to 0.0901 and never stops improving. Validation
loss falls to 0.5261 at epoch five and then climbs back to 0.8367.

Those two lines are the whole subject. **Training loss** measures how well the
model fits data it is being corrected on, so it can always be driven down by
memorising harder. **Validation loss** measures data held back from training,
so it is the only one that tells you anything about new examples.

The moment the two separate is the moment extra training stops helping. Past
epoch five, every update makes this model better at its 1500 training images
and worse at everything else.

!!! warning "Loss and accuracy do not peak at the same time"

    Validation loss bottoms out at epoch 5. Validation accuracy peaks at epoch
    12, at 0.8340. At epoch 5 the accuracy is only 0.8040.

    They can disagree because cross-entropy punishes confident mistakes very
    hard, as page three showed. A model can get more answers right while
    becoming badly overconfident on the ones it gets wrong, and the loss will
    rise even as the accuracy climbs.

    So if accuracy is the number you report, watch accuracy. This is not a
    technicality: it changes what early stopping should monitor, as you will
    see below.

## L2 regularization

The simplest idea on this page. Add the size of the weights to the loss, so the
optimizer has to balance fitting the data against keeping the weights small.

$$J_{\text{total}} = J + \lambda \sum w^2$$

Why should small weights help? A function with large weights can swing sharply
between nearby inputs, which is exactly what memorising individual examples
requires. Keeping the weights small limits how sharply the model can turn, so
it is pushed towards smoother explanations that cover many examples at once.

```python
from keras import regularizers

layers.Dense(512, activation="relu",
             kernel_regularizer=regularizers.l2(1e-3))
```

It does precisely what it claims. Here are the first layer's weights after
training, with and without it:

<svg viewBox="0 0 680 240" role="img" aria-labelledby="d2-title d2-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d2-title">Distribution of first layer weights with and without L2</title>
<desc id="d2-desc">Two histograms over the same axis. Without L2 the weights spread widely with a standard deviation of 0.0499. With L2 at 0.001 the distribution is far narrower, with a standard deviation of 0.0202, concentrated tightly around zero.</desc>
<line x1="60" y1="180" x2="640" y2="180" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="340" y1="50" x2="340" y2="188" stroke="var(--h-surface-line)" stroke-width="1.2" stroke-dasharray="3 3"/>
<polyline points="69.0,180.0 87.1,180.0 105.2,179.9 123.2,179.8 141.3,179.6 159.4,179.0 177.4,177.9 195.5,175.9 213.5,171.1 231.6,160.7 249.7,138.2 267.7,98.7 285.8,75.5 303.9,64.5 321.9,61.3 340.0,60.0 358.1,61.1 376.1,67.3 394.2,80.1 412.3,113.1 430.3,147.4 448.4,165.0 466.5,172.8 484.5,176.6 502.6,178.4 520.6,179.2 538.7,179.6 556.8,179.8 574.8,179.9 592.9,180.0 611.0,180.0" fill="none" stroke="var(--h-steel)" stroke-width="2.4"/>
<polyline points="69.0,180.0 87.1,180.0 105.2,180.0 123.2,180.0 141.3,180.0 159.4,180.0 177.4,180.0 195.5,180.0 213.5,180.0 231.6,179.8 249.7,179.5 267.7,178.4 285.8,174.7 303.9,166.2 321.9,146.4 340.0,60.0 358.1,150.8 376.1,166.7 394.2,174.7 412.3,178.3 430.3,179.5 448.4,179.8 466.5,179.9 484.5,180.0 502.6,180.0 520.6,180.0 538.7,180.0 556.8,180.0 574.8,180.0 592.9,180.0 611.0,180.0" fill="none" stroke="var(--h-cherry)" stroke-width="2.6"/>
<text x="69" y="198" text-anchor="middle" font-size="11" fill="var(--h-space)">-0.25</text>
<text x="340" y="198" text-anchor="middle" font-size="11" fill="var(--h-space)">0</text>
<text x="611" y="198" text-anchor="middle" font-size="11" fill="var(--h-space)">0.25</text>
<text x="340" y="220" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-space)">weight value</text>
<text x="120" y="92" font-size="11.5" font-weight="700" fill="var(--h-steel)">no L2</text>
<text x="120" y="108" font-size="11" fill="var(--h-space)">std 0.0499</text>
<text x="120" y="124" font-size="11" fill="var(--h-space)">largest 0.3197</text>
<text x="490" y="92" font-size="11.5" font-weight="700" fill="var(--h-cherry)">L2 at 1e-3</text>
<text x="490" y="108" font-size="11" fill="var(--h-space)">std 0.0202</text>
<text x="490" y="124" font-size="11" fill="var(--h-space)">largest 0.1920</text>
<text x="340" y="38" text-anchor="middle" font-size="11" fill="var(--h-space)">same network, same data, same number of epochs</text>
</svg>

The standard deviation drops from 0.0499 to 0.0202 and the largest weight from
0.3197 to 0.1920. Nothing was clipped or forced. The optimizer simply found it
cheaper to keep them small.

**L1** does the same thing with $\sum |w|$ instead of $\sum w^2$. The difference
is that L1 drives many weights to exactly zero rather than merely small, which
produces a sparse model and can be useful when you want to know which inputs
matter. For deep networks L2 is the default and L1 is rarely worth the trouble.

## Dropout

Dropout is stranger and usually works better. During training, each unit in a
layer is switched off at random, independently, on every batch.

<svg viewBox="0 0 680 250" role="img" aria-labelledby="d3-title d3-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d3-title">Dropout on two different training batches</title>
<desc id="d3-desc">The same layer of six units shown twice. On the first batch three units are switched off and the rest carry the signal. On the second batch a different three are off. At test time all six units are active.</desc>
<text x="24" y="30" font-size="12" font-weight="700" fill="var(--h-space)">BATCH 1</text>
<circle cx="70" cy="70" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="70" cy="110" r="15" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="3 3"/>
<line x1="62" y1="102" x2="78" y2="118" stroke="var(--h-steel)" stroke-width="1.5"/>
<circle cx="70" cy="150" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="70" cy="190" r="15" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="3 3"/>
<line x1="62" y1="182" x2="78" y2="198" stroke="var(--h-steel)" stroke-width="1.5"/>
<circle cx="130" cy="90" r="15" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="3 3"/>
<line x1="122" y1="82" x2="138" y2="98" stroke="var(--h-steel)" stroke-width="1.5"/>
<circle cx="130" cy="130" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="130" cy="170" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="100" y="228" text-anchor="middle" font-size="11" fill="var(--h-space)">three units off</text>
<line x1="222" y1="130" x2="222" y2="40" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="4 4"/>
<line x1="222" y1="130" x2="222" y2="210" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="4 4"/>
<text x="268" y="30" font-size="12" font-weight="700" fill="var(--h-space)">BATCH 2</text>
<circle cx="314" cy="70" r="15" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="3 3"/>
<line x1="306" y1="62" x2="322" y2="78" stroke="var(--h-steel)" stroke-width="1.5"/>
<circle cx="314" cy="110" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="314" cy="150" r="15" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="3 3"/>
<line x1="306" y1="142" x2="322" y2="158" stroke="var(--h-steel)" stroke-width="1.5"/>
<circle cx="314" cy="190" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="374" cy="90" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="374" cy="130" r="15" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="3 3"/>
<line x1="366" y1="122" x2="382" y2="138" stroke="var(--h-steel)" stroke-width="1.5"/>
<circle cx="374" cy="170" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="344" y="228" text-anchor="middle" font-size="11" fill="var(--h-space)">a different three</text>
<line x1="466" y1="130" x2="466" y2="40" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="4 4"/>
<line x1="466" y1="130" x2="466" y2="210" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="4 4"/>
<text x="512" y="30" font-size="12" font-weight="700" fill="var(--h-cherry)">AT TEST TIME</text>
<circle cx="558" cy="70" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="558" cy="110" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="558" cy="150" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="558" cy="190" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="618" cy="90" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="618" cy="130" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="618" cy="170" r="15" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="588" y="228" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-cherry)">every unit on</text>
</svg>

```python
layers.Dense(512, activation="relu"),
layers.Dropout(0.5),
```

The rate is the fraction switched off. `Dropout(0.5)` means half.

Why does deliberately breaking the network help? Because no unit can rely on
any particular other unit being present. A network without dropout can develop
delicate arrangements where several units only work in combination, and those
arrangements are exactly how a model memorises specific examples. Dropout makes
them impossible, so each unit has to be independently useful.

!!! tip "Dropout is on during training and off at test time"

    Keras handles this for you. `fit` applies dropout, while `predict` and
    `evaluate` switch it off and use the full network.

    This is why your training loss can look **worse** than your validation
    loss when dropout is on: the training number was measured on a crippled
    network, the validation number on the whole one. It is not a bug, and it
    surprises people every time.

## Early stopping

The cheapest regularizer: stop when validation stops improving.

```python
keras.callbacks.EarlyStopping(
    monitor="val_accuracy", mode="max",
    patience=5, restore_best_weights=True)
```

`restore_best_weights=True` rolls the model back to its best epoch instead of
leaving it wherever it happened to finish. Without it, early stopping gives you
a model five epochs past its peak.

Note `monitor="val_accuracy"`. The default is `val_loss`, and on this problem
that default actively hurts, for the reason in the box above: validation loss
bottoms at epoch 5 while accuracy keeps climbing until epoch 12. Monitor
whichever number you actually care about.

## What each one is worth

Same network, same data, same optimizer, forty epochs unless stopped.

| Setup | Training loss | Test accuracy |
| --- | --- | --- |
| No regularization | 0.0901 | 0.7987 |
| L2 at 1e-4 | 0.1453 | 0.8041 |
| L2 at 1e-3 | 0.3843 | 0.8094 |
| Dropout 0.2 | 0.0540 | 0.7992 |
| Dropout 0.5 | 0.2094 | **0.8167** |
| Early stopping on `val_loss` | 0.1965 | 0.7780 |
| Early stopping on `val_accuracy` | | 0.8044 |
| L2 1e-3 and dropout 0.5 together | 0.6066 | 0.8037 |

Each row there is a single training run, so small differences carry some luck
with them. The hyperparameter tuning page comes back to this table and works
out which of these gaps are real. Four things in it are worth more than the
ranking.

**Every technique that worked raised the training loss.** That is the trade
being made. You are giving up fit on data you have in exchange for performance
on data you do not.

**Dropout 0.2 did essentially nothing**, while 0.5 gained nearly two points.
The rate matters as much as the decision to use it, which is what the next page
is for.

**Early stopping on validation loss came last**, below doing nothing at all. It
stopped at epoch 10 and restored epoch 5, which was the best loss and not the
best accuracy. Changing one argument to `monitor="val_accuracy"` let it run to
epoch 17 and took test accuracy from 0.7780 to 0.8044, which is now better than
doing nothing. Same callback, same patience, one word different. Defaults are
not neutral.

**Combining L2 and dropout was worse than dropout alone**, 0.8037 against
0.8167. Two regularizers both pushing towards a simpler model pushed too far,
and the training loss of 0.6066 shows a model that can no longer fit even the
data it has.

## Choosing, rather than stacking

That last row is the practical lesson of this page. Regularization is not
cumulative, and reaching for all of it at once is how you turn an overfitting
model into an underfitting one.

A reasonable order:

1. **Get more data** if you possibly can. Nothing here beats it, and this
   experiment used 2000 images out of 60000 precisely to make that point.
2. **Early stopping**, with the right `monitor`. It costs one line and never
   makes training longer.
3. **Dropout**, starting at 0.5 for a wide layer and 0.2 for a narrow one.
4. **L2**, starting at 1e-4, if a gap remains.
5. **A smaller network.** Often the honest answer, and frequently skipped
   because it feels like giving up.

Add one, measure, keep it only if it helped. That sounds obvious and the table
above is what happens when nobody does it.

**Batch normalization** also has a mild regularizing effect, which is why it is
often listed here. Its real job is making training work at all, so it lives on
the optimization page.

## What to take from this page

Training loss going down means nothing on its own. The gap between it and
validation loss is the number that matters.

Validation loss and validation accuracy can peak at different epochs. Decide
which one you care about and monitor that one.

L2 keeps weights small and makes the model smoother. Dropout stops units from
depending on each other, and is off at test time. Early stopping is free and
its default `monitor` may not be what you want.

Every regularizer that helps will make your training loss worse. If it did not,
it did nothing.

And none of these numbers was chosen by any principle. Dropout 0.5 beat 0.2 by
two points, and nothing told you that in advance except trying both. Searching
that space properly is the next page.

<div class="grid cards" markdown>

-   **Next**

    ---

    Searching for the rates, sizes and strengths instead of guessing them one
    at a time.

    [Hyperparameter tuning](tuning.md)

-   **Back one step**

    ---

    Learning rates, optimizers, and why batch normalization lives there.

    [Optimization](optimization.md)

-   **Worth re-reading**

    ---

    Why cross-entropy punishes confident mistakes, which is why loss and
    accuracy can disagree.

    [How a network learns](backprop.md)

</div>
