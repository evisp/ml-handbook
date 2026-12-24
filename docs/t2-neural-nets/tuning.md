# Hyperparameter tuning

<span class="badge">65 minutes</span>
<span class="badge">Needs: Regularization</span>

By now you have met a long list of numbers that you choose rather than learn:
the learning rate, the number of layers, the width of each one, the dropout
rate, the L2 strength, the batch size. The last page ended by admitting that
dropout 0.5 beat dropout 0.2 by two points and nothing predicted that in
advance.

This page is about searching that space properly instead of guessing. It is
also about the part most tutorials leave out, which is how to tell whether the
thing you found is real.

## Parameters and hyperparameters

A **parameter** is a number the model learns. Weights and biases. There are
hundreds of thousands of them and you never set one by hand.

A **hyperparameter** is a number you choose before training starts. There are
perhaps five to ten of them and every one is yours.

The split matters because gradient descent cannot help you with the second
group. There is no derivative of the validation score with respect to "number
of hidden units". The only way to find out is to train a model and look.

## Why hand tuning stops working

Suppose you want to try eight widths, six dropout rates and five learning
rates. That is $8 \times 6 \times 5 = 240$ combinations. At a minute each, four
hours, and you will not keep track of which you have already tried.

Worse, changing one at a time is misleading. The best dropout rate for a
512-unit layer is not the best rate for a 64-unit layer, because a wider layer
has more to spare. Hyperparameters interact, so tuning them one after another
finds a corner rather than a peak.

## A model that takes its own hyperparameters

Keras Tuner needs a function that builds a model from a hyperparameter object
rather than from fixed numbers.

```python
import keras_tuner as kt

def build_model(hp):
    units = hp.Int("units", 64, 512, step=64)
    drop  = hp.Float("dropout", 0.0, 0.5, step=0.1)
    lr    = hp.Float("learning_rate", 1e-4, 1e-2, sampling="log")

    model = keras.Sequential([
        keras.Input(shape=(784,)),
        layers.Dense(units, activation="relu"),
        layers.Dropout(drop),
        layers.Dense(units, activation="relu"),
        layers.Dropout(drop),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model
```

That is your ordinary model with three numbers replaced by requests. `hp.Int`
asks for a whole number in a range, `hp.Float` for a decimal, and `hp.Choice`
for one of a fixed list.

!!! tip "Use `sampling=\"log\"` for the learning rate"

    Learning rates matter by factor, not by amount. The gap between 0.0001 and
    0.001 is the same size as the gap between 0.001 and 0.01, even though one
    is a difference of 0.0009 and the other of 0.009. Sampling uniformly
    between 0.0001 and 0.01 would put 90 percent of your trials above 0.001.
    Log sampling spreads them evenly across the powers of ten.

## How the search picks what to try

**Grid search** tries every combination. Thorough, and hopeless past two or
three hyperparameters, because the count multiplies.

**Random search** samples combinations at random. It sounds worse and is
usually better.

<svg viewBox="0 0 680 262" role="img" aria-labelledby="d1-title d1-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d1-title">Grid search and random search coverage with nine trials each</title>
<desc id="d1-desc">Two panels, nine trials in each. The grid lays points in three columns, so it tests only three distinct values of the parameter that matters. Random search scatters its nine points, testing nine distinct values of that parameter.</desc>
<text x="60" y="30" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">grid: 9 trials</text>
<rect x="60" y="56" width="250" height="150" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<circle cx="116" cy="164" r="5.5" fill="var(--h-steel)"/>
<circle cx="116" cy="125" r="5.5" fill="var(--h-steel)"/>
<circle cx="116" cy="86" r="5.5" fill="var(--h-steel)"/>
<circle cx="185" cy="164" r="5.5" fill="var(--h-steel)"/>
<circle cx="185" cy="125" r="5.5" fill="var(--h-steel)"/>
<circle cx="185" cy="86" r="5.5" fill="var(--h-steel)"/>
<circle cx="254" cy="164" r="5.5" fill="var(--h-steel)"/>
<circle cx="254" cy="125" r="5.5" fill="var(--h-steel)"/>
<circle cx="254" cy="86" r="5.5" fill="var(--h-steel)"/>
<line x1="116" y1="208" x2="116" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="185" y1="208" x2="185" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="254" y1="208" x2="254" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<text x="185" y="238" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--h-cherry)">3 distinct values tried</text>
<text x="185" y="254" text-anchor="middle" font-size="11" fill="var(--h-space)">of the parameter that matters</text>
<text x="380" y="30" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">random: 9 trials</text>
<rect x="380" y="56" width="250" height="150" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<circle cx="424.9" cy="153.7" r="5.5" fill="var(--h-cherry)"/>
<circle cx="563.2" cy="116.0" r="5.5" fill="var(--h-cherry)"/>
<circle cx="426.6" cy="132.3" r="5.5" fill="var(--h-cherry)"/>
<circle cx="501.0" cy="162.2" r="5.5" fill="var(--h-cherry)"/>
<circle cx="550.3" cy="167.2" r="5.5" fill="var(--h-cherry)"/>
<circle cx="484.0" cy="123.2" r="5.5" fill="var(--h-cherry)"/>
<circle cx="491.6" cy="115.5" r="5.5" fill="var(--h-cherry)"/>
<circle cx="551.0" cy="75.2" r="5.5" fill="var(--h-cherry)"/>
<circle cx="463.3" cy="108.8" r="5.5" fill="var(--h-cherry)"/>
<line x1="424.9" y1="208" x2="424.9" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="426.6" y1="208" x2="426.6" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="463.3" y1="208" x2="463.3" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="484.0" y1="208" x2="484.0" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="491.6" y1="208" x2="491.6" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="501.0" y1="208" x2="501.0" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="550.3" y1="208" x2="550.3" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="551.0" y1="208" x2="551.0" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="563.2" y1="208" x2="563.2" y2="218" stroke="var(--h-cherry)" stroke-width="2.4"/>
<text x="505" y="238" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--h-cherry)">9 distinct values tried</text>
<text x="505" y="254" text-anchor="middle" font-size="11" fill="var(--h-space)">for the same nine runs</text>
</svg>

That picture is the argument. In almost every search, one or two
hyperparameters matter a great deal and the rest barely matter at all. A grid
spends nine runs testing three values of the important one, because it insists
on pairing each with every value of the unimportant one. Random search spends
the same nine runs testing nine values of each. You do not know in advance
which parameter is the important one, which is exactly why you should not
commit your budget to a grid.

**Hyperband** goes further. Instead of training every candidate fully, it
trains many briefly, keeps the promising ones, and gives them more epochs.

<svg viewBox="0 0 680 226" role="img" aria-labelledby="d2-title d2-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d2-title">How Hyperband allocates epochs</title>
<desc id="d2-desc">Nine candidates each get a short run. The best three continue for a medium run. The best one of those gets a full length run. Most candidates are abandoned early, so the budget goes to the promising ones.</desc>
<text x="100" y="30" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-space)">9 candidates</text>
<text x="100" y="46" text-anchor="middle" font-size="11" fill="var(--h-space)">2 epochs each</text>
<rect x="52" y="60" width="96" height="11" rx="3" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="52" y="76" width="96" height="11" rx="3" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="52" y="92" width="96" height="11" rx="3" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="52" y="108" width="96" height="11" rx="3" fill="var(--h-steel)" opacity="0.4"/>
<rect x="52" y="124" width="96" height="11" rx="3" fill="var(--h-steel)" opacity="0.4"/>
<rect x="52" y="140" width="96" height="11" rx="3" fill="var(--h-steel)" opacity="0.4"/>
<rect x="52" y="156" width="96" height="11" rx="3" fill="var(--h-steel)" opacity="0.4"/>
<rect x="52" y="172" width="96" height="11" rx="3" fill="var(--h-steel)" opacity="0.4"/>
<rect x="52" y="188" width="96" height="11" rx="3" fill="var(--h-steel)" opacity="0.4"/>
<line x1="164" y1="90" x2="202" y2="90" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="210,90 198,84 198,96" fill="var(--h-steel)"/>
<text x="187" y="76" text-anchor="middle" font-size="10" fill="var(--h-space)">top 3</text>
<text x="300" y="30" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-space)">3 survive</text>
<text x="300" y="46" text-anchor="middle" font-size="11" fill="var(--h-space)">6 epochs each</text>
<rect x="222" y="60" width="156" height="11" rx="3" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="222" y="76" width="156" height="11" rx="3" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="222" y="92" width="156" height="11" rx="3" fill="var(--h-steel)" opacity="0.4"/>
<line x1="394" y1="70" x2="432" y2="70" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="440,70 428,64 428,76" fill="var(--h-steel)"/>
<text x="417" y="56" text-anchor="middle" font-size="10" fill="var(--h-space)">top 1</text>
<text x="540" y="30" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-cherry)">1 finishes</text>
<text x="540" y="46" text-anchor="middle" font-size="11" fill="var(--h-space)">18 epochs</text>
<rect x="452" y="60" width="196" height="11" rx="3" fill="var(--h-cherry)"/>
<text x="340" y="218" text-anchor="middle" font-size="11" fill="var(--h-space)">same total compute as training three candidates fully, but thirteen were considered</text>
</svg>

**Bayesian optimization** builds a model of which regions look promising from
the trials so far, and samples where it expects improvement. It is the most
sample efficient of the four and the slowest to decide each next step, so it
pays off when a single trial is expensive.

Start with random search. Move to Hyperband when each trial is slow.

## Running a search

```python
tuner = kt.RandomSearch(
    build_model,
    objective=kt.Objective("val_accuracy", "max"),
    max_trials=12,
    seed=0,
    directory="tuning",
    project_name="fashion",
)

tuner.search(X_train, y_train, epochs=15, batch_size=64,
             validation_data=(X_val, y_val))

best_hp = tuner.get_best_hyperparameters(1)[0]
print(best_hp.values)
```

Running that on 1500 Fashion-MNIST images with 500 held back for validation:

| Rank | units | dropout | learning rate | val accuracy |
| --- | --- | --- | --- | --- |
| 1 | 512 | 0.2 | 0.00066 | 0.8520 |
| 2 | 448 | 0.4 | 0.00150 | 0.8520 |
| 3 | 64 | 0.0 | 0.00086 | 0.8480 |
| 4 | 128 | 0.2 | 0.00195 | 0.8460 |
| 5 | 384 | 0.4 | 0.00218 | 0.8460 |
| 8 | 128 | 0.0 | 0.00271 | 0.8400 |
| 11 | 64 | 0.0 | 0.00019 | 0.8000 |
| 12 | 64 | 0.4 | 0.00020 | 0.7540 |

The obvious move is to take row one and ship it. Do not.

## How much of that table is real

The validation set has 500 images. An accuracy measured on 500 examples is an
estimate, and estimates have error bars.

For an accuracy near 0.85 on 500 examples, the standard error is

$$\sqrt{\frac{0.85 \times 0.15}{500}} = 0.016$$

That is 1.6 percentage points, for a single measurement. Comparing two
measurements compounds it, so two trials need to differ by roughly
$1.96 \times 1.6 \times \sqrt{2} = 4.4$ points before you can say one is
genuinely better.

<svg viewBox="0 0 680 266" role="img" aria-labelledby="d3-title d3-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d3-title">Validation accuracy of twelve trials against the noise threshold</title>
<desc id="d3-desc">Twelve bars showing validation accuracy from 0.852 down to 0.754. A shaded band covers everything within statistical noise of the best score, and ten of the twelve bars fall inside it. Only the last two are clearly worse.</desc>
<rect x="70" y="50" width="560" height="60" fill="var(--h-cherry)" opacity="0.07"/>
<line x1="70" y1="110" x2="630" y2="110" stroke="var(--h-cherry)" stroke-width="1.6" stroke-dasharray="5 4"/>
<rect x="74.0" y="73.3" width="38.7" height="126.7" rx="2" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="120.7" y="73.3" width="38.7" height="126.7" rx="2" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="167.3" y="76.7" width="38.7" height="123.3" rx="2" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="214.0" y="78.3" width="38.7" height="121.7" rx="2" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="260.7" y="78.3" width="38.7" height="121.7" rx="2" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="307.3" y="78.3" width="38.7" height="121.7" rx="2" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="354.0" y="78.3" width="38.7" height="121.7" rx="2" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="400.7" y="83.3" width="38.7" height="116.7" rx="2" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="447.3" y="95.0" width="38.7" height="105.0" rx="2" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="494.0" y="96.7" width="38.7" height="103.3" rx="2" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="540.7" y="116.7" width="38.7" height="83.3" rx="2" fill="var(--h-steel)" opacity="0.5"/>
<rect x="587.3" y="155.0" width="38.7" height="45.0" rx="2" fill="var(--h-steel)" opacity="0.5"/>
<line x1="70" y1="200" x2="630" y2="200" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="70" y1="45" x2="70" y2="206" stroke="var(--h-steel)" stroke-width="1.4"/>
<text x="62" y="204" text-anchor="end" font-size="11" fill="var(--h-space)">0.70</text>
<text x="62" y="162" text-anchor="end" font-size="11" fill="var(--h-space)">0.75</text>
<text x="62" y="120" text-anchor="end" font-size="11" fill="var(--h-space)">0.80</text>
<text x="62" y="79" text-anchor="end" font-size="11" fill="var(--h-space)">0.85</text>
<text x="350" y="222" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-space)">trials, ranked by validation accuracy</text>
<text x="350" y="40" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--h-cherry)">everything in this band is a statistical tie with the best</text>
<text x="350" y="248" text-anchor="middle" font-size="11" fill="var(--h-space)">ten of twelve trials are inside it. only the last two are genuinely worse.</text>
</svg>

**Ten of the twelve trials are statistically tied.** The search did not find a
winner. It found a large region of settings that all work, and two that do not.

This is not a flaw in Keras Tuner. It is what a small validation set can tell
you, and the tuner reports its ranking without comment because it has no way to
know how much of that ranking is noise. You do.

!!! danger "The tuner's top pick lost on the test set"

    Each of the top three configurations was retrained on all 2000 images,
    three times with different seeds, and measured on the real 10,000-image
    test set.

    | Configuration | Validation rank | Test accuracy |
    | --- | --- | --- |
    | 512 units, dropout 0.2, lr 0.00066 | 1st | 0.8030 |
    | 448 units, dropout 0.4, lr 0.00150 | 2nd | **0.8103** |
    | 64 units, dropout 0.0, lr 0.00086 | 3rd | 0.8020 |
    | 512 units, dropout 0.5, lr 0.001, chosen by hand on page 6 | not in search | 0.8093 |

    The trial that won the search came last of the three on test. The
    hand-picked configuration from the previous page matched the second-place
    trial and beat the first.

    Picking the single highest row out of a noisy table is choosing the trial
    that got luckiest on your validation set. That is a real and well known
    effect, and it is worth more to you than any tuning library.

## So what do you do with the results

**Look at the region, not the row.** Of the ten tied trials, learning rates
between roughly 0.0005 and 0.002 appear repeatedly, and both small and large
widths appear. That tells you the learning rate band matters and the width
mostly does not, which is far more useful than one winning triple.

**Make the validation set bigger** if you can. The 4.4 point threshold above
falls to about 1.4 points with 5000 validation images. Most of the uncertainty
here came from using 500.

**Repeat the promising ones with different seeds.** Three runs of a candidate
tell you more than one run each of three candidates, once you are inside the
tied region. The test column above is an average of three seeds for exactly
that reason.

**Prefer the simpler model when scores tie.** Between 512 units and 64 units at
the same validation accuracy, take 64. It trains faster, it needs less data,
and if the two really are equal you have gained everything and lost nothing.

## Choose on validation, never on test

Every trial above was scored on the validation set, and the test set was
touched once, at the very end, to produce a single honest number.

If you tune against the test set, you have no test set. You will have chosen
whichever configuration happened to suit those particular 10,000 images, your
reported accuracy will be optimistic, and nothing will warn you. Page four
already showed a mild version of this, where validation accuracy finished at
0.9000 and test accuracy at 0.8667. Twelve trials of selection makes that gap
much wider.

## When to stop

Sooner than feels satisfying.

Stop when the top handful of trials are within noise of each other, because at
that point more trials only find more noise. Stop when the remaining gain is
smaller than the gain from better data, which is nearly always. And stop before
the search has consumed the time you needed for the writing up, since a 0.3
point improvement nobody can explain is worth less than a result you can
defend.

## What to take from this page

Hyperparameters cannot be learned by gradient descent, so they have to be
searched. Random search beats grid search for the same budget because it tests
more distinct values of whichever parameter turns out to matter.

A validation score is an estimate with an error bar. Work out that error bar
before you read a ranking. On 500 examples it was 1.6 points, which made ten of
twelve trials indistinguishable.

Do not ship the top row. Find the region that works, prefer the simpler model
inside it, confirm with repeated seeds, and keep the test set untouched until
the end.

<div class="grid cards" markdown>

-   **Next**

    ---

    Everything in this block, turned into a procedure for when a model will
    not behave.

    [When a model will not learn](error-analysis.md)

-   **Back one step**

    ---

    The dropout and L2 settings this page was searching over.

    [Regularization](regularization.md)

-   **Worth re-reading**

    ---

    Sampling, estimates and why a number from 500 examples carries an error
    bar.

    [Probability](../t1-maths-tools/probability.md)

</div>
