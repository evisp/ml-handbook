# From classification to a neuron

<span class="badge">50 minutes</span>
<span class="badge">Needs: Classification, Linear Models</span>

A neural network is not a new kind of model. It is logistic regression,
repeated and stacked. If you can write down logistic regression, and you did
that in trimester one, then you already hold the central idea and most of what
follows is bookkeeping.

This page makes that claim exactly. Then it shows the one thing a single unit
cannot do, which is the reason networks have more than one.

## Where you already are

Three words from trimester one, because the rest of the page leans on them.

A **model** is something that takes input and produces output, with internal
numbers that you adjust until the output is useful. In **supervised learning**
you adjust those numbers by showing the model inputs whose correct answers you
already know, and correcting it when it is wrong. A **prediction** is what
comes out when you give the trained model an input it has not seen.

Nothing on this page changes any of that. What changes is how much of it you
are willing to stack.

## Logistic regression, one more time

You used logistic regression to decide whether something belonged to one class
or the other. It works in two steps.

First it adds up the inputs, each multiplied by its own number, plus a constant:

$$z = w_1x_1 + w_2x_2 + w_3x_3 + b$$

Then it squashes that result into the range 0 to 1, so you can read it as a
probability:

$$\hat{y} = \sigma(z)$$

In code, with three features:

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = np.array([2.0, 3.0, 1.0])       # one example, three features
w = np.array([0.5, -0.25, 0.75])    # one weight per feature
b = 0.25                            # one bias for the whole model

z = np.dot(w, x) + b
y_hat = sigmoid(z)

print(z)        # 1.25
print(y_hat)    # 0.7772998611746911
```

The model says this example belongs to the positive class with probability
0.78. Change the weights and the answer changes. Training is the process of
finding weights that make these answers right more often, and you already know
how that works.

## The same thing, drawn differently

Here is the whole model written as an equation, and the whole model drawn as a
picture. They are the same object.

<svg viewBox="0 0 680 250" role="img" aria-labelledby="d1-title d1-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d1-title">Logistic regression drawn as a neuron</title>
<desc id="d1-desc">On the left, two lines of algebra: z equals a weighted sum of three inputs plus a bias, then y-hat equals sigmoid of z. On the right, the same model drawn as three input circles whose connections carry the weights into a single unit, which sums and then applies sigmoid to produce a prediction.</desc>
<text x="24" y="30" font-size="12" font-weight="700" fill="var(--h-space)">WHAT YOU WROTE IN TRIMESTER 1</text>
<text x="24" y="94" font-size="17" fill="var(--md-default-fg-color)">z = w₁x₁ + w₂x₂ + w₃x₃ + b</text>
<text x="24" y="136" font-size="17" fill="var(--md-default-fg-color)">ŷ = σ(z)</text>
<text x="24" y="198" font-size="13" fill="var(--h-space)">Two steps: add everything up,</text>
<text x="24" y="218" font-size="13" fill="var(--h-space)">then squash the answer.</text>
<line x1="320" y1="20" x2="320" y2="232" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="4 4"/>
<text x="352" y="30" font-size="12" font-weight="700" fill="var(--h-space)">THE SAME MODEL, DRAWN</text>
<circle cx="392" cy="78" r="18" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="392" y="78" dy="0.36em" text-anchor="middle" font-size="13" fill="var(--md-default-fg-color)">x₁</text>
<circle cx="392" cy="133" r="18" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="392" y="133" dy="0.36em" text-anchor="middle" font-size="13" fill="var(--md-default-fg-color)">x₂</text>
<circle cx="392" cy="188" r="18" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="392" y="188" dy="0.36em" text-anchor="middle" font-size="13" fill="var(--md-default-fg-color)">x₃</text>
<line x1="410" y1="78" x2="516" y2="124" stroke="var(--h-steel)" stroke-width="1.6"/>
<line x1="410" y1="133" x2="516" y2="133" stroke="var(--h-steel)" stroke-width="1.6"/>
<line x1="410" y1="188" x2="516" y2="142" stroke="var(--h-steel)" stroke-width="1.6"/>
<text x="456" y="92" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-cherry)">w₁</text>
<text x="456" y="126" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-cherry)">w₂</text>
<text x="456" y="180" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-cherry)">w₃</text>
<rect x="518" y="108" width="84" height="50" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<line x1="560" y1="108" x2="560" y2="158" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="539" y="133" dy="0.36em" text-anchor="middle" font-size="16" fill="var(--md-default-fg-color)">Σ</text>
<text x="581" y="133" dy="0.36em" text-anchor="middle" font-size="16" fill="var(--md-default-fg-color)">σ</text>
<line x1="560" y1="198" x2="560" y2="160" stroke="var(--h-steel)" stroke-width="1.6"/>
<text x="560" y="216" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-cherry)">b</text>
<line x1="602" y1="133" x2="642" y2="133" stroke="var(--h-steel)" stroke-width="1.6"/>
<text x="658" y="133" dy="0.36em" text-anchor="middle" font-size="15" fill="var(--md-default-fg-color)">ŷ</text>
<text x="352" y="228" font-size="13" fill="var(--h-space)">One node. Nothing new has happened yet.</text>
</svg>

Read the picture from left to right. Each input arrives on its own line. Each
line carries a weight, which is the number that input gets multiplied by. Inside
the box, everything is added together along with the bias, and then the sum is
squashed. What comes out is the prediction.

That is a **node**. People also call it a unit, or a neuron. All three words
mean the picture above, which means they mean logistic regression.

## The vocabulary changes, the maths does not

Deep learning renamed several things you already use. The names are worth
learning because every paper and every library uses them, but there is no new
mathematics hiding behind any of them.

| In trimester 1 you called it | Here it is called |
| --- | --- |
| coefficient | weight |
| intercept | bias |
| the logistic function | the activation function |
| the whole model | a node, a unit, or a neuron |

The last row is the one to sit with for a moment. The entire model you spent a
week on in trimester one is, in this block, one circle in a diagram.

## Sigmoid, properly

Sigmoid is the squashing step. It takes any number at all, from minus a million
to plus a million, and returns something between 0 and 1.

<svg viewBox="0 0 680 270" role="img" aria-labelledby="d2-title d2-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d2-title">The sigmoid curve</title>
<desc id="d2-desc">An S-shaped curve rising from 0 on the left to 1 on the right, crossing 0.5 at z equals zero. The regions beyond z equals minus three and z equals three are shaded to show where the curve is almost flat and its slope is close to zero.</desc>
<text x="24" y="26" font-size="14" fill="var(--md-default-fg-color)">σ(z) = 1 / (1 + exp(-z))</text>
<rect x="60" y="40" width="140" height="180" fill="var(--h-cherry)" opacity="0.07"/>
<rect x="480" y="40" width="140" height="180" fill="var(--h-cherry)" opacity="0.07"/>
<line x1="50" y1="220" x2="648" y2="220" stroke="var(--h-steel)" stroke-width="1.5"/>
<line x1="340" y1="34" x2="340" y2="236" stroke="var(--h-steel)" stroke-width="1.5"/>
<line x1="50" y1="130" x2="648" y2="130" stroke="var(--h-surface-line)" stroke-width="1.2" stroke-dasharray="4 4"/>
<text x="332" y="46" text-anchor="end" font-size="12" fill="var(--h-space)">1</text>
<text x="332" y="126" text-anchor="end" font-size="12" fill="var(--h-space)">0.5</text>
<text x="332" y="236" text-anchor="end" font-size="12" fill="var(--h-space)">0</text>
<text x="60" y="252" text-anchor="middle" font-size="12" fill="var(--h-space)">-6</text>
<text x="200" y="252" text-anchor="middle" font-size="12" fill="var(--h-space)">-3</text>
<text x="344" y="252" font-size="12" fill="var(--h-space)">0</text>
<text x="480" y="252" text-anchor="middle" font-size="12" fill="var(--h-space)">3</text>
<text x="620" y="252" text-anchor="middle" font-size="12" fill="var(--h-space)">6</text>
<text x="664" y="224" text-anchor="end" font-size="12" font-style="italic" fill="var(--h-space)">z</text>
<polyline points="60.0,219.6 83.3,219.3 106.7,218.8 130.0,218.0 153.3,216.8 176.7,214.7 200.0,211.5 223.3,206.3 246.7,198.5 270.0,187.2 293.3,171.6 316.7,152.0 340.0,130.0 363.3,108.0 386.7,88.4 410.0,72.8 433.3,61.5 456.7,53.7 480.0,48.5 503.3,45.3 526.7,43.2 550.0,42.0 573.3,41.2 596.7,40.7 620.0,40.4" fill="none" stroke="var(--h-cherry)" stroke-width="2.6"/>
<circle cx="340" cy="130" r="4.5" fill="var(--h-cherry)"/>
<text x="246" y="100" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-cherry)">σ(0) = 0.5</text>
<line x1="268" y1="106" x2="332" y2="126" stroke="var(--h-cherry)" stroke-width="1.2"/>
<text x="130" y="112" text-anchor="middle" font-size="12" fill="var(--h-space)">almost flat</text>
<text x="130" y="130" text-anchor="middle" font-size="12" fill="var(--h-space)">slope near zero</text>
<text x="550" y="152" text-anchor="middle" font-size="12" fill="var(--h-space)">almost flat</text>
<text x="550" y="170" text-anchor="middle" font-size="12" fill="var(--h-space)">slope near zero</text>
</svg>

Three things to notice, and the third one will cost you time later if you skip
it now.

It is smooth, so small changes in the weights produce small changes in the
output. It passes through 0.5 at zero, so a sum of exactly zero means the model
is undecided. And it flattens at both ends.

That flatness is the part worth remembering. On page three you will see that
learning depends on the slope of this curve, because the slope is what tells
each weight which way to move. At $z = 0$ the slope is 0.25. At $z = 6$ it is
0.0025, which is about a hundred times smaller. A node whose sum has drifted
far from zero has almost stopped learning, and it will not obviously look
broken when it happens.

!!! note "Why this one"

    Sigmoid is here because it is the function logistic regression already
    used, so nothing new was introduced. On the next page you will meet two
    others that work better inside a network, and the reason they are better is
    exactly the flatness problem above.

## One node draws one straight line

A node decides by asking whether $z$ is above or below zero. Everything above
is one class, everything below is the other. But $z$ is a weighted sum of the
inputs, and setting a weighted sum equal to zero gives you a straight line.
With three inputs it gives a flat plane, and with more it gives the
higher dimensional version of the same flat thing.

So a single node can separate data that a straight line can separate, and
nothing else. Sometimes that is plenty.

<svg viewBox="0 0 680 300" role="img" aria-labelledby="d3-title d3-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d3-title">Data a single node can separate, and data it cannot</title>
<desc id="d3-desc">Two panels. On the left, two groups of points that one straight line divides cleanly. On the right, the XOR pattern, where the two groups sit on opposite diagonal corners, and three attempted dividing lines all fail.</desc>
<text x="24" y="34" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">One node can do this</text>
<rect x="24" y="52" width="296" height="214" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<line x1="44" y1="250" x2="304" y2="96" stroke="var(--h-cherry)" stroke-width="2.4"/>
<circle cx="74" cy="104" r="6" fill="var(--h-cherry)"/>
<circle cx="106" cy="130" r="6" fill="var(--h-cherry)"/>
<circle cx="140" cy="98" r="6" fill="var(--h-cherry)"/>
<circle cx="88" cy="150" r="6" fill="var(--h-cherry)"/>
<circle cx="120" cy="166" r="6" fill="var(--h-cherry)"/>
<circle cx="230" cy="230" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<circle cx="262" cy="202" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<circle cx="292" cy="238" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<circle cx="244" cy="180" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<circle cx="276" cy="170" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<text x="360" y="34" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">One node cannot do this</text>
<rect x="360" y="52" width="296" height="214" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<line x1="508" y1="62" x2="508" y2="256" stroke="var(--h-steel)" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.65"/>
<line x1="370" y1="159" x2="646" y2="159" stroke="var(--h-steel)" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.65"/>
<line x1="372" y1="248" x2="644" y2="74" stroke="var(--h-steel)" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.65"/>
<circle cx="400" cy="96" r="6" fill="var(--h-cherry)"/>
<circle cx="424" cy="112" r="6" fill="var(--h-cherry)"/>
<circle cx="406" cy="124" r="6" fill="var(--h-cherry)"/>
<circle cx="596" cy="210" r="6" fill="var(--h-cherry)"/>
<circle cx="620" cy="226" r="6" fill="var(--h-cherry)"/>
<circle cx="602" cy="238" r="6" fill="var(--h-cherry)"/>
<circle cx="596" cy="96" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<circle cx="620" cy="112" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<circle cx="602" cy="124" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<circle cx="400" cy="210" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<circle cx="424" cy="226" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<circle cx="406" cy="238" r="6" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="2"/>
<text x="508" y="288" text-anchor="middle" font-size="12" fill="var(--h-space)">no straight line puts the filled points on one side</text>
<text x="172" y="288" text-anchor="middle" font-size="12" fill="var(--h-space)">one line is enough</text>
</svg>

## XOR, and why it mattered

The pattern on the right has a name. It is XOR, and it is the smallest problem
that defeats a single node.

| x₁ | x₂ | y |
| --- | --- | --- |
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

The answer is 1 when the two inputs differ, and 0 when they agree. Try to draw
one straight line that puts both 1s on one side and both 0s on the other. You
cannot, and no choice of weights and bias will find one, because no such line
exists.

The fix is not a cleverer line. The fix is more nodes. One node can learn
"$x_1$ or $x_2$". Another can learn "not both". A third node, reading the
output of those two instead of reading the data, combines them into the answer.
Three nodes in two stages solve what one node could never solve, and this is
the entire reason the rest of this block exists.

!!! info "A decade of consequences"

    In 1969 Minsky and Papert pointed out this limit in print. The argument was
    correct and it was also widely read as showing that the whole approach was
    a dead end, which it was not. Funding and interest collapsed for years. The
    answer, stacking units in layers, was already understood by then. What was
    missing was a practical way to train the stack, and that is backpropagation,
    which you will write yourself on page three.

## So that is a layer

Put several nodes side by side, each looking at the same inputs but each with
its own weights, and you have a **layer**.

<svg viewBox="0 0 680 236" role="img" aria-labelledby="d4-title d4-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d4-title">From one node to a layer</title>
<desc id="d4-desc">On the left, two inputs feeding a single node. An arrow leads to the right, where the same two inputs feed three separate nodes, each with its own connections. The group of three is labelled a layer.</desc>
<circle cx="62" cy="82" r="16" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="62" y="82" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--md-default-fg-color)">x₁</text>
<circle cx="62" cy="152" r="16" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="62" y="152" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--md-default-fg-color)">x₂</text>
<line x1="78" y1="82" x2="152" y2="110" stroke="var(--h-steel)" stroke-width="1.6"/>
<line x1="78" y1="152" x2="152" y2="124" stroke="var(--h-steel)" stroke-width="1.6"/>
<circle cx="174" cy="117" r="22" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="174" y="206" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">one node</text>
<line x1="248" y1="117" x2="302" y2="117" stroke="var(--h-steel)" stroke-width="2"/>
<polygon points="310,117 298,111 298,123" fill="var(--h-steel)"/>
<text x="279" y="100" text-anchor="middle" font-size="12" fill="var(--h-space)">add units</text>
<circle cx="392" cy="82" r="16" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="392" y="82" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--md-default-fg-color)">x₁</text>
<circle cx="392" cy="152" r="16" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="392" y="152" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--md-default-fg-color)">x₂</text>
<line x1="408" y1="82" x2="518" y2="62" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="408" y1="82" x2="518" y2="117" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="408" y1="82" x2="518" y2="170" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="408" y1="152" x2="518" y2="64" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="408" y1="152" x2="518" y2="119" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="408" y1="152" x2="518" y2="172" stroke="var(--h-steel)" stroke-width="1.4"/>
<circle cx="540" cy="62" r="22" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="540" cy="117" r="22" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="540" cy="172" r="22" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<rect x="508" y="32" width="64" height="170" rx="12" fill="none" stroke="var(--h-cherry)" stroke-width="1.4" stroke-dasharray="5 4" opacity="0.6"/>
<text x="540" y="226" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">a layer</text>
</svg>

Every node in that layer sees the same inputs. Because each one holds different
weights, each one learns to notice something different. One might respond to
large values of $x_1$, another to the two inputs disagreeing. Nobody tells them
which job to take. They are pushed apart by training, and page three explains
the mechanism.

A layer that sits between the input and the final answer is called a **hidden
layer**. Hidden is a modest word for it. It means only that its values never
appear in your data: you see what goes into the network and what comes out, and
the values in between are the network's own working. You will build one on the
next page.

## What to take from this page

A node is logistic regression. A layer is several of them looking at the same
inputs. A network is layers feeding into layers.

One node can only draw a straight boundary, which is why networks need more
than one. And sigmoid goes flat at its ends, which is a problem you have not
met yet but will.

<div class="grid cards" markdown>

-   **Next**

    ---

    Stack the layers, get the shapes right, and push data all the way
    through.

    [Building a network](forward.md)

-   **Worth re-reading first**

    ---

    If the logistic regression section felt thin, the original treatment is
    one click away.

    [Classification](../t1-models/classification.md)

-   **Where this is going**

    ---

    The slope problem, the chain rule, and the algorithm that trains the
    whole stack.

    [How a network learns](backprop.md)

</div>
