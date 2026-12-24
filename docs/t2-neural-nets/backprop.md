# How a network learns

<span class="badge">95 minutes</span>
<span class="badge">Needs: Building a network</span>

The network from the last page produces predictions. It has no idea whether
they are any good, and no way to improve them. Every weight is exactly where
random initialization left it.

This page closes that gap. You will measure how wrong the network is, work out
how each individual weight contributed to being wrong, and nudge every one of
them in the direction that helps. Do that a few thousand times and the network
learns.

This is the hardest page in the block and the one worth the most. Write
backpropagation once by hand and you will never again wonder what `.fit()` is
doing.

!!! note "The maths you need"

    One idea: a derivative tells you how much one quantity changes when
    another one moves a little. One rule: if $a$ affects $b$ and $b$ affects
    $c$, then the effect of $a$ on $c$ is the product of the two. That is the
    chain rule, and the computation graph section below builds it up from a
    worked example you can check by hand. You do not need to have studied
    calculus formally to follow this page.

## Measuring how wrong

The network outputs a probability for each class. The data says which class was
correct. We need a single number that is small when those agree and large when
they do not.

Two words get used for this and students mix them constantly, so here is the
distinction plainly.

**Loss** is the error on one example. **Cost** is the average loss over all the
examples you are currently looking at. Same formula, different scope. When
somebody says "the loss went down" they usually mean the cost, and the context
makes it harmless, but when you are writing the code the difference decides
whether you divide by `m`.

## Cross-entropy

For classification, the natural measure is **cross-entropy**. For one example
it is

$$L = -\sum_i y_i \log(\hat{y}_i)$$

where $y$ is the one-hot answer and $\hat{y}$ is what softmax produced. Because
$y$ is one-hot, every term is zero except the one for the correct class. So the
whole expression collapses to something simple:

$$L = -\log(\text{the probability the model gave the correct class})$$

That is the entire loss function. If the model gave the right answer a
probability of 1, the loss is 0. As that probability falls towards zero, the
loss climbs without limit.

<svg viewBox="0 0 680 262" role="img" aria-labelledby="d1-title d1-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d1-title">Cross-entropy loss against the probability given to the correct class</title>
<desc id="d1-desc">A curve falling steeply from the top left to the bottom right. When the model gives the correct class a probability near zero the loss is very large. At a probability of 0.5 the loss is 0.69. At a probability of 1 the loss is zero.</desc>
<text x="24" y="26" font-size="13" fill="var(--md-default-fg-color)">L = -log(probability given to the correct class)</text>
<line x1="60" y1="210" x2="645" y2="210" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="60" y1="36" x2="60" y2="218" stroke="var(--h-steel)" stroke-width="1.4"/>
<line x1="60" y1="167.5" x2="645" y2="167.5" stroke="var(--h-surface-line)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="60" y1="125" x2="645" y2="125" stroke="var(--h-surface-line)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="60" y1="82.5" x2="645" y2="82.5" stroke="var(--h-surface-line)" stroke-width="1" stroke-dasharray="3 4"/>
<text x="52" y="214" text-anchor="end" font-size="11" fill="var(--h-space)">0</text>
<text x="52" y="171" text-anchor="end" font-size="11" fill="var(--h-space)">1</text>
<text x="52" y="129" text-anchor="end" font-size="11" fill="var(--h-space)">2</text>
<text x="52" y="86" text-anchor="end" font-size="11" fill="var(--h-space)">3</text>
<text x="52" y="44" text-anchor="end" font-size="11" fill="var(--h-space)">4</text>
<text x="20" y="128" font-size="11" font-weight="700" fill="var(--h-space)">loss</text>
<polyline points="60.0,43.7 79.3,85.3 98.6,105.9 118.0,119.8 137.3,130.2 156.6,138.5 175.9,145.5 195.3,151.5 214.6,156.8 233.9,161.4 253.2,165.6 272.5,169.5 291.9,173.0 311.2,176.2 330.5,179.3 349.8,182.1 369.2,184.7 388.5,187.2 407.8,189.5 427.1,191.8 446.4,193.9 465.8,195.9 485.1,197.8 504.4,199.7 523.7,201.4 543.1,203.1 562.4,204.7 581.7,206.3 601.0,207.8 620.3,209.3 630.0,210.0" fill="none" stroke="var(--h-cherry)" stroke-width="2.6"/>
<circle cx="106.5" cy="112.1" r="4.5" fill="var(--h-cherry)"/>
<text x="124" y="100" font-size="11" fill="var(--h-space)">p = 0.1, loss 2.30</text>
<circle cx="339.2" cy="180.5" r="4.5" fill="var(--h-cherry)"/>
<text x="352" y="172" font-size="11" fill="var(--h-space)">p = 0.5, loss 0.69</text>
<circle cx="571.8" cy="205.5" r="4.5" fill="var(--h-cherry)"/>
<text x="560" y="194" text-anchor="middle" font-size="11" fill="var(--h-space)">p = 0.9, loss 0.11</text>
<text x="60" y="236" text-anchor="middle" font-size="11" fill="var(--h-space)">0</text>
<text x="339" y="236" text-anchor="middle" font-size="11" fill="var(--h-space)">0.5</text>
<text x="630" y="236" text-anchor="middle" font-size="11" fill="var(--h-space)">1</text>
<text x="352" y="256" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-space)">probability the model gave the correct class</text>
</svg>

The shape of that curve is the point. Being a bit wrong is cheap. Being
confidently wrong is enormously expensive, because the curve goes to infinity
as the probability goes to zero. Cross-entropy punishes false confidence much
harder than squared error would, which is exactly the behaviour you want from a
classifier.

In code, over a whole batch:

```python
def cost(A2, Y):
    """A2 and Y are both (n_classes, m). Y is one-hot."""
    m = Y.shape[1]
    return -np.sum(Y * np.log(A2 + 1e-12)) / m
```

The `1e-12` stops `log(0)` from returning negative infinity when the model is
catastrophically confident and wrong. It is a guard rail, not mathematics.

!!! tip "A sanity check you can use immediately"

    Before training, a network with $k$ classes outputs roughly $1/k$ for
    everything, so its cost should start near $\log k$. For three classes that
    is $\log 3 = 1.0986$. The network below starts at 1.0961.

    If your starting cost is far from $\log k$, something is wrong with your
    initialization, your labels, or your softmax, and no amount of training
    will repair it.

## Gradient descent, again

You met gradient descent in trimester one. Nothing about it changes here except
the number of things it adjusts.

The cost depends on every weight in the network. For any one weight, the
derivative of the cost with respect to that weight tells you which way the cost
moves when the weight increases. If the derivative is positive, increasing the
weight makes things worse, so decrease it. If negative, increase it. The size
of the step is the derivative multiplied by the learning rate.

$$w \leftarrow w - \alpha \frac{\partial J}{\partial w}$$

One line, applied to every weight and every bias, over and over. The only
difficult part is getting $\partial J / \partial w$ for a weight that sits two
layers away from the output and affects the answer only indirectly. That is
what backpropagation computes.

## The computation graph

Before touching the network, here is the whole idea on something small enough
to check by hand.

Take $e = (ab + 1)^2$ with $a = 2$ and $b = 3$. Break it into single steps:
$c = ab$, then $d = c + 1$, then $e = d^2$.

<svg viewBox="0 0 680 286" role="img" aria-labelledby="d2-title d2-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d2-title">A computation graph with a forward and a backward pass</title>
<desc id="d2-desc">Inputs a equals 2 and b equals 3 flow right into a multiply node giving c equals 6, then an add one node giving d equals 7, then a square node giving e equals 49. Below, arrows run right to left carrying derivatives: the derivative of e with respect to d is 14, with respect to c is 14, with respect to a is 42 and with respect to b is 28.</desc>
<text x="24" y="26" font-size="12" font-weight="700" fill="var(--h-space)">FORWARD: VALUES MOVE RIGHT</text>
<circle cx="66" cy="76" r="22" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="66" y="76" dy="0.36em" text-anchor="middle" font-size="13" fill="var(--md-default-fg-color)">a=2</text>
<circle cx="66" cy="146" r="22" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="66" y="146" dy="0.36em" text-anchor="middle" font-size="13" fill="var(--md-default-fg-color)">b=3</text>
<line x1="88" y1="76" x2="172" y2="100" stroke="var(--h-steel)" stroke-width="1.6"/>
<line x1="88" y1="146" x2="172" y2="122" stroke="var(--h-steel)" stroke-width="1.6"/>
<rect x="174" y="88" width="72" height="46" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="210" y="105" dy="0.36em" text-anchor="middle" font-size="14" fill="var(--md-default-fg-color)">×</text>
<text x="210" y="124" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">c = 6</text>
<line x1="248" y1="111" x2="326" y2="111" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="334,111 322,105 322,117" fill="var(--h-steel)"/>
<rect x="336" y="88" width="72" height="46" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="372" y="105" dy="0.36em" text-anchor="middle" font-size="13" fill="var(--md-default-fg-color)">+ 1</text>
<text x="372" y="124" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">d = 7</text>
<line x1="410" y1="111" x2="488" y2="111" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="496,111 484,105 484,117" fill="var(--h-steel)"/>
<rect x="498" y="88" width="72" height="46" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="534" y="105" dy="0.36em" text-anchor="middle" font-size="13" fill="var(--md-default-fg-color)">square</text>
<text x="534" y="124" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">e = 49</text>
<line x1="572" y1="111" x2="618" y2="111" stroke="var(--h-steel)" stroke-width="1.6"/>
<text x="640" y="111" dy="0.36em" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">e</text>
<text x="24" y="196" font-size="12" font-weight="700" fill="var(--h-cherry)">BACKWARD: DERIVATIVES MOVE LEFT</text>
<line x1="618" y1="226" x2="574" y2="226" stroke="var(--h-cherry)" stroke-width="1.8"/>
<polygon points="566,226 578,220 578,232" fill="var(--h-cherry)"/>
<text x="596" y="248" text-anchor="middle" font-size="11" fill="var(--h-cherry)">1</text>
<line x1="564" y1="226" x2="416" y2="226" stroke="var(--h-cherry)" stroke-width="1.8"/>
<polygon points="408,226 420,220 420,232" fill="var(--h-cherry)"/>
<text x="490" y="248" text-anchor="middle" font-size="11" fill="var(--h-cherry)">∂e/∂d = 2d = 14</text>
<line x1="406" y1="226" x2="254" y2="226" stroke="var(--h-cherry)" stroke-width="1.8"/>
<polygon points="246,226 258,220 258,232" fill="var(--h-cherry)"/>
<text x="330" y="248" text-anchor="middle" font-size="11" fill="var(--h-cherry)">∂e/∂c = 14 × 1 = 14</text>
<line x1="244" y1="226" x2="104" y2="226" stroke="var(--h-cherry)" stroke-width="1.8"/>
<polygon points="96,226 108,220 108,232" fill="var(--h-cherry)"/>
<text x="172" y="248" text-anchor="middle" font-size="11" fill="var(--h-cherry)">∂e/∂a = 14 × b = 42</text>
<text x="172" y="266" text-anchor="middle" font-size="11" fill="var(--h-cherry)">∂e/∂b = 14 × a = 28</text>
</svg>

Going forward, you compute values. Going backward, you compute derivatives, and
each step only needs two things: the derivative that arrived from the right,
and the local derivative of its own little operation. Multiply them together
and pass the result further left. That is the chain rule, and that is all
backpropagation is.

Check it by hand. $e = (ab+1)^2$, so $\partial e / \partial a = 2(ab+1)b =
2 \times 7 \times 3 = 42$. The graph gave 42. Nobody had to differentiate the
whole expression at once, which is the entire reason this works for networks
with millions of parameters.

## Backpropagation through the network

The network is the same picture with bigger boxes. Here is the backward pass
laid over the forward pass from the previous page.

<svg viewBox="0 0 680 250" role="img" aria-labelledby="d3-title d3-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d3-title">Forward and backward through a 4-5-3 network</title>
<desc id="d3-desc">A row of five boxes: X, Z1, A1, Z2, A2. Grey arrows above run left to right for the forward pass. Red arrows below run right to left for the backward pass, labelled dZ2 equals A2 minus Y, then dA1, then dZ1, with the weight gradients dW2 and dW1 branching off.</desc>
<rect x="18" y="86" width="86" height="50" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="61" y="105" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">X</text>
<text x="61" y="123" text-anchor="middle" font-size="11" fill="var(--h-space)">(4, m)</text>
<rect x="160" y="86" width="86" height="50" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="203" y="105" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">Z1</text>
<text x="203" y="123" text-anchor="middle" font-size="11" fill="var(--h-space)">(5, m)</text>
<rect x="302" y="86" width="86" height="50" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="345" y="105" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">A1</text>
<text x="345" y="123" text-anchor="middle" font-size="11" fill="var(--h-space)">(5, m)</text>
<rect x="444" y="86" width="86" height="50" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="487" y="105" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">Z2</text>
<text x="487" y="123" text-anchor="middle" font-size="11" fill="var(--h-space)">(3, m)</text>
<rect x="586" y="86" width="76" height="50" rx="8" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="624" y="105" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">A2</text>
<text x="624" y="123" text-anchor="middle" font-size="11" fill="var(--h-space)">(3, m)</text>
<line x1="106" y1="72" x2="150" y2="72" stroke="var(--h-steel)" stroke-width="1.5"/>
<polygon points="158,72 146,66 146,78" fill="var(--h-steel)"/>
<text x="131" y="60" text-anchor="middle" font-size="10" fill="var(--h-space)">W1</text>
<line x1="248" y1="72" x2="292" y2="72" stroke="var(--h-steel)" stroke-width="1.5"/>
<polygon points="300,72 288,66 288,78" fill="var(--h-steel)"/>
<text x="273" y="60" text-anchor="middle" font-size="10" fill="var(--h-space)">tanh</text>
<line x1="390" y1="72" x2="434" y2="72" stroke="var(--h-steel)" stroke-width="1.5"/>
<polygon points="442,72 430,66 430,78" fill="var(--h-steel)"/>
<text x="415" y="60" text-anchor="middle" font-size="10" fill="var(--h-space)">W2</text>
<line x1="532" y1="72" x2="576" y2="72" stroke="var(--h-steel)" stroke-width="1.5"/>
<polygon points="584,72 572,66 572,78" fill="var(--h-steel)"/>
<text x="557" y="60" text-anchor="middle" font-size="10" fill="var(--h-space)">softmax</text>
<text x="340" y="38" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-space)">FORWARD</text>
<line x1="576" y1="156" x2="534" y2="156" stroke="var(--h-cherry)" stroke-width="1.8"/>
<polygon points="526,156 538,150 538,162" fill="var(--h-cherry)"/>
<text x="556" y="176" text-anchor="middle" font-size="10" font-weight="700" fill="var(--h-cherry)">dZ2 = A2 - Y</text>
<line x1="434" y1="156" x2="392" y2="156" stroke="var(--h-cherry)" stroke-width="1.8"/>
<polygon points="384,156 396,150 396,162" fill="var(--h-cherry)"/>
<text x="414" y="176" text-anchor="middle" font-size="10" font-weight="700" fill="var(--h-cherry)">dA1</text>
<line x1="292" y1="156" x2="250" y2="156" stroke="var(--h-cherry)" stroke-width="1.8"/>
<polygon points="242,156 254,150 254,162" fill="var(--h-cherry)"/>
<text x="272" y="176" text-anchor="middle" font-size="10" font-weight="700" fill="var(--h-cherry)">dZ1</text>
<line x1="487" y1="158" x2="487" y2="196" stroke="var(--h-cherry)" stroke-width="1.4" stroke-dasharray="3 3"/>
<text x="487" y="212" text-anchor="middle" font-size="10" fill="var(--h-cherry)">dW2, db2</text>
<line x1="203" y1="158" x2="203" y2="196" stroke="var(--h-cherry)" stroke-width="1.4" stroke-dasharray="3 3"/>
<text x="203" y="212" text-anchor="middle" font-size="10" fill="var(--h-cherry)">dW1, db1</text>
<text x="340" y="240" text-anchor="middle" font-size="11" fill="var(--h-space)">the gradients you actually want are the ones that drop out at the bottom</text>
</svg>

The pass starts with a gift. If your output layer is softmax and your loss is
cross-entropy, the derivative of the cost with respect to $Z_2$ is just

$$dZ_2 = A_2 - Y$$

Predicted minus actual. No softmax derivative, no quotient rule, nothing. The
two functions were built for each other and the ugly parts cancel exactly. This
is the main practical reason softmax and cross-entropy are always paired.

From there it is mechanical:

| Step | Formula | Shape |
| --- | --- | --- |
| `dZ2` | `A2 - Y` | (3, m) |
| `dW2` | `dZ2 @ A1.T / m` | (3, 5) |
| `db2` | `dZ2.sum(axis=1, keepdims=True) / m` | (3, 1) |
| `dA1` | `W2.T @ dZ2` | (5, m) |
| `dZ1` | `dA1 * (1 - A1**2)` | (5, m) |
| `dW1` | `dZ1 @ X.T / m` | (5, 4) |
| `db1` | `dZ1.sum(axis=1, keepdims=True) / m` | (5, 1) |

Two patterns are worth naming, because they repeat for every layer you will
ever add.

A weight gradient is always the error arriving at this layer times the input
that arrived at this layer, divided by `m`. A bias gradient is always the error
summed across examples, divided by `m`, because the bias contributed equally to
every one of them.

And `dZ1 = dA1 * (1 - A1**2)` is the tanh derivative, since
$\tanh'(z) = 1 - \tanh(z)^2$ and `A1` is already $\tanh(Z_1)$. Change the
activation and this single line is what changes.

!!! warning "Every gradient has the shape of its parameter"

    `dW1` must have exactly the shape of `W1`. If it does not, you have a
    transpose in the wrong place. Checking that is faster than rereading the
    derivation, and it catches almost every mistake in this section.

Here it is in full. Note that `forward` now returns the intermediate values as
well, because the backward pass needs them and recomputing would be wasteful.

```python
def forward(X, p):
    Z1 = p["W1"] @ X + p["b1"]
    A1 = np.tanh(Z1)
    Z2 = p["W2"] @ A1 + p["b2"]
    A2 = softmax(Z2)
    return A2, {"A1": A1}


def backward(X, Y, A2, cache, p):
    m = X.shape[1]
    A1 = cache["A1"]

    dZ2 = A2 - Y
    dW2 = dZ2 @ A1.T / m
    db2 = dZ2.sum(axis=1, keepdims=True) / m

    dA1 = p["W2"].T @ dZ2
    dZ1 = dA1 * (1 - A1 ** 2)
    dW1 = dZ1 @ X.T / m
    db1 = dZ1.sum(axis=1, keepdims=True) / m

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
```

Nine lines of arithmetic. That is the algorithm that trains every network in
this trimester.

## Now, why not zeros

Page two told you to start the weights at small random numbers and not at zero,
and promised a reason. Here it is, and it is an argument about gradients.

Suppose every weight in the hidden layer starts identical. Then every unit
computes the same `z`, so every unit outputs the same activation. When the
backward pass runs, every unit receives the same gradient, because the gradient
depends on the weights and activations that are identical. So every unit gets
the same update, and they stay identical.

They are identical at step one thousand for the same reason they were identical
at step zero. Five hidden units that always agree are an expensive way to have
one hidden unit.

<svg viewBox="0 0 680 238" role="img" aria-labelledby="d4-title d4-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d4-title">Identical weights give identical gradients</title>
<desc id="d4-desc">Five hidden units all showing the same value receive the same incoming gradient and therefore the same update, so they remain identical after every step. A note records that with all weights starting at zero the network ends up predicting a single class for every input.</desc>
<text x="24" y="28" font-size="12" font-weight="700" fill="var(--h-space)">FIVE UNITS THAT ALL START THE SAME</text>
<circle cx="120" cy="66" r="20" fill="var(--h-surface)" stroke="var(--h-steel)" stroke-width="1.8"/>
<text x="120" y="66" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">0.0</text>
<circle cx="120" cy="110" r="20" fill="var(--h-surface)" stroke="var(--h-steel)" stroke-width="1.8"/>
<text x="120" y="110" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">0.0</text>
<circle cx="120" cy="154" r="20" fill="var(--h-surface)" stroke="var(--h-steel)" stroke-width="1.8"/>
<text x="120" y="154" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">0.0</text>
<circle cx="120" cy="198" r="20" fill="var(--h-surface)" stroke="var(--h-steel)" stroke-width="1.8"/>
<text x="120" y="198" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">0.0</text>
<circle cx="64" cy="132" r="20" fill="var(--h-surface)" stroke="var(--h-steel)" stroke-width="1.8"/>
<text x="64" y="132" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">0.0</text>
<line x1="182" y1="78" x2="146" y2="70" stroke="var(--h-cherry)" stroke-width="1.5"/>
<line x1="182" y1="104" x2="146" y2="108" stroke="var(--h-cherry)" stroke-width="1.5"/>
<line x1="182" y1="140" x2="146" y2="150" stroke="var(--h-cherry)" stroke-width="1.5"/>
<line x1="182" y1="170" x2="146" y2="194" stroke="var(--h-cherry)" stroke-width="1.5"/>
<text x="196" y="110" font-size="12" font-weight="700" fill="var(--h-cherry)">the same gradient</text>
<text x="196" y="130" font-size="12" font-weight="700" fill="var(--h-cherry)">arrives at each one</text>
<line x1="372" y1="124" x2="420" y2="124" stroke="var(--h-steel)" stroke-width="2"/>
<polygon points="428,124 416,118 416,130" fill="var(--h-steel)"/>
<text x="400" y="106" text-anchor="middle" font-size="11" fill="var(--h-space)">any number</text>
<text x="400" y="146" text-anchor="middle" font-size="11" fill="var(--h-space)">of steps</text>
<circle cx="490" cy="66" r="20" fill="var(--h-surface)" stroke="var(--h-steel)" stroke-width="1.8"/>
<circle cx="490" cy="110" r="20" fill="var(--h-surface)" stroke="var(--h-steel)" stroke-width="1.8"/>
<circle cx="490" cy="154" r="20" fill="var(--h-surface)" stroke="var(--h-steel)" stroke-width="1.8"/>
<circle cx="490" cy="198" r="20" fill="var(--h-surface)" stroke="var(--h-steel)" stroke-width="1.8"/>
<text x="490" y="66" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">=</text>
<text x="490" y="110" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">=</text>
<text x="490" y="154" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">=</text>
<text x="490" y="198" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">=</text>
<text x="546" y="124" font-size="12" font-weight="700" fill="var(--md-default-fg-color)">still identical</text>
<text x="546" y="146" font-size="11" fill="var(--h-space)">five units doing</text>
<text x="546" y="162" font-size="11" fill="var(--h-space)">one unit's job</text>
</svg>

This is not a theoretical worry. Start the 4-5-3 network with every weight at
zero, train it for 400 steps on data where the three classes are plainly
separable, and it predicts **one single class for every input**, reaching 35.8
percent accuracy, which is exactly the share of the most common class. The same
network with random starting weights reaches 92.8 percent.

Random initialization is not a detail. It is what lets units become different
from each other, and being different is the only reason you wanted more than
one.

Biases can start at zero safely. The weights have already broken the symmetry,
so the biases are free to begin wherever.

## The training loop

Put the pieces in a loop: predict, measure, get the gradients, take a step.

```python
def train(X, Y, p, learning_rate=0.5, iterations=1500):
    for i in range(iterations):
        A2, cache = forward(X, p)
        grads = backward(X, Y, A2, cache, p)

        for k in p:
            p[k] -= learning_rate * grads[k]

        if i % 500 == 0:
            print(f"iteration {i:5d}   cost {cost(A2, Y):.4f}")
    return p
```

Run on 600 examples in three overlapping classes, with eight hidden units:

| Iteration | Cost | Training accuracy | Test accuracy |
| --- | --- | --- | --- |
| 0 | 1.0961 | 0.395 | 0.437 |
| 50 | 0.2070 | 0.922 | 0.893 |
| 500 | 0.1788 | 0.932 | 0.900 |
| 1500 | 0.1537 | 0.940 | 0.897 |

Read that table carefully, because it shows three real things.

The cost starts at 1.0961, which is $\log 3$, exactly where an untrained
three-class network should start. Most of the learning happens in the first
fifty iterations and the remaining 1450 buy very little. And by the end,
training accuracy is 0.940 while test accuracy is 0.897. That gap is the model
starting to memorise, and closing it is what the regularization page is for.

### Epochs, batches and iterations

Three words that get muddled.

<svg viewBox="0 0 680 190" role="img" aria-labelledby="d5-title d5-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d5-title">Epochs, batches and iterations</title>
<desc id="d5-desc">A row of eight blocks representing the training set split into eight batches. One highlighted block is labelled one iteration, meaning one weight update. A bracket across all eight blocks is labelled one epoch, meaning every example seen once.</desc>
<text x="24" y="30" font-size="12" font-weight="700" fill="var(--h-space)">THE TRAINING SET, SPLIT INTO EIGHT BATCHES</text>
<rect x="24" y="66" width="72" height="46" rx="6" fill="var(--h-cherry)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="60" y="89" dy="0.36em" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">1</text>
<rect x="104" y="66" width="72" height="46" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="140" y="89" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">2</text>
<rect x="184" y="66" width="72" height="46" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="220" y="89" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">3</text>
<rect x="264" y="66" width="72" height="46" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="300" y="89" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">4</text>
<rect x="344" y="66" width="72" height="46" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="380" y="89" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">5</text>
<rect x="424" y="66" width="72" height="46" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="460" y="89" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">6</text>
<rect x="504" y="66" width="72" height="46" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="540" y="89" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">7</text>
<rect x="584" y="66" width="72" height="46" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="620" y="89" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--h-space)">8</text>
<line x1="60" y1="60" x2="60" y2="46" stroke="var(--h-cherry)" stroke-width="1.6"/>
<text x="60" y="38" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-cherry)">one iteration</text>
<path d="M 24 126 L 24 138 L 656 138 L 656 126" fill="none" stroke="var(--h-steel)" stroke-width="1.6"/>
<line x1="340" y1="138" x2="340" y2="150" stroke="var(--h-steel)" stroke-width="1.6"/>
<text x="340" y="168" text-anchor="middle" font-size="12" font-weight="700" fill="var(--md-default-fg-color)">one epoch: every example seen once, eight weight updates</text>
</svg>

A **batch** is the group of examples used for one update. An **iteration** is
one update. An **epoch** is one complete pass through the training set. With
800 examples and a batch size of 100, one epoch is eight iterations.

The loop above uses the whole training set as one batch, which is the simplest
thing and fine at this size. Real datasets do not fit in memory that way, and
smaller batches turn out to train better as well. The optimization page comes
back to this properly.

## Checking your gradients

You will get a derivative wrong. Everyone does. The dangerous part is that a
wrong gradient rarely crashes: it trains, slowly and badly, and looks like a
bad learning rate.

So check the maths against the definition of a derivative. Nudge one parameter
up by a tiny amount, nudge it down, see how much the cost actually moved, and
compare that to what your formula claimed.

```python
def gradient_check(X, Y, p, eps=1e-6):
    A2, cache = forward(X, p)
    grads = backward(X, Y, A2, cache, p)
    worst = 0.0

    for k in p:
        numeric = np.zeros_like(p[k])
        it = np.nditer(p[k], flags=["multi_index"])
        while not it.finished:
            i = it.multi_index
            original = p[k][i]

            p[k][i] = original + eps
            cost_up = cost(forward(X, p)[0], Y)
            p[k][i] = original - eps
            cost_down = cost(forward(X, p)[0], Y)
            p[k][i] = original

            numeric[i] = (cost_up - cost_down) / (2 * eps)
            it.iternext()

        scale = np.abs(numeric).max() + np.abs(grads[k]).max() + 1e-12
        worst = max(worst, np.abs(numeric - grads[k]).max() / scale)

    return worst
```

On the network above this returns something around `1e-9`. Anything below
roughly `1e-7` means your derivatives are right. Anything above `1e-3` means
they are not, and the parameter with the largest disagreement tells you which
layer to look at.

This is agonisingly slow, because it runs two full forward passes for every
single parameter. That is fine. Run it once on a tiny network with a handful of
examples, confirm it passes, then never run it again.

## Saving what you trained

Your trained network is a dictionary of NumPy arrays. Python can write that
straight to disk with **pickle**, which converts a Python object into a stream
of bytes and back again.

```python
import pickle

with open("model.pkl", "wb") as f:      # wb: write, binary
    pickle.dump(p, f)

with open("model.pkl", "rb") as f:      # rb: read, binary
    p = pickle.load(f)
```

The restored dictionary holds the same arrays, so you can predict with it
immediately without retraining.

!!! danger "Never unpickle a file you did not create"

    Loading a pickle can execute arbitrary code. A pickle file from the
    internet, or from a stranger's repository, is as dangerous as running a
    script you have not read. For anything you did not produce yourself, use
    `np.savez` and `np.load`, which only ever store arrays.

Page four shows the Keras way of doing this, which saves the architecture
alongside the weights so that the file describes a whole model rather than a
bag of matrices.

## What to take from this page

Loss is one example, cost is the average. Cross-entropy is just the negative
log of the probability you gave the right answer, and it punishes confident
mistakes severely.

The computation graph is the whole idea: values forward, derivatives backward,
each step multiplying what arrived by its own local derivative. Softmax paired
with cross-entropy gives you `dZ2 = A2 - Y` for free.

Random initialization is not cosmetic. Identical weights give identical
gradients, and the units never separate.

Check your gradients numerically once, on something small. It takes ten minutes
and saves you a day.

You can now build a network, train it, and save it, all from NumPy. The next
page does the same thing in about a tenth of the code, and everything in it
maps onto something you have now written yourself.

<div class="grid cards" markdown>

-   **Next**

    ---

    The same network in Keras, with every piece mapped back to the code you
    just wrote.

    [Deep learning with Keras](keras.md)

-   **Back one step**

    ---

    Shapes, vectorization and the forward pass this page differentiates.

    [Building a network](forward.md)

-   **Worth re-reading**

    ---

    Matrix shapes and transposes, which every line of the backward pass
    depends on.

    [Linear algebra](../t1-maths-tools/linear-algebra.md)

</div>
