# Building a network

<span class="badge">80 minutes</span>
<span class="badge">Needs: From classification to a neuron</span>

The last page ended with a layer: several nodes looking at the same inputs,
each holding its own weights. This page connects layers to each other, works
out what shape every matrix has to be, and pushes a batch of data all the way
from input to prediction.

Nothing here learns anything yet. Every weight stays exactly where it started.
Getting data cleanly through an untrained network is a real milestone on its
own, and it is most of the code you need before training can begin.

## From a layer to a network

Feed the outputs of one layer into the inputs of the next and you have a
network. The layer that receives your data is the **input layer**. The layer
that produces the answer is the **output layer**. Everything in between is a
**hidden layer**.

<svg viewBox="0 0 680 300" role="img" aria-labelledby="d1-title d1-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d1-title">A network with four inputs, five hidden units and three outputs</title>
<desc id="d1-desc">Three columns of circles. Four input circles on the left, five hidden units in the middle, three output units on the right. Every circle in one column connects to every circle in the next, showing a fully connected network written as four, five, three.</desc>
<line x1="121" y1="74" x2="323" y2="50" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="74" x2="323" y2="98" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="74" x2="323" y2="146" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="74" x2="323" y2="194" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="74" x2="323" y2="242" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="122" x2="323" y2="50" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="122" x2="323" y2="98" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="122" x2="323" y2="146" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="122" x2="323" y2="194" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="122" x2="323" y2="242" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="170" x2="323" y2="50" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="170" x2="323" y2="98" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="170" x2="323" y2="146" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="170" x2="323" y2="194" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="170" x2="323" y2="242" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="218" x2="323" y2="50" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="218" x2="323" y2="98" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="218" x2="323" y2="146" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="218" x2="323" y2="194" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="121" y1="218" x2="323" y2="242" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="50" x2="559" y2="98" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="50" x2="559" y2="146" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="50" x2="559" y2="194" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="98" x2="559" y2="98" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="98" x2="559" y2="146" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="98" x2="559" y2="194" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="146" x2="559" y2="98" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="146" x2="559" y2="146" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="146" x2="559" y2="194" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="194" x2="559" y2="98" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="194" x2="559" y2="146" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="194" x2="559" y2="194" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="242" x2="559" y2="98" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="242" x2="559" y2="146" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<line x1="357" y1="242" x2="559" y2="194" stroke="var(--h-steel)" stroke-width="0.9" opacity="0.5"/>
<circle cx="104" cy="74" r="17" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="104" y="74" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--md-default-fg-color)">x₁</text>
<circle cx="104" cy="122" r="17" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="104" y="122" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--md-default-fg-color)">x₂</text>
<circle cx="104" cy="170" r="17" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="104" y="170" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--md-default-fg-color)">x₃</text>
<circle cx="104" cy="218" r="17" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="104" y="218" dy="0.36em" text-anchor="middle" font-size="12" fill="var(--md-default-fg-color)">x₄</text>
<circle cx="340" cy="50" r="17" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="340" cy="98" r="17" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="340" cy="146" r="17" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="340" cy="194" r="17" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="340" cy="242" r="17" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="576" cy="98" r="17" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="576" cy="146" r="17" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="576" cy="194" r="17" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="104" y="268" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">input</text>
<text x="104" y="286" text-anchor="middle" font-size="12" fill="var(--h-space)">4 features</text>
<text x="340" y="268" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">hidden layer</text>
<text x="340" y="286" text-anchor="middle" font-size="12" fill="var(--h-space)">5 units</text>
<text x="576" y="268" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">output</text>
<text x="576" y="286" text-anchor="middle" font-size="12" fill="var(--h-space)">3 classes</text>
<text x="340" y="26" text-anchor="middle" font-size="13" font-weight="700" fill="var(--h-cherry)">a 4-5-3 network</text>
</svg>

People describe a network by listing its sizes, so the one above is a 4-5-3
network. Four features go in, three probabilities come out, and the five in the
middle are a choice you made rather than something the data dictated.

Notice that the input layer is not really a layer of nodes. It is just your
data standing at the door. When somebody says a network has two layers, they
usually mean two layers of weights, which is the hidden layer and the output
layer in this picture. The counting is sloppy in the wild, so read it from the
shape rather than the sentence.

A network with one hidden layer is called **shallow**. A network with several
is called **deep**, and that word is the whole reason this field is called deep
learning. There is no official threshold where one becomes the other.

## How we write the data down

Before any shapes, one convention, because everything that follows depends on
it and getting it backwards produces errors that are genuinely hard to read.

In this block, **each column of the data is one example, and each row is one
feature**. A batch of 6 examples with 4 features each is a matrix of shape
`(4, 6)`.

!!! warning "This is the opposite of what you are used to"

    In pandas, and in scikit-learn through all of trimester one, rows were
    examples and columns were features. Here it is flipped.

    The reason is that it keeps the algebra honest. Written this way, the
    equation for a layer is $Z = WX + b$, which reads left to right in exactly
    the order the picture does. With examples as rows you have to write
    $Z = XW^\top + b$, and that transpose will follow you through every
    derivative on the next page.

    Keras, which you meet on page four, uses the other convention again. That
    is normal. When you pick up any new deep learning code, find out which way
    it stores a batch before you write a line.

## Getting the shapes right

This section is short and you will come back to it more than any other part of
this page.

A layer turns however many values arrive into however many values it has units
for. So its weight matrix has one row per unit in this layer, and one column
per unit in the previous layer.

For the 4-5-3 network above:

| Thing | Shape | Why |
| --- | --- | --- |
| `X` | (4, 6) | 4 features, 6 examples |
| `W1` | (5, 4) | 5 units in this layer, 4 inputs arriving |
| `b1` | (5, 1) | one bias per unit |
| `Z1`, `A1` | (5, 6) | 5 units, still 6 examples |
| `W2` | (3, 5) | 3 units in this layer, 5 inputs arriving |
| `b2` | (3, 1) | one bias per unit |
| `Z2`, `A2` | (3, 6) | 3 classes, still 6 examples |

The number of examples never changes as data moves through. Only the number of
rows changes, because that is the number of units.

When a matrix multiplication is wrong, it is almost always because the two
inner numbers do not match.

<svg viewBox="0 0 680 230" role="img" aria-labelledby="d2-title d2-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d2-title">Why the inner dimensions must match</title>
<desc id="d2-desc">Three labelled boxes showing W1 of shape five by four, multiplied by X of shape four by six, giving Z1 of shape five by six. The inner fours are highlighted and joined by an arc labelled these must match. The outer five and six are joined below and labelled these become the answer.</desc>
<rect x="58" y="72" width="120" height="74" rx="8" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="118" y="100" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">W1</text>
<text x="100" y="128" text-anchor="middle" font-size="15" fill="var(--md-default-fg-color)">5</text>
<text x="118" y="128" text-anchor="middle" font-size="15" fill="var(--h-space)">×</text>
<text x="136" y="128" text-anchor="middle" font-size="15" font-weight="700" fill="var(--h-cherry)">4</text>
<text x="206" y="116" text-anchor="middle" font-size="18" fill="var(--h-space)">@</text>
<rect x="234" y="72" width="120" height="74" rx="8" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="294" y="100" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">X</text>
<text x="276" y="128" text-anchor="middle" font-size="15" font-weight="700" fill="var(--h-cherry)">4</text>
<text x="294" y="128" text-anchor="middle" font-size="15" fill="var(--h-space)">×</text>
<text x="312" y="128" text-anchor="middle" font-size="15" fill="var(--md-default-fg-color)">6</text>
<text x="382" y="116" text-anchor="middle" font-size="18" fill="var(--h-space)">=</text>
<rect x="410" y="72" width="120" height="74" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="470" y="100" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">Z1</text>
<text x="452" y="128" text-anchor="middle" font-size="15" fill="var(--md-default-fg-color)">5</text>
<text x="470" y="128" text-anchor="middle" font-size="15" fill="var(--h-space)">×</text>
<text x="488" y="128" text-anchor="middle" font-size="15" fill="var(--md-default-fg-color)">6</text>
<path d="M 136 112 C 160 36, 252 36, 276 112" fill="none" stroke="var(--h-cherry)" stroke-width="1.6"/>
<text x="206" y="40" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-cherry)">these must match</text>
<path d="M 100 140 C 140 198, 412 198, 452 140" fill="none" stroke="var(--h-steel)" stroke-width="1.4" stroke-dasharray="4 3"/>
<path d="M 312 140 C 360 182, 460 182, 488 140" fill="none" stroke="var(--h-steel)" stroke-width="1.4" stroke-dasharray="4 3"/>
<text x="276" y="214" text-anchor="middle" font-size="12" fill="var(--h-space)">the outer two become the answer</text>
<text x="594" y="104" text-anchor="middle" font-size="12" fill="var(--h-space)">then add b1,</text>
<text x="594" y="122" text-anchor="middle" font-size="12" fill="var(--h-space)">shape (5, 1),</text>
<text x="594" y="140" text-anchor="middle" font-size="12" fill="var(--h-space)">to every column</text>
</svg>

The bias is shape `(5, 1)` rather than `(5, 6)` because NumPy stretches it
across all six columns for you. That is broadcasting, from trimester one, and
it is doing real work here: one bias per unit, applied to every example.

!!! tip "The debugging habit worth forming now"

    When a forward pass breaks, print the shape of everything before you read
    a single line of the error:

    ```python
    for name, value in [("X", X), ("W1", W1), ("b1", b1), ("Z1", Z1)]:
        print(f"{name:3} {value.shape}")
    ```

    This finds the bug faster than staring at the traceback, nearly every time.

## Why loops will not do

The obvious way to run a batch through a layer is to loop over the examples,
and for each example loop over the units. It is also the slowest thing you will
ever write.

Here are three versions of the same calculation, on a layer with 100 inputs and
50 units, run over 1000 examples:

| Version | Time |
| --- | --- |
| Loops written in Python | 741 ms |
| NumPy, one example at a time | 4.1 ms |
| One matrix multiplication | 1.0 ms |

All three produce the same numbers. The last one is about 700 times faster than
the first, and that gap grows with the size of the problem. On a real dataset
it is the difference between a training run of minutes and one you abandon.

```python
import numpy as np

# the slow shape of the idea: one example at a time
Z = np.empty((n_units, n_examples))
for j in range(n_examples):
    Z[:, j] = W @ X[:, j] + b[:, 0]

# the same thing, all examples at once
Z = W @ X + b
```

This is what **vectorization** means: express the work as operations on whole
arrays, and let NumPy run the loops in compiled code instead of in Python. The
rule for the rest of this block is simple. If you have written a `for` loop
over examples, there is a matrix operation that replaces it.

## Activations for the hidden layers

Each layer applies an activation function after the weighted sum. Without one,
the whole network collapses: a stack of matrix multiplications is just another
matrix multiplication, and your deep network would have exactly the power of a
single layer. The activation is what makes depth worth anything.

Sigmoid is available, but it is a poor choice inside a network, for the reason
page one flagged. It goes flat at both ends, and a flat function has almost no
slope to learn from. Two alternatives are used instead.

<svg viewBox="0 0 680 262" role="img" aria-labelledby="d3-title d3-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d3-title">Sigmoid, tanh and ReLU compared</title>
<desc id="d3-desc">Three panels side by side. Sigmoid rises from zero to one and flattens at both ends. Tanh has the same S shape but runs from minus one to one and is centred on zero. ReLU is flat at zero for negative inputs and then rises as a straight line, with no flattening on the right.</desc>
<rect x="24" y="52" width="176" height="166" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="112" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">sigmoid</text>
<line x1="38" y1="200" x2="186" y2="200" stroke="var(--h-steel)" stroke-width="1.2"/>
<line x1="112" y1="64" x2="112" y2="208" stroke="var(--h-steel)" stroke-width="1.2"/>
<polyline points="38.0,199.1 45.4,198.6 52.8,197.7 60.2,196.2 67.6,193.8 75.0,190.1 82.4,184.5 89.8,176.3 97.2,165.0 104.6,150.9 112.0,135.0 119.4,119.1 126.8,105.0 134.2,93.7 141.6,85.5 149.0,79.9 156.4,76.2 163.8,73.8 171.2,72.3 178.6,71.4 186.0,70.9" fill="none" stroke="var(--h-cherry)" stroke-width="2.4"/>
<text x="112" y="238" text-anchor="middle" font-size="12" fill="var(--h-space)">0 to 1, flat both ends</text>
<rect x="252" y="52" width="176" height="166" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="340" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">tanh</text>
<line x1="266" y1="135" x2="414" y2="135" stroke="var(--h-steel)" stroke-width="1.2"/>
<line x1="340" y1="64" x2="340" y2="208" stroke="var(--h-steel)" stroke-width="1.2"/>
<polyline points="266.0,199.7 273.4,199.4 280.8,198.9 288.2,198.1 295.6,196.5 303.0,193.8 310.4,189.2 317.8,181.6 325.2,169.9 332.6,153.9 340.0,135.0 347.4,116.1 354.8,100.1 362.2,88.4 369.6,80.8 377.0,76.2 384.4,73.5 391.8,71.9 399.2,71.1 406.6,70.6 414.0,70.3" fill="none" stroke="var(--h-cherry)" stroke-width="2.4"/>
<text x="340" y="238" text-anchor="middle" font-size="12" fill="var(--h-space)">-1 to 1, centred on zero</text>
<rect x="480" y="52" width="176" height="166" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="568" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">ReLU</text>
<line x1="494" y1="200" x2="642" y2="200" stroke="var(--h-steel)" stroke-width="1.2"/>
<line x1="568" y1="64" x2="568" y2="208" stroke="var(--h-steel)" stroke-width="1.2"/>
<polyline points="494.0,200.0 568.0,200.0 642.0,70.0" fill="none" stroke="var(--h-cherry)" stroke-width="2.4"/>
<text x="568" y="238" text-anchor="middle" font-size="12" fill="var(--h-space)">zero, then a straight line</text>
</svg>

**Tanh** is the same S shape as sigmoid, stretched to run from -1 to 1 and
centred on zero. Being centred helps: the values coming out of a layer average
around zero rather than around 0.5, and the next layer has an easier time with
them. It still goes flat at the ends, so it has not solved the real problem.

**ReLU** solves it by being blunt. If the input is negative, output zero. If it
is positive, output it unchanged. That is the whole function:

$$\text{ReLU}(z) = \max(0, z)$$

It never flattens on the positive side, so the slope there is always exactly 1
and learning never stalls for that reason. It is also trivially cheap to
compute, which matters when you run it billions of times.

ReLU has one honest flaw. A unit whose input is negative outputs zero and has
zero slope, so it receives no correction and can stay stuck at zero forever.
This is called a dead unit. In practice it affects some fraction of units and
networks tolerate it, partly because the surviving units compensate. Variants
such as leaky ReLU exist to address it and you will meet them later.

!!! tip "What to actually use"

    Use ReLU in hidden layers unless you have a specific reason not to. Reach
    for tanh when you want outputs centred on zero, which comes up again in
    recurrent networks. Keep sigmoid for an output layer that needs a single
    probability, not for the middle of a network.

## The output layer depends on the job

Hidden layers are where you have freedom. The output layer is not a free
choice: it is determined by the question you are answering.

| The job | Output units | Activation |
| --- | --- | --- |
| Yes or no | 1 | sigmoid |
| One of k classes | k | softmax |
| Predict a number | 1 | none |

The third row surprises people. If you are predicting a price, there is no
squashing step at all. You want the raw sum, because a price is not a
probability and not confined between 0 and 1.

## Multiclass, and one-hot vectors

**Multiclass classification** is choosing one label out of several, rather than
answering yes or no. Handwritten digits, with ten classes, is the standard
example.

The labels usually arrive as integers: 0, 1, 2 and so on. Feeding those
integers to the network directly is a mistake, because the numbers carry an
order and a spacing that the classes do not have. Class 8 is not twice class 4,
and class 2 is not between class 1 and class 3. The arithmetic would be
meaningless and the model would try to use it anyway.

A **one-hot vector** removes the problem. Each label becomes a vector that is
all zeros except for a single 1 in the position of the correct class. No class
is nearer to any other.

<svg viewBox="0 0 680 212" role="img" aria-labelledby="d4-title d4-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d4-title">One-hot encoding and decoding</title>
<desc id="d4-desc">On the left, the label 2 becomes a column of three numbers: zero, zero, one. An arrow labelled encode points right. Below, a reverse arrow labelled decode shows that taking the position of the largest value recovers the original label.</desc>
<text x="24" y="34" font-size="12" font-weight="700" fill="var(--h-space)">THE LABEL</text>
<rect x="34" y="88" width="56" height="56" rx="8" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="62" y="116" dy="0.36em" text-anchor="middle" font-size="22" font-weight="700" fill="var(--md-default-fg-color)">2</text>
<line x1="106" y1="100" x2="168" y2="100" stroke="var(--h-steel)" stroke-width="1.8"/>
<polygon points="176,100 164,94 164,106" fill="var(--h-steel)"/>
<text x="140" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-cherry)">encode</text>
<line x1="176" y1="136" x2="114" y2="136" stroke="var(--h-steel)" stroke-width="1.8"/>
<polygon points="106,136 118,130 118,142" fill="var(--h-steel)"/>
<text x="140" y="158" text-anchor="middle" font-size="12" font-weight="700" fill="var(--h-cherry)">decode</text>
<text x="196" y="34" font-size="12" font-weight="700" fill="var(--h-space)">AS A ONE-HOT VECTOR</text>
<rect x="196" y="56" width="52" height="36" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="222" y="74" dy="0.36em" text-anchor="middle" font-size="15" fill="var(--h-space)">0</text>
<text x="268" y="74" dy="0.36em" font-size="12" fill="var(--h-space)">class 0</text>
<rect x="196" y="98" width="52" height="36" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="222" y="116" dy="0.36em" text-anchor="middle" font-size="15" fill="var(--h-space)">0</text>
<text x="268" y="116" dy="0.36em" font-size="12" fill="var(--h-space)">class 1</text>
<rect x="196" y="140" width="52" height="36" rx="6" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2.4"/>
<text x="222" y="158" dy="0.36em" text-anchor="middle" font-size="15" font-weight="700" fill="var(--h-cherry)">1</text>
<text x="268" y="158" dy="0.36em" font-size="12" font-weight="700" fill="var(--h-cherry)">class 2</text>
<line x1="392" y1="20" x2="392" y2="196" stroke="var(--h-surface-line)" stroke-width="1.5" stroke-dasharray="4 4"/>
<text x="424" y="34" font-size="12" font-weight="700" fill="var(--h-space)">WHAT THE NETWORK PRODUCES</text>
<rect x="424" y="56" width="74" height="36" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="461" y="74" dy="0.36em" text-anchor="middle" font-size="14" fill="var(--h-space)">0.0986</text>
<rect x="424" y="98" width="74" height="36" rx="6" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="461" y="116" dy="0.36em" text-anchor="middle" font-size="14" fill="var(--h-space)">0.2424</text>
<rect x="424" y="140" width="74" height="36" rx="6" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2.4"/>
<text x="461" y="158" dy="0.36em" text-anchor="middle" font-size="14" font-weight="700" fill="var(--h-cherry)">0.6590</text>
<text x="524" y="116" dy="0.36em" font-size="12" fill="var(--h-space)">adds up to 1,</text>
<text x="524" y="134" dy="0.36em" font-size="12" fill="var(--h-space)">largest wins</text>
<text x="524" y="164" dy="0.36em" font-size="12" font-weight="700" fill="var(--h-cherry)">predicts class 2</text>
</svg>

Encoding and decoding are both one line:

```python
import numpy as np

def one_hot(y, n_classes):
    """Labels as integers, shape (m,), to one-hot columns, shape (n_classes, m)."""
    Y = np.zeros((n_classes, y.size))
    Y[y, np.arange(y.size)] = 1
    return Y

y = np.array([2, 0, 1, 1])
Y = one_hot(y, 3)
print(Y)
# [[0. 1. 0. 0.]
#  [0. 0. 1. 1.]
#  [1. 0. 0. 0.]]

print(np.argmax(Y, axis=0))   # [2 0 1 1]  back to the original labels
```

Decoding is just `argmax`: the row with the largest value is the chosen class.
You will use the same line to read a prediction, because the network's output
has the same shape as the one-hot answer.

## Softmax

For a multiclass output you need k numbers that behave like probabilities: all
positive, and adding up to 1. **Softmax** does that. It exponentiates every
score, which makes them positive, then divides by the total, which makes them
sum to one.

$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

With three raw scores of 2.0, 1.0 and 0.1:

```python
def softmax(Z):
    Z = Z - Z.max(axis=0, keepdims=True)   # for stability, see below
    E = np.exp(Z)
    return E / E.sum(axis=0, keepdims=True)

z = np.array([[2.0], [1.0], [0.1]])
print(softmax(z).ravel())    # [0.659  0.2424 0.0986]
```

The largest score took 66 percent of the mass, not 100 percent. Softmax
preserves the ordering but keeps the answer soft, which is what the name says
and what makes it trainable.

Softmax with two classes is sigmoid. They are the same function, so nothing
contradicts page one.

!!! warning "Always subtract the maximum first"

    `np.exp(1000)` overflows to infinity, and then everything downstream
    becomes `nan`. Subtracting the largest score from all of them before
    exponentiating leaves the result mathematically identical, because the
    constant cancels between the top and the bottom, and it keeps every
    exponent at zero or below. Every real implementation does this. Skip it and
    your network will produce `nan` on some batch, eventually, with no obvious
    cause.

## Starting weights

Before anything can run, the weights need values. Two rules for now.

Do not set them all to zero. If every unit in a layer starts identical, every
unit receives an identical correction, and they stay identical forever. Five
units all computing the same thing is an expensive way to have one unit. The
full argument needs backpropagation, so page three makes it properly.

Do use small random numbers. Large starting weights push the weighted sums far
from zero, which is exactly where sigmoid and tanh go flat.

Biases can start at zero. They are not affected by the symmetry problem,
because the weights have already broken it.

```python
def initialize(n_x, n_h, n_y, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, 0.1, (n_h, n_x)),
        "b1": np.zeros((n_h, 1)),
        "W2": rng.normal(0, 0.1, (n_y, n_h)),
        "b2": np.zeros((n_y, 1)),
    }
```

There are better schemes than "small random numbers", and they matter more as
networks get deeper. The optimization page comes back to this.

## Forward propagation, end to end

**Forward propagation** is the whole trip: data in at the left, prediction out
at the right, one layer at a time.

<svg viewBox="0 0 680 196" role="img" aria-labelledby="d5-title d5-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d5-title">One forward pass through a 4-5-3 network</title>
<desc id="d5-desc">A left to right chain of five boxes: X of shape four by six, then Z1 of shape five by six after multiplying by W1 and adding b1, then A1 of the same shape after tanh, then Z2 of shape three by six after multiplying by W2 and adding b2, then A2 of shape three by six after softmax.</desc>
<rect x="18" y="68" width="92" height="56" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="64" y="90" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">X</text>
<text x="64" y="110" text-anchor="middle" font-size="12" fill="var(--h-space)">(4, 6)</text>
<line x1="112" y1="96" x2="150" y2="96" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="158,96 146,90 146,102" fill="var(--h-steel)"/>
<text x="135" y="74" text-anchor="middle" font-size="11" fill="var(--h-cherry)">W1 @ X</text>
<text x="135" y="60" text-anchor="middle" font-size="11" fill="var(--h-cherry)">+ b1</text>
<rect x="160" y="68" width="92" height="56" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="206" y="90" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">Z1</text>
<text x="206" y="110" text-anchor="middle" font-size="12" fill="var(--h-space)">(5, 6)</text>
<line x1="254" y1="96" x2="292" y2="96" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="300,96 288,90 288,102" fill="var(--h-steel)"/>
<text x="277" y="74" text-anchor="middle" font-size="11" fill="var(--h-cherry)">tanh</text>
<rect x="302" y="68" width="92" height="56" rx="8" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="348" y="90" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">A1</text>
<text x="348" y="110" text-anchor="middle" font-size="12" fill="var(--h-space)">(5, 6)</text>
<line x1="396" y1="96" x2="434" y2="96" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="442,96 430,90 430,102" fill="var(--h-steel)"/>
<text x="419" y="74" text-anchor="middle" font-size="11" fill="var(--h-cherry)">W2 @ A1</text>
<text x="419" y="60" text-anchor="middle" font-size="11" fill="var(--h-cherry)">+ b2</text>
<rect x="444" y="68" width="92" height="56" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="490" y="90" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">Z2</text>
<text x="490" y="110" text-anchor="middle" font-size="12" fill="var(--h-space)">(3, 6)</text>
<line x1="538" y1="96" x2="568" y2="96" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="576,96 564,90 564,102" fill="var(--h-steel)"/>
<text x="557" y="74" text-anchor="middle" font-size="11" fill="var(--h-cherry)">softmax</text>
<rect x="578" y="68" width="84" height="56" rx="8" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="620" y="90" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">A2</text>
<text x="620" y="110" text-anchor="middle" font-size="12" fill="var(--h-space)">(3, 6)</text>
<text x="64" y="152" text-anchor="middle" font-size="12" fill="var(--h-space)">the data</text>
<text x="348" y="152" text-anchor="middle" font-size="12" fill="var(--h-space)">hidden activations</text>
<text x="620" y="152" text-anchor="middle" font-size="12" fill="var(--h-space)">predictions</text>
<text x="340" y="182" text-anchor="middle" font-size="12" fill="var(--h-space)">six examples go in, six predictions come out, and the column count never changes</text>
</svg>

Written out, that is the entire network:

```python
def forward(X, p):
    Z1 = p["W1"] @ X + p["b1"]
    A1 = np.tanh(Z1)
    Z2 = p["W2"] @ A1 + p["b2"]
    A2 = softmax(Z2)
    return A2

rng = np.random.default_rng(1)
X = rng.normal(0, 1, (4, 6))        # 4 features, 6 examples
p = initialize(4, 5, 3)

A2 = forward(X, p)
print(A2.shape)                     # (3, 6)
print(np.round(A2.sum(axis=0), 6))  # [1. 1. 1. 1. 1. 1.]
```

Eight lines. Every prediction is close to one third, because the weights are
small random numbers and the network knows nothing. That is correct behaviour
for an untrained network, and it is a useful sanity check: if an untrained
network on k classes does not sit near 1/k, something is wrong before training
has even started.

## Splitting the data

Nothing about splitting changes here, so this is a reminder rather than new
material. Divide the data into training, validation and test sets before you do
anything else. Train on the first, make every decision with the second, and
touch the third once, at the end.

Deep learning raises the stakes rather than changing the rules. These models
have enough capacity to memorise a training set completely, so a training score
tells you even less than it did in trimester one.

## What to take from this page

A layer's weight matrix is shaped (units in this layer, units arriving). The
number of examples travels through unchanged, which makes it the easiest thing
to check when something breaks.

Vectorize everything. A `for` loop over examples has a matrix operation that
replaces it, and the difference is a factor of hundreds.

ReLU in the hidden layers, and an output layer chosen by the job rather than by
preference. Softmax for one of k, with the maximum subtracted first.

And forward propagation is only half the story. The network above produces
predictions, but it has no idea whether they are any good, and no way to
improve. That is the next page.

<div class="grid cards" markdown>

-   **Next**

    ---

    Measuring how wrong the network is, and the algorithm that fixes it.

    [How a network learns](backprop.md)

-   **Back one step**

    ---

    If the layer idea felt rushed, it is built up from a single unit here.

    [From classification to a neuron](neuron.md)

-   **Worth re-reading**

    ---

    Broadcasting and matrix shapes, from trimester one.

    [Linear algebra](../t1-maths-tools/linear-algebra.md)

</div>
