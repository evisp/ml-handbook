# Deep learning with Keras

<span class="badge">75 minutes</span>
<span class="badge">Needs: How a network learns</span>

You have written a neural network from nothing: the forward pass, the loss, the
gradients, the training loop. About sixty lines of NumPy.

This page does the same thing in eight lines, and that is the only reason it
comes fourth rather than first. Everything Keras does for you here is something
you have already done by hand, so none of it is magic. You will recognise every
piece.

## What TensorFlow and Keras are

**TensorFlow** is the engine. It holds the arrays, runs the matrix
multiplications, works out the derivatives automatically, and pushes the work
onto a GPU if you have one.

**Keras** is the interface you actually write. It turns "a layer of 8 units
with ReLU" into the tensors and gradients TensorFlow needs. Since Keras 3 it can
also run on PyTorch or JAX instead, but the code you write stays the same.

In practice you import Keras and rarely touch TensorFlow directly.

```python
import keras
from keras import layers
```

## Your own network, in Keras

Here is the 4-5-3 network from the last three pages, written both ways.

<svg viewBox="0 0 680 320" role="img" aria-labelledby="d1-title d1-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d1-title">Each piece of the NumPy network and its Keras equivalent</title>
<desc id="d1-desc">Four rows pairing what you wrote with what Keras calls it. Initialising weights becomes a Dense layer. The forward function becomes calling the model. The cost function becomes the loss argument to compile. The backward pass and the update loop together become fit.</desc>
<text x="24" y="32" font-size="12" font-weight="700" fill="var(--h-space)">WHAT YOU WROTE</text>
<text x="400" y="32" font-size="12" font-weight="700" fill="var(--h-cherry)">WHAT KERAS CALLS IT</text>
<rect x="24" y="52" width="246" height="46" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="40" y="75" dy="0.36em" font-size="12" fill="var(--md-default-fg-color)">initialize(4, 5, 3)</text>
<line x1="272" y1="75" x2="394" y2="75" stroke="var(--h-steel)" stroke-width="1.4" stroke-dasharray="4 3"/>
<rect x="398" y="52" width="258" height="46" rx="8" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="414" y="75" dy="0.36em" font-size="12" fill="var(--md-default-fg-color)">Dense(5), Dense(3)</text>
<rect x="24" y="118" width="246" height="46" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="40" y="141" dy="0.36em" font-size="12" fill="var(--md-default-fg-color)">forward(X, p)</text>
<line x1="272" y1="141" x2="394" y2="141" stroke="var(--h-steel)" stroke-width="1.4" stroke-dasharray="4 3"/>
<rect x="398" y="118" width="258" height="46" rx="8" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="414" y="141" dy="0.36em" font-size="12" fill="var(--md-default-fg-color)">model.predict(X)</text>
<rect x="24" y="184" width="246" height="46" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="40" y="207" dy="0.36em" font-size="12" fill="var(--md-default-fg-color)">cost(A2, Y)</text>
<line x1="272" y1="207" x2="394" y2="207" stroke="var(--h-steel)" stroke-width="1.4" stroke-dasharray="4 3"/>
<rect x="398" y="184" width="258" height="46" rx="8" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="414" y="207" dy="0.36em" font-size="12" fill="var(--md-default-fg-color)">compile(loss=...)</text>
<rect x="24" y="250" width="246" height="52" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="40" y="268" dy="0.36em" font-size="12" fill="var(--md-default-fg-color)">backward(...) and</text>
<text x="40" y="286" dy="0.36em" font-size="12" fill="var(--md-default-fg-color)">the update loop</text>
<line x1="272" y1="276" x2="394" y2="276" stroke="var(--h-steel)" stroke-width="1.4" stroke-dasharray="4 3"/>
<rect x="398" y="250" width="258" height="52" rx="8" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="414" y="276" dy="0.36em" font-size="12" fill="var(--md-default-fg-color)">model.fit(X, y)</text>
</svg>

The right-hand column is the whole of this page. Four ideas, and you have
written all four yourself.

To prove they are the same network rather than merely similar ones, you can
build it in Keras and then push your own trained weights into it:

```python
model = keras.Sequential([
    keras.Input(shape=(4,)),
    layers.Dense(5, activation="tanh"),
    layers.Dense(3, activation="softmax"),
])

# your weights, transposed, because Keras stores them the other way round
model.layers[0].set_weights([p["W1"].T, p["b1"].ravel()])
model.layers[1].set_weights([p["W2"].T, p["b2"].ravel()])

mine  = forward(X, p)                      # (3, 6)
theirs = model.predict(X.T, verbose=0).T   # (3, 6)

print(np.abs(mine - theirs).max())         # 3.7e-08
```

Thirty-seven billionths. That difference is float32 against float64, nothing
more. It is the same function.

!!! warning "Two things are transposed, and you will hit both"

    **Examples are rows in Keras.** Pages two and three put examples in
    columns, so `X` was `(4, 6)`. Keras wants `(6, 4)`. Every Keras model, and
    every dataset that ships with Keras, works this way.

    **Weights are stored the other way too.** Your `W1` is
    `(units, inputs)`. A Keras `Dense` layer stores `(inputs, units)`. Hence
    the `.T` in the code above.

    This is not Keras being awkward. It is the convention the rest of the
    ecosystem uses, and page two warned you it was coming. From here on, rows
    are examples.

## Sequential

Most networks are a straight line of layers, and `Sequential` is for exactly
that case.

```python
model = keras.Sequential([
    keras.Input(shape=(4,)),
    layers.Dense(8, activation="relu"),
    layers.Dense(3, activation="softmax"),
])

model.summary()
```

```
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃ Layer (type)        ┃ Output Shape  ┃   Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━┩
│ dense (Dense)       │ (None, 8)     │        40 │
│ dense_1 (Dense)     │ (None, 3)     │        27 │
└─────────────────────┴───────────────┴───────────┘
 Total params: 67
```

Check that parameter count by hand, because it is the fastest way to confirm
the model is the shape you meant. The first layer has 4 inputs and 8 units, so
$4 \times 8 + 8 = 40$. The second has 8 inputs and 3 units, so
$8 \times 3 + 3 = 27$. Together, 67.

The `None` in the output shape is the batch size, left unspecified because the
model does not care how many examples you hand it.

## The functional API

`Sequential` cannot express a network that branches, merges, or has more than
one input. For those you name each layer's input explicitly.

```python
inputs  = keras.Input(shape=(4,))
hidden  = layers.Dense(8, activation="relu")(inputs)
outputs = layers.Dense(3, activation="softmax")(hidden)

model = keras.Model(inputs=inputs, outputs=outputs)
```

That builds exactly the same 67-parameter model as above. The syntax is heavier
because each layer is called on the thing that feeds it, and that is precisely
what buys you the freedom.

<svg viewBox="0 0 680 262" role="img" aria-labelledby="d2-title d2-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d2-title">Sequential against functional topology</title>
<desc id="d2-desc">On the left, a straight chain of input, dense, dense, output, which Sequential can express. On the right, an input that both feeds a dense layer and skips past it to an add node, which Sequential cannot express and the functional API can.</desc>
<text x="24" y="30" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">Sequential handles this</text>
<rect x="24" y="52" width="296" height="150" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<rect x="46" y="104" width="56" height="42" rx="7" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="1.6"/>
<text x="74" y="125" dy="0.36em" text-anchor="middle" font-size="11" fill="var(--md-default-fg-color)">input</text>
<line x1="104" y1="125" x2="134" y2="125" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="142,125 130,119 130,131" fill="var(--h-steel)"/>
<rect x="144" y="104" width="56" height="42" rx="7" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="1.8"/>
<text x="172" y="125" dy="0.36em" text-anchor="middle" font-size="11" fill="var(--md-default-fg-color)">dense</text>
<line x1="202" y1="125" x2="232" y2="125" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="240,125 228,119 228,131" fill="var(--h-steel)"/>
<rect x="242" y="104" width="56" height="42" rx="7" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="1.8"/>
<text x="270" y="125" dy="0.36em" text-anchor="middle" font-size="11" fill="var(--md-default-fg-color)">dense</text>
<text x="172" y="226" text-anchor="middle" font-size="12" fill="var(--h-space)">one path, start to finish</text>
<text x="360" y="30" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">Only the functional API handles this</text>
<rect x="360" y="52" width="296" height="150" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<rect x="378" y="104" width="54" height="42" rx="7" fill="var(--md-default-bg-color)" stroke="var(--h-steel)" stroke-width="1.6"/>
<text x="405" y="125" dy="0.36em" text-anchor="middle" font-size="11" fill="var(--md-default-fg-color)">input</text>
<line x1="434" y1="125" x2="464" y2="125" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="472,125 460,119 460,131" fill="var(--h-steel)"/>
<rect x="474" y="104" width="54" height="42" rx="7" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="1.8"/>
<text x="501" y="125" dy="0.36em" text-anchor="middle" font-size="11" fill="var(--md-default-fg-color)">dense</text>
<line x1="530" y1="125" x2="560" y2="125" stroke="var(--h-steel)" stroke-width="1.6"/>
<polygon points="568,125 556,119 556,131" fill="var(--h-steel)"/>
<circle cx="592" cy="125" r="18" fill="var(--h-surface)" stroke="var(--h-cherry)" stroke-width="2"/>
<text x="592" y="125" dy="0.36em" text-anchor="middle" font-size="14" fill="var(--md-default-fg-color)">+</text>
<path d="M 405 102 C 405 72, 592 72, 592 105" fill="none" stroke="var(--h-cherry)" stroke-width="1.8"/>
<text x="498" y="66" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-cherry)">skip connection</text>
<text x="508" y="226" text-anchor="middle" font-size="12" fill="var(--h-space)">the input reaches the end by two routes</text>
</svg>

Use `Sequential` until it stops being enough. That skip connection on the right
is the idea behind ResNet, which you will meet in the computer vision block, so
you will need the functional API before long.

## What compile does

`compile` attaches three things to the model and trains nothing.

```python
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
```

The **optimizer** is the rule for turning gradients into weight updates. Yours
was `p[k] -= learning_rate * grads[k]`, which is plain gradient descent. The
**loss** is the number being minimised, and yours was cross-entropy. The
**metrics** are extra numbers reported for your benefit and never used for
training. Accuracy is a metric, not a loss, because you cannot differentiate it.

### Choosing a loss and an optimizer

Use this table now and learn the reasoning on the next page.

| Your job | Loss | Labels look like |
| --- | --- | --- |
| Yes or no | `binary_crossentropy` | 0 or 1 |
| One of k classes | `sparse_categorical_crossentropy` | 2, 0, 1, … |
| One of k classes | `categorical_crossentropy` | one-hot columns |
| Predict a number | `mse` | any number |

The two multiclass losses compute the identical thing. `sparse_` takes integer
labels and one-hots them internally, which saves you a step. If you already
built one-hot vectors on page two, use the other one.

For the optimizer, start with `"adam"` and change it only when you have a
reason. The next page gives you reasons.

## fit, and reading what it prints

```python
history = model.fit(
    X_train, y_train,
    epochs=40,
    batch_size=32,
    validation_split=0.2,
)
```

That single call does everything your training loop did: split off a validation
set, shuffle, cut the rest into batches, run forward, compute the loss, run
backward, update every weight, and repeat for 40 epochs.

<svg viewBox="0 0 680 206" role="img" aria-labelledby="d3-title d3-desc" style="width:100%;height:auto;margin:1.4rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="d3-title">Anatomy of one line of fit output</title>
<desc id="d3-desc">A line of training output broken into labelled parts: the batch counter fifteen of fifteen, the time per step, then accuracy and loss measured on the training batches, then validation accuracy and validation loss measured on data held out from training.</desc>
<text x="24" y="30" font-size="12" font-weight="700" fill="var(--h-space)">EPOCH 20/40</text>
<rect x="24" y="48" width="632" height="44" rx="8" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1.5"/>
<text x="40" y="70" dy="0.36em" font-size="12.5" fill="var(--md-default-fg-color)">15/15</text>
<text x="92" y="70" dy="0.36em" font-size="12.5" fill="var(--h-space)">0s 7ms/step</text>
<text x="190" y="70" dy="0.36em" font-size="12.5" fill="var(--md-default-fg-color)">accuracy: 0.8938</text>
<text x="326" y="70" dy="0.36em" font-size="12.5" fill="var(--md-default-fg-color)">loss: 0.3991</text>
<text x="432" y="70" dy="0.36em" font-size="12.5" fill="var(--h-cherry)">val_accuracy: 0.8833</text>
<text x="588" y="70" dy="0.36em" font-size="12.5" fill="var(--h-cherry)">val_loss: 0.4038</text>
<line x1="52" y1="94" x2="52" y2="118" stroke="var(--h-steel)" stroke-width="1.3"/>
<text x="52" y="134" text-anchor="middle" font-size="11" fill="var(--h-space)">batches done</text>
<text x="52" y="150" text-anchor="middle" font-size="11" fill="var(--h-space)">this epoch</text>
<line x1="258" y1="94" x2="258" y2="118" stroke="var(--h-steel)" stroke-width="1.3"/>
<text x="258" y="134" text-anchor="middle" font-size="11" fill="var(--h-space)">measured on data it</text>
<text x="258" y="150" text-anchor="middle" font-size="11" fill="var(--h-space)">is training on</text>
<line x1="540" y1="94" x2="540" y2="118" stroke="var(--h-cherry)" stroke-width="1.3"/>
<text x="540" y="134" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-cherry)">measured on data held back</text>
<text x="540" y="150" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-cherry)">from training</text>
<text x="340" y="186" text-anchor="middle" font-size="12" fill="var(--h-space)">watch the gap between the two pairs: that gap is the subject of the regularization page</text>
</svg>

Training the 4-5-3 network with 8 hidden units on 600 examples gives this:

| Epoch | loss | accuracy | val_loss | val_accuracy |
| --- | --- | --- | --- | --- |
| 1 | 1.1277 | 0.4667 | 1.0966 | 0.4583 |
| 10 | 0.6495 | 0.6979 | 0.6401 | 0.6917 |
| 20 | 0.3991 | 0.8938 | 0.4038 | 0.8833 |
| 40 | 0.2488 | 0.9104 | 0.2484 | 0.9000 |

Compare that first row to page three, where the same data started at a cost of
1.0961. Here it is 1.1277 after a full epoch of updates, because Adam's default
learning rate is 0.001 and yours was 0.5. Keras is not doing something cleverer.
It is taking much smaller steps, and it needs more of them.

`history.history` is a dictionary holding `loss`, `accuracy`, `val_loss` and
`val_accuracy`, one entry per epoch. Plot those four and you have the diagnostic
picture that the next two pages are built on.

!!! tip "Always pass validation data"

    `validation_split=0.2` holds back the last 20 percent of what you gave it.
    Without it you get `loss` and `accuracy` only, which tell you how well the
    model has memorised the training set and nothing about whether it learned
    anything.

    Note the word *last*. `validation_split` takes the final slice **before**
    shuffling, so if your data is sorted by class your validation set will be
    one class. Shuffle before you call `fit`, or pass `validation_data`
    explicitly.

## Callbacks

A callback is code Keras runs at the end of every epoch.

```python
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True),
    keras.callbacks.ModelCheckpoint(
        "best.keras", monitor="val_loss", save_best_only=True),
    keras.callbacks.TensorBoard(log_dir="logs"),
]

history = model.fit(X_train, y_train, epochs=60,
                    validation_split=0.2, callbacks=callbacks)
```

**EarlyStopping** watches `val_loss` and stops when it has not improved for
`patience` epochs. `restore_best_weights=True` then rolls the model back to its
best epoch rather than leaving it at the worst one it finished on. That argument
is off by default and it is almost always what you want.

**ModelCheckpoint** writes the model to disk whenever it improves, so a crash
at epoch 55 does not cost you the run.

Early stopping only stops when progress stops. On the run above it was asked
for 60 epochs and used all 60, because `val_loss` was still falling. That is
the callback working, not failing.

## Evaluate, and predict

```python
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"test loss {loss:.4f}  test accuracy {accuracy:.4f}")
# test loss 0.3118  test accuracy 0.8667
```

`evaluate` returns the loss followed by whatever metrics you named in
`compile`. It only measures, so you can run it on the test set once, at the end,
exactly as trimester one taught.

```python
probabilities = model.predict(X_new, verbose=0)   # (n_examples, 3)
classes = probabilities.argmax(axis=1)
```

`predict` returns probabilities, not labels, because the last layer is softmax.
Turning those into a decision is your job, and `argmax` is the same line you
wrote for decoding one-hot vectors on page two. Note `axis=1`, because examples
are rows here.

!!! warning "Test accuracy is lower than validation accuracy here"

    Validation accuracy finished at 0.9000 and test accuracy came out at
    0.8667. That is normal and worth noticing. Every decision made while
    watching the validation score leaks a little information into the model,
    so the validation score is mildly optimistic. The test set, touched once,
    is the honest number.

## Saving a trained model

Two different things to save, for two different reasons.

```python
model.save("model.keras")                 # architecture + weights + optimizer
model.save_weights("model.weights.h5")    # weights only
```

```python
reloaded = keras.models.load_model("model.keras")   # ready to use immediately
```

Saving the **whole model** gives you a file that describes itself. Loading it
needs no knowledge of how the model was built, and training can resume where it
stopped because the optimizer state travels with it. This is what you want
almost always.

Saving **weights only** produces a smaller file that is useless on its own: to
load it you must first build an identical architecture in code. That is the
right choice when the architecture lives in your repository anyway, or when you
are loading pretrained weights into a model you have modified, which is exactly
what transfer learning does in the vision block.

```python
fresh = keras.Sequential([
    keras.Input(shape=(4,)),
    layers.Dense(8, activation="relu"),
    layers.Dense(3, activation="softmax"),
])
fresh.load_weights("model.weights.h5")    # fails if the shapes do not match
```

Both round-trip exactly. For the model above, `model.keras` is 21,833 bytes and
`model.weights.h5` is 19,896 bytes, and predictions from the reloaded models are
identical to the originals.

This is the grown-up version of pickling your dictionary on page three, and it
is safer: a `.keras` file stores a description of the model rather than
arbitrary Python objects.

## TensorBoard

TensorBoard is a small web page that draws your training curves as they happen,
and keeps every run so you can compare them.

```bash
pip install tensorboard      # it does not come with tensorflow
tensorboard --logdir logs
```

Then open the address it prints. With the `TensorBoard` callback attached, loss
and metrics appear live, and each run shows up as its own line.

It earns its setup cost once you are comparing runs, which starts on the
hyperparameter tuning page. For a single model, plotting `history.history` with
matplotlib is faster.

## The dataset for the rest of this block

Everything from here uses **Fashion-MNIST**: 70,000 greyscale images, 28 by 28
pixels, in ten clothing categories. It ships with Keras.

```python
(X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

print(X_train.shape, y_train.shape)     # (60000, 28, 28) (60000,)

X_train = X_train.reshape(60000, 784).astype("float32") / 255.0
X_test  = X_test.reshape(10000, 784).astype("float32") / 255.0
```

Two things happen in that reshape. The 28 by 28 image is flattened into a row of
784 numbers, because a dense layer takes a flat vector. And the pixel values,
which arrive as integers from 0 to 255, are divided by 255 to land between 0 and
1, because page five explains what large inputs do to training.

Flattening throws away every fact about which pixels were next to each other.
That it works at all is surprising, and that it stops working on larger images
is the opening argument of the computer vision block.

## What to take from this page

Keras is your own code with better names. `Dense` is `initialize`, `predict` is
`forward`, `compile` chooses the loss, and `fit` is `backward` plus the update
loop.

Rows are examples now. Weights are transposed too. Both will bite you once.

`compile` attaches, `fit` trains, `evaluate` measures, `predict` returns
probabilities. Use `validation_split` every time, watch the gap between `loss`
and `val_loss`, and save with `model.save` unless you have a specific reason to
save weights alone.

And none of this chose a learning rate, an optimizer, or a layer size. Those
are the next three pages.

<div class="grid cards" markdown>

-   **Next**

    ---

    Learning rates, momentum, Adam, and why the default is not always right.

    [Optimization](optimization.md)

-   **Back one step**

    ---

    The sixty lines of NumPy that everything on this page replaces.

    [How a network learns](backprop.md)

-   **Coming up**

    ---

    That gap between `loss` and `val_loss` is overfitting, and here is what to
    do about it.

    [Regularization](regularization.md)

</div>
