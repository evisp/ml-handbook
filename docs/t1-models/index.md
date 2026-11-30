# Classic models

<span class="badge">7 pages</span>
<span class="badge">about 9 hours of reading</span>

The data half is finished. This is where a model finally reads the table you
spent a trimester learning to build.

These pages carry the concepts. The tasks live on the intranet and follow the
same order, so read the page for a topic before you start its project and come
back to it while you work. The four groups below are the order to go in:
**Classification** sets up the vocabulary everything else uses, the supervised
pages are where most of your project time goes, the unsupervised pages cover
what you can do with no target column, and the reference page is the one the
others keep pointing back to.

## Start here

<div class="grid cards" markdown>

-   :material-map-outline: **Classification**

    ---

    The map for this group. Classification against regression, the families of
    algorithms, how to judge a model, and what a baseline is for.

    [Open](classification.md)

</div>

## Supervised models

<div class="grid cards" markdown>

-   :material-chart-line-variant: **Linear Models**

    ---

    Coefficients, decision boundaries and the models that are still the default
    wherever somebody has to explain the answer.

    [Open](linear-models.md)

-   :material-file-tree: **Tree-Based Models**

    ---

    Splits, depth and ensembles. Usually the strongest thing you will run on
    tabular data.

    [Open](tree-models.md)

</div>

## Unsupervised models

<div class="grid cards" markdown>

-   :material-shape-outline: **Unsupervised Learning**

    ---

    What you can learn when nobody gave you a target column, and why having no
    score to check against changes how you work.

    [Open](unsupervised-learning.md)

-   :material-scatter-plot: **Clustering**

    ---

    Finding the groups, choosing how many, and showing evidence that they are
    not an accident. k-means, Gaussian mixtures, hierarchical and DBSCAN.

    [Open](clustering.md)

-   :material-arrow-collapse-all: **Dimensionality Reduction**

    ---

    Why distance stops working as columns pile up, and how PCA throws columns
    away without throwing away what was in them.

    [Open](dimensionality-reduction.md)

</div>

## Reference

<div class="grid cards" markdown>

-   :material-target: **Bias, Variance and Tuning**

    ---

    What every knob in the pages above is actually turning, how to tell a model
    that is too simple from one that is too complex, and how to search for
    settings without fooling yourself.

    [Open](bias-variance.md)

</div>

!!! tip "The model is rarely the interesting part"

    Switching between reasonable algorithms moves your score a couple of points.
    The work you did in the last two groups moves it far more. Every project
    here assumes a properly prepared, properly split dataset, and will punish you
    quietly if it does not have one.
