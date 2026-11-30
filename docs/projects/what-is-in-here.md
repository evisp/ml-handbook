# Project 5: What is in here?

<span class="badge badge--time">Due 23 December</span>
<span class="badge badge--level">Classic models</span>
<span class="badge">Groups of 3 or 4</span>
<span class="badge">Five datasets</span>

Project 4 gave you a column with the answers in it. This one does not. You get a
table, or a pile of images, or a folder of text, and a question that amounts to
"what is going on in here".

## What you are doing

Five groups, five datasets, and the same eight phases.

<svg viewBox="0 0 680 212" role="img" aria-labelledby="p1-title p1-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="p1-title">The eight phases of this project</title>
<desc id="p1-desc">Eight phases in order: load and look at the data, choose which columns go in, scale or justify not scaling, reduce with PCA if it helps, group with k-means or a Gaussian mixture or Ward linkage, validate by checking stability, profile what is in each group, and name the groups and defend the names. Validation loops back to the grouping step, because a result that is not stable sends you back rather than forward. There is no score at the end, which is what makes this project different from the last one.</desc>
<defs><marker id="p1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="var(--h-steel)"/></marker></defs>
<text x="340" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">Every group does these eight things, whatever the data is</text>
<text x="340" y="42" text-anchor="middle" font-size="11" fill="var(--h-space)">Phase 5 is the one groups skip, and phase 7 is the one they get wrong.</text>
<rect x="14" y="66" width="74" height="62" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<circle cx="51" cy="53" r="10" fill="var(--h-steel)"/>
<text x="51" y="53" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">0</text>
<text x="51" y="88" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">load</text>
<text x="51" y="116" text-anchor="middle" font-size="8.4" fill="var(--h-space)">and look at it</text>
<line x1="89" y1="97" x2="95" y2="97" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#p1a)"/>
<rect x="97" y="66" width="74" height="62" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<circle cx="134" cy="53" r="10" fill="var(--h-steel)"/>
<text x="134" y="53" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">1</text>
<text x="134" y="83" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">choose</text>
<text x="134" y="96" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">columns</text>
<text x="134" y="116" text-anchor="middle" font-size="8.4" fill="var(--h-space)">what goes in</text>
<line x1="172" y1="97" x2="178" y2="97" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#p1a)"/>
<rect x="180" y="66" width="74" height="62" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<circle cx="217" cy="53" r="10" fill="var(--h-steel)"/>
<text x="217" y="53" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">2</text>
<text x="217" y="88" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">scale</text>
<text x="217" y="116" text-anchor="middle" font-size="8.4" fill="var(--h-space)">or justify not</text>
<line x1="255" y1="97" x2="261" y2="97" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#p1a)"/>
<rect x="263" y="66" width="74" height="62" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<circle cx="300" cy="53" r="10" fill="var(--h-steel)"/>
<text x="300" y="53" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">3</text>
<text x="300" y="88" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">reduce</text>
<text x="300" y="116" text-anchor="middle" font-size="8.4" fill="var(--h-space)">PCA, if it helps</text>
<line x1="338" y1="97" x2="344" y2="97" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#p1a)"/>
<rect x="346" y="66" width="74" height="62" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<circle cx="383" cy="53" r="10" fill="var(--h-steel)"/>
<text x="383" y="53" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">4</text>
<text x="383" y="88" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">group</text>
<text x="383" y="116" text-anchor="middle" font-size="8.4" fill="var(--h-space)">k-means or GMM</text>
<line x1="421" y1="97" x2="427" y2="97" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#p1a)"/>
<rect x="429" y="66" width="74" height="62" rx="9" fill="var(--h-cherry-wash)" stroke="var(--h-cherry-line)"/>
<circle cx="466" cy="53" r="10" fill="var(--h-cherry)"/>
<text x="466" y="53" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">5</text>
<text x="466" y="88" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--h-cherry)">validate</text>
<text x="466" y="116" text-anchor="middle" font-size="8.4" fill="var(--h-space)">stability</text>
<line x1="504" y1="97" x2="510" y2="97" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#p1a)"/>
<rect x="512" y="66" width="74" height="62" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<circle cx="549" cy="53" r="10" fill="var(--h-steel)"/>
<text x="549" y="53" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">6</text>
<text x="549" y="88" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">profile</text>
<text x="549" y="116" text-anchor="middle" font-size="8.4" fill="var(--h-space)">what is in each</text>
<line x1="587" y1="97" x2="593" y2="97" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#p1a)"/>
<rect x="595" y="66" width="74" height="62" rx="9" fill="var(--h-cherry-wash)" stroke="var(--h-cherry-line)"/>
<circle cx="632" cy="53" r="10" fill="var(--h-cherry)"/>
<text x="632" y="53" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">7</text>
<text x="632" y="88" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--h-cherry)">name</text>
<text x="632" y="116" text-anchor="middle" font-size="8.4" fill="var(--h-space)">and defend it</text>
<polyline points="466,132 466,148 383,148 383,132" fill="none" stroke="var(--h-cherry)" stroke-width="1.8" stroke-dasharray="5 4" marker-end="url(#p1a)"/>
<text x="424" y="162" text-anchor="middle" font-size="9.6" fill="var(--h-cherry)">not stable, go back</text>
<text x="340" y="196" text-anchor="middle" font-size="12" fill="var(--h-graphite)">Notice what is missing at the end. There is no test set and no score. You finish with a judgment you have to defend.</text>
</svg>

The hard part is not getting a result. Four lines of scikit-learn produce a
result on any of these datasets, and it will look convincing whether or not
there is anything there. The hard part is what you do afterwards to find out
whether to believe it.

Three of the five datasets have labels. You are not allowed to use them to
build anything. You use them at the end, as a grader, to check how close your
discovery came to something real. That is a luxury you will not have on your
own data, and the point of having it here is to see how a method you cannot
score behaves when, just this once, you can.

## What everyone must show

| | Phase | What is in the notebook |
|---|---|---|
| 0 | Load and look | Shape, column types, a plot or a sample of the raw data before anything else |
| 1 | Choose columns | Which columns go in and which you dropped, with a reason for each |
| 2 | Scale | Scaled or not, and the sentence justifying which. Not optional |
| 3 | Reduce | PCA with the variance curve, how many components you kept, and why |
| 4 | Group | At least two methods from k-means, Gaussian mixtures and Ward linkage |
| 5 | Choose the number | Elbow, silhouette and BIC where available, and what you did when they disagreed |
| 6 | Validate | The stability check, with a number |
| 7 | Profile and name | What distinguishes each group, and names you can defend from the table |

## The rules

!!! warning "Labels are the grader, never the teacher"
    If your dataset has labels, they do not go into `fit`, they do not help you
    choose k, and they do not pick your columns. You decide everything first,
    write down what you decided, and only then look. A group that peeks will be
    obvious on presentation day, because the choices will be suspiciously
    correct and nobody will be able to explain how they were made.

!!! warning "Scaling is a decision you argue for"
    Both answers are defensible depending on the data, and the wrong one can
    halve your result. On a table with mixed units, scaling is close to
    mandatory. On images, where every column is already a pixel in the same
    range, standardising can make things clearly worse by inflating the
    near-constant border pixels into noise. Run it both ways, report both
    numbers, and say which you kept.

!!! warning "t-SNE is for looking at, not for building on"
    You may use it to produce a picture. You may not cluster its output, feed
    it to anything, or read distances off it. If it appears on your poster,
    the caption says which settings produced it.

## What you hand in

**The notebook.** The eight phases in order, each with the decision written
down in a sentence before the code that acts on it. It must run top to bottom
on a fresh kernel. If your data needs downloading, cache it to a file and make
the notebook work from the cache with the wifi off.

**The poster.** One landscape page, PDF.

<svg viewBox="0 0 680 384" role="img" aria-labelledby="p2-title p2-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="p2-title">The poster layout</title>
<desc id="p2-desc">One landscape page. A title strip across the top holding a full sentence finding. Below it, a large area on the left for the one figure that carries the poster, and a narrower column on the right for the evidence: how many groups there are, how that number was chosen, and the stability score. A strip across the bottom holds what the groups turned out to be, and what you are not claiming.</desc>
<text x="340" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">Fill this frame. Do not redesign it.</text>
<rect x="83" y="35" width="514" height="304" rx="11" fill="none" stroke="var(--h-steel)" stroke-width="1.4" stroke-dasharray="6 4"/>
<text x="74" y="187" text-anchor="middle" font-size="10.5" fill="var(--h-space)" transform="rotate(-90 74 187)">one landscape page</text>
<rect x="90" y="42" width="500" height="56" rx="7" fill="var(--h-cherry-wash)" stroke="var(--h-cherry-line)" stroke-width="1.6"/>
<text x="340" y="65" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--h-cherry)">Your finding, as a full sentence</text>
<text x="340" y="82" text-anchor="middle" font-size="9.6" fill="var(--h-space)">not "Clustering of the digits dataset"</text>
<rect x="90" y="106" width="318" height="150" rx="7" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1"/>
<text x="249" y="176" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">The one figure</text>
<text x="249" y="193" text-anchor="middle" font-size="9.6" fill="var(--h-space)">the picture somebody remembers</text>
<rect x="416" y="106" width="174" height="150" rx="7" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1"/>
<text x="503" y="164" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">The evidence</text>
<text x="503" y="181" text-anchor="middle" font-size="9.6" fill="var(--h-space)">how many groups,</text>
<text x="503" y="194" text-anchor="middle" font-size="9.6" fill="var(--h-space)">how you chose it,</text>
<text x="503" y="207" text-anchor="middle" font-size="9.6" fill="var(--h-space)">the stability score</text>
<rect x="90" y="264" width="244" height="68" rx="7" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1"/>
<text x="212" y="293" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">What the groups are</text>
<text x="212" y="310" text-anchor="middle" font-size="9.6" fill="var(--h-space)">one honest line each</text>
<rect x="342" y="264" width="248" height="68" rx="7" fill="var(--h-cherry-wash)" stroke="var(--h-cherry-line)" stroke-width="1.6"/>
<text x="466" y="293" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--h-cherry)">What you are not claiming</text>
<text x="466" y="310" text-anchor="middle" font-size="9.6" fill="var(--h-space)">the limits, in your own words</text>
<text x="340" y="366" text-anchor="middle" font-size="12" fill="var(--h-graphite)">The bottom right box is the one that separates a good poster from a confident one.</text>
</svg>

The title is a finding written as a full sentence. "Four of the ten digits do
not separate at all" is a title. "Clustering analysis of the digits dataset" is
a label on a folder.

**The repository.**

```text
project-5/
  data/            cached data, so the notebook runs offline
  notebook.ipynb
  poster.pdf
  README.md        two paragraphs: what you found, what you would not claim
```

## The one thing that separates a good project from a confident one

Every group will produce clusters. The difference will be whether you can show
the clusters are a property of the data rather than of the seed you happened to
use.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

n = len(X_ready)

def sample_labels(seed, k):
    idx = np.sort(np.random.default_rng(seed).choice(n, int(n * 0.8), replace=False))
    return idx, KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X_ready[idx])

def stability(k, trials=20):
    scores = []
    for t in range(trials):
        ia, la = sample_labels(1000 + 2 * t, k)
        ib, lb = sample_labels(1001 + 2 * t, k)
        shared = np.intersect1d(ia, ib)
        pa = {v: i for i, v in enumerate(ia)}
        pb = {v: i for i, v in enumerate(ib)}
        scores.append(adjusted_rand_score([la[pa[v]] for v in shared], [lb[pb[v]] for v in shared]))
    return float(np.mean(scores))

print(round(stability(k=3), 2))
```

Run it at your chosen number of groups and at one either side. A number near 1
means the grouping survives being resampled. A number near 0 means you found a
seed, not a structure, and the honest poster says so.

It is worth knowing what this check cannot do. On data with only two or three
columns it reports high agreement even when there is no structure at all, so a
stable result has passed a test it could have failed rather than been proved.
Most of you have far more columns than that, where it bites properly.
## The five briefs

=== "Group A: ten digits, or fewer?"

    **The question.** Everybody knows there are ten digits. Does the data know?
    Find the groups without looking at the labels, decide for yourself how many
    there are, and only then check how close you came.

    **The data.** Bundled with scikit-learn. No download, nothing to cache.

    ```python
    from sklearn.datasets import load_digits

    d = load_digits()
    X, y = d.data, d.target      # 1797 rows, 64 columns, 8 by 8 images
    ```

    **Must do.** Choose the number of groups from the elbow, the silhouette and
    the BIC, with the labels untouched, and write down your answer before you
    look. Run k-means and a Gaussian mixture. Reshape every cluster centre back
    into an 8 by 8 image and put them on the poster, because a centre you can
    look at is worth more than a centroid table. Then cross-tabulate your
    clusters against the true digits and report which digits the method found,
    which it merged, and which it split in two.

    **Watch out for.** Twelve of the 64 pixels are almost always blank, so
    standardising inflates them into noise. Run it both ways. Also resist
    deciding on ten groups because you know there are ten digits. That number
    is a hypothesis, and this project is about testing it.

    **If you finish early.** Load the full 28 by 28 MNIST through
    `fetch_openml("mnist_784")` and find out whether more pixels makes the
    separation better or worse.

=== "Group B: how few numbers is a jumper?"

    **The question.** Each garment arrives as 784 numbers. How many of those do
    you actually need before a person can still tell what it is, and does
    working in that smaller space change what the clustering finds?

    **The data.** Fashion-MNIST, 70,000 images of clothing in ten classes. You
    will also meet it again in the second trimester, so this is a head start.

    ```python
    from sklearn.datasets import fetch_openml

    d = fetch_openml("Fashion-MNIST", version=1, as_frame=False)
    X, y = d.data, d.target.astype(int)
    ```

    Cache it to disk the first time, so the notebook runs offline afterwards.

    **Must do.** The variance curve, and how many components reach 90 per cent.
    Reconstruct the same four garments from 5, 20, 50 and 150 components and put
    that ladder on the poster. Cluster in the reduced space and in the raw
    space, and compare both the quality and the time taken. Finish with a t-SNE
    picture of a sample, at two different perplexities.

    **Watch out for.** 70,000 rows will stall t-SNE and anything hierarchical.
    Take a random sample of about 5,000 and say on the poster that you did.
    Expect the four upper-body garments to give you trouble, and do not hide it.

    **If you finish early.** Find the number of components at which you
    personally can no longer tell the reconstruction from the original, and
    compare it with what the variance curve recommended.

=== "Group C: a face in fifty numbers"

    **The question.** PCA on faces produces components that are themselves
    faces. What do they look like, how many do you need to rebuild somebody
    recognisably, and do the groups you find correspond to people?

    **The data.** Forty people, ten photographs each, 64 by 64 pixels.

    ```python
    from sklearn.datasets import fetch_olivetti_faces

    d = fetch_olivetti_faces()
    X, y = d.data, d.target      # 400 rows, 4096 columns
    ```

    **Must do.** Show the first sixteen components as images. That grid is your
    poster. Show the variance curve and a reconstruction ladder. Then cluster in
    the reduced space and answer the real question: does one cluster correspond
    to one person, or does the method group by something else entirely, such as
    glasses, lighting or head angle?

    **Watch out for.** You have 4096 columns and 400 rows, so PCA can return at
    most 400 components and the data is extremely sparse in that space. Ten
    examples per person also makes the stability check noisy, so run more trials
    than the others and report the spread rather than just the mean.

    **If you finish early.** Rebuild one person's face using only the components
    fitted on everybody else, and see what survives.

    !!! question "Worth half a slide"

        This is face data, and the task is working out who somebody is from a
        photograph without being told. Put one honest paragraph on the poster
        about where that is used and who gets to decide.

=== "Group D: what are these people talking about?"

    **The question.** Four discussion groups, thousands of posts, no topic
    labels in sight. Recover the topics from the words alone, then name them.

    **The data.** Pick four categories that are clearly different, for example
    `sci.space`, `comp.graphics`, `rec.autos` and `rec.sport.baseball`.

    ```python
    from sklearn.datasets import fetch_20newsgroups

    cats = ["sci.space", "comp.graphics", "rec.autos", "rec.sport.baseball"]
    d = fetch_20newsgroups(subset="all", categories=cats,
                           remove=("headers", "footers", "quotes"))
    ```

    **Must do.** Turn the text into numbers with `TfidfVectorizer`, reduce with
    `TruncatedSVD`, which is PCA for sparse data, and cluster. For each cluster,
    print the fifteen highest-weighted terms, and write the name you would give
    it from those terms alone. Then compare your names against the real
    categories and report how many you got.

    **Watch out for.** Leaving `remove=` out is the classic mistake. Without it
    you will cluster on email signatures and quoted replies and get a beautiful
    result that is about nothing. Set `min_df` and `max_df` so you drop terms
    appearing almost never and almost everywhere. Your naming is a human
    judgment, so say on the poster who did the naming and whether they had seen
    the categories first.

    **If you finish early.** Add a fifth category that overlaps one you already
    have, such as `sci.electronics` next to `comp.graphics`, and find out
    whether the method still separates them.

=== "Group E: how many kinds of country are there?"

    **The question.** Group the world's countries by how they actually live
    rather than by region, then say what each group has in common. And since no
    country is purely one type, use a method that can say a country is 70 per
    cent one group and 30 per cent another.

    **The data.** World Bank indicators. Choose eight to ten covering health,
    wealth, education, infrastructure and population, for one recent year.

    ```python
    # pip install wbgapi
    import wbgapi as wb

    codes = ["NY.GDP.PCAP.CD", "SP.DYN.LE00.IN", "SP.DYN.IMRT.IN",
             "SP.DYN.TFRT.IN", "SP.URB.TOTL.IN.ZS", "IT.NET.USER.ZS"]
    df = wb.data.DataFrame(codes, time=2021, labels=True, skipAggs=True)
    ```

    Add the indicators you want, save the result to CSV, and work from the CSV.
    If the package gives you trouble, download the same indicators as CSV from
    data.worldbank.org and move on.

    **Must do.** Show what happens without scaling first, because GDP per capita
    runs to tens of thousands while fertility runs to single digits, and the
    unscaled result is a good opening slide. Then cluster properly. Use Ward
    linkage and show the dendrogram, since the tree tells you something a flat
    grouping cannot. Use a Gaussian mixture and report `predict_proba` for a
    handful of countries, including at least two that sit between groups. Name
    the groups from the profile table.

    **Watch out for.** Missing values are everywhere in this data. Decide
    whether to drop countries or drop indicators and justify it, because
    dropping countries quietly removes the poorest ones and changes your answer.
    `skipAggs=True` is there to stop "World" and "Euro area" being clustered as
    if they were countries. Check it worked.

    **If you finish early.** Run the same pipeline for 1990 and for 2021 and
    find the countries that changed group.

    !!! question "Worth half a slide"

        You are about to put labels on countries, and whatever you call group 3
        is what people will remember. Write down the names you chose and one
        sentence on what each one might unfairly imply.
## What you will be asked

The same five questions to every group, published now so there are no
surprises.

1. **How did you decide on that number of groups, and what did the three
   methods say?** If they disagreed, we want to hear how you broke the tie.
2. **Show us your stability number.** What is it at your chosen number of
   groups, and at one either side?
3. **Which of your groups would you not defend?** Every result has a weak one.
   Naming it yourself is worth more than hoping nobody asks.
4. **What did you decide about scaling, and what happened when you tried it the
   other way?** Both numbers, please.
5. **Somebody wants to act on this tomorrow.** What is the one thing you would
   tell them not to do with it?

## Before you run anything

!!! tip "Write down what you expect"

    On paper, before any code: how many groups do you think are in there, and
    what do you think will separate them? Put the paper in the repository at
    the end.

    This costs you five minutes and it is the only protection you have against
    the thing that ruins unsupervised projects, which is finding exactly what
    you went in expecting and never noticing that you did.

A last word on what counts as a good result here. Project 4 had a scoreboard and
you could win on it. This one does not. A group that reports three solid groups,
one doubtful one, and a clear account of what they cannot claim has done better
work than a group presenting ten confident clusters with nothing behind them.
The honest version is also the harder one to produce, which is rather the point.

[Back to all projects](index.md){ .h-button }
