# Data augmentation

<span class="badge">50 minutes</span>
<span class="badge">Needs: Convolutional networks</span>

The cheapest way to get more data is to make more of it out of what you have.
This page covers how, and the transforms that quietly destroy your labels.

!!! note "This page is being written"

    Planned sections:

    - Why augmentation is regularisation
    - Flips, crops, rotations, colour shifts
    - Augmentation that breaks the label, with examples
    - Doing it in the data pipeline instead of on disk
    - Augmenting training data only, and never the test set
