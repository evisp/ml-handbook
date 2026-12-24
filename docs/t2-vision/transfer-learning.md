# Transfer learning

<span class="badge">70 minutes</span>
<span class="badge">Needs: Classic architectures</span>

Almost nobody trains a vision model from scratch. They start from one that has
already seen millions of images and adapt it. This page is how, and when it
does not work.

!!! note "This page is being written"

    Planned sections:

    - What a pretrained network already knows
    - Feature extraction: freeze everything, replace the head
    - Fine tuning: unfreeze the top, lower the learning rate
    - Choosing between the two, based on how much data you have
    - When transfer learning fails, and the domain gap that causes it
