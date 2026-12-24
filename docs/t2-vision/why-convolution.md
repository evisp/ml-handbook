# Why images break dense networks

<span class="badge">30 minutes</span>
<span class="badge">Needs: Building a network</span>

A short page with one number in it. Work out how many weights a dense layer
needs for a colour photograph and convolution stops looking like a new
technique and starts looking like the only sensible option.

!!! note "This page is being written"

    Planned sections:

    - Counting the weights in a dense layer on a 224 by 224 colour image
    - Why that is not just slow, it is unlearnable
    - What a pixel's neighbours tell you that a flattened vector loses
    - Two ideas that fix it: local connections and shared weights
