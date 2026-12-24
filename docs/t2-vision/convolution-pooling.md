# Convolution and pooling

<span class="badge">85 minutes</span>
<span class="badge">Needs: Why images break dense networks</span>

The mechanics, in NumPy first. A convolution is a small window sliding over an
image and multiplying as it goes. Write that loop once and the rest of this
block reads easily.

!!! note "This page is being written"

    Planned sections:

    - A kernel as a small matrix, applied by hand
    - Edge detectors you can write yourself
    - Stride, padding, and the output size formula
    - Convolution over several channels
    - Max and average pooling, and what pooling throws away
    - The whole thing in NumPy, then the same thing in one Keras line
