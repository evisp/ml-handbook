# Object detection with YOLO

<span class="badge">80 minutes</span>
<span class="badge">Needs: Detection, boxes and metrics</span>

The idea in the name: you only look once. Earlier detectors ran a classifier
many times over one image. YOLO does it in a single pass, which is what makes
real time detection possible.

!!! note "This page is being written"

    Planned sections:

    - What came before, and why it was too slow
    - The grid, the anchor boxes, and the output tensor
    - Reading a YOLO prediction by hand
    - Running a pretrained model on your own images
    - Training on your own classes
    - Confidence thresholds, and the trade off you are choosing
