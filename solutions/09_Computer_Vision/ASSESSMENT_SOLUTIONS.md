# Module 09 Assessment Solutions

1. **Conv2d Output & Depthwise Separable**:
   - Output spatial size: $\\lfloor (64 + 2(1) - 3) / 2 \\rfloor + 1 = 32 \\implies$ `(B, 64, 32, 32)`.
   - Standard Conv params: $64 \\times 32 \\times 3 \\times 3 = 18{,}432$.
   - Depthwise Separable params: $(32 \\times 1 \\times 3 \\times 3) + (64 \\times 32 \\times 1 \\times 1) = 288 + 2{,}048 = 2{,}336$ (~7.9x reduction!).
2. **IoU & NMS**:
   - Intersection box: `[5, 5, 10, 10]` $\\implies$ area $25$. Union $= 100 + 100 - 25 = 175$. $\\text{IoU} = 25 / 175 = 1/7 \\approx 0.1429$.
   - Sorting descending ensures the highest-confidence box survives and suppresses lower-scoring overlapping duplicates around the same object.
3. **CTC Collapse**: Step 1 merges consecutive identical symbols *before* removing `-`: `["k", "k", "-", "k", "h", "h"]` $\\to$ `["k", "-", "k", "h"]` $\\to$ `"kkh"`; `["k", "k", "h", "h"]` $\\to$ `"kh"`. Thus the blank token lets CTC emit repeated consecutive characters while summing over all valid frame alignments via dynamic programming without per-character bounding boxes.
4. **CER vs WER in Khmer**: Khmer prose omits spaces between words, so a single character mistake can invalidate a whole unsegmented phrase (inflating WER drastically) or depend heavily on word-segmentation boundaries. CER measures normalized Unicode character/grapheme edit distance directly and remains stable across segmentation differences.
5. **Deskew vs Perspective + Thresholding**: Rotation only corrects 2D in-plane tilt (3 DOF), whereas 4-point homography corrects 3D camera keystone tilt (8 DOF). Adaptive local thresholding computes per-window background intensity, preserving dark ink across uneven lighting shadows where global Otsu wipes out shaded text.
