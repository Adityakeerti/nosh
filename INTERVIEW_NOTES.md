# Interview notes

Use these notes as a study guide. Run the scripts, inspect a few inputs and outputs, and practice explaining the tradeoffs in your own words before submitting.

## Data and experimental design

The archive has classification folder labels only. A class name says nothing about the count or outline of the eggs in that image. I would explain why visual point prompts are needed, why the prompt CSV includes an explicit no-visible-egg decision for three difficult pot images, and why those decisions are uncertain. The original archive split is preserved in file paths for provenance.

The split algorithm hashes low-frequency luminance, connects similar hashes and manually identified related scenes, then assigns entire connected groups. It searches for a group subset with 22 images after shuffling group order with the recorded seed. One near-duplicate edge or shared scene can transitively join multiple images. A random image split could place almost the same bowl, background, or egg arrangement in dev and eval. Whole-scene grouping reduces that risk, with broader uncertainty because eval covers only a few scenes. This split does not prove that every hidden capture relationship was found.

## Code walkthrough

1. `data_prep.py` checks that the images correspond to the official ZIP and records each file SHA-256, perceptual hash, group, and split.
2. `reference.py` runs pretrained SAM 2.1 Tiny. Each recorded positive point supplies a target. Four refined images also specify rectangular cues for the decoder. Other eggs' points are negatives. The encoder runs once per image. The decoder proposes three masks per egg, then the highest-scoring mask that agrees with the points is used. The higher-scoring mask keeps contested pixels. The index of the point becomes the instance ID.
3. `classical.py` returns an integer label plane from pixels alone. Zero is background. HSV thresholds select bright, low-saturation regions. Opening removes narrow structures and closing repairs small holes or breaks. Contours are filtered by relative area, fitted ellipse aspect and overlap, convex-hull solidity and contrast with a surrounding ring. The experimental Canny branch proposes closed silhouettes. Multiple thresholds can propose the same egg, so overlapping candidates are suppressed and assigned disjoint labels.
4. `evaluate.py` runs the dev trials, selects the highest macro IoU, writes the configuration and then scores the frozen eval split. A separate command renders the ranked examples and the distribution.
5. `track.py` runs the selected segmentation family on frames with a video-specific tabletop crop and thresholds. Each segmented instance supplies a centroid and box. The tracker predicts a centroid using smoothed velocity, builds a cost matrix combining normalized distance and box IoU, and uses Hungarian matching to find a minimum-cost one-to-one assignment. A distance gate blocks implausible matches. Tracks can survive missed detections briefly. The output draws boxes, mask edges, and IDs only for current detections.

## Math to explain at a whiteboard

- **Otsu.** Find the grayscale threshold that maximizes between-class variance, equivalent to minimizing the weighted within-class variances. It can label almost an entire bright background.
- **HSV.** Low saturation selects nearly neutral colors even when hue is unstable. Value is the brightest color channel. Shadow, warm color casts and grayscale backgrounds are counterexamples to the basic threshold.
- **Morphology.** Opening is erosion followed by dilation. Closing reverses the order. An elliptical structuring element avoids favoring axes. A kernel that is too large can remove small eggs or join nearby ones.
- **Geometry.** Solidity is contour area divided by convex-hull area. Fitted ellipse IoU compares the actual region to a filled ellipse. A tightly fitting ellipse can still be a highlight, dish, or carton recess. The ring contrast compares inside and nearby outside luminance.
- **Watershed.** Distance-transform peaks give internal markers to separate a component with multiple centers. The mask exterior is a background marker. OpenCV floods from those seeds on image gradients. Shallow valleys, unequal sizes and shadows can create missing or misplaced seeds.
- **Pixel metrics.** TP is overlapping foreground. FP is the extra predicted area. FN is missed reference area. IoU is TP/(TP+FP+FN). Dice is 2TP/(2TP+FP+FN). Precision is TP/(TP+FP). Recall is TP/(TP+FN). When both masks are empty, the code assigns one to all four scores. If just one is empty, it assigns zero. Macro averages image scores equally. Micro pools pixel counts first.
- **Instance metrics.** Construct a matrix of pairwise mask IoUs, then assign one-to-one. Valid matches have IoU at least 0.5. The objective prioritizes the number of valid matches before their IoUs. Count MAE averages the absolute difference in object counts per image even if the same wrong objects were found.
- **Tracking.** The Hungarian algorithm solves the linear assignment problem globally. Greedy nearest-neighbor can claim a detection twice or sacrifice a more plausible pairing. Assignment and persistence are still limited by segmentation, occlusion, very fast motion, similar appearance and camera cuts.

## Practice live

- Open one eval error panel, point to FP and FN pixels and account for the reported count independently of IoU.
- Predict how lowering the HSV value threshold affects recall and precision on shadowed eggs and shiny pots. Change the setting in a new **dev** trial and observe the result.
- Use the tiny test fixture to see how merging two reference IDs can give perfect foreground IoU while failing the count.
- Adjust distance gating or allowed misses on the supplied video. Observe ID birth or recovery on a brief occlusion, and explain why a track ID is not an egg identity guarantee.
- Explain how a human audit of reference masks or independently drawn outlines would change the interpretation of the numbers.
