# Clothes Segmentation Report (CVCY002)

**Task:** segment worn clothes from images of people (virtual fitting use case).
**Result in one line:** U-Net / ResNet34 reaches **0.7248 mIoU** (0.832 mDice, 97.6% pixel accuracy) on 1,000 held-out ATR test images and 0.6576 mIoU on 200 studio photos from outside ATR.

All headline numbers come from one checkpoint, trained on Kaggle with `src/train.py` and scored with `src/evaluate.py`. The files are in `results/atr_split/`. Versions 1.0 and 1.1 used an older data split; [Section 6](#earlier-split) explains the difference.

---

## 1. Dataset choice and reason

**Dataset:** ATR (Active Template Regression) human-parsing dataset, 18 pixel-level labels, from [Hugging Face](https://huggingface.co/datasets/mattmdjaga/human_parsing_dataset). It has 17,706 images in a single split. `splits/atr_split.json` divides them into **16,006 train, 700 validation and 1,000 test** images, close to the sizes used in ATR papers (16,000 / 700 / 1,000). The papers' own image list was not found for this copy, so the images differ from theirs.

**Similar images.** Some photos appear twice, or several times from the same shoot. ResNet34 features were compared for every pair of images, and pairs above 0.90 cosine similarity were linked. This gives 584 groups (1,322 images), and no group is divided between splits. A few similar photos below that threshold may remain. The split was chosen so that every label is about as common in each part as in the whole dataset.

**Studio photos (extra check):** 200 studio shop photos (768x1024) with the same 18 labels. They are not from ATR, whose images are mostly 400x600 street-style photos. They come from the `test` split of [ckotait/ATRDataset](https://huggingface.co/datasets/ckotait/ATRDataset), whose page does not say where the photos first came from. Their score shows how the model handles a different image style.

**Why ATR**
- Person-centric images with per-pixel labels for individual garments (upper-clothes, pants, skirt, dress, belt, shoes, bag, scarf, hat), matching the "segment worn clothes from people" task directly.
- Body-part labels (face, hair, arms, legs) let the model learn the boundary between skin and clothing, which matters for virtual fitting.
- Large enough to train a deep model (17,706 labeled images).

**Label handling.** The 18 raw labels are merged into **11 classes**: hair, face, arms, legs and sunglasses became `body`, and left/right shoes became `shoes`. This focuses the task on clothes and removes left/right ambiguity. (`--full18` keeps all 18.)

**Class balance (train split, first 2,000 images):**

| Class | Pixel share |
|-------|-------------|
| background | 77.80% |
| body | 6.94% |
| upper-clothes | 5.31% |
| pants | 2.84% |
| dress | 2.68% |
| skirt | 1.89% |
| bag | 1.05% |
| shoes | 1.02% |
| hat | 0.16% |
| scarf | 0.19% |
| belt | 0.11% |

The data is strongly imbalanced: background dominates and hat, belt and scarf are under 0.2% of pixels. This drives the loss design (Section 3) and the choice of mIoU over pixel accuracy (Section 4).

**Preprocessing**
- Aspect-preserving resize (longest side to 512 px) and centered zero-padding to a square, so garments are not distorted.
- ImageNet mean/std normalization (required by the pretrained encoder).

**Augmentation (training only)**
- Horizontal flip (p=0.5) with left/right label swapping (shoes 9<->10, legs 12<->13, arms 14<->15) applied on the raw mask before class merging. Albumentations' own flip would silently corrupt these labels.
- Affine: scale 0.75-1.25, rotation +-15 deg, translation +-10% (p=0.7; masks use nearest-neighbor interpolation).
- Color jitter (brightness, contrast, saturation +-0.3, hue 0.03; p=0.6) and, with p=0.2, Gaussian blur or noise to mimic phone-camera conditions.
- Validation and test use no augmentation. Samples: `results/figures/augmentation_samples.png`.

## 2. Model architecture

**U-Net** with a **ResNet34** encoder pretrained on ImageNet (`segmentation_models_pytorch`), 24.4M parameters.

- **Encoder:** ResNet34 extracts features at five scales (1/2 to 1/32 resolution). Pretrained weights speed up convergence and help generalization.
- **Decoder:** upsamples step by step and concatenates the matching encoder feature map at each level (skip connections) to recover fine boundaries, which matters for garment edges.
- **Head:** 1x1 convolution to 11 class logits at input resolution.
- **Why this choice:** skip connections suit precise boundaries, and ResNet34 is light enough to train on free Kaggle GPUs and to run in real time.

**Training setup**
- AdamW (lr 3e-4, weight decay 1e-4), cosine learning-rate schedule to 1e-6, 25 epochs.
- Input 512x512, effective batch 32, mixed precision (AMP).
- **EMA of the weights** (decay 0.999). After every epoch both the raw and the EMA weights are validated and the better one is kept (EMA won in 23 of 25 epochs); the final checkpoint (epoch 23) uses the raw weights.
- Best checkpoint selected by **validation mIoU**; the test split was evaluated only after training.
- About 890 s per epoch, roughly 6.2 hours in total. The v1.x run used DistributedDataParallel and took about 236 s per epoch; the cause of the slowdown has not been found.

## 3. Loss function selection and reason

**Loss = class-weighted cross-entropy + Dice loss.**

- **Cross-entropy** gives stable per-pixel gradients and drives overall classification.
- **Dice loss** optimizes region overlap directly and is much less affected by class imbalance, so small classes (hat, belt, scarf) still receive meaningful gradient.
- **Class weights** are the inverse square root of pixel frequency, scaled so the most common class has weight 1 and capped at 10: background 1.0, body 3.3, upper-clothes 3.8, pants 5.2, dress 5.4, skirt 6.4, bag 8.6, shoes 8.7, hat/belt/scarf 10.

Plain cross-entropy alone would reach high pixel accuracy by predicting background almost everywhere, which is why the combination is used.

## 4. Performance analysis and evaluation metrics

**Metrics**
- **mIoU** (headline): intersection over union averaged over classes, insensitive to the dominant background.
- **mDice:** overlap measure that is more forgiving on small regions.
- **Per-class IoU/Dice:** exposes weak classes hidden by the average.
- **Pixel accuracy:** reported for completeness only, since background is about 76% of pixels.
- **Boundary IoU:** IoU of only the pixels near each garment's edge (within 14 pixels at 512x512, 2% of the diagonal), from [Cheng et al., CVPR 2021](https://arxiv.org/pdf/2103.16562). It shows edge errors that mIoU hides.
- **Foreground accuracy and F1:** often reported in ATR papers. The papers use 18 classes and their own image list, so these numbers can't be compared with theirs directly.

All metrics are added up over the whole split before they are averaged over classes. The test split was scored once, after training.

**Training behavior** (`results/figures/curves.png`). Validation mIoU rose from 0.554 after epoch 1 to 0.716 at epoch 10 and 0.734 at epoch 19, then stayed between 0.732 and 0.735. The training loss kept falling (1.20 to 0.288) while the validation loss levelled off near 0.41 from epoch 17, a mild sign of overfitting that did not hurt mIoU.

**Headline results**

| Split | Images | mIoU | mDice | Boundary IoU | Foreground acc. | F1 | Pixel acc. |
|-------|--------|------|-------|--------------|-----------------|----|-----------|
| **Test** | 1,000 | **0.7248** | 0.8319 | 0.6604 | 0.8912 | 0.8331 | 0.9764 |
| Validation | 700 | 0.7349 | 0.8401 | 0.6679 | 0.8933 | 0.8409 | 0.9776 |
| Studio photos | 200 | 0.6576 | 0.7603 | 0.5956 | 0.9338 | 0.7855 | 0.9721 |

The studio photos contain no scarf, and the model predicted none, so their mIoU covers 10 classes.

**Per-class results (ATR)**

| Class | Val IoU | Test IoU | Test Boundary IoU | Test precision | Test recall | Test pixel share |
|-------|---------|----------|-------------------|----------------|-------------|------------------|
| background | 0.989 | 0.989 | 0.921 | 0.997 | 0.992 | 84.89% |
| body | 0.839 | 0.847 | 0.768 | 0.903 | 0.931 | 4.33% |
| hat | 0.752 | 0.751 | 0.736 | 0.839 | 0.878 | 0.15% |
| upper-clothes | 0.814 | 0.801 | 0.671 | 0.877 | 0.903 | 4.43% |
| skirt | 0.719 | 0.700 | 0.587 | 0.835 | 0.813 | 1.10% |
| pants | 0.808 | 0.825 | 0.764 | 0.894 | 0.914 | 2.06% |
| dress | 0.695 | 0.657 | 0.546 | 0.783 | 0.804 | 1.54% |
| belt | 0.482 | 0.508 | 0.508 | 0.659 | 0.690 | 0.04% |
| shoes | 0.715 | 0.718 | 0.708 | 0.781 | 0.899 | 0.61% |
| bag | 0.740 | 0.730 | 0.648 | 0.808 | 0.883 | 0.74% |
| scarf | 0.531 | 0.447 | 0.407 | 0.690 | 0.559 | 0.12% |

Pants (0.825) and upper-clothes (0.801) are the strongest garments. Scarf (0.447) and belt (0.508) are the weakest. Scarf also drops most from validation (0.531) to test; only 41 validation and 61 test images contain one, so its score is noisy.

**Confusion matrix** (`results/figures/confusion_matrix.png`, row-normalized). The main confusions are scarf to upper-clothes (32% of scarf pixels), skirt to dress (12%), belt to upper-clothes (12%) and dress to upper-clothes (11%).

**Per-image view (test).** Mean per-image mIoU is 0.742, the median is 0.764, the 10th percentile 0.527 and the minimum 0.198. The best and worst images are in `results/figures/best_cases.png` and `results/figures/worst_cases.png`.

**Studio photos.** Dress is the clear weak spot: IoU 0.194, with recall 0.76 but precision only 0.21. About 70% of the pixels predicted as dress are really upper-clothes. Dress covers 0.35% of these pixels, and hat, belt, shoes and bag cover even less, so a few images decide those scores. Two v1.x runs with the same settings also differed noticeably here (0.5775 and 0.6135 mIoU).

**Speed.** 9.2 ms per 512x512 image on a Tesla T4 (batch 1, mixed precision), about 109 FPS, 24.4M parameters. This was measured in the earlier run, which has the same architecture, and covers the model only, not image loading or resizing.

**Test on a personal photo** (`results/figures/personal_photo.png`, made with the v1.x weights): a full-body photo is segmented into body, upper-clothes, pants and shoes, matching the visible garments cleanly.

## 5. Limitations of the system

**Strengths**
- Good accuracy on pants and upper-clothes (test IoU 0.80-0.83) and clean body/background separation (0.85 / 0.99).
- Similar validation and test scores (0.735 and 0.725) on images kept apart from the training set.
- Real-time speed (about 109 FPS on a T4) and a small model (24.4M parameters).

**Drawbacks and observed failure modes**
- **One-piece and two-piece outfits get mixed up.** On ATR, 12% of skirt pixels are labeled as dress. In `results/figures/worst_cases.png`, a red top with a red skirt (image #479) and a white top with a white skirt (image #393) are each labeled as one dress. On studio photos this is the main failure, mostly for tops labeled as dress.
- **Rare and thin items are weakest.** Scarf (test IoU 0.447) is often labeled as upper-clothes, and belt (0.508) as upper-clothes or pants.
- **Unusual poses and crops.** Kneeling or bent poses (images #717 and #345) are among the worst results.
- **Some ground-truth masks are wrong.** In image #367 only part of the person is labeled, so a mostly sensible prediction scores 0.26.

**Limitations / recommended capture conditions**
- Best suited to a single person, mostly upright, with the garments visible. Solid-color outfits photographed only from the waist up are the weak spot described above.
- The model outputs a class mask, not instance masks, so garments of several people in one photo cannot be separated.
- Only 11 classes: no finer garment types (jacket vs. coat vs. shirt) and no separation of layered clothing.
- Input is processed at 512 px and upsampled to the original size, so very thin details (narrow belts, straps) can be lost.
- Dataset bias: ATR's image style and demographics limit generalization to very different domains. Behavior under low light, heavy occlusion or unusual poses has not been measured systematically.

**Possible improvements (not done)**
- Reduce the dress class weight or drop class weighting, which may reduce dress false positives.
- Add more waist-up studio-style training images.
- Use a stronger encoder (for example ConvNeXt-Tiny).

<a id="earlier-split"></a>
## 6. Why the score is lower than in v1.0 and v1.1

The earlier releases reported 0.7652 validation mIoU. They used the first 1,000 rows of the dataset for validation and the other 16,706 for training, with no ATR test set. The files are in `results/exp1/`.

The new number does not mean that the new model is worse. 95 of the 1,700 new validation and test images were also in the old validation set, so neither model was trained on them. On those images the new model reaches 0.775 mIoU and the old one 0.749. The sample is small, and the 95% bootstrap interval of the difference includes zero. The new model scores higher on those images than on the full new test set, which suggests that the first 1,000 rows are easier than the rest of the dataset.

Near-copies explain little of the change: 12 old validation images had near-copies in training, and leaving them out changed the score by less than 0.001.
