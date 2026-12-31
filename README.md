# Clothes Segmentation

Deep-learning model that segments worn clothes from images of people (e.g. for virtual fitting rooms).
A U-Net with a pretrained ResNet34 encoder is trained on the ATR human-parsing dataset (11 clothes-focused classes).

| | mIoU | mDice | Pixel acc. |
|---|---|---|---|
| **Validation** (1,000 images) | **0.7652** | 0.8612 | 0.9811 |
| Studio photos, not ATR (200 images) | 0.5775 (0.6352 over classes present) | 0.6673 | 0.9734 |

The 200 test images are studio shop photos whose source was not recorded, so that row measures a different image style
and cannot be reproduced from this repo. Validation is the headline result.

Target performance (self-defined, the assignment does not give a number): validation mIoU >= 0.70, met.
Inference speed: 9.2 ms per 512x512 image on a Tesla T4 (about 109 FPS, model only, measured in an earlier run of the same architecture), 24.4M parameters.

The full write-up (dataset choice, architecture, loss, metrics, failure analysis, limitations) is in [`report.md`](report.md).

![personal photo result](results/figures/personal_photo.png)

## Project structure

```
clothes-segmentation/
├── README.md
├── report.md                  # dataset, architecture, loss, metrics, limitations
├── requirements.txt
├── src/
│   ├── convert_parquet.py     # parquet -> images/ + masks/ folders, creates the val split
│   ├── dataset.py             # class remapping, preprocessing, augmentation, loaders
│   ├── model.py               # U-Net builder, checkpoint loading, flip-TTA helper
│   ├── losses.py              # class-weighted cross-entropy + Dice
│   ├── metrics.py             # confusion-matrix metrics (mIoU, Dice, per-class)
│   ├── train.py               # training (AMP, EMA, cosine LR, resumable)
│   ├── evaluate.py            # val/test metrics, confusion matrix, best/worst cases
│   ├── infer.py               # personal photo -> mask / overlay / clothes cutout
│   ├── viz.py                 # plotting helpers
│   ├── plot_curves.py         # history.csv -> curves.png
│   └── export_weights.py      # best.pt -> fp16 inference-only file (about half the size)
├── data/                      # dataset goes here (git-ignored)
├── results/
│   └── figures/               # curves, confusion matrix, best/worst cases, samples
└── samples/{input,output}/    # your own photos and their segmentation
```

## 1. Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/macOS: source venv/bin/activate)
# install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## 2. Data

Download the ATR dataset (parquet version from [Hugging Face](https://huggingface.co/datasets/mattmdjaga/human_parsing_dataset)) into `data/ATRDataset/data/` (two
`train-*.parquet` files, about 800 MB), then convert it:

```bash
python src/convert_parquet.py --data-dir data/ATRDataset/data --out-dir data/ATR_extracted
```

The dataset has one split of 17,706 images. The converter uses the first 1,000 as validation and the other 16,706 for
training, the same split as the reported model. There is no test split in it; `train.py` and `evaluate.py` work without one.

Check the data pipeline (prints raw label ids, class balance, one batch shape):

```bash
python src/dataset.py
```

**Classes.** The 18 ATR labels are merged into 11 (hair, face, arms, legs, sunglasses -> `body`; left/right shoes -> `shoes`):
`background, body, hat, upper-clothes, skirt, pants, dress, belt, shoes, bag, scarf`. Use `--full18` to keep all 18.

## 3. Train

The reported model was trained on Kaggle (2x T4, effective batch 32). The equivalent single-GPU command, if you have about 16 GB of VRAM:

```bash
python src/train.py --size 512 --bs 16 --accum 2 --epochs 25
```

For a small GPU (e.g. 4 GB) trade resolution and batch size for gradient accumulation:

```bash
python src/train.py --size 384 --bs 4 --accum 8 --epochs 25 --out results/exp_384
```

Outputs go to the `--out` folder (default `results/exp1/`): `best.pt` (best validation mIoU; EMA or raw weights, whichever validated better),
`last.pt` (for resuming), `history.csv`, `class_freq.npy`. Training is resumable: re-run the same command. Use a new `--out` folder for different settings.
Training uses ImageNet-pretrained weights, so the first run needs internet access.

```bash
python src/plot_curves.py --exp results/exp1     # -> results/exp1/curves.png
```

## 4. Evaluate

```bash
python src/evaluate.py --out results/exp1          # add --tta for flip test-time augmentation
```

Prints mIoU, mDice, pixel accuracy and per-class IoU, precision and recall for val (and test, if `data/ATR_extracted/test` exists); writes `per_class_val_test.csv`, `test_metrics.json`,
`confusion_matrix.png`, `worst_cases.png` and `best_cases.png` into `results/exp1/`.

## 5. Run on your own photo

```bash
python src/infer.py --ckpt results/exp1/best.pt --input samples/input --output samples/output
```

`--input` can be one image or a folder. For each photo you get a color mask, an overlay, a transparent
clothes-only cutout and a side-by-side panel.

## Model weights

Pretrained FP16 weights (`model_fp16.pt`, ~49 MB) can be downloaded from the [GitHub Releases](https://github.com/MahmoudOsama20/clothes-segmentation/releases) and placed into `results/exp1/`.

`infer.py` and `evaluate.py` load the fp16 file directly (`--ckpt results/exp1/model_fp16.pt`).

To export the fp16 file from a full 98 MB checkpoint (`best.pt`):
```bash
python src/export_weights.py --ckpt results/exp1/best.pt --out results/exp1/model_fp16.pt
```

## Reproducing the results

The reported model was trained on Kaggle (2× Tesla T4, DistributedDataParallel) with the same data processing, model, loss, and optimizer, and `src/train.py` is the single-GPU equivalent (using gradient accumulation to match the effective batch size of 32):
- Train locally: `python src/train.py --size 512 --bs 16 --accum 2 --epochs 25`
- Evaluate: `python src/evaluate.py --out results/exp1`. Expect small run-to-run variations in validation mIoU. The 200-photo test score cannot be reproduced without those images.

## Known limitations (short version)

- Single-color top + trousers photographed waist-up are often labeled as one "dress" (the main failure mode).
- Rare and thin classes (belt, scarf, hat, bag) are the least reliable; the 200 studio photos contain almost none of them.
- One person per image, 11 classes, no instance separation. Details and figures in [`report.md`](report.md).

## License

The code and model weights are released under the [MIT License](LICENSE). The ATR dataset is not included and has its own terms.
