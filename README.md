# Clothes Segmentation

Deep-learning model that segments worn clothes from images of people (e.g. for virtual fitting rooms).
A U-Net with a pretrained ResNet34 encoder is trained on the ATR human-parsing dataset (11 clothes-focused classes).

**[Try it in your browser](https://mahmoudosama20.github.io/clothes-segmentation/):** choose a photo, then recolor a garment or save it as a cutout. The photo stays on your device.

[![The browser demo with a recolored jacket](results/figures/demo.png)](https://mahmoudosama20.github.io/clothes-segmentation/)

| | mIoU | mDice | Boundary IoU | Pixel acc. |
|---|---|---|---|---|
| **Test** (1,000 ATR images) | **0.7248** | 0.8319 | 0.6604 | 0.9764 |
| Validation (700 ATR images) | 0.7349 | 0.8401 | 0.6679 | 0.9776 |
| Studio photos, not ATR (200 images) | 0.6576 | 0.7603 | 0.5956 | 0.9721 |

The test images were not used for training or for choosing the model, and copies and near-identical photos are kept out of the training set.
The studio photos are the `test` split of [ckotait/ATRDataset](https://huggingface.co/datasets/ckotait/ATRDataset), a different image style. That page does not say where the photos first came from.
These scores are lower than the 0.7652 reported for v1.0 and v1.1, which used a different and probably easier set of validation images ([details](report.md#earlier-split)).

Target performance (self-defined, the assignment does not give a number): mIoU >= 0.70, met on validation and test.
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
│   ├── convert_parquet.py     # parquet -> images/ + masks/ folders, using the fixed split
│   ├── make_split.py          # how splits/atr_split.json was made
│   ├── dataset.py             # class remapping, preprocessing, augmentation, loaders
│   ├── model.py               # U-Net builder, checkpoint loading, flip-TTA helper
│   ├── losses.py              # class-weighted cross-entropy + Dice
│   ├── metrics.py             # mIoU, Dice, per-class scores, Boundary IoU, F1
│   ├── train.py               # training (AMP, EMA, cosine LR, resumable)
│   ├── evaluate.py            # val/test metrics, confusion matrix, best/worst cases
│   ├── infer.py               # personal photo -> mask / overlay / clothes cutout
│   ├── viz.py                 # plotting helpers
│   ├── plot_curves.py         # history.csv -> curves.png
│   ├── export_weights.py      # best.pt -> fp16 inference-only file (about half the size)
│   └── export_onnx.py         # weights -> ONNX file for the browser demo
├── demo/                      # the browser demo (static page, no server code)
├── splits/atr_split.json      # which rows are val and test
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

The dataset has one split of 17,706 images. [`splits/atr_split.json`](splits/atr_split.json) fixes which rows are used for what:
16,006 train, 700 validation and 1,000 test, sizes close to those used in ATR papers. The original papers' image list is not available
for this copy, so the images differ from theirs. Copies and most photos from the same shoot are kept in one split (`src/make_split.py` shows how).

Versions 1.0 and 1.1 used an older split: the first 1,000 rows as validation and the other 16,706 for training. Add `--split first-rows` to
the command to get it. Don't score the weights from those releases on the new test images, because they were trained on most of them.

Check the data pipeline (prints raw label ids, class balance, one batch shape):

```bash
python src/dataset.py
```

**Classes.** The 18 ATR labels are merged into 11 (hair, face, arms, legs, sunglasses -> `body`; left/right shoes -> `shoes`):
`background, body, hat, upper-clothes, skirt, pants, dress, belt, shoes, bag, scarf`. Use `--full18` to keep all 18.

## 3. Train

The reported model was trained on Kaggle with an effective batch of 32:

```bash
python src/train.py --size 512 --bs 32 --accum 1 --epochs 25     # two GPUs, 16 images each
python src/train.py --size 512 --bs 16 --accum 2 --epochs 25     # one GPU with about 16 GB of VRAM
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

Prints mIoU, mDice, Boundary IoU, foreground accuracy, F1, pixel accuracy and per-class scores for val (and test, if `data/ATR_extracted/test` exists); writes `per_class_val_test.csv`, `test_metrics.json`,
`confusion_matrix.png`, `worst_cases.png` and `best_cases.png` into `results/exp1/`.

## 5. Run on your own photo

```bash
python src/infer.py --ckpt results/exp1/best.pt --input samples/input --output samples/output
```

`--input` can be one image or a folder. For each photo you get a color mask, an overlay, a transparent
clothes-only cutout and a side-by-side panel.

## 6. Browser demo

The page in [`demo/`](demo) runs the v1.2 model with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) on the visitor's device. To run it locally:

```bash
bash demo/get_files.sh                  # downloads the model and ONNX Runtime Web
python -m http.server -d demo           # then open http://localhost:8000
```

On four test photos its masks matched `src/infer.py` on more than 99.98% of pixels. A photo took about 1 second in desktop Chrome on a 4-core machine; phones have not been timed.
Every change to `demo/` on `main` is published by `.github/workflows/demo.yml`.

## Model weights

Pretrained FP16 weights (`model_fp16.pt`, ~49 MB, release v1.2 for the scores above) can be downloaded from the [GitHub Releases](https://github.com/MahmoudOsama20/clothes-segmentation/releases) and placed into `results/exp1/`.

`infer.py` and `evaluate.py` load the fp16 file directly (`--ckpt results/exp1/model_fp16.pt`).

To export the fp16 file from a full 98 MB checkpoint (`best.pt`):
```bash
python src/export_weights.py --ckpt results/exp1/best.pt --out results/exp1/model_fp16.pt
```

## Reproducing the results

- Data: `src/convert_parquet.py` with the default split (Section 2).
- Train: `python src/train.py --size 512 --bs 32 --accum 1 --epochs 25` on Kaggle. The best epoch (23) was chosen on validation.
- Evaluate: `python src/evaluate.py --out results/exp1`. Expect small run-to-run variations.
- Saved results: [`results/atr_split/`](results/atr_split) for this model, [`results/exp1/`](results/exp1) for v1.0 and v1.1.

## Known limitations (short version)

- Single-color top + trousers photographed waist-up are often labeled as one "dress" (the main failure mode on studio photos).
- Rare and thin classes (belt, scarf, hat, bag) are the least reliable; the 200 studio photos contain almost none of them.
- One person per image, 11 classes, no instance separation. Details and figures in [`report.md`](report.md).

## License

The code and model weights are released under the [MIT License](LICENSE). The ATR dataset is not included and has its own terms.
