# 🎨 ConvPaint

ConvPaint is the **deep-features pixel classifier**. Instead of computing classical features (smoothed intensity / edge / spot filters like [APOC](apoc.md) or [Pixel Classifier](pixel_classifier.md)), it runs each Z slice of your image through a pretrained CNN or transformer feature extractor (VGG16, DINOv2, …) and then fits a CatBoost gradient-boosted classifier on top of the extracted features. Features are therefore 2-D: each slice is classified on its own, without looking at the slices above and below. The result is a single multi-class pixel classifier that predicts *every* cell type at once.

```{important}
ConvPaint is **multi-class single-model**: one classifier maps each pixel to background or *any* of the cell types. This is different from [APOC](apoc.md) and [Pixel Classifier](pixel_classifier.md), where you train one binary classifier per cell type. In practice you paint all classes onto a single `User Provided Labels` layer; the **Annotation legend** tells you which label value belongs to which cell type. The dead channel (when declared) gets its own separate binary model.
```

ConvPaint runs on a PyTorch-compatible device (CPU, or a CUDA GPU — strongly preferred). For method choice across all six segmentation options, see the [segmentation overview](./index.md#how-to-pick-a-method).

## Strategies

The **Strategy:** dropdown controls how the classifier output becomes instance labels:

| Strategy | What it does |
|---|---|
| **ConvPaint Mask + EDT/Watershed** (default) | Takes ConvPaint's predicted mask for the cell type → fill holes / opening → distance transform → watershed seeds above the EDT threshold → watershed → size filter. |
| **ConvPaint Probability + Watershed** | Uses the cell type's probability map: a mask threshold defines foreground, a higher seed threshold defines watershed seeds. |
| **Advanced (per cell type)** | Each cell-type tab gets its own **↳ Cell type strategy:** dropdown with the two strategies above. |

## Workflow at a glance

1. **Open the Segmentation tab** and pick **ConvPaint (DL pixel classifier)** from the **Method:** dropdown.
2. [Pick a device](#1--device) in **Device:** (CUDA GPU strongly preferred).
3. [Pick a strategy](#2--strategy--training-data). Start with **ConvPaint Mask + EDT/Watershed** (default); switch to **ConvPaint Probability + Watershed** only if the mask boundary is noisy or uncertain (see [Strategies](#strategies)). The strategy and the per-cell-type post-processing parameters can be set as soon as metadata is loaded; the feature-extractor and classifier settings stay greyed out until training data is loaded.
4. [Generate and label the training data](#2--strategy--training-data):
   1. Set **Examples/sample** (default `3`) and click **Generate Training Data**. The viewer loads evenly spaced timepoints of every sample as `Channel …` image layers plus **one** `User Provided Labels` layer (and `User Provided Labels (Dead)` when a dead channel is declared). See [Generate Training Data](./index.md#common-structure-of-the-pixel-classifier-pages).
   2. Open the **Annotation legend** (under **Generate Training Data**) to see which label value maps to which cell type (`1` = background, `2` = first cell type, `3` = next, …). Click a row to paint that class.
   3. Paint each class on the single label layer. A few hundred pixels per class is usually enough; bias your strokes toward boundaries and confusing regions.
5. [Set the feature extractor](#3--feature-extractor-applies-to-all-cell-types): usually leave it on **VGG16 (default)** + **Multichannel** + **Normalize stack** + Downsample `1`. Try a richer model only if the classes keep being confused.
6. (Optional) [Set the classifier (CatBoost)](#4--classifier-catboost): start from the defaults (`100` iterations, depth `5`, learning rate `0.1`, **Balanced (default)** class weights).
7. [Train and preview](#6--train--preview): in the **Training** panel at the bottom of the page, click **▶ Train Classifier**. This trains the multi-class classifier from `User Provided Labels` (and the separate binary death classifier if dead labels are present), runs it on all loaded training frames and builds a preview for every cell type.
8. [Inspect and tune](#5--annotation--segmentation-tabs) the post-processing in each cell-type tab and click **🔁 Re-run preview** in the **Training** panel. This re-applies only the post-processing to the stored classifier output (no feature extraction), so it is fast. Retrain after changing labels or the feature-extractor or classifier settings (see [Tuning the parameters](#tuning-the-parameters)).
9. [Batch segmentation](#7--batch-segmentation): in the **Apply** panel at the bottom of the page, choose the timepoint range, then click **▶ Run ConvPaint Batch Segmentation** to run now or **+🛒** to queue.

Each numbered step is described in the sections below.

```{warning}
Changing the feature extractor **Model:** invalidates the trained classifier. You **must** retrain after switching models.
```

## Step-by-step in the napari plugin

### 1 · Device

| Control | Default | Effect |
|---|---|---|
| **Device:** | First CUDA GPU when one is available, otherwise **Auto (best available)** (your last choice is remembered) | Lists **CPU**, **Auto (best available)** and one **GPU n: <name>** entry per CUDA GPU. A CUDA GPU is strongly preferred for any non-trivial volume. |

### 2 · Strategy + Training data

| Control | Default | Effect |
|---|---|---|
| **Examples/sample:** | `3` | Number of evenly spaced timepoints taken from each sample as training data (range 1–10). |
| **Generate Training Data** | — | Reads the timepoints in the background, then clears the viewer and loads them + the `User Provided Labels` layer (previously saved labels are restored if the cell types are unchanged). Asks **Generate New / Load Existing** when training images already exist. |
| **Strategy:** | ConvPaint Mask + EDT/Watershed | One of the strategies listed above. |

The **Annotation legend** lists **Idx**, **Color**, **Cell type** and **Annotated voxels** for each class; **Refresh counts & colors** updates the voxel counts. Background must always be label `1`. When a dead channel is declared, the legend also has a **Dead** row with **0: Eraser**, **1: Background**, **2: Foreground** buttons for the `User Provided Labels (Dead)` layer. The shared labeling guidance (where and how much to paint) applies here too — see [Labeling foreground and background](./index.md#labeling-foreground-and-background).

**Input channels are chosen automatically.** When the metadata declares one dead channel, the multi-class model uses all other channels and the death model uses only the dead channel; otherwise both use all channels.

### 3 · Feature Extractor (applies to all cell types)

This group controls how raw pixels are turned into per-pixel feature vectors *before* the classifier sees them.

| Control | Options | Default | Effect |
|---|---|---|---|
| **Model:** | VGG16 (default), VGG16 Medium, VGG16 Large, DINOv2, JAFAR DINOv2, Gaussian, Cellpose, Ilastik | VGG16 (default) | Pretrained network used to extract features. **VGG16** uses the first layer of the network at three image scales — fast and lightweight; **VGG16 Medium** / **Large** add deeper layers and scales (richer, slower). **DINOv2** is a transformer that captures broader, more semantic context but works on 14 × 14-pixel patches, so its boundaries are coarser; **JAFAR DINOv2** adds an upsampler that brings DINOv2 features back to full resolution (both slower). **Gaussian** is a single Gaussian blur at a few image scales — a quick non-deep-learning baseline. |
| **Channels:** | Single channel, Multichannel, RGB (3-ch color images) | Multichannel | How the channels are fed to the extractor. **Multichannel** processes each channel separately and combines the features (more features, more memory); **RGB** feeds exactly three channels together as one colour image; **Single channel** is for one-channel input (with several channels, napari-convpaint switches to Multichannel). |
| **Normalize:** | No normalization, Normalize stack, Normalize per plane | Normalize stack | Intensity normalization (per channel) before feature extraction: none, over the whole stack, or per image plane. |
| **Downsample:** | −4 to 16 | `1` | Downsampling factor (in X and Y) applied before feature extraction; predictions are scaled back to full size. `1` = native resolution; >1 = faster but coarser; <0 upsamples (rarely useful). |
| **Smoothen:** | 0 to 20 | `1` | Radius of a majority filter applied to the predicted class map in each Z slice; `0` and `1` = no smoothing. Removes isolated mislabelled pixels but can erode thin structures. It changes the mask used by **ConvPaint Mask + EDT/Watershed**, not the probability map. |

### 4 · Classifier (CatBoost)

ConvPaint uses [CatBoost](https://catboost.ai), a gradient-boosted decision-tree classifier (not a Random Forest).

| Control | Range | Default | Effect |
|---|---|---|---|
| **Iterations:** | 10–2000 | `100` | Number of boosting rounds (trees). More iterations = richer model, slower to train, more risk of overfit. |
| **Depth:** | 1–16 | `5` | Depth of each tree. Deeper trees fit more complex decision boundaries, train more slowly and can overfit. |
| **Learning rate:** | 0.001–1.0 | `0.1` | Shrinkage applied to each new tree's contribution. Lower values need more iterations but often generalise better. |
| **Class weights:** | Balanced (default), SqrtBalanced, None | Balanced | How to handle classes with far fewer painted pixels. **Balanced** boosts rare classes (inverse-frequency weights); **SqrtBalanced** is a milder version; **None** trains as-is. |
| **Tile annotations** | checkbox | OFF | Training only: extracts features only in boxes around the painted regions instead of the whole image — faster when annotations are small/sparse. No effect on prediction. |

A separate **Prediction Performance (large images)** group affects prediction (training preview, **🔁 Re-run preview**, batch) and stays available even when no training images are loaded:

| Checkbox | Default | Effect |
|---|---|---|
| **Tile image** | OFF | Splits the image into ~1000 × 1000 px blocks (with an overlap margin) for feature extraction and classification, then stitches the result. Lower peak memory, somewhat slower. Turn on when a large image runs out of memory during prediction. |
| **Use Dask** | OFF | Beta. Processes the tiles in parallel; checking it also checks **Tile image**. Can speed up tiled prediction on machines with free CPU cores, but does not lower memory further (peak memory can be higher). |

### 5 · Annotation & Segmentation tabs

The **Annotation & Segmentation** group has one tab per cell type, plus a **Dead** tab when a dead channel is declared. Each cell-type tab shows the active strategy, a **Units:** px ⇄ µm switch, and the post-processing parameters of that strategy. With **Advanced (per cell type)**, a **↳ Cell type strategy:** dropdown appears at the top of each cell-type tab. The **Dead** tab has no post-processing parameters. **🔁 Re-run preview** in the **Training** panel acts on the active tab.

```{seealso}
**These instance post-processing parameters are explained once, centrally — read them there.** What each control does (EDT threshold, Mask/Seed threshold, Min size, Opening px, Fill holes, Units): [Instance post-processing parameters](./index.md#instance-post-processing-parameters). What to change when the result looks wrong: [Tuning (failure mode → fix)](./index.md#instance-post-processing-tuning). Starting points for large vs small objects: [Advice: large vs small objects](./index.md#advice-large-vs-small-objects).
```

| Strategy | Parameters shown (ConvPaint defaults, in pixels/voxels) |
|---|---|
| **ConvPaint Mask + EDT/Watershed** | **EDT threshold** `1.0`, **Opening px** `0` (0–50), **Min size** `10`, **Fill holes** ON |
| **ConvPaint Probability + Watershed** | **Mask threshold** `0.5`, **Seed threshold** `0.8`, **Opening px** `0` (0–50), **Min size** `10` |

With pixel sizes in the metadata, EDT threshold and Min size are displayed in µm / µm³ by default (switch **Units:** to **px** to see the pixel values above).

### 6 · Train + Preview

- **▶ Train Classifier** fits the multi-class CatBoost classifier on the painted labels using features from the chosen extractor (plus the binary death classifier when dead labels exist). Labels are saved first. The classifier is then run on all loaded training frames and every cell type's preview is built.
- **🔁 Re-run preview** re-applies the post-processing of the active tab (a cell-type tab or **Dead**) to the stored classifier output, without re-extracting features — iterate on watershed parameters with it.
- **💾 Save User Labels** saves the label layers (see [Labeling foreground and background](./index.md#labeling-foreground-and-background)).

The death classifier uses the same feature extractor and classifier settings as the multi-class model, but always reads its channels as **Multichannel**, so it works whatever you choose under **Channels:**.

These buttons sit in the **Training** panel pinned at the bottom of the page, so they stay in view while you scroll the settings (see [Training and Apply panels](./index.md#training-and-apply-panels)). The panel is shown once training data is loaded. From top to bottom: **💾 Save User Labels**, **▶ Train Classifier** and **🔁 Re-run preview**, then a status line showing the progress of a save. Folded, the panel keeps **💾 Save User Labels**, **▶ Train Classifier** and the status line.

Preview layers in the viewer: `Pixel Classification (Unified)` (the multi-class prediction), `<Cell type> Segments` (instance preview), `Probability Map (<Cell type>)` (probability strategy only; hidden by default) and `Pixel Classification (Dead)` (death mask). They are stored in the `PixelClassification` folder and restored the next time you load the training data.

## Tuning the parameters

Use **🔁 Re-run preview** between post-processing changes, and **▶ Train Classifier** after any change to labels, the feature extractor or the classifier. There are three groups of parameters that can affect the result: **feature extractor**, **CatBoost classifier**, and **per cell-type post-processing**.

**Feature Extractor — Model**

- **VGG16 (default)** is the fastest; napari-convpaint describes its low-level features as good for telling apart textures and brightness. Try it first.
- Classes that should be separable keep being confused even after more labels → try **VGG16 Medium** / **Large** (more layers and scales), or **DINOv2** / **JAFAR DINOv2** (broader, more semantic context; prefer JAFAR if DINOv2's borders are too coarse), and retrain.
- Out-of-memory error during training or prediction → switch to a smaller model (**VGG16** instead of **VGG16 Large**, or **Gaussian** for a quick non-deep-learning baseline), raise **Downsample:**, or turn on **Tile image**.

**Feature Extractor — Channels**

- **Multichannel** (default) preserves per-channel information and is almost always what you want.
- **Single channel** only makes a difference when the model gets one channel; with more, napari-convpaint falls back to Multichannel.
- Use **RGB (3-ch color images)** only for true 3-channel colour images (rare in fluorescence microscopy).

```{note}
**Normalize**, **Downsample** and **Smoothen** follow the
napari-convpaint definitions; no BEHAV3D EXPLORER-specific tuning guidance has been validated for
them. See the
[napari-convpaint documentation](https://guiwitz.github.io/napari-convpaint/book/Params_settings.html).
```

**CatBoost — Iterations, Depth, Learning rate**

The defaults (`100` iterations, depth `5`, learning rate `0.1`) are napari-convpaint's own defaults; start there.

- Classifier **under-fits** (misses cells even where you painted) → raise **Iterations:** (e.g. 100 → 200–500) and, if that is not enough, **Depth:** a little (CatBoost's tuning guide finds the best depth usually between 4 and 10). Training takes longer.
- Classifier **over-fits** (great on the painted frames, poor elsewhere) → lower **Learning rate:** (e.g. 0.1 → 0.03) and raise **Iterations:** to compensate — CatBoost's tuning guide recommends lowering the learning rate when the model overfits.
- Before tuning the classifier, try painting more labels where it fails: that usually helps more.

**Per cell-type post-processing**

The EDT / Mask / Seed thresholds, Opening px, Min size and Fill holes follow the shared rules — see [Tuning (failure mode → fix)](./index.md#instance-post-processing-tuning) for what to change when something looks wrong, and [Advice: large vs small objects](./index.md#advice-large-vs-small-objects) for large vs small starting points.

### 7 · Batch segmentation

The **Apply** panel at the bottom of the page is always visible and starts folded; click its title to open it. It holds the batch controls (**Process ALL timepoints** with **Workers:** on the same line, and **From t:** / **to t:** when the box is unticked) — see [Batch segmentation controls](./index.md#batch-segmentation-controls). The run/queue buttons here are **▶ Run ConvPaint Batch Segmentation** and **+🛒**; they stay visible when the panel is folded. The run needs a trained multi-class model; it uses each tab's strategy and post-processing parameters, and **Tile image** / **Use Dask** when checked. **Workers:** has no effect for ConvPaint; it is the shared [Workers](../../plugin_essentials/running_steps.md#workers) setting, so changing it here also changes it for Zarr conversion and the Pixel Classifier.

**Live preview.** With **Show live preview** ticked (default, below the timepoint range) the viewer shows each finished timepoint while the run goes, with a **Follow latest** checkbox under the run button; the run button turns into **⏹  Stop after this timepoint**. Finished timepoints are kept; run again with **Skip & Resume** to continue. Details: [Live preview and Stop](./index.md#live-preview-and-stop). Before the run replaces segments behind an edited tracked zarr you get the [manual-edit warning](./index.md#manual-edit-warning).

## Outputs

| File | Path |
|---|---|
| Per-cell-type instance labels | `<output_dir>/images/<sample>/<sample>_<cell_type>_segments.zarr` |
| Per-cell-type foreground mask | `<output_dir>/images/<sample>/<sample>_<cell_type>_mask.zarr` |
| Death mask (dead channel only) | `<output_dir>/images/<sample>/<sample>_mask_dead.zarr` |
| Trained ConvPaint models | `<output_dir>/images/PixelClassification/` — `ConvPaintModel_Unified.pkl` (multi-class model, with its label map) and `ConvPaintModel_Dead.pkl` (death model). Treat the files as a set; don't edit them. |
| Saved labels and previews | `<output_dir>/images/PixelClassification/` |

```{note}
**Models saved with an earlier version.** A death model, or a **Single channel** model trained on one channel, saved with an earlier version of BEHAV3D EXPLORER could stop segmentation with an error. These models now work without retraining. An earlier death model used your feature extractor but napari-convpaint's defaults for the other settings; click **▶ Train Classifier** again if you want it to use your current settings.
```

## Good practices & tips

- **Start with VGG16.** It is the default and runs fastest. Switch to a heavier extractor only if classes stay confused after more labels — these are slower and need more GPU memory. No extractor is best on every dataset; if VGG16 struggles, compare DINOv2 on the same labels before deciding.
- **Start from the CatBoost defaults** (100 iterations, depth 5, learning rate 0.1); see [Tuning the parameters](#tuning-the-parameters) for when to change them.
- **Downsample > 1 if GPU memory is tight.** Prediction time scales with the number of feature vectors; a downsample of 2 cuts the work roughly 4× per plane. The predictions are scaled back to full size at the end. Inference time per timepoint depends on GPU, volume size, extractor and downsample, so time a short timepoint range before queuing a full batch.
- **Switching feature extractors invalidates the model.** Retrain after any change to **Model:**.
- **Save labels before switching method** — switching to another method removes the training layers without asking (leaving the tab does ask).

## See also

- [napari-convpaint documentation](https://github.com/guiwitz/napari-convpaint) — upstream project, including details on the feature extractors and CatBoost integration.
- [APOC](apoc.md) — classical-features alternative when speed and GPU memory matter more than feature richness.
- [Pixel Classifier](pixel_classifier.md) — CPU-only baseline.
- [Processing Queue](../../plugin_essentials/processing_queue.md) for batching segmentation steps.
