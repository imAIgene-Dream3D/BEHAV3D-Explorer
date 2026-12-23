# 🛒 Processing Queue

The Processing Queue is the collapsible panel at the bottom of the BEHAV3D EXPLORER dock widget, under the title bar **🛒 Processing Queue (N)** (N = number of steps in the list). Click the title bar or the **▲** / **▼** button to open or close it. It batches steps from segmentation, tracking, feature extraction, filtering and analysis and runs them one after the other. Use it to leave a long pipeline running overnight.

## What it does

The queue:

- collects the steps you add with the **+🛒** buttons in the tabs, or with a preset;
- runs them **in the order of the list**, which is normally the order you added them in;
- remembers each step's settings from the moment you add it;
- offers to add a missing earlier step (for example tracking before feature extraction);
- warns you when an order would leave results outdated;
- asks what to do with results that already exist;
- runs in the background, showing progress per step and overall.

## What can be queued

| From | Steps |
|---|---|
| Segmentation | Each segmentation method, **🧠 Train Classifier** (Pixel Classifier), **☠ Dead Mask (Otsu)** |
| Tracking | **📍 Batch Tracking**, or **📍 Tracking** for one cell type |
| Feature Extraction | **🧪 Feature Extraction** (all or one cell type), **🔄 Re-run Death**, **🔥 Active Killing**, **🎞 Killing GIFs** |
| Filtering | **🧹 Filtering** (all or one cell type) |
| Analysis → 👥 Population Dynamics | Death Dynamics, Combined Death Dynamics, Interaction Analysis, Interaction Overview, Invasiveness |
| Analysis → 🧬 Single Cell | **🔬 State Clustering**, **🧬 Apply Saved HMM**, **🛤️ Track Clustering**, **🌳 Train Track Classifier**, **🎯 Apply Track Classifier** (your own or a pretrained one) |
| Single Cell reports | The state, trajectory and contact **📄 Report** cards, and both backprojection exports |

Single Cell steps are added for the cell type selected in that tab. The **+🛒** next to **▶▶ Run All Available** in Population Dynamics adds every applicable analysis step at once, and the one next to **Run All** in the contact reports adds one row per report.

## Adding steps

Click the **+🛒** button next to a step's run button. The queue opens and the step is added to the end of the list.

### Settings are saved when you add the step

A queued step uses the settings that were on screen when you added it, so you can change the tabs afterwards, for example to queue the same report twice with different options. Two exceptions are read from their tab when the step starts:

- **Cellpose-SAM**: channel selection, thresholds, timepoint range and size filter (the step remembers the cell type, model, device, CPU threads and cooldown);
- **🧠 Train Classifier**: its training settings.

If you load another output folder or change the samples, steps added before are removed or skipped. Add them again.

### Questions you may get

| Dialog | When | What you can do |
|---|---|---|
| **Missing Input** | The step needs data that does not exist and no queued step creates it | **Add it first** also queues the step that creates it. For segmentation this is the method selected in the Segmentation tab. |
| **Already in the Queue** | A step of the same kind is already waiting to make the same result | **Replace the waiting one** with the current settings |
| **Order of Steps** | A step already in the list uses what the new step makes, or removes what it needs | **Place it before** that step |

Adding exactly the same step twice does nothing. Reports and exports only read data, so you can add as many as you like.

## Adding steps while something runs

You do not have to wait for a run to finish.

- Click **+🛒**, or click a run button and choose **Add to queue**.
- If you started the running job with a run button, it appears in the queue as **▶ Started by hand** and your steps start when it finishes. If that job fails, the waiting steps are not run.
- The question about existing results is asked when you add the step, so nothing stops the run later.
- If the new step changes data that a running or finished step used, the queue asks first (**Already Run**) and marks those rows **⚠ Needs to be run again**.

While the queue runs you can browse the tabs and prepare the next steps. Changing project files (Data Preparation), cell type groups, renaming clusters and editing segments stay locked.

## Presets

The **Preset:** drop-down fills the queue with a ready-made chain, replacing what was queued:

| Preset | Expands to |
|---|---|
| **Segment + Track** | Segmentation → Batch Tracking |
| **Segment → Filter** | Segmentation → Batch Tracking → Feature Extraction → Filtering |

The segmentation step is the method currently selected in the Segmentation tab. The line under the preset row shows it: **📍 Segmentation preset will use: …**. **Import** cannot be queued; with it selected, the presets are refused.

## Running the queue

Click **▶ Run Queue**. The metadata must be loaded, and nothing else may be running.

1. If results already exist for any queued step, a dialog lists them, with **Overwrite All**, **Skip Existing** (or **Skip & Resume**), **Customize…** and **Cancel**. See [Running Steps](running_steps.md#when-results-already-exist).
2. If an edited tracked zarr would be replaced, [one manual-edit warning](#manual-edits) is shown.
3. The steps run one after the other:
   - the icon of each row goes ⏸️ pending → ⏳ running → ✅ done (or ❌ failed, ⏭ skipped, ⏹ stopped);
   - a small progress bar in the running row shows the progress of that step; a finished row shows the elapsed time (e.g. `12s`, `3.4m`);
   - the line above the run button shows which step is running (`Queue 2/4: …`).
4. If a step fails or has nothing to work on, only the steps that depend on it are skipped. The others still run.
5. At the end, one **Queue Finished** message lists the steps that did not run. Hover over a row to read why. Click **▶ Run Queue** again to retry them.

To pause, click **⏹ Stop after current step**. The running step finishes and the rest stay in the list until you click **▶ Run Queue**.

### Live preview in the queue

A segmentation step (APOC, ConvPaint, Pixel Classifier, Cellpose-SAM) remembers the **Show live preview** setting it had when you added it; its row shows **· live preview**. The preview appears only when the viewer is empty or holds nothing but an earlier preview; otherwise the step runs without it and the row says *no live preview: viewer in use* (or *no live preview: unsaved work*). The tab is not switched. Hover the row to read where **Stop** and **Follow latest** are: on the method's page in the Segmentation tab.

### Stopping a segmentation step

While a queued segmentation step runs, the method page's run button reads **⏹  Stop after this timepoint**. Clicking it stops the whole queue after the timepoint in progress. The step gets the status **⏹ stopped**, finished timepoints are kept and the steps that depend on it stay pending. Click **▶ Run Queue** again: the stopped step is queued again and you can continue it with **Skip & Resume**. **Clear finished** keeps stopped steps. A run you started by hand and that the queue adopted behaves the same: stopping it stops the queue.

(manual-edits)=
### Manual edits

If you edited tracked segments by hand in the [Segment editor](../processing/tracking/manual_editing.md), the queue asks once at **▶ Run Queue**, after the existing-results question, with one list of every edited sample and cell type and the steps that would replace it. **Overwrite anyway** runs everything; **Skip edited samples** skips those samples in every step of this run (row message *skipped: manual edits*); **Cancel** does not start the queue. A sample edited after you clicked **▶ Run Queue**, and samples of steps added while the queue runs, are skipped without a new question (*skipped: edited after Run Queue*). Edits saved before this feature are not detected, and notebook widgets do not show the warning.

```{note}
The queue refuses to run the Pixel Classifier segmentation and APOC segmentation together; remove one of them.
```

## Reordering, removing and clearing

These work while the queue is not running.

- **▲** / **▼** on a row move a waiting step. A step cannot move past one it depends on.
- **x** removes a step. If other steps need its result, you are asked whether to remove them too. Removing the Pixel Classifier segmentation step also removes its **🧠 Train Classifier** step.
- **Clear** empties the whole queue.
- **Clear finished** removes the steps that completed, failed or were skipped.

## What the queue does *not* do

- It does not run steps or samples in parallel.
- It is not saved: after restarting napari, add the steps again. Use **Skip Existing** to continue where it stopped.
