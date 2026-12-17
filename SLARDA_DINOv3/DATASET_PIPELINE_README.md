# Processed dataset and Colab pipeline

The generated dataset is in `../processed_dataset/`. Its `EEG/` directory
contains the six files expected by the original SLARDA loader:

```text
train_a.pt  val_a.pt  test_a.pt   # sleep-cassette
train_b.pt  val_b.pt  test_b.pt   # sleep-telemetry
```

Every file is a PyTorch dictionary:

```python
{"samples": float32[N, 1, 3000], "labels": int64[N]}
```

The converter selects `EEG Fpz-Cz`, keeps a 100 Hz sampling rate, divides the
recording into 30-second epochs, applies per-epoch z-score normalization, and
maps labels to `W=0`, `N1=1`, `N2=2`, `N3/N4=3`, `REM=4`. Unknown and movement
annotations are ignored. Subjects are split deterministically with seed 42,
so epochs from one subject cannot appear in multiple splits.

`../processed_dataset/summary.json` records the configuration and epoch
counts. `manifest.json` records every input pair, split, kept epochs, and drop
reasons. The complete conversion of the 197 available PSG/hypnogram pairs has
been run; the tensor files are approximately 5 GB in total.

## Recreate the dataset

From the workspace root:

```powershell
python raw/prepare_sleep_edf.py `
  --raw-root raw `
  --output-root processed_dataset `
  --normalization zscore `
  --seed 42 `
  --overwrite
```

The script uses `pyedflib` when installed. On environments without a matching
`pyedflib` wheel (for example Windows Python 3.13), it falls back to the pure
Python `edfio` reader. Both dependencies are listed in
`SLARDA_DINOv3/requirements.txt`.

## Google Colab

Open [`prepare_sleepedf_colab.ipynb`](prepare_sleepedf_colab.ipynb) after
mounting the Drive Desktop folder in Google Drive. The first cell assumes:

```python
PROJECT = Path('/content/drive/MyDrive/SleepCare')
```

Change that value if the synced folder is mounted elsewhere. The notebook then
installs dependencies, runs the converter, copies the six tensors to
`SLARDA_DINOv3/Autorgressive_Adaptation/data/EEG`, checks their shapes, and
starts `train_CD.py` with `--device cuda` and `EEG_DINOv3_S`. The DINOv3
checkpoint is resolved from `PROJECT/model.safetensors` by the existing config;
set `DINOV3_MODEL_PATH` to override it.

## Checkpoints and resume

The Colab command includes `--checkpoint_dir checkpoints --resume`. Checkpoints
are written under `Autorgressive_Adaptation/checkpoints/` on Drive:

```text
EEG/EEG_DINOv3_S/source_only/src_a_progress.pt
EEG/EEG_DINOv3_S/source_only/src_b_progress.pt
EEG/EEG_DINOv3_S/a_to_b/run_0/last.pt
EEG/EEG_DINOv3_S/b_to_a/run_0/last.pt
```

The source-only progress file is updated after every epoch. The adaptation
checkpoint stores the target model, teacher, discriminator, optimizer states,
learning-rate scheduler, and completed epoch. Re-running the same command
resumes from the next epoch. The current workspace contains no training
checkpoint yet; it will be created only after a Colab training epoch finishes.
