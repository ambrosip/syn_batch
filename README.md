# Batch SyN motion correction

Motion-corrects every multipage TIFF in an input folder using a rigid pre-alignment
followed by ANTs **SyN** diffeomorphic deformable registration, and writes the results
to an output folder. Built for large fields of view with large-scale warping, and for
batches too big to fit in RAM.

It produces:

- `OUTPUT_DIR/<name>_syn.tif` — one motion-corrected stack per input, same dtype/encoding
- `OUTPUT_DIR/batch_compare.mp4` — a single temporally-downsampled movie spanning the whole
  batch, raw (left) | SyN (right). Files are concatenated in alphabetical stem order (which
  matches acquisition order given your naming convention), keeping every Nth frame
  (`--movie-stride`, default 10).

## Install

**Recommended (conda) — avoids the manual OpenBLAS/threading setup entirely:**

```bash
conda env create -f environment.yml      # or mamba env create -f environment.yml
conda activate mc-syn
```

**Alternative (venv/pip):**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`imageio-ffmpeg` bundles its own ffmpeg, so no system ffmpeg is required.

## Run

```bash
python motion_correct_syn.py INPUT_DIR OUTPUT_DIR
```

Re-running skips files whose output already exists, so an interrupted batch resumes
where it left off (the batch movie is still rebuilt from all existing outputs). Use
`--overwrite` to force reprocessing, or `--no-movie` to skip the movie. A file that
errors is logged and skipped; the batch continues.

The batch movie streams every Nth frame from each `_syn.tif` and its source, so it stays
memory-safe regardless of how many files the batch contains. All frames are crop/padded to
the first file's dimensions and share one intensity scale for consistent brightness.

## Memory

Nothing ever holds a whole stack in RAM, let alone the whole batch:

- frames are streamed from the TIFF one at a time (memmapped when the file allows);
- the rigid-corrected stack is kept in an on-disk temp memmap, not memory;
- SyN runs in small parallel chunks (`--chunk`) that are flushed to the output TIFF and
  movie immediately, so peak RAM is roughly `n_jobs + chunk` frames plus ANTs working
  set — independent of stack length.

Peak RAM scales with `--n-jobs`. If you are memory-limited, lower it (even `--n-jobs 1`
works); if you have headroom and want more speed, raise it.

### Disk usage

By default each file's rigid stack is held in an on-disk temp memmap (~`frames x H x W x 4`
bytes in `--work-dir`, removed after each file). If you have plenty of RAM and would rather
not touch the disk, pass **`--in-memory`** to keep that stack in RAM instead.

ANTs registration writes its warp-field files to a temp dir; this script gives each frame a
private temp prefix and deletes it immediately after use, so those files do **not** accumulate
over a long batch. (Earlier versions could fill the disk this way.) joblib is also told not to
spill arrays to disk scratch.

The only thing that grows on disk during a run is the intended output (`_syn.tif` files), so
make sure the output drive has room for roughly the combined size of your input TIFFs.

## The two knobs that matter

| option | default | effect |
|---|---|---|
| `--flow-sigma` | 6.0 | deformation-field smoothness. **Higher = stiffer, more stable** — fixes large-scale warping without destabilizing already-stable regions. Main tuning lever. |
| `--hp-sigma` | 12.0 | spatial high-pass (px) used only for *estimating* the alignment, so it follows stable anatomy rather than transient activity. The transform is applied to the unfiltered data. Set `0` to disable. |

Suggested workflow for a large experiment: tune `--flow-sigma`/`--hp-sigma` once on one
representative recording, then run the whole batch with those fixed.

Other options: `--type-tx` (`SyNOnly` default, or `SyN` to add an affine init),
`--upsample`/`--refine-iters` (rigid stage), `--fps`/`--crf` (movie), `--no-movie`.
See `python motion_correct_syn.py --help`.
