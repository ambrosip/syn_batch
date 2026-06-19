#!/usr/bin/env python3
"""
Batch motion correction (rigid pre-align -> mean template -> ANTs SyN deformable).

Folder in -> folder out. For every TIFF in the input folder it writes:
  <stem>_syn.tif       motion-corrected multipage TIFF (same dtype/encoding as input)
  <stem>_compare.mp4   side-by-side movie: raw (left) | SyN (right)

Memory-safe by design: frames are streamed one at a time, the rigid-corrected
stack lives in an on-disk memmap, and SyN runs in small parallel chunks that are
flushed to disk immediately. Nothing ever holds a whole stack (let alone the whole
batch) in RAM.

Usage:
    python motion_correct_syn.py INPUT_DIR OUTPUT_DIR [options]
See --help for all options.
"""

# --- Thread control: set BEFORE importing numpy/ants so OpenBLAS/OMP/ITK honour it.
# We parallelise across frames with processes, so each process should stay single-
# threaded to avoid oversubscription (this also avoids the OpenBLAS threading crash
# that otherwise needs manual env exports on macOS). Override by exporting yourself.
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
import tempfile
import shutil
import traceback
from pathlib import Path

import numpy as np
import tifffile
import imageio.v2 as imageio
from scipy.ndimage import shift as nd_shift, gaussian_filter
from skimage.registration import phase_cross_correlation
from joblib import Parallel, delayed

TIFF_EXTS = (".tif", ".tiff", ".TIF", ".TIFF")


# --------------------------------------------------------------------------- IO
class TiffReader:
    """Streaming reader: yields one frame at a time, memmapped when possible."""
    def __init__(self, path):
        self.tf = tifffile.TiffFile(path)
        self.series = self.tf.series[0]
        self.shape = tuple(int(x) for x in self.series.shape)   # (T, H, W)
        if len(self.shape) != 3:
            raise ValueError(f"Expected a 3D (T,H,W) stack, got shape {self.shape}")
        self.dtype = self.series.dtype
        try:
            mm = tifffile.memmap(path)
            self._mm = mm.reshape(self.shape) if mm.shape != self.shape else mm
        except Exception:
            self._mm = None  # compressed/tiled -> fall back to per-page decode

    def __len__(self):
        return self.shape[0]

    def frame(self, i):
        if self._mm is not None:
            return np.asarray(self._mm[i])
        return self.tf.pages[i].asarray()

    def close(self):
        try:
            self.tf.close()
        except Exception:
            pass


def highpass(img, sigma):
    return (img - gaussian_filter(img, sigma)) if sigma else img


# ------------------------------------------------------------------ SyN worker
def _syn_one(frame_rigid, template_hp, template_raw, hp_sigma,
             type_tx, flow_sigma, grad_step):
    """Register one (rigid-corrected) frame to the template and warp it.

    Estimation is done on a spatial high-pass image (activity-invariant); the
    resulting deformation is applied to the unfiltered frame. Returns float32.
    """
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    import shutil
    import ants  # imported in-worker so this is safe under 'spawn' start method

    fr = np.ascontiguousarray(frame_rigid, dtype=np.float32)
    # Give ANTs a private temp prefix and delete it after each frame. ants.registration
    # otherwise leaves its warp-field files in the system temp dir and never cleans them,
    # which fills the disk over a long batch.
    tmp = tempfile.mkdtemp(prefix="mc_ants_")
    try:
        mov_hp = ants.from_numpy(highpass(fr, hp_sigma).astype(np.float32))
        fix_hp = ants.from_numpy(np.ascontiguousarray(template_hp, dtype=np.float32))
        reg = ants.registration(fixed=fix_hp, moving=mov_hp, type_of_transform=type_tx,
                                flow_sigma=flow_sigma, grad_step=grad_step,
                                outprefix=os.path.join(tmp, "r_"), verbose=False)
        warped = ants.apply_transforms(
            fixed=ants.from_numpy(np.ascontiguousarray(template_raw, dtype=np.float32)),
            moving=ants.from_numpy(fr),
            transformlist=reg["fwdtransforms"], interpolator="linear")
        return warped.numpy().astype(np.float32)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------- batch movie
def _fit_to(img, H, W):
    """Crop/pad a frame to exactly (H, W) so panels line up across files."""
    img = img[:H, :W]
    ph, pw = H - img.shape[0], W - img.shape[1]
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw)), mode="edge")
    return img


def build_batch_movie(pairs, movie_path, cfg, log):
    """One temporally-downsampled raw|SyN movie spanning the whole batch.

    `pairs` is an ordered list of (raw_path, syn_path). Everything is streamed a
    frame at a time, so memory use is independent of batch (or stack) size.
    """
    # reference panel size from the first SyN output
    r0 = TiffReader(pairs[0][1])
    H, W = r0.shape[1], r0.shape[2]
    r0.close()

    # shared display scaling sampled across the batch (raw intensities)
    take = max(1, len(pairs) // 12)
    sample = []
    for raw_path, _ in pairs[::take]:
        rr = TiffReader(raw_path)
        for i in {0, len(rr) // 2}:
            sample.append(_fit_to(rr.frame(i).astype(np.float32), H, W))
        rr.close()
    lo, hi = np.percentile(np.stack(sample), (1.0, 99.5))
    del sample

    def to_u8(im):
        return (np.clip((im - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)

    bar = np.full((H, cfg.sep), 255, np.uint8)
    pad_h, pad_w = H % 2, (2 * W + cfg.sep) % 2   # yuv420p needs even dimensions

    movie = imageio.get_writer(
        movie_path, fps=cfg.fps, codec="libx264", macro_block_size=None,
        pixelformat="yuv420p", output_params=["-crf", str(cfg.crf), "-preset", "medium"])
    n_written = 0
    try:
        for raw_path, syn_path in pairs:
            rr, ss = TiffReader(raw_path), TiffReader(syn_path)
            try:
                T = min(len(rr), len(ss))
                for i in range(0, T, cfg.movie_stride):
                    raw = to_u8(_fit_to(rr.frame(i).astype(np.float32), H, W))
                    syn = to_u8(_fit_to(ss.frame(i).astype(np.float32), H, W))
                    frame = np.hstack([raw, bar, syn])
                    if pad_h or pad_w:
                        frame = np.pad(frame, ((0, pad_h), (0, pad_w)), mode="edge")
                    movie.append_data(frame)
                    n_written += 1
            finally:
                rr.close()
                ss.close()
            log(f"  movie: added {raw_path.stem}")
    finally:
        movie.close()
    log(f"  wrote {movie_path.name}  ({n_written} frames, stride {cfg.movie_stride})")


# ------------------------------------------------------------------- per-file
def process_file(in_path, out_path, cfg, log):
    t0 = time.time()
    reader = TiffReader(in_path)
    T, H, W = reader.shape
    orig_dtype = reader.dtype
    info = np.iinfo(orig_dtype)
    log(f"  {T} frames {H}x{W}, dtype={orig_dtype}")

    work_dir = Path(tempfile.mkdtemp(prefix="mc_syn_", dir=cfg.work_dir or None))
    rigid_path = work_dir / "rigid.dat"
    try:
        # --- Stage 1: rigid pre-correction -------------------------------------
        # In-memory (RAM) or an on-disk memmap, depending on --in-memory.
        if cfg.in_memory:
            rigid = np.zeros((T, H, W), dtype=np.float32)
        else:
            rigid = np.memmap(rigid_path, dtype=np.float32, mode="w+", shape=(T, H, W))

        # initial reference = running mean of raw (one frame in RAM at a time)
        acc = np.zeros((H, W), np.float64)
        for i in range(T):
            acc += reader.frame(i)
        reference = (acc / T).astype(np.float32)

        def rigid_pass(ref):
            ssum = np.zeros((H, W), np.float64)
            for i in range(T):
                fr = reader.frame(i).astype(np.float32)
                sh, _, _ = phase_cross_correlation(ref, fr, upsample_factor=cfg.upsample)
                fr = nd_shift(fr, sh, order=1, mode="nearest")
                rigid[i] = fr
                ssum += fr
            return (ssum / T).astype(np.float32)

        template = rigid_pass(reference)
        for _ in range(cfg.refine_iters):       # refine reference from corrected mean
            template = rigid_pass(template)
        if not cfg.in_memory:
            rigid.flush()
        template_hp = highpass(template, cfg.hp_sigma).astype(np.float32)
        log(f"  rigid done ({time.time()-t0:.0f}s); running SyN...")

        # --- Stage 2: SyN in memory-bounded parallel chunks --------------------
        nbytes = T * H * W * np.dtype(orig_dtype).itemsize
        bigtiff = nbytes > 3_900_000_000

        writer = tifffile.TiffWriter(out_path, bigtiff=bigtiff)
        try:
            for start in range(0, T, cfg.chunk):
                idxs = list(range(start, min(start + cfg.chunk, T)))
                # max_nbytes=None -> joblib passes arrays in-RAM instead of memmapping
                # them to disk scratch.
                warped_chunk = Parallel(n_jobs=cfg.n_jobs, max_nbytes=None)(
                    delayed(_syn_one)(np.asarray(rigid[i]), template_hp, template,
                                      cfg.hp_sigma, cfg.type_tx, cfg.flow_sigma,
                                      cfg.grad_step)
                    for i in idxs)

                for i, warped in zip(idxs, warped_chunk):
                    out = np.clip(np.rint(warped), info.min, info.max).astype(orig_dtype)
                    writer.write(out, photometric="minisblack", contiguous=True)
                log(f"  frames {idxs[0]}-{idxs[-1]} done ({time.time()-t0:.0f}s)")
        finally:
            writer.close()

        log(f"  wrote {out_path.name}  [{time.time()-t0:.0f}s]")
    finally:
        reader.close()
        # drop the memmap handle before removing its backing file (matters on Windows)
        rigid = None
        shutil.rmtree(work_dir, ignore_errors=True)


# ----------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(
        description="Batch SyN motion correction (folder in -> folder out).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input_dir", type=Path, help="folder containing input TIFFs")
    p.add_argument("output_dir", type=Path, help="folder for outputs (created if needed)")
    p.add_argument("--glob", default="*.tif*", help="filename pattern to match")
    p.add_argument("--overwrite", action="store_true",
                   help="reprocess files even if the output already exists")
    p.add_argument("--no-movie", action="store_true",
                   help="skip the single batch comparison movie")

    g = p.add_argument_group("compute / memory")
    g.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                   help="parallel frames at once (RAM scales with this)")
    g.add_argument("--chunk", type=int, default=8,
                   help="frames per parallel batch flushed to disk")
    g.add_argument("--work-dir", default=None,
                   help="scratch dir for the temp rigid memmap (default: system temp)")
    g.add_argument("--in-memory", action="store_true",
                   help="hold each file's rigid stack in RAM instead of an on-disk memmap "
                        "(uses ~frames x H x W x 4 bytes of RAM per file; recommended when "
                        "you have plenty of RAM and want to avoid disk scratch)")

    g = p.add_argument_group("rigid stage")
    g.add_argument("--upsample", type=int, default=10, help="sub-pixel precision = 1/upsample px")
    g.add_argument("--refine-iters", type=int, default=1, help="template-refinement passes")

    g = p.add_argument_group("SyN stage")
    g.add_argument("--type-tx", default="SyNOnly",
                   help="ANTs transform type ('SyNOnly' or 'SyN' to add affine init)")
    g.add_argument("--flow-sigma", type=float, default=6.0,
                   help="deformation smoothness: higher = stiffer/more stable")
    g.add_argument("--grad-step", type=float, default=0.2, help="SyN gradient step")
    g.add_argument("--hp-sigma", type=float, default=12.0,
                   help="spatial high-pass sigma (px) for activity-invariant alignment; 0 disables")

    g = p.add_argument_group("batch movie")
    g.add_argument("--movie-stride", type=int, default=10,
                   help="temporal downsample: keep every Nth frame across the batch")
    g.add_argument("--movie-name", default="batch_compare.mp4",
                   help="filename of the single batch movie (in OUTPUT_DIR)")
    g.add_argument("--fps", type=int, default=15)
    g.add_argument("--crf", type=int, default=14, help="x264 quality (lower = better, 0 = lossless)")
    g.add_argument("--sep", type=int, default=4, help="separator bar width (px)")

    cfg = p.parse_args(argv)

    if not cfg.input_dir.is_dir():
        p.error(f"input_dir not found: {cfg.input_dir}")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(f for f in cfg.input_dir.iterdir()
                   if f.suffix in TIFF_EXTS and f.match(cfg.glob))
    if not files:
        p.error(f"no TIFFs matching {cfg.glob!r} in {cfg.input_dir}")

    def log(msg):
        print(msg, flush=True)

    log(f"Found {len(files)} file(s); n_jobs={cfg.n_jobs} chunk={cfg.chunk} "
        f"flow_sigma={cfg.flow_sigma} hp_sigma={cfg.hp_sigma}")
    ok = skipped = failed = 0
    pairs = []   # ordered (raw_path, syn_path) for the single batch movie
    for n, f in enumerate(files, 1):
        out_path = cfg.output_dir / f"{f.stem}_syn.tif"
        log(f"[{n}/{len(files)}] {f.name}")
        if out_path.exists() and not cfg.overwrite:
            log("  output exists, skipping (use --overwrite to redo)")
            skipped += 1
            pairs.append((f, out_path))   # already done -> still include in movie
            continue
        try:
            process_file(f, out_path, cfg, log)
            ok += 1
            pairs.append((f, out_path))
        except Exception:
            failed += 1
            log(f"  FAILED: {f.name}\n{traceback.format_exc()}")
            # remove partial output so a later resume re-runs it
            out_path.unlink(missing_ok=True)

    if cfg.no_movie:
        log("\n(batch movie skipped: --no-movie)")
    elif pairs:
        movie_path = cfg.output_dir / cfg.movie_name
        log(f"\nBuilding batch comparison movie from {len(pairs)} file(s) "
            f"(alphabetical, 1 frame in {cfg.movie_stride})...")
        try:
            build_batch_movie(pairs, movie_path, cfg, log)
        except Exception:
            log(f"  batch movie FAILED\n{traceback.format_exc()}")

    log(f"\nDone. ok={ok} skipped={skipped} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
