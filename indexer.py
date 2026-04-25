"""
Indexing pipeline: video → sampled frames → CLIP embeddings → FAISS index
"""

import os
import sys
import json
import time
import logging
import argparse
import tracemalloc
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import faiss
import torch
import clip
from PIL import Image
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("indexer")


# ──────────────────────────────────────────────────────────────────────────────
# Config defaults
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_SCENE_THRESHOLD = 27.0   # pixel-diff threshold for scene detection
DEFAULT_MIN_SCENE_GAP   = 1.0    # seconds: ignore scenes closer than this
DEFAULT_UNIFORM_FPS     = 1.0    # fallback uniform sampling rate
DEFAULT_BATCH_SIZE      = 32
DEFAULT_INDEX_DIR       = "index"
FRAMES_DIR_NAME         = "frames"
METADATA_FILE           = "metadata.json"
FAISS_INDEX_FILE        = "faiss.index"
EMBEDDINGS_FILE         = "embeddings.npy"


# ──────────────────────────────────────────────────────────────────────────────
# Frame Sampler
# ──────────────────────────────────────────────────────────────────────────────
class FrameSampler:
    """
    Hybrid sampler: scene-change detection + uniform floor.
    Strategy:
      1. Walk every frame, compute mean-absolute-diff vs previous frame.
      2. If diff > threshold AND gap since last sample > min_scene_gap → keyframe.
      3. Additionally insert uniform samples so no window > 1/uniform_fps is empty.
    This gives dense coverage at cuts/events and sparse coverage during static scenes.
    """

    def __init__(
        self,
        scene_threshold: float = DEFAULT_SCENE_THRESHOLD,
        min_scene_gap: float   = DEFAULT_MIN_SCENE_GAP,
        uniform_fps: float     = DEFAULT_UNIFORM_FPS,
    ):
        self.scene_threshold = scene_threshold
        self.min_scene_gap   = min_scene_gap
        self.uniform_fps     = uniform_fps

    def sample(self, video_path: str, frames_dir: str) -> list[dict]:
        """
        Returns list of dicts:
          { frame_idx, timestamp_sec, timestamp_str, frame_path, video_path }
        Also saves thumbnails to frames_dir.
        """
        os.makedirs(frames_dir, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps        = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration   = total_frames / fps
        log.info(f"Video: {Path(video_path).name}  |  {duration:.1f}s  |  {fps:.2f} fps  |  {total_frames} frames")

        uniform_interval = fps / self.uniform_fps          # every N frames
        min_gap_frames   = self.min_scene_gap * fps

        sampled      = []
        prev_gray    = None
        last_sample  = -min_gap_frames                     # force first frame
        last_uniform = -uniform_interval

        video_stem = Path(video_path).stem

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0

        with tqdm(total=total_frames, desc=f"Sampling {Path(video_path).name}", unit="fr") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray_small = cv2.resize(gray, (160, 90))    # fast diff

                # Scene-change detection
                is_scene_change = False
                if prev_gray is not None:
                    diff = np.mean(np.abs(gray_small.astype(np.float32) - prev_gray.astype(np.float32)))
                    if diff > self.scene_threshold and (frame_idx - last_sample) >= min_gap_frames:
                        is_scene_change = True

                # Uniform floor
                is_uniform = (frame_idx - last_uniform) >= uniform_interval

                if is_scene_change or is_uniform or frame_idx == 0:
                    ts  = frame_idx / fps
                    h   = int(ts // 3600)
                    m   = int((ts % 3600) // 60)
                    s   = int(ts % 60)
                    ts_str = f"{h:02d}:{m:02d}:{s:02d}"

                    fname = f"{video_stem}_f{frame_idx:07d}.jpg"
                    fpath = os.path.join(frames_dir, fname)
                    # Save as 320×180 thumbnail to save disk
                    thumb = cv2.resize(frame, (320, 180))
                    cv2.imwrite(fpath, thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])

                    sampled.append({
                        "frame_idx":     frame_idx,
                        "timestamp_sec": round(ts, 3),
                        "timestamp_str": ts_str,
                        "frame_path":    fpath,
                        "video_path":    video_path,
                        "is_scene_change": is_scene_change,
                    })
                    last_sample  = frame_idx
                    if is_uniform or frame_idx == 0:
                        last_uniform = frame_idx

                prev_gray = gray_small
                frame_idx += 1
                pbar.update(1)

        cap.release()
        log.info(f"Sampled {len(sampled)} frames from {total_frames} total ({len(sampled)/total_frames*100:.1f}%)")
        return sampled


# ──────────────────────────────────────────────────────────────────────────────
# CLIP Embedder
# ──────────────────────────────────────────────────────────────────────────────
class CLIPEmbedder:
    """
    Wraps OpenAI CLIP for both image and text embedding.
    Uses FP16 on CUDA/MPS, FP32 on CPU.
    """

    def __init__(self, model_name: str = "ViT-B/32", batch_size: int = DEFAULT_BATCH_SIZE):
        self.batch_size = batch_size
        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        log.info(f"Loading CLIP {model_name} on {self.device}")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()

        # FP16 on GPU for speed
        if self.device in ("cuda", "mps"):
            self.model = self.model.half()

        self.dim = self.model.visual.output_dim

    @torch.no_grad()
    def embed_frames(self, frame_paths: list[str]) -> np.ndarray:
        """Returns (N, D) float32 array."""
        all_embeddings = []

        for i in range(0, len(frame_paths), self.batch_size):
            batch_paths = frame_paths[i : i + self.batch_size]
            images = []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    images.append(self.preprocess(img))
                except Exception as e:
                    log.warning(f"Skipping bad frame {p}: {e}")
                    images.append(torch.zeros(3, 224, 224))  # placeholder

            batch = torch.stack(images).to(self.device)
            if self.device in ("cuda", "mps"):
                batch = batch.half()

            feats = self.model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)   # L2-normalise
            all_embeddings.append(feats.float().cpu().numpy())

        return np.vstack(all_embeddings).astype(np.float32)

    @torch.no_grad()
    def embed_text(self, text: str) -> np.ndarray:
        """Returns (D,) float32 array."""
        tokens = clip.tokenize([text]).to(self.device)
        feats  = self.model.encode_text(tokens)
        feats  = feats / feats.norm(dim=-1, keepdim=True)
        return feats.float().cpu().numpy()[0]


# ──────────────────────────────────────────────────────────────────────────────
# Temporal Context Pooling
# ──────────────────────────────────────────────────────────────────────────────
def apply_temporal_context(embeddings: np.ndarray, window: int = 2) -> np.ndarray:
    """
    Blend each frame's embedding with its ±window neighbours (weighted average).
    Weights: centre=1.0, neighbours decay by 0.5 per step.
    This gives each embedding awareness of what's happening around it in time.
    """
    n, d = embeddings.shape
    result = np.zeros_like(embeddings)

    for i in range(n):
        total_w = 0.0
        blended = np.zeros(d, dtype=np.float32)
        for offset in range(-window, window + 1):
            j = i + offset
            if 0 <= j < n:
                w = 1.0 / (abs(offset) + 1)          # 1, 0.5, 0.33, ...
                blended  += w * embeddings[j]
                total_w  += w
        blended /= total_w
        # Re-normalise
        norm = np.linalg.norm(blended)
        result[i] = blended / norm if norm > 1e-8 else blended

    return result.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Index Builder
# ──────────────────────────────────────────────────────────────────────────────
def build_index(
    video_paths: list[str],
    index_dir:   str = DEFAULT_INDEX_DIR,
    batch_size:  int = DEFAULT_BATCH_SIZE,
    scene_threshold: float = DEFAULT_SCENE_THRESHOLD,
    min_scene_gap:   float = DEFAULT_MIN_SCENE_GAP,
    uniform_fps:     float = DEFAULT_UNIFORM_FPS,
    temporal_window: int   = 2,
):
    os.makedirs(index_dir, exist_ok=True)
    frames_dir = os.path.join(index_dir, FRAMES_DIR_NAME)
    os.makedirs(frames_dir, exist_ok=True)

    # ── 1. Sample frames ────────────────────────────────────────────────────
    sampler     = FrameSampler(scene_threshold, min_scene_gap, uniform_fps)
    all_meta    = []

    t0_sample = time.time()
    for vp in video_paths:
        meta = sampler.sample(vp, frames_dir)
        all_meta.extend(meta)
    t_sample = time.time() - t0_sample

    if not all_meta:
        log.error("No frames were sampled. Aborting.")
        sys.exit(1)

    log.info(f"Total frames to embed: {len(all_meta)}")

    # ── 2. Embed ─────────────────────────────────────────────────────────────
    tracemalloc.start()
    embedder   = CLIPEmbedder(batch_size=batch_size)
    frame_paths = [m["frame_path"] for m in all_meta]

    t0_embed = time.time()
    embeddings = embedder.embed_frames(frame_paths)
    t_embed    = time.time() - t0_embed

    # ── 3. Temporal pooling ──────────────────────────────────────────────────
    log.info("Applying temporal context pooling...")
    embeddings = apply_temporal_context(embeddings, window=temporal_window)

    # ── 4. Build FAISS index (Inner Product on L2-normed = cosine sim) ───────
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    log.info(f"FAISS index: {index.ntotal} vectors, dim={dim}")

    # ── 5. Persist ───────────────────────────────────────────────────────────
    faiss.write_index(index, os.path.join(index_dir, FAISS_INDEX_FILE))
    np.save(os.path.join(index_dir, EMBEDDINGS_FILE), embeddings)
    with open(os.path.join(index_dir, METADATA_FILE), "w") as f:
        json.dump(all_meta, f, indent=2)

    # ── 6. Benchmark report ──────────────────────────────────────────────────
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_frames = len(all_meta)
    total_video_s = sum(
        max(m["timestamp_sec"] for m in all_meta if m["video_path"] == vp)
        for vp in set(m["video_path"] for m in all_meta)
    )

    report = {
        "total_videos":       len(video_paths),
        "total_frames_indexed": total_frames,
        "total_video_seconds":  round(total_video_s, 1),
        "sample_time_s":       round(t_sample, 2),
        "embed_time_s":        round(t_embed, 2),
        "frames_per_sec":      round(total_frames / max(t_embed, 0.01), 1),
        "peak_memory_mb":      round(peak_mem / 1e6, 1),
        "device":              embedder.device,
        "embedding_dim":       dim,
        "index_path":          os.path.abspath(index_dir),
    }
    bench_path = os.path.join(index_dir, "benchmark.json")
    with open(bench_path, "w") as f:
        json.dump(report, f, indent=2)

    log.info("─" * 60)
    log.info(f"  Indexing complete!")
    log.info(f"  Frames indexed   : {total_frames}")
    log.info(f"  Embedding speed  : {report['frames_per_sec']} frames/sec")
    log.info(f"  Peak memory      : {report['peak_memory_mb']} MB")
    log.info(f"  Device           : {embedder.device}")
    log.info(f"  Index saved to   : {index_dir}")
    log.info("─" * 60)

    return report


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Index video files for semantic search")
    parser.add_argument("input", nargs="+", help="Video file(s) or directory")
    parser.add_argument("--index-dir",        default=DEFAULT_INDEX_DIR)
    parser.add_argument("--batch-size",        type=int,   default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--scene-threshold",   type=float, default=DEFAULT_SCENE_THRESHOLD)
    parser.add_argument("--min-scene-gap",     type=float, default=DEFAULT_MIN_SCENE_GAP)
    parser.add_argument("--uniform-fps",       type=float, default=DEFAULT_UNIFORM_FPS)
    parser.add_argument("--temporal-window",   type=int,   default=2)
    args = parser.parse_args()

    # Resolve video paths
    video_paths = []
    for inp in args.input:
        p = Path(inp)
        if p.is_dir():
            for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm", "*.flv"):
                video_paths.extend(str(x) for x in p.glob(ext))
        elif p.is_file():
            video_paths.append(str(p))
        else:
            log.warning(f"Skipping (not found): {inp}")

    if not video_paths:
        log.error("No video files found.")
        sys.exit(1)

    log.info(f"Videos to index: {video_paths}")
    build_index(
        video_paths,
        index_dir       = args.index_dir,
        batch_size      = args.batch_size,
        scene_threshold = args.scene_threshold,
        min_scene_gap   = args.min_scene_gap,
        uniform_fps     = args.uniform_fps,
        temporal_window = args.temporal_window,
    )


if __name__ == "__main__":
    main()
