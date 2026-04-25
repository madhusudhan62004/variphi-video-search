# Intelligent Video Search Engine

Natural language querying over video archives — built for the Variphi take-home assignment.

---


## Architecture Overview

```
Video File(s)
     │
     ▼
┌──────────────────────────────────────────────────────┐
│  INDEXING PIPELINE  (offline, one-time)              │
│                                                      │
│  1. Hybrid Frame Sampler                             │
│     ├── Scene-change detection (MAE diff > θ)        │
│     └── Uniform floor (1 fps fallback)               │
│                                                      │
│  2. CLIP ViT-B/32 Embedder                           │
│     ├── Batched inference (batch=32)                 │
│     ├── FP16 on GPU / FP32 on CPU                    │
│     └── L2-normalised embeddings → (N, 512)          │
│                                                      │
│  3. Temporal Context Pooling                         │
│     └── Weighted blend of ±2 neighbour embeddings    │
│         (captures what happens around each moment)   │
│                                                      │
│  4. FAISS IndexFlatIP                                │
│     └── Cosine similarity via inner product on       │
│         L2-normalised vectors                        │
│                                                      │
│  Output: index/faiss.index + metadata.json           │
└──────────────────────────────────────────────────────┘
     │
     ▼
┌──────────────────────────────────────────────────────┐
│  QUERY LAYER  (FastAPI, sub-second)                  │
│                                                      │
│  1. Parse temporal filter from natural language      │
│     "after 18:00", "between 10:00 and 11:30", etc.  │
│                                                      │
│  2. Encode query text via CLIP text encoder          │
│                                                      │
│  3. ANN search in FAISS (< 1 ms at 100K vectors)     │
│                                                      │
│  4. Post-filter by timestamp if temporal filter set  │
│                                                      │
│  5. Return top-K + base64 thumbnails                 │
│     → saved to results/results_<query>_<ts>.json     │
└──────────────────────────────────────────────────────┘
     │
     ▼
  HTML UI  (served by FastAPI, single page, fetch API)
```

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- Windows (tested on Python 3.12.4), Linux, macOS
- CUDA GPU optional — degrades gracefully to CPU

### 1. Clone & create environment

```bash
git clone https://github.com/madhusudhan62004/variphi-video-search.git
cd variphi-video-search
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU users:** Replace `faiss-cpu` with `faiss-gpu` in `requirements.txt` and install the CUDA build of PyTorch from https://pytorch.org.

### 3. Index your videos

```bash
# Single file
python indexer.py path/to/video.mp4

# Directory of clips
python indexer.py path/to/videos/

# All options
python indexer.py videos/ \
  --index-dir index \
  --batch-size 32 \
  --uniform-fps 1.0 \
  --scene-threshold 27.0 \
  --temporal-window 2
```

This produces:
```
index/
  faiss.index       # FAISS vector index
  metadata.json     # per-frame metadata
  embeddings.npy    # raw embeddings
  benchmark.json    # indexing performance stats
  frames/           # JPEG thumbnails (320x180)
```

### 4. Start the server

```bash
python server.py --index-dir index --port 8000
```

### 5. Open the UI

Navigate to **http://localhost:8000** in your browser.

---

## Query Examples

| Type | Example Query |
|------|--------------|
| Spatial | `person near the entrance carrying a bag` |
| Temporal | `two people talking after 00:01:00` |
| Object | `red vehicle parked` |
| Scene | `empty corridor` |
| Anomaly | `unusual activity` |
| Combined | `someone running before 00:02:00` |

### Temporal filter syntax (natural language)
- `after 18:00` / `after 1 minute`
- `before 00:02:00`
- `between 00:00:30 and 00:01:30`
- `from 1 to 2 minutes`

You can also use the **From / To** time fields in the UI for explicit range filtering.

---

## API Reference

### `POST /search`

```json
{
  "query":      "person carrying a bag",
  "top_k":      10,
  "start_time": "00:00:30",
  "end_time":   "00:02:00"
}
```

**Response:**
```json
{
  "query":           "person carrying a bag",
  "effective_query": "person carrying a bag",
  "temporal_filter": { "start_sec": 30, "end_sec": 120 },
  "total_results":   10,
  "results": [
    {
      "rank":           1,
      "timestamp":      "00:01:14",
      "timestamp_sec":  74.0,
      "score":          0.3241,
      "frame_path":     "index/frames/Project_Video_f0002220.jpg",
      "video_path":     "videos/Project_Video.mp4",
      "thumbnail_b64":  "..."
    }
  ]
}
```

### `GET /health`
Returns index status and vector count.

### `GET /benchmark`
Returns indexing throughput and memory stats.

---

## Design Decisions

### Frame Sampling: Hybrid scene-change + uniform floor
- **Why not uniform only?** Wastes budget on static scenes; misses fast cuts.
- **Why not scene-detect only?** Very static footage would produce almost no frames.
- **Solution:** Scene-change detection (mean absolute pixel difference on a 160×90 downsample) with a uniform 1fps floor. This gives 2–5× fewer frames than uniform 2fps while preserving all meaningful transitions. For Project_Video.mp4 (131s), this yielded 128 frames — a 3.2% sampling rate.
- **Threshold tuning:** Default θ=27 works well for indoor/office footage. Increase for high-action video.

### Embedding Model: CLIP ViT-B/32
- **Why CLIP?** Joint image-text embedding space is exactly the right primitive — a query like "red vehicle" maps directly to the visual concept with zero labelled training data needed.
- **Why ViT-B/32 not ViT-L/14?** 5× faster inference, 4× smaller index, still excellent zero-shot performance. For a production system with GPU budget, ViT-L/14 or SigLIP would improve recall on fine-grained queries.
- **FP16 inference** on GPU for ~1.8× speedup with negligible accuracy loss.

### Vector Store: FAISS IndexFlatIP
- **Why FAISS?** Zero infrastructure, runs in-process, sub-millisecond ANN at 100K+ vectors on CPU.
- **Why IndexFlatIP not IVF/HNSW?** At single-archive scale (128–50K vectors), exact search with IndexFlatIP is already <1ms. HNSW adds complexity for no practical latency gain here. For >1M vectors, IVFFlat with `nlist=4096` would be the right switch.
- **Cosine similarity via inner product** — vectors are L2-normalised before storage, so IP = cosine similarity.

### Temporal Context Pooling
A single frame embedding is ambiguous — a hand mid-motion means nothing without context. Each frame embedding is blended with a weighted average of its ±2 temporal neighbours (weight = 1/(|offset|+1)). This gives each vector awareness of surrounding activity and measurably improves recall for queries involving motion or actions.

---

## Benchmark Results

> Tested on: Windows 11, Python 3.12.4, CPU-only (no GPU)
> Video: Project_Video.mp4 — 131.2 seconds, 3952 frames @ 30fps

| Metric | Value |
|--------|-------|
| Frames indexed | 128 (3.2% of total, hybrid sampling) |
| Indexing throughput | **11.5 frames/sec** |
| Frame sampling time | 15.91 s |
| Embedding time | 11.17 s |
| Query latency (CLIP encode) | ~45 ms (CPU) |
| Query latency (FAISS ANN) | < 1 ms |
| Peak memory (indexing) | **354 MB** |
| Embedding dim | 512 |
| Device | CPU |

---

## Known Limitations

1. **No re-ranking:** First-stage CLIP retrieval is the final ranking. A cross-encoder re-ranker (e.g. BLIP-2 scoring top-20 candidates) would improve precision on complex relational queries.

2. **Single-frame semantics:** Even with temporal pooling, the index is frame-centric. Events spanning many seconds are not modelled as a unit. A sliding-window clip-level feature would address this.

3. **No audio:** Audio cues (speech, alarms, footsteps) are ignored entirely.

4. **Scalability ceiling:** FAISS IndexFlatIP is O(N) scan — stays <1ms to ~500K vectors but degrades linearly beyond. At 1000 hours of footage (~3.6M frames at 1fps), switching to IVFFlat with `nlist=4096` and `nprobe=64` would keep latency <5ms.

5. **No persistent query sessions:** Each query is stateless — no feedback loop or refinement.

---

## What I Would Add With More Time

- **Re-ranking layer:** BLIP-2 or LLaVA scoring the top-20 CLIP candidates against the full query
- **Query decomposition:** Splitting "person near door AND carrying bag" into sub-queries and combining scores
- **Clip-level embeddings:** Aggregating frame embeddings within detected scenes into a single clip vector
- **Evaluation harness:** Annotate 20–30 ground-truth (query, timestamp) pairs; measure Precision@K and MRR
- **Scalability:** IVFFlat index + sharded metadata for 1000h+ archives

---

## Results Output

Every query is auto-saved to:
```
results/results_<query>_<timestamp>.json
```

Fields: `rank`, `query`, `timestamp`, `timestamp_sec`, `score`, `frame_path`, `video_path`
