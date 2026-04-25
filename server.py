"""
FastAPI server: natural language query -> FAISS ANN -> ranked timestamped results
"""

import os
import re
import sys
import json
import time
import logging
import base64
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

import numpy as np
import faiss
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("server")

# ------------------------------------------------------------------------------
# Temporal filter parsing
# ------------------------------------------------------------------------------
_TIME_PATTERNS = [
    (
        r"between\s+(\d{1,2}):(\d{2})\s+and\s+(\d{1,2}):(\d{2})",
        lambda m: (int(m[0])*3600 + int(m[1])*60, int(m[2])*3600 + int(m[3])*60),
    ),
    (
        r"between\s+(\d+)\s*(?:min(?:utes?)?)?\s+and\s+(\d+)\s*(?:min(?:utes?)?)?",
        lambda m: (int(m[0])*60, int(m[1])*60),
    ),
    (
        r"from\s+(\d+)\s*(?:min(?:utes?)?)?\s+to\s+(\d+)\s*(?:min(?:utes?)?)?",
        lambda m: (int(m[0])*60, int(m[1])*60),
    ),
    (
        r"after\s+(\d{1,2}):(\d{2})",
        lambda m: (int(m[0])*3600 + int(m[1])*60, None),
    ),
    (
        r"after\s+(\d+)\s*(?:min(?:utes?)?)?",
        lambda m: (int(m[0])*60, None),
    ),
    (
        r"before\s+(\d{1,2}):(\d{2})",
        lambda m: (None, int(m[0])*3600 + int(m[1])*60),
    ),
    (
        r"before\s+(\d+)\s*(?:min(?:utes?)?)?",
        lambda m: (None, int(m[0])*60),
    ),
    (
        r"\bat\s+(\d{1,2}):(\d{2})",
        lambda m: (max(0, int(m[0])*3600 + int(m[1])*60 - 30),
                   int(m[0])*3600 + int(m[1])*60 + 30),
    ),
]


def parse_temporal_filter(query: str):
    q_lower = query.lower()
    for pattern, extractor in _TIME_PATTERNS:
        m = re.search(pattern, q_lower)
        if m:
            groups = m.groups()
            start, end = extractor(groups)
            cleaned = re.sub(pattern, "", q_lower, flags=re.IGNORECASE).strip(" ,.")
            return start, end, cleaned
    return None, None, query


# ------------------------------------------------------------------------------
# Index state
# ------------------------------------------------------------------------------
class SearchIndex:
    def __init__(self):
        self.index     = None
        self.metadata  = []
        self.embedder  = None
        self.index_dir = ""

    def load(self, index_dir: str):
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)

        from indexer import CLIPEmbedder, FAISS_INDEX_FILE, METADATA_FILE

        self.index_dir = index_dir
        faiss_path = os.path.join(index_dir, FAISS_INDEX_FILE)
        meta_path  = os.path.join(index_dir, METADATA_FILE)

        if not os.path.exists(faiss_path):
            raise FileNotFoundError(f"No FAISS index at {faiss_path} — run indexer.py first.")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"No metadata at {meta_path} — run indexer.py first.")

        log.info(f"Loading FAISS index from {faiss_path}")
        self.index = faiss.read_index(faiss_path)

        with open(meta_path, encoding="utf-8") as f:
            self.metadata = json.load(f)

        log.info(f"Loaded {self.index.ntotal} vectors | {len(self.metadata)} frames")
        log.info("Loading CLIP embedder...")
        self.embedder = CLIPEmbedder()
        log.info("Server ready.")

    def search(self, query: str, top_k: int = 10,
               start_sec: Optional[float] = None,
               end_sec:   Optional[float] = None):
        if self.index is None:
            raise RuntimeError("Index not loaded.")

        t0 = time.perf_counter()
        q_emb = self.embedder.embed_text(query).reshape(1, -1).astype(np.float32)
        embed_ms = (time.perf_counter() - t0) * 1000

        fetch_k = top_k * 20 if (start_sec is not None or end_sec is not None) else top_k * 3
        fetch_k = min(fetch_k, self.index.ntotal)

        t1 = time.perf_counter()
        scores, indices = self.index.search(q_emb, fetch_k)
        ann_ms = (time.perf_counter() - t1) * 1000

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            ts = meta.get("timestamp_sec", 0)
            if start_sec is not None and ts < start_sec:
                continue
            if end_sec is not None and ts > end_sec:
                continue
            results.append({
                **meta,
                "score":            float(score),
                "latency_embed_ms": round(embed_ms, 2),
                "latency_ann_ms":   round(ann_ms, 2),
            })
            if len(results) >= top_k:
                break

        log.info(f"Query='{query}' -> {len(results)} results | embed={embed_ms:.1f}ms ann={ann_ms:.2f}ms")
        return results


_idx = SearchIndex()


# ------------------------------------------------------------------------------
# Lifespan (modern replacement for deprecated @app.on_event)
# ------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    index_dir = os.environ.get("INDEX_DIR", "index")
    try:
        _idx.load(index_dir)
    except Exception as e:
        log.warning(f"Index not loaded at startup: {e}")
    yield


app = FastAPI(title="Video Search Engine", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------------------
# Request model
# ------------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query:      str
    top_k:      int           = 10
    start_time: Optional[str] = None
    end_time:   Optional[str] = None


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def _parse_time_arg(t: Optional[str]) -> Optional[float]:
    if not t:
        return None
    parts = t.strip().split(":")
    try:
        if len(parts) == 3:
            return int(parts[0])*3600 + int(parts[1])*60 + float(parts[2])
        elif len(parts) == 2:
            return int(parts[0])*60 + float(parts[1])
        return float(t)
    except ValueError:
        return None


def _frame_to_b64(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return None


def _save_results(results: list, query: str, out_dir: str = "results"):
    os.makedirs(out_dir, exist_ok=True)
    safe_q = re.sub(r"[^\w\s-]", "", query)[:40].strip().replace(" ", "_")
    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    path   = os.path.join(out_dir, f"results_{safe_q}_{ts_tag}.json")
    payload = {
        "query":     query,
        "timestamp": ts_tag,
        "results": [
            {
                "rank":          r["rank"],
                "query":         query,
                "timestamp":     r.get("timestamp_str", "00:00:00"),
                "timestamp_sec": r.get("timestamp_sec", 0),
                "score":         r["score"],
                "frame_path":    r.get("frame_path", ""),
                "video_path":    r.get("video_path", ""),
            }
            for r in results
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    log.info(f"Results saved -> {path}")


# ------------------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = Path(__file__).parent / "static" / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Video Search Engine</h1><p>static/index.html not found.</p>")


@app.get("/health")
async def health():
    return {
        "status":        "ok",
        "index_loaded":  _idx.index is not None,
        "total_vectors": int(_idx.index.ntotal) if _idx.index else 0,
        "total_frames":  len(_idx.metadata),
    }


@app.get("/benchmark")
async def benchmark():
    bench_path = os.path.join(_idx.index_dir, "benchmark.json")
    if not os.path.exists(bench_path):
        raise HTTPException(404, "benchmark.json not found")
    with open(bench_path, encoding="utf-8") as f:
        return json.load(f)


@app.post("/search")
async def search(req: QueryRequest):
    if _idx.index is None:
        raise HTTPException(503, "Index not loaded. Run indexer.py first, then restart server.")

    start_sec = _parse_time_arg(req.start_time)
    end_sec   = _parse_time_arg(req.end_time)

    if start_sec is None and end_sec is None:
        start_sec, end_sec, clean_query = parse_temporal_filter(req.query)
    else:
        _, _, clean_query = parse_temporal_filter(req.query)

    effective_query = clean_query.strip() or req.query

    try:
        raw = _idx.search(effective_query, top_k=req.top_k,
                          start_sec=start_sec, end_sec=end_sec)
    except Exception as e:
        log.exception("Search failed")
        raise HTTPException(500, f"Search error: {e}")

    results = []
    for i, r in enumerate(raw):
        results.append({
            "rank":             i + 1,
            "timestamp":        r.get("timestamp_str", "00:00:00"),
            "timestamp_sec":    r.get("timestamp_sec", 0),
            "score":            round(r["score"], 4),
            "frame_path":       r.get("frame_path", ""),
            "video_path":       r.get("video_path", ""),
            "is_scene_change":  r.get("is_scene_change", False),
            "thumbnail_b64":    _frame_to_b64(r.get("frame_path", "")),
            "query":            req.query,
            "latency_embed_ms": r.get("latency_embed_ms"),
            "latency_ann_ms":   r.get("latency_ann_ms"),
        })

    _save_results(results, req.query)

    return {
        "query":           req.query,
        "effective_query": effective_query,
        "temporal_filter": {"start_sec": start_sec, "end_sec": end_sec},
        "total_results":   len(results),
        "results":         results,
    }


@app.get("/thumbnail")
async def thumbnail(frame_path: str = Query(...)):
    if not os.path.exists(frame_path):
        raise HTTPException(404, "Frame not found")
    return FileResponse(frame_path, media_type="image/jpeg")


@app.get("/results/latest")
async def latest_results():
    results_dir = "results"
    if not os.path.exists(results_dir):
        return {"files": []}
    files = sorted(Path(results_dir).glob("*.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    return {"files": [str(f) for f in files[:10]]}


# ------------------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", default="index")
    parser.add_argument("--host",      default="0.0.0.0")
    parser.add_argument("--port",      type=int, default=8000)
    args = parser.parse_args()

    os.environ["INDEX_DIR"] = args.index_dir
    uvicorn.run("server:app", host=args.host, port=args.port, reload=False)
