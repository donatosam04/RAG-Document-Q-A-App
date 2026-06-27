"""
=============================================================
 Phase-1 Diagnostic Script — DO NOT SHIP TO PRODUCTION
 Run:  python debug_index.py <path_to_your_pdf>
=============================================================
This script replicates EXACTLY what build_index_from_pdf() does
inside app.py, but with:
  - psutil RSS / CPU probes before/after every major step
  - print() at every decision point
  - full traceback on every exception
  - a final DEBUG_REPORT.md written to the project root
=============================================================
"""

import gc
import os
import sys
import time
import traceback
import datetime

# ── psutil ──────────────────────────────────────────────────────────────────
try:
    import psutil
    PROC = psutil.Process(os.getpid())
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("[WARN] psutil not installed — memory figures will be unavailable.")
    print("       Install with:  pip install psutil")


# ── Helpers ──────────────────────────────────────────────────────────────────
def rss_mb() -> str:
    if not HAS_PSUTIL:
        return "N/A (psutil missing)"
    mem = PROC.memory_info().rss / 1024 / 1024
    return f"{mem:.1f} MB"


def cpu_pct() -> str:
    if not HAS_PSUTIL:
        return "N/A"
    # interval=None → non-blocking delta since last call
    return f"{PROC.cpu_percent(interval=None):.1f}%"


def section(title: str) -> None:
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  {title}")
    print(f"  RSS: {rss_mb()}   CPU: {cpu_pct()}   time: {datetime.datetime.now().isoformat()}")
    print(sep)


# ── Log accumulator (for the final report) ──────────────────────────────────
LOG: list[str] = []

def log(msg: str) -> None:
    """Print and also append to LOG for the report."""
    print(msg)
    LOG.append(msg)


# ════════════════════════════════════════════════════════════════════════════
#  Main diagnostic function
# ════════════════════════════════════════════════════════════════════════════
def run_diagnostics(pdf_path: str,
                    batch_size: int = 12,
                    chunk_size: int = 800,
                    chunk_overlap: int = 120) -> None:

    EMBED_MODEL = "all-MiniLM-L6-v2"
    report_lines: list[str] = []

    def rl(msg: str) -> None:
        """Append line to report."""
        report_lines.append(msg)

    # ── Baseline ────────────────────────────────────────────────────────────
    section("BASELINE (before any imports)")
    log(f"RSS baseline   : {rss_mb()}")
    log(f"CPU baseline   : {cpu_pct()}")
    log(f"PDF path       : {pdf_path}")
    log(f"PDF exists     : {os.path.exists(pdf_path)}")
    log(f"PDF size       : {os.path.getsize(pdf_path) / 1024:.1f} KB" if os.path.exists(pdf_path) else "PDF NOT FOUND")
    log(f"batch_size     : {batch_size}")
    log(f"chunk_size     : {chunk_size}")
    log(f"chunk_overlap  : {chunk_overlap}")

    rl(f"# DEBUG_REPORT.md")
    rl(f"Generated: {datetime.datetime.now().isoformat()}")
    rl(f"PDF: {pdf_path}")
    rl(f"")
    rl(f"## Baseline")
    rl(f"- RSS baseline: {rss_mb()}")
    rl(f"")

    # ── Step 1 — Import heavy libraries ─────────────────────────────────────
    section("STEP 1 — Importing langchain / FAISS / sentence-transformers")
    try:
        t0 = time.time()
        from langchain_community.document_loaders import PyPDFLoader
        from langchain_community.vectorstores import FAISS
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        dt = time.time() - t0
        log(f"[OK] Imports done in {dt:.2f}s — RSS: {rss_mb()}")
        rl(f"## Step 1 — Imports")
        rl(f"- OK in {dt:.2f}s, RSS: {rss_mb()}")
    except Exception:
        tb = traceback.format_exc()
        log(f"[CRASH] Import failed:\n{tb}")
        rl(f"## Step 1 — Imports")
        rl(f"- **CRASH during imports**")
        rl(f"```\n{tb}\n```")
        _write_report(report_lines)
        return

    # ── Step 2 — Load embedding model ───────────────────────────────────────
    section("STEP 2 — Loading embedding model")
    emb = None
    try:
        t0 = time.time()
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ModuleNotFoundError:
            from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings

        log(f"RSS before model load : {rss_mb()}")
        emb = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            encode_kwargs={"batch_size": 8, "normalize_embeddings": True},
        )
        dt = time.time() - t0
        log(f"[OK] Embedding model loaded in {dt:.2f}s — RSS: {rss_mb()}")
        rl(f"## Step 2 — Embedding model")
        rl(f"- OK in {dt:.2f}s, RSS: {rss_mb()}")
    except Exception:
        tb = traceback.format_exc()
        log(f"[CRASH] Embedding model failed:\n{tb}")
        rl(f"## Step 2 — Embedding model")
        rl(f"- **CRASH loading model**")
        rl(f"```\n{tb}\n```")
        _write_report(report_lines)
        return

    # ── Step 3 — PyPDFLoader ────────────────────────────────────────────────
    section("STEP 3 — Creating PyPDFLoader")
    try:
        loader = PyPDFLoader(pdf_path)
        log(f"[OK] PyPDFLoader created — RSS: {rss_mb()}")
        rl(f"## Step 3 — PyPDFLoader created")
        rl(f"- RSS: {rss_mb()}")
    except Exception:
        tb = traceback.format_exc()
        log(f"[CRASH] PyPDFLoader init failed:\n{tb}")
        rl(f"## Step 3 — PyPDFLoader")
        rl(f"- **CRASH**\n```\n{tb}\n```")
        _write_report(report_lines)
        return

    # ── Step 4 — Page loading (lazy_load vs load) ────────────────────────────
    section("STEP 4 — Loading PDF pages")
    pages = None
    page_list = []
    try:
        t0 = time.time()
        if hasattr(loader, "lazy_load"):
            log("Using lazy_load()...")
            pages = loader.lazy_load()
        else:
            log("lazy_load not available — using load()...")
            pages = loader.load()

        # Materialise into a list so we can count pages safely
        log(f"RSS before materialising pages: {rss_mb()}")
        page_list = list(pages)
        dt = time.time() - t0
        log(f"[OK] Pages materialised: {len(page_list)} pages in {dt:.2f}s — RSS: {rss_mb()}")
        rl(f"## Step 4 — PDF page loading")
        rl(f"- Pages: {len(page_list)}, time: {dt:.2f}s, RSS: {rss_mb()}")
    except Exception:
        tb = traceback.format_exc()
        log(f"[CRASH] Page loading failed:\n{tb}")
        rl(f"## Step 4 — PDF page loading")
        rl(f"- **CRASH**\n```\n{tb}\n```")
        _write_report(report_lines)
        return

    # ── Step 5 — Chunk creation ──────────────────────────────────────────────
    section("STEP 5 — Chunking pages")
    all_chunks = []
    try:
        t0 = time.time()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for i, page in enumerate(page_list):
            page_chunks = splitter.split_documents([page])
            all_chunks.extend(page_chunks)
            if i % 10 == 0:
                log(f"  Page {i+1}/{len(page_list)} → {len(page_chunks)} chunks, "
                    f"total so far: {len(all_chunks)}, RSS: {rss_mb()}")
        dt = time.time() - t0
        log(f"[OK] Total chunks: {len(all_chunks)} from {len(page_list)} pages in {dt:.2f}s — RSS: {rss_mb()}")
        rl(f"## Step 5 — Chunking")
        rl(f"- Pages: {len(page_list)}, chunks: {len(all_chunks)}, time: {dt:.2f}s, RSS: {rss_mb()}")
    except Exception:
        tb = traceback.format_exc()
        log(f"[CRASH] Chunking failed:\n{tb}")
        rl(f"## Step 5 — Chunking")
        rl(f"- **CRASH**\n```\n{tb}\n```")
        _write_report(report_lines)
        return

    # ── Step 6 — Batched FAISS indexing ─────────────────────────────────────
    section("STEP 6 — Batched FAISS indexing")
    vectorstore = None
    total_chunks = len(all_chunks)
    batches = [all_chunks[i:i + batch_size] for i in range(0, total_chunks, batch_size)]
    log(f"Total chunks: {total_chunks}, batch_size: {batch_size}, num_batches: {len(batches)}")
    rl(f"## Step 6 — FAISS indexing")
    rl(f"- Total chunks: {total_chunks}, batches: {len(batches)}")

    for batch_num, batch in enumerate(batches):
        log(f"\n  [Batch {batch_num+1}/{len(batches)}]  size={len(batch)}  RSS: {rss_mb()}")
        try:
            if vectorstore is None:
                log(f"    Calling FAISS.from_documents() ...")
                t0 = time.time()
                vectorstore = FAISS.from_documents(batch, emb)
                dt = time.time() - t0
                log(f"    [OK] FAISS.from_documents() done in {dt:.2f}s — RSS: {rss_mb()}")
                rl(f"- Batch {batch_num+1}: FAISS.from_documents() OK in {dt:.2f}s, RSS: {rss_mb()}")
            else:
                log(f"    Calling vectorstore.add_documents() ...")
                t0 = time.time()
                vectorstore.add_documents(batch)
                dt = time.time() - t0
                log(f"    [OK] add_documents() done in {dt:.2f}s — RSS: {rss_mb()}")
                rl(f"- Batch {batch_num+1}: add_documents() OK in {dt:.2f}s, RSS: {rss_mb()}")

            log(f"    Running gc.collect() ...")
            gc.collect()
            log(f"    After gc.collect(): RSS: {rss_mb()}")

        except Exception:
            tb = traceback.format_exc()
            log(f"    [CRASH] Batch {batch_num+1} failed:\n{tb}")
            rl(f"- **CRASH at batch {batch_num+1}**\n```\n{tb}\n```")
            _write_report(report_lines)
            return

    # ── Step 7 — save_index ──────────────────────────────────────────────────
    section("STEP 7 — save_index (FAISS.save_local)")
    save_path = "faiss_index_debug"
    try:
        log(f"RSS before save: {rss_mb()}")
        t0 = time.time()
        vectorstore.save_local(save_path)
        dt = time.time() - t0
        log(f"[OK] Index saved to '{save_path}' in {dt:.2f}s — RSS: {rss_mb()}")
        rl(f"## Step 7 — save_index")
        rl(f"- OK in {dt:.2f}s, RSS: {rss_mb()}")
    except Exception:
        tb = traceback.format_exc()
        log(f"[CRASH] save_local() failed:\n{tb}")
        rl(f"## Step 7 — save_index")
        rl(f"- **CRASH**\n```\n{tb}\n```")
        _write_report(report_lines)
        return

    # ── Step 8 — Memory object sizes ─────────────────────────────────────────
    section("STEP 8 — Object size estimates")
    import sys as _sys
    objects = {
        "page_list":    page_list,
        "all_chunks":   all_chunks,
        "vectorstore":  vectorstore,
        "emb":          emb,
    }
    for name, obj in objects.items():
        size_kb = _sys.getsizeof(obj) / 1024
        log(f"  sys.getsizeof({name}): {size_kb:.1f} KB")
        rl(f"- sys.getsizeof({name}): {size_kb:.1f} KB")

    # ── Final cleanup ────────────────────────────────────────────────────────
    section("STEP 9 — Cleanup")
    del vectorstore
    del all_chunks
    del page_list
    gc.collect()
    log(f"[OK] Cleanup done — RSS: {rss_mb()}")
    rl(f"## Step 9 — After cleanup")
    rl(f"- RSS: {rss_mb()}")

    # ── Summary ─────────────────────────────────────────────────────────────
    rl(f"")
    rl(f"## Summary")
    rl(f"- **No crash detected** — all steps completed successfully.")
    rl(f"- If Streamlit crashes but this script does NOT crash, the root cause")
    rl(f"  is likely the **Streamlit session/progress-bar rerun loop** or the")
    rl(f"  **`@st.cache_resource` embeddings held in two scopes simultaneously**.")
    rl(f"")
    rl(f"## Recommended next step")
    rl(f"- Compare RSS peak in this script vs. the Render 512 MB limit.")
    rl(f"- If peak > 256 MB, the fix is to reduce batch_size or chunk_size.")

    _write_report(report_lines)
    print("\n✅  Diagnostics complete — see DEBUG_REPORT.md")


def _write_report(lines: list[str]) -> None:
    report_path = os.path.join(os.path.dirname(__file__), "DEBUG_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n📄  Report written → {report_path}")


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:  python debug_index.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    if not os.path.exists(pdf_path):
        print(f"[ERROR] File not found: {pdf_path}")
        sys.exit(1)

    # First ensure psutil is available
    if not HAS_PSUTIL:
        print("\n[ACTION REQUIRED] psutil is not installed.")
        print("Run:  pip install psutil")
        print("Then re-run this script.\n")
        # Continue anyway — script still works, just without memory figures

    run_diagnostics(pdf_path)
