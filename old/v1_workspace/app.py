
# ===========================
# app.py (Part 1/3)
# Core imports, constants, utilities, parsers, repo/taxonomy persistence,
# and UPDATED workspace persistence with multi-pool support.
# ===========================

import io
import os
import re
import html
import time
import json
import shutil
import hashlib
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Iterable, Any

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

# Optional cross-encoder re-ranker
try:
    from sentence_transformers import CrossEncoder
    HAVE_CROSS = True
except Exception:
    HAVE_CROSS = False

# Optional token chunking
try:
    import tiktoken  # type: ignore
    HAVE_TIKTOKEN = True
except Exception:
    HAVE_TIKTOKEN = False

# Optional PDF and Word support
try:
    from pypdf import PdfReader
    HAVE_PYPDF = True
except Exception:
    HAVE_PYPDF = False

try:
    import docx  # python-docx
    HAVE_PYTHON_DOCX = True
except Exception:
    HAVE_PYTHON_DOCX = False

# Optional legacy .doc via textract
try:
    import textract
    HAVE_TEXTRACT = True
except Exception:
    HAVE_TEXTRACT = False

# Optional FAISS ANN
try:
    import faiss
    HAVE_FAISS = True
except Exception:
    HAVE_FAISS = False

APP_TITLE = "SemanticPGround — Repo, Matching, Search & Workspace Studio"
REPOS_DIR = Path("semanticpg_repos")
REPOS_DIR.mkdir(exist_ok=True)

# Taxonomy storage
TAXO_DIR = Path("semanticpg_taxonomies")
TAXO_DIR.mkdir(exist_ok=True)

# Workspaces storage
WORKSPACES_DIR = Path("semanticpg_workspaces")
WORKSPACES_DIR.mkdir(exist_ok=True)

MAX_PREVIEW_COLS = 6
PAGE_SIZE_DEFAULT = 25

# ------------------------------
# Utilities
# ------------------------------

def clean_text(x) -> str:
    if pd.isna(x):
        return ""
    x = str(x)
    return " ".join(x.split())

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def sha256_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()

def embed_texts(texts: List[str], model: SentenceTransformer, batch_size: int = 256) -> np.ndarray:
    embs = model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    return np.array(embs, dtype=np.float32)

def nearest_neighbors(query: np.ndarray, corpus: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    nn = NearestNeighbors(n_neighbors=min(k, len(corpus)), metric="cosine")
    nn.fit(corpus)
    distances, indices = nn.kneighbors(query, return_distance=True)
    sims = 1 - distances
    return indices, sims

# ------------------------------
# Excel-safe sanitization helpers
# ------------------------------
_ILLEGAL_CTRL_RANGES = list(range(0x00, 0x09)) + [0x0B, 0x0C] + list(range(0x0E, 0x20))
_ILLEGAL_CTRL = ''.join(map(chr, _ILLEGAL_CTRL_RANGES))
_ILLEGAL_RE = re.compile('[%s]' % re.escape(_ILLEGAL_CTRL))

def sanitize_excel_text(val, limit=32767):
    if val is None:
        return None
    if isinstance(val, (int, float, bool, np.number)):
        return val
    s = str(val)
    if '\x00' in s:
        s = s.replace('\x00', '')
    s = _ILLEGAL_RE.sub('', s)
    s = s.replace('\r', '\n')
    if len(s) > limit:
        s = s[:limit]
    return s

def sanitize_df_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    safe = df.copy()
    for col in safe.columns:
        if safe[col].dtype == object:
            safe[col] = safe[col].map(sanitize_excel_text)
    return safe

# ------------------------------
# Chunking & query helpers
# ------------------------------

def chunk_by_tokens_stream(text: str, chunk_size: int = 400, overlap: int = 80, encoding_name: str = "cl100k_base") -> Iterable[str]:
    text = (text or "").strip()
    if not text:
        return
    if HAVE_TIKTOKEN:
        enc = tiktoken.get_encoding(encoding_name)
        toks = enc.encode(text)
        start = 0
        step = max(1, chunk_size - overlap)
        while start < len(toks):
            end = min(start + chunk_size, len(toks))
            yield enc.decode(toks[start:end])
            start += step
    else:
        approx_ratio = 4
        chars_per_chunk = chunk_size * approx_ratio
        chars_step = max(1, chars_per_chunk - overlap * approx_ratio)
        start = 0
        while start < len(text):
            end = min(start + chars_per_chunk, len(text))
            yield text[start:end]
            start += chars_step

def split_query_terms(q: str) -> List[str]:
    phrases = re.findall(r'"([^"]+)"', q)
    q_wo = re.sub(r'"[^"]+"', ' ', q)
    terms = [t.strip() for t in q_wo.split() if t.strip()]
    all_terms = phrases + terms
    seen = set()
    ordered = []
    for t in sorted(all_terms, key=len, reverse=True):
        low = t.lower()
        if low not in seen:
            seen.add(low)
            ordered.append(t)
    return ordered

def make_snippet(text: str, terms: List[str], window: int = 180) -> str:
    if not text:
        return ""
    low = text.lower()
    pos = -1
    for t in terms:
        if not t: continue
        pp = low.find(t.lower())
        if pp != -1:
            pos = pp
            break
    if pos == -1:
        snippet = text[:window]
        if len(text) > window: snippet += "…"
        return snippet
    half = window // 2
    s = max(0, pos - half)
    e = min(len(text), pos + half)
    prefix = "…" if s > 0 else ""
    suffix = "…" if e < len(text) else ""
    return prefix + text[s:e] + suffix

# ------------------------------
# Parsers (PDF / DOCX / DOC / TXT/MD / XLSX/XLS/CSV)
# ------------------------------

def pdf_pages(file_like) -> List[str]:
    if not HAVE_PYPDF:
        raise RuntimeError("PyPDF not installed. Add 'pypdf' to requirements.")
    reader = PdfReader(file_like)
    out = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        txt = "\n".join(line.strip() for line in txt.splitlines())
        out.append(sanitize_excel_text(txt))
    return out

def docx_blocks(file_like) -> List[str]:
    if not HAVE_PYTHON_DOCX:
        raise RuntimeError("python-docx not installed. Add 'python-docx'.")
    document = docx.Document(file_like)
    blocks, buf = [], []
    for para in document.paragraphs:
        t = sanitize_excel_text(para.text.strip())
        if t:
            buf.append(t)
        elif buf:
            blocks.append("\n".join(buf)); buf = []
    if buf: blocks.append("\n".join(buf))
    return blocks

def doc_blocks_from_bytes(file_bytes: bytes) -> List[str]:
    if not HAVE_TEXTRACT:
        raise RuntimeError("Legacy .doc requires 'textract'.")
    import tempfile
    with tempfile.NamedTemporaryFile(delete=True, suffix=".doc") as tmp:
        tmp.write(file_bytes); tmp.flush()
        try:
            raw = textract.process(tmp.name).decode("utf-8", errors="ignore")
        except Exception:
            raw = ""
    blocks = [sanitize_excel_text(b.strip()) for b in re.split(r"\n\s*\n", raw) if b.strip()]
    return blocks

def txt_blocks(file_like) -> List[str]:
    raw = file_like.read().decode("utf-8", errors="ignore")
    return [sanitize_excel_text(b.strip()) for b in re.split(r"\n\s*\n", raw) if b.strip()]

def read_tabular(file_bytes: bytes, name: str) -> pd.DataFrame:
    """Read CSV / Excel into a DataFrame."""
    lname = name.lower()
    bio = io.BytesIO(file_bytes)
    if lname.endswith(".csv"):
        try:
            df = pd.read_csv(bio)
        except Exception:
            bio.seek(0)
            df = pd.read_csv(bio, encoding="utf-8", engine="python")
        return df
    elif lname.endswith(".xlsx") or lname.endswith(".xls"):
        return pd.read_excel(bio)
    else:
        raise ValueError("Unsupported tabular format")

# ------------------------------
# Cleaning rules & presets
# ------------------------------

DEFAULT_RULES = {
    "page_start": 1,
    "page_end": None,
    "trim_first_pages": 0,
    "trim_last_pages": 0,
    "min_line_len": 2,
    "strip_page_numbers": True,
    "regex_ignores": [
        r"Authorized licensed use limited to:",
        r"Copyright © \d{4} .*",
        r"All rights reserved\.",
        r"Restrictions apply\.",
        r"^\s*Figure\s+\d+[-–]?\d*",
        r"^\s*Table\s+\d+[-–]?\d*",
        r"^IEEE Std",
    ],
    "auto_footer_header": True,
    "auto_repeat_threshold": 0.6,
}

PRESETS = {
    "Generic": DEFAULT_RULES,
    "IEEE": {
        **DEFAULT_RULES,
        "regex_ignores": [
            r"Authorized licensed use limited to:",
            r"Copyright © \d{4} IEEE\. All rights reserved\.",
            r"All rights reserved\.",
            r"Restrictions apply\.",
            r"^IEEE Std.*",
            r"^\s*Figure\s+\d+[-–]?\d*",
            r"^\s*Table\s+\d+[-–]?\d*",
        ],
        "auto_repeat_threshold": 0.5,
    },
    "WIPO": {
        **DEFAULT_RULES,
        "regex_ignores": [
            r"World Intellectual Property Organization",
            r"WIPO.*Publication",
            r"International Bureau",
            r"^\s*Figure\s+\d+[-–]?\d*",
            r"^\s*Table\s+\d+[-–]?\d*",
        ],
    },
    "USPTO": {
        **DEFAULT_RULES,
        "regex_ignores": [
            r"United States Patent.*",
            r"U\.S\. Patent Application Publication",
            r"Applicant:.*",
            r"Assignee:.*",
            r"Attorney Docket.*",
            r"^\s*FIG\.\s*\d+",
        ],
    },
}

PAGE_NUM_PATTERNS = [
    r"^\s*\d+\s*$",
    r"^\s*\d+\s*/\s*\d+\s*$",
    r"^\s*Page\s*\d+(\s*/\s*\d+)?\s*$",
    r"^\s*\d+\s+of\s+\d+\s*$",
]

def compile_regexes(patterns: List[str]) -> List[re.Pattern]:
    out = []
    for p in patterns:
        try:
            out.append(re.compile(p, re.IGNORECASE))
        except Exception:
            pass
    return out

def is_page_number(line: str, compiled_page_re: List[re.Pattern]) -> bool:
    for r in compiled_page_re:
        if r.search(line):
            return True
    return False

def detect_repeated_lines(pages: List[str], min_frac: float) -> set:
    if not pages: return set()
    counts: Dict[str, int] = {}
    total = 0
    for pg in pages:
        lines = [ln.strip() for ln in (pg or "").splitlines() if ln.strip()]
        head = lines[:5]
        tail = lines[-5:]
        seen = set(head + tail)
        for ln in seen:
            counts[ln] = counts.get(ln, 0) + 1
        total += 1
    if total == 0: return set()
    thresh = max(2, int(np.ceil(min_frac * total)))
    return {ln for ln, c in counts.items() if c >= thresh}

def clean_pages_or_blocks(raw_pages: List[str], rules: Dict) -> List[str]:
    rs = DEFAULT_RULES.copy()
    rs.update({k:v for k,v in rules.items() if v is not None})

    N = len(raw_pages)
    start = max(1, int(rs["page_start"])) if rs["page_start"] else 1
    end = int(rs["page_end"]) if rs["page_end"] else N
    start = max(1, min(start, N))
    end = max(start, min(end, N))
    pages = raw_pages[start-1:end]

    if rs["trim_first_pages"] > 0:
        pages = pages[rs["trim_first_pages"]:]
    if rs["trim_last_pages"] > 0 and len(pages) > rs["trim_last_pages"]:
        pages = pages[:len(pages)-rs["trim_last_pages"]]

    compiled_ignores = compile_regexes(rs["regex_ignores"])
    compiled_page_re = compile_regexes(PAGE_NUM_PATTERNS)

    repeated = set()
    if rs["auto_footer_header"] and pages:
        repeated = detect_repeated_lines(pages, float(rs["auto_repeat_threshold"]))

    cleaned_pages: List[str] = []
    for pg in pages:
        lines = []
        for line in (pg or "").splitlines():
            t = line.strip()
            if not t:
                continue
            if len(t) < int(rs["min_line_len"]):
                continue
            if rs["strip_page_numbers"] and is_page_number(t, compiled_page_re):
                continue
            skip = False
            if repeated and t in repeated:
                skip = True
            if not skip:
                for r in compiled_ignores:
                    if r.search(t):
                        skip = True; break
            if not skip:
                lines.append(t)
        cleaned_pages.append("\n".join(lines))
    return cleaned_pages

# ------------------------------
# Repository persistence (Windows-safe atomic writes)
# ------------------------------

def repo_path(name: str) -> Path:
    return REPOS_DIR / name

def list_repos() -> List[str]:
    return sorted([p.name for p in REPOS_DIR.iterdir() if p.is_dir()])

def repo_cfg_path(name: str) -> Path:
    return repo_path(name) / "config.json"

def repo_index_path(name: str) -> Path:
    return repo_path(name) / "faiss.index"

def init_repo(name: str):
    p = repo_path(name)
    p.mkdir(parents=True, exist_ok=True)
    meta_csv = p / "metadata.csv"
    if not meta_csv.exists():
        pd.DataFrame(columns=[
            "id","file_hash","source","doc_name","kind","loc_label","chunk_no","text","text_hash","extra_json"
        ]).to_csv(meta_csv, index=False)
    emb_path = p / "embeddings.npy"
    if not emb_path.exists():
        with open(emb_path, "wb") as f:
            np.save(f, np.zeros((0,0), dtype=np.float32))
    cfg = {
        "embedding_model": None,
        "created_at": time.time(),
        "file_hashes": {},           # {file_hash: [rules_hash, ...]}
        "default_rules": DEFAULT_RULES,
    }
    if not repo_cfg_path(name).exists():
        repo_cfg_path(name).write_text(json.dumps(cfg, indent=2))

def load_repo(name: str) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    p = repo_path(name)
    meta_csv = p / "metadata.csv"
    meta = pd.read_csv(meta_csv) if meta_csv.exists() else pd.DataFrame(columns=[
        "id","file_hash","source","doc_name","kind","loc_label","chunk_no","text","text_hash","extra_json"
    ])
    emb_path = p / "embeddings.npy"
    if emb_path.exists():
        emb = np.load(emb_path, allow_pickle=False)
    else:
        emb = np.zeros((0,0), dtype=np.float32)
    if emb.size and emb.dtype != np.float32:
        emb = emb.astype(np.float32, copy=False)
    cfgp = repo_cfg_path(name)
    cfg = json.loads(cfgp.read_text()) if cfgp.exists() else {
        "embedding_model": None, "created_at": time.time(), "file_hashes": {}, "default_rules": DEFAULT_RULES
    }
    if isinstance(cfg.get("file_hashes"), dict):
        for k,v in list(cfg["file_hashes"].items()):
            if isinstance(v, str):
                cfg["file_hashes"][k] = [v]
            elif isinstance(v, list):
                continue
            else:
                cfg["file_hashes"][k] = []
    else:
        cfg["file_hashes"] = {}
    return meta, emb, cfg

def save_repo(name: str, meta: pd.DataFrame, emb: np.ndarray, cfg: Dict[str,Any]):
    p = repo_path(name)
    p.mkdir(parents=True, exist_ok=True)

    meta_path = p / "metadata.csv"
    emb_path = p / "embeddings.npy"
    cfg_path = repo_cfg_path(name)

    tmp_meta = p / "metadata.csv.tmp"
    tmp_emb  = p / "embeddings.npy.tmp"

    meta.to_csv(tmp_meta, index=False)
    with open(tmp_emb, "wb") as f:
        np.save(f, emb)

    os.replace(tmp_meta, meta_path)
    os.replace(tmp_emb, emb_path)

    cfg_path.write_text(json.dumps(cfg, indent=2))

def add_vectors_to_faiss(repo_name: str, new_emb: np.ndarray):
    if not HAVE_FAISS: return False
    ipath = repo_index_path(repo_name)
    if ipath.exists():
        index = faiss.read_index(str(ipath))
        if index.d != new_emb.shape[1]:
            index = faiss.IndexFlatIP(new_emb.shape[1])
            meta, emb, _ = load_repo(repo_name)
            if emb.size: index.add(emb)
    else:
        index = faiss.IndexFlatIP(new_emb.shape[1])
        meta, emb, _ = load_repo(repo_name)
        if emb.size: index.add(emb)
    if new_emb.size: index.add(new_emb)
    faiss.write_index(index, str(ipath))
    return True

def rebuild_faiss(repo_name: str) -> bool:
    if not HAVE_FAISS: return False
    ipath = repo_index_path(repo_name)
    meta, emb, _ = load_repo(repo_name)
    if not emb.size:
        if ipath.exists(): ipath.unlink(missing_ok=True)
        return True
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(ipath))
    return True

# ------------------------------
# Self-healing ANN search
# ------------------------------

def ann_search(repo_name: str, q_emb: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    meta, emb, _ = load_repo(repo_name)
    n = emb.shape[0]
    if n == 0:
        return np.zeros((q_emb.shape[0], 0), dtype=int), np.zeros((q_emb.shape[0], 0), dtype=np.float32)

    use_faiss = HAVE_FAISS and repo_index_path(repo_name).exists()
    if use_faiss:
        try:
            index = faiss.read_index(str(repo_index_path(repo_name)))
            if getattr(index, "ntotal", None) != n or index.d != emb.shape[1]:
                index = faiss.IndexFlatIP(emb.shape[1])
                index.add(emb.astype(np.float32))
                faiss.write_index(index, str(repo_index_path(repo_name)))
        except Exception:
            index = faiss.IndexFlatIP(emb.shape[1])
            index.add(emb.astype(np.float32))
            try:
                faiss.write_index(index, str(repo_index_path(repo_name)))
            except Exception:
                pass
        D, I = index.search(q_emb.astype(np.float32), min(k, n))
        return I, D
    else:
        return nearest_neighbors(q_emb, emb, k=min(k, n))

# ------------------------------
# Taxonomy persistence
# ------------------------------

def taxo_path(name: str) -> Path:
    return TAXO_DIR / name

def list_taxonomies() -> List[str]:
    return sorted([p.name for p in TAXO_DIR.iterdir() if p.is_dir()])

def taxo_cfg_path(name: str) -> Path:
    return taxo_path(name) / "config.json"

def taxo_df_path(name: str) -> Path:
    return taxo_path(name) / "taxonomy.csv"

def taxo_emb_path(name: str) -> Path:
    return taxo_path(name) / "embeddings.npy"

def init_taxonomy(name: str):
    p = taxo_path(name)
    p.mkdir(parents=True, exist_ok=True)
    cfg = {
        "embedding_model": None,
        "created_at": time.time(),
        "columns": [],
        "desc_col": None,
    }
    if not taxo_cfg_path(name).exists():
        taxo_cfg_path(name).write_text(json.dumps(cfg, indent=2))

def load_taxonomy(name: str) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    p = taxo_path(name)
    dfp = taxo_df_path(name)
    if dfp.exists():
        df = pd.read_csv(dfp)
    else:
        df = pd.DataFrame(columns=["node_path","node_text"])
    embp = taxo_emb_path(name)
    if embp.exists():
        emb = np.load(embp, allow_pickle=False)
    else:
        emb = np.zeros((0,0), dtype=np.float32)
    cfgp = taxo_cfg_path(name)
    cfg = json.loads(cfgp.read_text()) if cfgp.exists() else {"embedding_model": None, "columns": [], "desc_col": None}
    if emb.size and emb.dtype != np.float32:
        emb = emb.astype(np.float32, copy=False)
    return df, emb, cfg

def save_taxonomy(name: str, df: pd.DataFrame, emb: np.ndarray, cfg: Dict[str, Any]):
    p = taxo_path(name)
    p.mkdir(parents=True, exist_ok=True)
    tmp_df = p / "taxonomy.csv.tmp"
    df.to_csv(tmp_df, index=False)
    os.replace(tmp_df, taxo_df_path(name))
    with open(taxo_emb_path(name), "wb") as f:
        np.save(f, emb)
    taxo_cfg_path(name).write_text(json.dumps(cfg, indent=2))

# ------------------------------
# Workspace persistence (UPDATED for multi-pool)
# ------------------------------

def ws_path(name: str) -> Path:
    return WORKSPACES_DIR / name

def list_workspaces() -> List[str]:
    return sorted([p.name for p in WORKSPACES_DIR.iterdir() if p.is_dir()])

def init_workspace(name: str):
    p = ws_path(name)
    p.mkdir(parents=True, exist_ok=True)
    (p / "runs").mkdir(exist_ok=True)
    cfg = {
        "created_at": time.time(),
        "dataset_file": None,     # points to dataset.csv in this folder
        "id_col": None,
        # ORIGINAL (kept for backward-compat; if set, will scaffold a default pool)
        "text_cols": [],
        "embedding_model": None,
        "notes": "",
        # NEW: multiple text pools
        # Example: [{"name":"Pool-A","cols":["title","abstract"],"enabled":True}, ...]
        "text_pools": [],
        # NEW: Template fields
        "is_template": False,
        "template_name": "",
        "default_repos": [],
        "default_taxonomy": "(none)",
        "default_threshold": 0.6,
        "default_top_k": 20,
    }
    cfgp = p / "config.json"
    if not cfgp.exists():
        cfgp.write_text(json.dumps(cfg, indent=2))

def load_workspace(name: str) -> Dict[str, Any]:
    p = ws_path(name)
    cfgp = p / "config.json"
    cfg = json.loads(cfgp.read_text()) if cfgp.exists() else {}
    # Backfill for older configs
    cfg.setdefault("text_pools", [])
    cfg.setdefault("notes", "")
    cfg.setdefault("text_cols", [])
    cfg.setdefault("is_template", False)
    cfg.setdefault("template_name", "")
    cfg.setdefault("default_repos", [])
    cfg.setdefault("default_taxonomy", "(none)")
    cfg.setdefault("default_threshold", 0.6)
    cfg.setdefault("default_top_k", 20)
    return cfg

def save_workspace(name: str, cfg: Dict[str, Any]):
    p = ws_path(name)
    p.mkdir(parents=True, exist_ok=True)
    (p / "runs").mkdir(exist_ok=True)
    (p / "config.json").write_text(json.dumps(cfg, indent=2))

def ws_dataset_path(name: str) -> Path:
    return ws_path(name) / "dataset.csv"

def _safe_pool_tag(pool_name: str) -> str:
    """Make a short, filesystem-safe tag from a pool name."""
    base = (pool_name or "pool").strip()
    h = hashlib.sha1(base.encode()).hexdigest()[:6]
    # retain some readable part + short hash
    slug = re.sub(r"[^a-zA-Z0-9\-]+", "_", base)[:16]
    return f"{slug}_{h}"

def ws_embed_cache_path(name: str, fhash: str, model_name: str, pool_tag: str) -> Path:
    tag = _safe_pool_tag(pool_tag)
    model_tag = hashlib.sha1(model_name.encode()).hexdigest()[:8]
    return ws_path(name) / f"emb_{fhash}_{model_tag}_{tag}.npy"

def ws_runs_dir(name: str) -> Path:
    return ws_path(name) / "runs"

def list_workspace_runs(name: str) -> List[str]:
    rdir = ws_runs_dir(name)
    if not rdir.exists():
        return []
    return sorted([p.stem for p in rdir.glob("*.json")])

def save_workspace_run(name: str, run_id: str, payload: Dict[str, Any]):
    rdir = ws_runs_dir(name)
    rdir.mkdir(exist_ok=True)
    (rdir / f"{run_id}.json").write_text(json.dumps(payload, indent=2))

def load_workspace_run(name: str, run_id: str) -> Dict[str, Any]:
    p = ws_runs_dir(name) / f"{run_id}.json"
    return json.loads(p.read_text()) if p.exists() else {}

# ------------------------------
# Embedding caches for pools (NEW)
# ------------------------------

@st.cache_resource(show_spinner=False)
def get_model(name: str):
    return SentenceTransformer(name)

@st.cache_resource(show_spinner=False)
def get_cross_encoder(name: str):
    if HAVE_CROSS:
        try: return CrossEncoder(name)
        except Exception: return None
    return None

def _signature_for_rows(df: pd.DataFrame, id_col: str, text_cols: List[str]) -> str:
    if not text_cols:
        return ""
    sig = "||COLS=" + "##".join(text_cols) + "||DATA=" + "|||".join(
        (df[id_col].astype(str) + "||" + df[text_cols].astype(str).apply(lambda r: " | ".join(r.values.tolist()), axis=1)).tolist()
    )
    return sha256_text(sig)

def embed_ws_pool_cached(
    ws_name: str,
    df: pd.DataFrame,
    id_col: str,
    text_cols: List[str],
    model_name: str,
    pool_name: str,
    batch_size: int = 64
) -> Tuple[np.ndarray, List[str], str, Path]:
    """
    Returns (embeddings, texts, signature_hash, cache_path) for a given pool.
    Creates/uses on-disk cache keyed by (data signature + model + pool_name).
    """
    if not text_cols:
        raise ValueError("Select at least one text column for the pool.")
    model = get_model(model_name)
    texts = df[text_cols].astype(str).apply(
        lambda r: " | ".join([clean_text(v) for v in r.values.tolist() if clean_text(v)]),
        axis=1
    ).tolist()
    sig_hash = _signature_for_rows(df, id_col, text_cols)
    cache_path = ws_embed_cache_path(ws_name, sig_hash, model_name, pool_name)
    if cache_path.exists():
        emb = np.load(cache_path, allow_pickle=False)
    else:
        emb = embed_texts(texts, model, batch_size=max(16, batch_size))
        with open(cache_path, "wb") as f:
            np.save(f, emb)
    return emb, texts, sig_hash, cache_path

# ------------------------------
# Analysis Logic (Refactored)
# ------------------------------

def run_workspace_analysis(
    ws_name: str,
    df: pd.DataFrame,
    id_col: str,
    pools: List[Dict[str, Any]],
    repos: List[str],
    taxo: str,
    model_name: str,
    threshold: float,
    top_k: int,
    batch_size: int,
    filters: Dict[str, Any] = None
) -> Tuple[str, pd.DataFrame, Dict[str, List[Dict[str, Any]]]]:
    """
    Executes the semantic matching logic for a workspace run.
    Returns (run_id, combined_df, rows_by_pool).
    """
    # 1. Apply filters
    if filters:
        for c, val in filters.items():
            if isinstance(val, tuple) and len(val) == 2:
                lo, hi = val
                with np.errstate(all='ignore'):
                    df = df[(pd.to_numeric(df[c], errors="coerce") >= lo) & (pd.to_numeric(df[c], errors="coerce") <= hi)]
            elif isinstance(val, set):
                df = df[df[c].astype(str).isin(val)]
    
    if df.empty:
        raise ValueError("Filtered dataset is empty.")

    # 2. Load Taxonomy (if any)
    taxo_pack = None
    if taxo and taxo != "(none)":
        t_df, t_emb, t_cfg = load_taxonomy(taxo)
        if t_emb.size == 0 or t_df.empty:
            raise ValueError(f"Taxonomy '{taxo}' is empty.")
        # We allow model mismatch warnings but proceed if possible, or fail? 
        # For now, we assume the caller handled model checks or we just run with what we have.
        # Ideally, we should check:
        if t_cfg.get("embedding_model") and t_cfg["embedding_model"] != model_name:
             raise ValueError(f"Taxonomy model mismatch: {t_cfg['embedding_model']} vs {model_name}")
        taxo_pack = (t_df, t_emb, t_cfg)

    # 3. Load Repos
    repo_cache: Dict[str, Dict[str, Any]] = {}
    for r in repos:
        meta_r, emb_r, cfg_r = load_repo(r)
        repo_cache[r] = {"meta": meta_r, "emb": emb_r, "cfg": cfg_r}

    # 4. Run Analysis
    run_id = time.strftime("%Y%m%d_%H%M%S")
    rows_by_pool: Dict[str, List[Dict[str, Any]]] = {}
    expand_k = max(int(top_k)*3, 50)

    for pool in pools:
        p_name = pool["name"]
        p_cols = pool["cols"]
        
        # Embed pool text
        pat_emb, pat_texts, sig_hash, cache_path = embed_ws_pool_cached(
            ws_name=ws_name,
            df=df,
            id_col=id_col,
            text_cols=p_cols,
            model_name=model_name,
            pool_name=p_name,
            batch_size=int(batch_size),
        )

        out_rows: List[Dict[str, Any]] = []
        
        # Taxonomy matching
        if taxo_pack:
            t_df, t_emb, _ = taxo_pack
            taxo_scores_all = np.matmul(pat_emb.astype(np.float32), t_emb.astype(np.float32).T)
            taxo_node_paths = t_df["node_path"].astype(str).tolist()
            taxo_node_texts = t_df["node_text"].astype(str).tolist()
        else:
            taxo_scores_all = None

        # Repo matching
        terms_cache = [split_query_terms(t) for t in pat_texts]
        
        for i in range(len(df)):
            pid = clean_text(df.iloc[i][id_col])
            row_snapshot = {col: df.iloc[i][col] for col in df.columns[:MAX_PREVIEW_COLS]}

            best_across = {"score": -1.0, "repo": None, "chunk_meta": None, "text": None, "snippet": None}
            
            for r in repos:
                emb_r = repo_cache[r]["emb"]
                if emb_r.size == 0: continue
                
                I, S = ann_search(r, pat_emb[i:i+1], k=min(expand_k, emb_r.shape[0]))
                indices = I[0] if I.ndim > 1 else I
                scores = S[0] if S.ndim > 1 else S
                texts = repo_cache[r]["meta"]["text"].astype(str).tolist()
                mcols = repo_cache[r]["meta"][["id","source","doc_name","kind","loc_label","chunk_no"]].to_dict("records")
                
                for j_pos, j in enumerate(indices):
                    jj = int(j)
                    if jj < 0 or jj >= len(mcols): continue
                    score = float(scores[j_pos])
                    if score < float(threshold): continue
                    
                    if score > best_across["score"]:
                        text = texts[jj]
                        metaB = mcols[jj]
                        snip = make_snippet(text, terms_cache[i], window=200)
                        best_across = {"score": score, "repo": r, "chunk_meta": metaB, "text": text, "snippet": snip}

            taxo_assignment = None
            if taxo_scores_all is not None:
                sims = taxo_scores_all[i]
                j = int(np.argmax(sims))
                sim = float(sims[j])
                taxo_assignment = {
                    "taxonomy": taxo,
                    "node_path": taxo_node_paths[j] if 0 <= j < len(taxo_node_paths) else None,
                    "node_text": taxo_node_texts[j] if 0 <= j < len(taxo_node_texts) else None,
                    "similarity": sim,
                }

            row = {
                "Pool": p_name,
                "PatentID": pid,
                "BestRepo": best_across["repo"],
                "BestScore": round(float(best_across["score"]) if best_across["score"] >= 0 else 0.0, 6),
                "BestSource": best_across["chunk_meta"].get("source") if best_across["chunk_meta"] else None,
                "BestDoc": best_across["chunk_meta"].get("doc_name") if best_across["chunk_meta"] else None,
                "BestLoc": best_across["chunk_meta"].get("loc_label") if best_across["chunk_meta"] else None,
                "BestChunk": best_across["chunk_meta"].get("chunk_no") if best_across["chunk_meta"] else None,
                "Snippet": best_across["snippet"],
                "BestText": best_across["text"] # Always include for saving, UI can hide
            }
            
            if taxo_assignment:
                row.update({
                    "Taxonomy": taxo_assignment["taxonomy"],
                    "Taxo_Node_Path": taxo_assignment["node_path"],
                    "Taxo_Node_Text": taxo_assignment["node_text"],
                    "Taxo_Similarity": round(taxo_assignment["similarity"], 6),
                })
            
            for k, v in row_snapshot.items():
                row[f"A_{k}"] = v
            
            out_rows.append(row)
        
        rows_by_pool[p_name] = out_rows

    # Build combined
    combined_rows = []
    for p_name, rows in rows_by_pool.items():
        for r in rows:
            combined_rows.append(r)
    combined_df = pd.DataFrame(combined_rows)
    if not combined_df.empty:
        combined_df.sort_values(by=["BestScore"], ascending=False, inplace=True)

    # Save Run
    payload = {
        "run_id": run_id,
        "timestamp": time.time(),
        "id_col": id_col,
        "pools_meta": pools,
        "repos": repos,
        "taxonomy": taxo,
        "threshold": float(threshold),
        "top_k": int(top_k),
        "page_size": 25, # Default
        "filters": filters or {},
        "rows_by_pool": rows_by_pool,
    }
    save_workspace_run(ws_name, run_id, payload)
    
    return run_id, combined_df, rows_by_pool

# ------------------------------
# User Dashboard
# ------------------------------

def user_dashboard():
    st.header("User Dashboard")
    
    # 1. Find Templates
    all_ws = list_workspaces()
    templates = []
    for w in all_ws:
        cfg = load_workspace(w)
        if cfg.get("is_template"):
            templates.append((w, cfg.get("template_name") or w))
    
    if not templates:
        st.info("No analysis templates available. Please ask an Admin to publish a workspace as a template.")
        return

    # 2. Select Template
    st.subheader("Start New Analysis")
    tmpl_map = {t[1]: t[0] for t in templates}
    sel_tmpl_name = st.selectbox("Select Analysis Template", options=list(tmpl_map.keys()))
    sel_ws_name = tmpl_map[sel_tmpl_name]
    
    ws_cfg = load_workspace(sel_ws_name)
    st.caption(f"Using configuration from: **{sel_ws_name}**")
    
    # 3. Upload File
    up_file = st.file_uploader("Upload your dataset (.xlsx/.xls/.csv)", type=["xlsx","xls","csv"])
    
    if up_file and st.button("Run Analysis"):
        try:
            # Create a temporary run workspace or just run?
            # We'll create a dedicated workspace for the user run to keep things organized.
            run_ws_name = f"UserRun_{int(time.time())}_{sel_ws_name}"
            init_workspace(run_ws_name)
            
            # Copy config
            run_cfg = load_workspace(run_ws_name)
            run_cfg["id_col"] = ws_cfg.get("id_col")
            run_cfg["text_pools"] = ws_cfg.get("text_pools")
            run_cfg["embedding_model"] = ws_cfg.get("embedding_model")
            save_workspace(run_ws_name, run_cfg)
            
            # Save dataset
            up_file.seek(0)
            fbytes = up_file.read()
            if up_file.name.lower().endswith((".xlsx",".xls")):
                df = pd.read_excel(io.BytesIO(fbytes))
            else:
                df = pd.read_csv(io.BytesIO(fbytes))
            
            df.to_csv(ws_dataset_path(run_ws_name), index=False)
            run_cfg["dataset_file"] = str(ws_dataset_path(run_ws_name).name)
            save_workspace(run_ws_name, run_cfg)
            
            # Run Analysis
            with st.spinner("Running analysis..."):
                run_id, combined_df, _ = run_workspace_analysis(
                    ws_name=run_ws_name,
                    df=df,
                    id_col=run_cfg["id_col"],
                    pools=[p for p in run_cfg["text_pools"] if p.get("enabled")],
                    repos=ws_cfg.get("default_repos", []),
                    taxo=ws_cfg.get("default_taxonomy", "(none)"),
                    model_name=run_cfg["embedding_model"],
                    threshold=ws_cfg.get("default_threshold", 0.6),
                    top_k=ws_cfg.get("default_top_k", 20),
                    batch_size=32
                )
            
            st.success(f"Analysis Complete! Run ID: {run_id}")
            
            # Show Results
            st.subheader("Results")
            st.dataframe(combined_df.head(100), use_container_width=True)
            
            csv_buf = io.StringIO()
            combined_df.to_csv(csv_buf, index=False)
            st.download_button(
                "Download Full Report (CSV)",
                data=csv_buf.getvalue().encode("utf-8"),
                file_name=f"Report_{run_id}.csv",
                mime="text/csv"
            )
            
        except Exception as e:
            st.error(f"Analysis failed: {e}")

    st.markdown("---")
    st.subheader("Recent Reports")
    # Simple list of recent runs in this session? Or scan all user runs?
    # For now, just show a placeholder or list all workspaces starting with "UserRun_"
    user_runs = [w for w in list_workspaces() if w.startswith("UserRun_")]
    if user_runs:
        sel_hist = st.selectbox("View past report", ["(select)"] + sorted(user_runs, reverse=True))
        if sel_hist != "(select)":
            runs = list_workspace_runs(sel_hist)
            if runs:
                last_run = runs[-1]
                r_obj = load_workspace_run(sel_hist, last_run)
                st.write(f"Run: {last_run}")
                # Reconstruct df
                rows = []
                for p, rlist in r_obj.get("rows_by_pool", {}).items():
                    rows.extend(rlist)
                df_hist = pd.DataFrame(rows)
                st.dataframe(df_hist.head(50))
                
                csv_buf_h = io.StringIO()
                df_hist.to_csv(csv_buf_h, index=False)
                st.download_button("Download CSV", data=csv_buf_h.getvalue().encode("utf-8"), file_name=f"{sel_hist}.csv", mime="text/csv")


# ------------------------------
# Streamlit app header & sidebar (shared)
# (UI tabs and Workspace multi-pool UI come in Parts 2 & 3)
# ------------------------------

st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)

with st.sidebar:
    st.header("Global Settings")
    model_name = st.text_input("Embedding model", value="sentence-transformers/all-MiniLM-L6-v2")
    batch_size = st.number_input("Embedding batch size", 8, 512, 64, 8)
    top_k_default = st.number_input("Default Top-K", 1, 100, 20, 1)
    threshold_default = st.slider("Default similarity threshold", 0.0, 1.0, 0.6, 0.01)
    max_chunks_guard = st.number_input("Max chunks per ingest", 100, 100000, 20000, 100)
    bigfile_warn_mb = st.number_input("Warn if file bigger than (MB)", 10, 2000, 200, 10)
    use_cross = st.checkbox("Re-rank with CrossEncoder (if available)", value=False)
    cross_model_name = st.text_input("CrossEncoder model", value="cross-encoder/ms-marco-MiniLM-L-6-v2")
    
    st.markdown("---")
    role = st.radio("Role", ["Admin", "End User"], index=0)


# Tabs are created in Part 2/3
# ===========================
# app.py (Part 2/3)
# Tabs + implementations for:
# - Repository Studio
# - Matching Studio
# - Search Studio
# - Taxonomy Matching (Stage 1)
# Workspace (Multi-Pool) comes in Part 3.
# ===========================

# ---------- Tabs / Dashboard ----------

if role == "End User":
    user_dashboard()
else:
    repo_tab, match_tab, search_tab, stage1_tab, workspace_tab = st.tabs([
        "Repository Studio", "Matching Studio", "Search Studio", "Taxonomy Matching (Stage 1)", "Workspace Studio (Multi-Pool NEW)"
    ])


# =========================================
# =========== Repository Studio ===========
# =========================================
with repo_tab:
    st.subheader("Repository Studio — Prepare, Clean, Ingest, Manage")

    # Create / select repo
    c1, c2, c3 = st.columns([2,2,1])
    with c1:
        existing = list_repos()
        selected_repo = st.selectbox("Open repository", options=["(choose/create)"] + existing, key="repo_sel")
    with c2:
        new_repo = st.text_input("New repository name", key="repo_new")
    with c3:
        if st.button("Create Repo"):
            nn = (new_repo or "").strip()
            if nn:
                init_repo(nn)
                st.success(f"Repo '{nn}' created.")
            else:
                st.warning("Enter a valid repository name.")

    if selected_repo != "(choose/create)":
        rname = selected_repo
        init_repo(rname)
        meta_r, emb_r, cfg_r = load_repo(rname)
        st.info(
            f"Repo: {rname} • Chunks: {len(meta_r)} • Dim: {emb_r.shape[1] if emb_r.size else 0} "
            f"• Model lock: {cfg_r.get('embedding_model') or '(none)'} "
            f"• FAISS: {'Yes' if (HAVE_FAISS and repo_index_path(rname).exists()) else 'No'}"
        )

        # ------- Cleaning Rules Panel with Presets -------
        st.markdown("### Cleaning Rules")
        rules = cfg_r.get("default_rules", DEFAULT_RULES)

        preset_names = list(PRESETS.keys())
        preset = st.selectbox("Preset", options=preset_names, index=preset_names.index("Generic") if "Generic" in preset_names else 0)
        if st.button("Load Preset"):
            rules = PRESETS[preset].copy()

        cr1, cr2, cr3 = st.columns(3)
        with cr1:
            page_start = st.number_input("Page/Block start (1-based)", 1, 100000, int(rules.get("page_start", 1)))
            trim_first = st.number_input("Trim first N pages/blocks", 0, 10000, int(rules.get("trim_first_pages", 0)))
            min_line = st.number_input("Min line length", 0, 200, int(rules.get("min_line_len", 2)))
        with cr2:
            page_end = st.text_input("Page/Block end (blank = till end)", value="" if rules.get("page_end") in [None, ""] else str(rules.get("page_end")))
            trim_last = st.number_input("Trim last N pages/blocks", 0, 10000, int(rules.get("trim_last_pages", 0)))
            strip_pn = st.checkbox("Strip page numbers", value=bool(rules.get("strip_page_numbers", True)))
        with cr3:
            auto_hf = st.checkbox("Auto-remove repeated head/foot", value=bool(rules.get("auto_footer_header", True)))
            auto_frac = st.slider("Auto repeat threshold (fraction of pages)", 0.1, 1.0, float(rules.get("auto_repeat_threshold", 0.6)), 0.05)

        st.caption("**Regex ignores (one per line)** — lines matching any will be removed.")
        regex_text = "\n".join(rules.get("regex_ignores", DEFAULT_RULES["regex_ignores"]))
        regex_text = st.text_area("Patterns (regex)", value=regex_text, height=140)

        # Use custom rules just for this file?
        use_custom_for_file = st.checkbox("Use these rules only for the next file (do not save as repo defaults)", value=False)

        # Save rules to repo config (if desired)
        if st.button("Save Rules as Repo Defaults"):
            cfg_r["default_rules"] = {
                "page_start": page_start,
                "page_end": int(page_end) if str(page_end).strip().isdigit() else None,
                "trim_first_pages": trim_first,
                "trim_last_pages": trim_last,
                "min_line_len": min_line,
                "strip_page_numbers": strip_pn,
                "regex_ignores": [ln for ln in regex_text.splitlines() if ln.strip()],
                "auto_footer_header": auto_hf,
                "auto_repeat_threshold": auto_frac,
            }
            save_repo(rname, meta_r, emb_r, cfg_r)
            st.success("Rules saved as repository defaults.")

        st.markdown("---")
        st.markdown("### Add Document/Table — Preview → Ingest")

        f1, f2 = st.columns([2,2])
        with f1:
            up = st.file_uploader(
                "Upload PDF/DOCX/DOC/TXT/MD **or** Excel/CSV",
                type=["pdf","docx","doc","txt","md","xlsx","xls","csv"],
                key="repo_upload"
            )
        with f2:
            chunk_sz = st.number_input("Chunk size (tokens)", 100, 8000, 400, 50)
            overlap = st.number_input("Overlap (tokens)", 0, 2000, 80, 10)

        prev_n = st.slider("Preview: show first N pages/blocks/rows (raw & cleaned/concatenated)", 1, 50, 5)

        def _is_tabular(name: str) -> bool:
            lname = (name or "").lower()
            return lname.endswith(".xlsx") or lname.endswith(".xls") or lname.endswith(".csv")

        def _current_rules():
            r = {
                "page_start": page_start,
                "page_end": int(page_end) if str(page_end).strip().isdigit() else None,
                "trim_first_pages": trim_first,
                "trim_last_pages": trim_last,
                "min_line_len": min_line,
                "strip_page_numbers": strip_pn,
                "regex_ignores": [ln for ln in regex_text.splitlines() if ln.strip()],
                "auto_footer_header": auto_hf,
                "auto_repeat_threshold": auto_frac,
            }
            return r if use_custom_for_file else cfg_r.get("default_rules", DEFAULT_RULES)

        # Extra UI for tabular files
        tab_text_cols: List[str] = []
        tab_meta_cols: List[str] = []
        tab_id_col: Optional[str] = None
        tab_limit_rows: int = 0
        if up is not None and _is_tabular(up.name):
            st.markdown("#### Tabular Options (Excel/CSV)")
            up.seek(0)
            file_bytes = up.read()
            try:
                df_tab = read_tabular(file_bytes, up.name)
            except Exception as e:
                st.error(f"Failed to read table: {e}")
                st.stop()

            st.caption(f"Rows: {len(df_tab)}, Columns: {list(df_tab.columns)}")
            tab_limit_rows = st.number_input("(Optional) Limit rows on ingest (0 = all)", 0, max(1, len(df_tab)), 0, 1)
            tab_text_cols = st.multiselect("Text columns to concatenate (for chunking)", options=list(df_tab.columns), default=list(df_tab.columns))
            tab_meta_cols = st.multiselect("Extra metadata columns to attach in each chunk", options=list(df_tab.columns), default=[])
            tab_id_col = st.selectbox("(Optional) Row ID column (used in loc_label)", options=["(none)"] + list(df_tab.columns), index=0)
            st.session_state["__tab_df_cache__"] = (file_bytes, up.name, df_tab.columns.tolist())

        # Preview
        if up is not None and st.button("Preview Cleaning/Concatenation"):
            name = up.name.lower()
            up.seek(0)
            try:
                if _is_tabular(name):
                    df_tab = read_tabular(up.getvalue(), up.name)
                    st.markdown("#### Preview — Table Head")
                    st.dataframe(df_tab.head(prev_n), use_container_width=True)

                    st.markdown("#### Preview — Concatenated Row Text (first N rows)")
                    rows_to_preview = df_tab.head(prev_n)
                    cols_to_use = tab_text_cols or list(df_tab.columns)
                    for _, row in rows_to_preview.iterrows():
                        parts = [clean_text(row[c]) for c in cols_to_use]
                        parts = [p for p in parts if p]
                        txt = " | ".join(parts)
                        st.code(txt or "", language="markdown")

                    approx_chunks = 0
                    for _, row in rows_to_preview.iterrows():
                        parts = [clean_text(row[c]) for c in cols_to_use]
                        parts = [p for p in parts if p]
                        txt = " | ".join(parts)
                        for _ in chunk_by_tokens_stream(txt, chunk_size=chunk_sz, overlap=overlap):
                            approx_chunks += 1
                    st.info(f"Estimated chunks from first {len(rows_to_preview)} rows: ~{approx_chunks} (total scales with rows)")

                else:
                    if name.endswith(".pdf"):
                        if not HAVE_PYPDF: st.error("PyPDF not installed."); st.stop()
                        raw_pages = pdf_pages(up)
                    elif name.endswith(".docx"):
                        if not HAVE_PYTHON_DOCX: st.error("python-docx not installed."); st.stop()
                        raw_pages = docx_blocks(up)
                    elif name.endswith(".doc"):
                        if not HAVE_TEXTRACT: st.error("Legacy .doc requires 'textract'."); st.stop()
                        up.seek(0); raw_pages = doc_blocks_from_bytes(up.read())
                    else:
                        raw_pages = txt_blocks(up)

                    cleaned = clean_pages_or_blocks(raw_pages, _current_rules())
                    st.markdown("#### Preview — Raw")
                    for pg in raw_pages[:prev_n]:
                        st.code(pg or "", language="markdown")

                    st.markdown("#### Preview — Cleaned")
                    for pg in cleaned[:prev_n]:
                        st.code(pg or "", language="markdown")

                    approx_chunks = 0
                    for page in cleaned:
                        for _ in chunk_by_tokens_stream(page, chunk_size=chunk_sz, overlap=overlap):
                            approx_chunks += 1
                    st.info(f"Estimated chunks after cleaning & chunking: ~{approx_chunks}")
            except Exception as e:
                st.error(f"Failed to preview file: {e}")
                st.stop()

        # Ingest
        if up is not None and st.button("Ingest into Repository"):
            model = get_model(model_name)
            if cfg_r.get("embedding_model") and cfg_r["embedding_model"] != model_name:
                st.error(f"Repo locked to model '{cfg_r['embedding_model']}', you selected '{model_name}'.")
                st.stop()
            if cfg_r.get("embedding_model") is None:
                cfg_r["embedding_model"] = model_name

            up.seek(0)
            file_bytes = up.read()
            fhash = sha256_bytes(file_bytes)

            used_rules = _current_rules()
            rhash = sha256_text(json.dumps(used_rules, sort_keys=True))

            seen = cfg_r.get("file_hashes", {})
            if fhash in seen and rhash in (seen.get(fhash) or []):
                st.warning("This file with the same rule profile already ingested. Skipping.")
                st.stop()

            name = up.name.lower()

            try:
                if _is_tabular(name):
                    df_tab = read_tabular(file_bytes, up.name)
                    if tab_limit_rows and tab_limit_rows > 0:
                        df_tab = df_tab.iloc[:int(tab_limit_rows)].copy()

                    chunk_texts, chunk_meta = [], []
                    total_added = 0

                    text_cols = tab_text_cols or list(df_tab.columns)
                    meta_cols = tab_meta_cols or []

                    for ridx, row in df_tab.iterrows():
                        parts = [clean_text(row[c]) for c in text_cols]
                        parts = [p for p in parts if p]
                        full_txt = " | ".join(parts).strip()
                        if not full_txt:
                            continue

                        row_meta = {c: clean_text(row[c]) for c in meta_cols}
                        if tab_id_col and tab_id_col != "(none)" and tab_id_col in df_tab.columns:
                            row_id_val = clean_text(row[tab_id_col])
                            loc_label = f"row:{row_id_val}"
                        else:
                            loc_label = f"row_index:{ridx}"

                        per_row_chunk_no = 0
                        for ch in chunk_by_tokens_stream(full_txt, chunk_size=chunk_sz, overlap=overlap):
                            ch = sanitize_excel_text(ch)
                            if not ch.strip():
                                continue
                            per_row_chunk_no += 1
                            total_added += 1
                            if total_added > int(max_chunks_guard):
                                st.warning("Reached max chunk guard; stopping ingestion.")
                                break
                            chunk_texts.append(ch)
                            kind = "excel" if (name.endswith(".xlsx") or name.endswith(".xls")) else "csv"
                            chunk_meta.append({
                                "doc_name": up.name,
                                "kind": kind,
                                "loc_label": loc_label,
                                "chunk_no": per_row_chunk_no,
                                "row_meta": row_meta
                            })
                        if total_added > int(max_chunks_guard):
                            break

                    if not chunk_texts:
                        st.warning("No text found to ingest from table.")
                        st.stop()

                else:
                    if name.endswith(".pdf"):
                        if not HAVE_PYPDF: st.error("PyPDF not installed."); st.stop()
                        from io import BytesIO
                        raw_pages = pdf_pages(BytesIO(file_bytes))
                    elif name.endswith(".docx"):
                        if not HAVE_PYTHON_DOCX: st.error("python-docx not installed."); st.stop()
                        from io import BytesIO
                        raw_pages = docx_blocks(BytesIO(file_bytes))
                    elif name.endswith(".doc"):
                        if not HAVE_TEXTRACT: st.error("Legacy .doc requires 'textract'."); st.stop()
                        raw_pages = doc_blocks_from_bytes(file_bytes)
                    else:
                        from io import BytesIO
                        raw_pages = txt_blocks(BytesIO(file_bytes))

                    cleaned = clean_pages_or_blocks(raw_pages, used_rules)
                    chunk_texts, chunk_meta = [], []
                    count_added = 0
                    for page_idx, page in enumerate(cleaned, start=1):
                        if not page.strip(): continue
                        i_c = 0
                        for ch in chunk_by_tokens_stream(page, chunk_size=chunk_sz, overlap=overlap):
                            ch = sanitize_excel_text(ch)
                            if not ch.strip(): continue
                            i_c += 1; count_added += 1
                            if count_added > int(max_chunks_guard):
                                st.warning("Reached max chunk guard; stopping ingestion.")
                                break
                            chunk_texts.append(ch)
                            kind = "pdf" if name.endswith(".pdf") else ("docx" if name.endswith(".docx") else ("doc" if name.endswith(".doc") else "text"))
                            chunk_meta.append({"doc_name": up.name, "kind": kind, "loc_label": f"page:{page_idx}", "chunk_no": i_c, "row_meta": None})
                        if count_added > int(max_chunks_guard):
                            break

                    if not chunk_texts:
                        st.warning("No text after cleaning.")
                        st.stop()
            except Exception as e:
                st.error(f"Failed to parse/ingest file: {e}")
                st.stop()

            meta_r, emb_r, cfg_r = load_repo(rname)
            exist_hashes = set(meta_r["text_hash"].astype(str)) if not meta_r.empty else set()
            new_texts, new_recs = [], []
            for t, m in zip(chunk_texts, chunk_meta):
                h = sha256_text(t)
                if h in exist_hashes: continue
                new_texts.append(t)
                extra = {"rules_hash": rhash}
                if m.get("row_meta") is not None:
                    extra["row_meta"] = m["row_meta"]
                new_recs.append({
                    "id": None,
                    "file_hash": fhash,
                    "source": f"{m['kind']}:{m['doc_name']}",
                    "doc_name": m["doc_name"],
                    "kind": m["kind"],
                    "loc_label": m["loc_label"],
                    "chunk_no": m["chunk_no"],
                    "text": t,
                    "text_hash": h,
                    "extra_json": json.dumps(extra)
                })

            if not new_texts:
                st.info("All chunks were duplicates; nothing new added.")
            else:
                model = get_model(model_name)
                new_emb = embed_texts(new_texts, model, batch_size=max(16, batch_size))
                next_id = int(meta_r["id"].max()) + 1 if not meta_r.empty else 0
                for i, rec in enumerate(new_recs):
                    rec["id"] = next_id + i
                meta_r = pd.concat([meta_r, pd.DataFrame(new_recs)], ignore_index=True)
                if emb_r.size == 0:
                    emb_r = new_emb
                else:
                    if emb_r.shape[1] != new_emb.shape[1]:
                        st.error("Embedding dimension mismatch. Check model lock.")
                        st.stop()
                    emb_r = np.vstack([emb_r, new_emb])

                cfg_r.setdefault("file_hashes", {}).setdefault(fhash, [])
                if rhash not in cfg_r["file_hashes"][fhash]:
                    cfg_r["file_hashes"][fhash].append(rhash)

                save_repo(rname, meta_r, emb_r, cfg_r)
                if HAVE_FAISS: add_vectors_to_faiss(rname, new_emb)
                st.success(f"Ingested {len(new_texts)} new chunks (skipped {len(chunk_texts)-len(new_texts)} duplicates).")

        st.markdown("---")
        st.markdown("### Repository Management")

        colm1, colm2, colm3, colm4 = st.columns(4)
        with colm1:
            if st.button("Rebuild ANN (FAISS)"):
                if not HAVE_FAISS:
                    st.warning("FAISS not installed.")
                else:
                    ok = rebuild_faiss(rname)
                    st.success("FAISS index rebuilt." if ok else "Failed.")
        with colm2:
            if st.button("Export metadata CSV"):
                meta_r, _, _ = load_repo(rname)
                csv_buf = io.StringIO()
                meta_r.to_csv(csv_buf, index=False)
                st.download_button("Download metadata.csv", data=csv_buf.getvalue().encode("utf-8"),
                                   file_name=f"{rname}_metadata.csv", mime="text/csv", key="dl_meta")
        with colm3:
            if st.button("Show first 100 rows"):
                meta_r, _, _ = load_repo(rname)
                st.dataframe(meta_r.head(100), use_container_width=True)
        with colm4:
            if st.button("Purge repository (irreversible)"):
                try:
                    shutil.rmtree(repo_path(rname))
                    st.success("Repository folder deleted. Refresh to update list.")
                except Exception as e:
                    st.error(f"Failed to delete: {e}")

        st.markdown("#### Duplicate Cleanup")
        if st.button("Remove duplicate chunks by text_hash (keep earliest)"):
            meta_r, emb_r, cfg_r = load_repo(rname)
            if meta_r.empty:
                st.info("Repo empty.")
            else:
                meta_r["first_idx"] = meta_r.groupby("text_hash").cumcount()
                keep_mask = meta_r["first_idx"] == 0
                if keep_mask.all():
                    st.info("No duplicates found.")
                else:
                    kept_meta = meta_r[keep_mask].drop(columns=["first_idx"]).reset_index(drop=True)
                    st.warning("Rebuilding embeddings after dedup…")
                    model = get_model(model_name)
                    new_emb = embed_texts(kept_meta["text"].astype(str).tolist(), model, batch_size=max(16, batch_size))
                    save_repo(rname, kept_meta, new_emb, cfg_r)
                    if HAVE_FAISS: rebuild_faiss(rname)
                    st.success(f"Removed duplicates. Remaining chunks: {len(kept_meta)}")

# =========================================
# ============ Matching Studio ============
# =========================================
with match_tab:
    st.subheader("Matching Studio — Patent Excel (A) → Repo (B)")

    existing = list_repos()
    sel_repo = st.selectbox("Select repository (B)", options=["(choose)"] + existing, key="match_repo")
    if sel_repo != "(choose)":
        meta_r, emb_r, cfg_r = load_repo(sel_repo)
        st.caption(f"Repo '{sel_repo}': {len(meta_r)} chunks • model: {cfg_r.get('embedding_model') or '(none)'}")

    up_pat = st.file_uploader("Upload Patent Excel (A)", type=["xlsx","xls"], key="pat_excel")
    dfA = None
    colsA: List[str] = []
    pid_col: Optional[str] = None
    if up_pat is not None:
        dfA = pd.read_excel(up_pat)
        st.caption(f"A rows: {len(dfA)}, columns: {list(dfA.columns)}")
        colsA = st.multiselect("Columns to include in A_text (semantic)", options=list(dfA.columns), default=list(dfA.columns))
        pid_col = st.selectbox("Patent ID column (A)", options=list(dfA.columns), index=0)

    st.markdown("---")
    st.markdown("### Settings")
    top_k = st.number_input("Top-K chunks per patent", 1, 50, int(top_k_default))
    thr = st.slider("Similarity threshold", 0.0, 1.0, float(threshold_default), 0.01, key="match_thr")
    snip_len = st.slider("Snippet length", 60, 600, 200, 20, key="match_snip")
    include_full = st.checkbox("Include full chunk text (heavy)", value=False)

    run = st.button("Run Matching")

    if run:
        if sel_repo == "(choose)":
            st.error("Select a repository (B)."); st.stop()
        if up_pat is None or dfA is None:
            st.error("Upload Patent Excel (A)."); st.stop()
        if emb_r.size == 0:
            st.error("Selected repo is empty."); st.stop()

        model = get_model(model_name)
        if cfg_r.get("embedding_model") and cfg_r["embedding_model"] != model_name:
            st.error(f"Repo locked to model '{cfg_r['embedding_model']}', you selected '{model_name}'.")
            st.stop()

        def concat_row(row: pd.Series, cols: List[str]) -> str:
            parts = [clean_text(row[c]) for c in cols]
            parts = [p for p in parts if p]
            return " | ".join(parts)
        textsA = [concat_row(dfA.loc[i], colsA) for i in range(len(dfA))]
        embA = embed_texts(textsA, model, batch_size=max(16, batch_size))

        expand_k = max(int(top_k)*3, 50)
        I, S = ann_search(sel_repo, embA, k=min(expand_k, emb_r.shape[0]))

        rows = []
        terms_cache = [split_query_terms(t) for t in textsA]
        chunks_text = meta_r["text"].astype(str).tolist()
        chunks_meta = meta_r[["source","doc_name","kind","loc_label","chunk_no"]].to_dict("records")

        for i in range(len(dfA)):
            base = {}
            base["PatentID"] = clean_text(dfA.loc[i, pid_col]) if pid_col in dfA.columns else f"A_{i}"
            base["A_index"] = i
            base["A_text"] = textsA[i]
            for c in list(dfA.columns[:MAX_PREVIEW_COLS]):
                base[f"A_{c}"] = clean_text(dfA.loc[i, c])

            matches = []
            row_idx_list = I[i] if I.ndim > 1 else I
            sim_list = S[i] if S.ndim > 1 else S
            for j_pos, j in enumerate(row_idx_list):
                if j is None:
                    continue
                jj = int(j)
                if jj < 0 or jj >= len(chunks_meta):
                    continue
                sim = float(sim_list[j_pos])
                if sim < float(thr):
                    continue
                metaB = chunks_meta[jj]
                textB = chunks_text[jj]
                snip = make_snippet(textB, terms_cache[i], window=int(snip_len))
                matches.append((sim, metaB, textB, snip))
            matches.sort(key=lambda x: x[0], reverse=True)
            matches = matches[:int(top_k)]

            for rank, (sim, metaB, textB, snip) in enumerate(matches, start=1):
                base[f"B{rank}_similarity"] = round(sim, 6)
                base[f"B{rank}_source"] = metaB.get("source")
                base[f"B{rank}_doc"] = metaB.get("doc_name", "")
                base[f"B{rank}_loc"] = metaB.get("loc_label")
                base[f"B{rank}_chunk_no"] = metaB.get("chunk_no")
                base[f"B{rank}_snippet"] = snip
                if include_full:
                    base[f"B{rank}_text"] = textB
            rows.append(base)

        wide_df = pd.DataFrame(rows)
        st.markdown("### Output Preview")
        st.dataframe(wide_df.head(20), use_container_width=True)

        if use_cross:
            ce = get_cross_encoder(cross_model_name)
            if ce is not None:
                new_rows = []
                for i in range(len(dfA)):
                    pairs, keys = [], []
                    for rank in range(1, top_k+1):
                        t = rows[i].get(f"B{rank}_text")
                        if t is None: break
                        pairs.append((textsA[i], t)); keys.append(rank)
                    if not pairs:
                        new_rows.append(rows[i]); continue
                    scores = ce.predict(pairs)
                    order = sorted(range(len(scores)), key=lambda x: scores[x], reverse=True)
                    base = {k:v for k,v in rows[i].items() if not re.match(r"^B\d+_", k)}
                    for new_rank, idx in enumerate(order, start=1):
                        old_rank = keys[idx]
                        for fld in ["similarity","source","doc","loc","chunk_no","snippet","text"]:
                            val = rows[i].get(f"B{old_rank}_{fld}")
                            base[f"B{new_rank}_{fld}"] = val
                    new_rows.append(base)
                wide_df = pd.DataFrame(new_rows)
                st.info("Applied CrossEncoder re-ranking to each row's Top-K.")
            else:
                st.warning("CrossEncoder not available; keeping vector similarity order.")

        xbuf = io.BytesIO()
        with pd.ExcelWriter(xbuf, engine="openpyxl") as writer:
            sanitize_df_for_excel(wide_df).to_excel(writer, index=False, sheet_name="Patent_Doc_Matches")
        st.download_button(
            "Download Output Excel",
            data=xbuf.getvalue(),
            file_name="patent_doc_matches.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        st.success(f"Matched {len(dfA)} patent rows against {len(meta_r)} repo chunks.")

# =========================================
# ============= Search Studio =============
# =========================================
with search_tab:
    st.subheader("Search Studio — Search across repositories")

    repos = list_repos()
    chosen = st.multiselect("Select one or more repositories", options=repos, default=repos[:1])
    qcol, kcol, thcol, sncol = st.columns([3,1,1,1])
    with qcol:
        query = st.text_input("Query (use quotes for phrases)", value="")
    with kcol:
        sk = st.number_input("Top-K", 1, 200, int(top_k_default))
    with thcol:
        sth = st.slider("Threshold", 0.0, 1.0, float(threshold_default), 0.01, key="search_thr")
    with sncol:
        sni = st.slider("Snippet", 60, 600, 200, 20, key="search_snip")

    sort_by = st.selectbox("Sort by", ["score_desc","score_asc","repo_then_score"], index=0)
    group_repo = st.checkbox("Group by repository in view", value=False)

    run_search = st.button("Search")

    if run_search:
        if not chosen:
            st.error("Select at least one repository.")
        elif not query.strip():
            st.error("Enter a query.")
        else:
            model = get_model(model_name)
            q_emb = embed_texts([query], model, batch_size=1)
            terms = split_query_terms(query)

            all_hits = []
            for r in chosen:
                meta_r, emb_r, cfg_r = load_repo(r)
                if emb_r.size == 0:
                    continue
                expand_k = max(int(sk)*3, 50)
                I, S = ann_search(r, q_emb, k=min(expand_k, emb_r.shape[0]))
                indices = I[0] if I.ndim > 1 else I
                scores = S[0] if S.ndim > 1 else S
                texts = meta_r["text"].astype(str).tolist()
                mcols = meta_r[["id","source","doc_name","kind","loc_label","chunk_no"]].to_dict("records")
                for j_pos, j in enumerate(indices):
                    if j is None:
                        continue
                    jj = int(j)
                    if jj < 0 or jj >= len(mcols):
                        continue
                    score = float(scores[j_pos])
                    if score < float(sth):
                        continue
                    rec = mcols[jj]
                    text = texts[jj]
                    all_hits.append({
                        "repo": r,
                        "score": score,
                        "id": rec["id"],
                        "source": rec["source"],
                        "doc": rec["doc_name"],
                        "kind": rec["kind"],
                        "loc": rec["loc_label"],
                        "chunk_no": rec["chunk_no"],
                        "snippet": make_snippet(text, terms, window=int(sni)),
                        "text": text,
                    })

            if use_cross and all_hits:
                ce = get_cross_encoder(cross_model_name)
                if ce is not None:
                    pairs = [(query, h["text"]) for h in all_hits]
                    scores = ce.predict(pairs)
                    for h, s in zip(all_hits, scores):
                        h["rerank"] = float(s)

            if sort_by == "repo_then_score":
                all_hits.sort(key=lambda x: (x["repo"], -(x.get("rerank", x["score"])) ))
            elif sort_by == "score_asc":
                all_hits.sort(key=lambda x: x.get("rerank", x["score"]))
            else:
                all_hits.sort(key=lambda x: x.get("rerank", x["score"]), reverse=True)

            st.caption(f"Total hits: {len(all_hits)}")
            if all_hits:
                exp = pd.DataFrame([{k:v for k,v in h.items() if k != "text"} for h in all_hits])
                csv_buf = io.StringIO()
                exp.to_csv(csv_buf, index=False)
                st.download_button("Export results (CSV)", data=csv_buf.getvalue().encode("utf-8"),
                                   file_name="repo_search_results.csv", mime="text/csv")

            if not all_hits:
                st.info("No hits above threshold.")
            else:
                if group_repo:
                    for r in sorted(set(h["repo"] for h in all_hits)):
                        st.markdown(f"### {r}")
                        sub = [h for h in all_hits if h["repo"] == r][:100]
                        for idx, h in enumerate(sub, 1):
                            with st.container():
                                st.markdown(f"**[{idx}] {html.escape(h['source'])} — {html.escape(h['doc'])} — {html.escape(h['loc'])} (score: {h.get('rerank', h['score']):.3f})**")
                                st.write(h["snippet"])
                                if st.checkbox(f"Open full chunk [{r} / {h['id']}]", key=f"open_{r}_{h['id']}"):
                                    st.code(h["text"])
                else:
                    sub = all_hits[:200]
                    for idx, h in enumerate(sub, 1):
                        with st.container():
                            st.markdown(f"**[{idx}] [{html.escape(h['repo'])}] {html.escape(h['source'])} — {html.escape(h['doc'])} — {html.escape(h['loc'])} (score: {h.get('rerank', h['score']):.3f})**")
                            st.write(h["snippet"])
                            if st.checkbox(f"Open full chunk [{h['repo']} / {h['id']}]", key=f"open_flat_{h['repo']}_{h['id']}"):
                                st.code(h["text"])

# =========================================
# ====== Taxonomy Matching (Stage 1) ======
# =========================================
with stage1_tab:
    st.subheader("Stage 1 — Patent → Taxonomy Semantic Matching")

    # ---- Taxonomy selection / creation ----
    st.markdown("### Taxonomy — Select existing or upload new")
    tcol1, tcol2 = st.columns([2,2])
    with tcol1:
        taxo_existing = list_taxonomies()
        selected_taxo = st.selectbox("Open taxonomy", options=["(choose/create)"] + taxo_existing, key="taxo_sel")
    with tcol2:
        new_taxo_name = st.text_input("New taxonomy name", key="taxo_new")

    if st.button("Create/Overwrite Taxonomy Folder"):
        nn = (new_taxo_name or "").strip()
        if nn:
            init_taxonomy(nn)
            st.success(f"Taxonomy '{nn}' ready.")
        else:
            st.warning("Enter a valid taxonomy name.")

    st.markdown("---")
    st.markdown("#### Upload/Update taxonomy Excel/CSV (optional)")
    taxo_up = st.file_uploader("Taxonomy file (.xlsx/.xls/.csv)", type=["xlsx","xls","csv"], key="taxo_upload")

    taxo_level_cols: List[str] = []
    taxo_desc_col: Optional[str] = None

    if taxo_up is not None:
        taxo_up.seek(0)
        tb = taxo_up.read()
        try:
            df_taxo_raw = read_tabular(tb, taxo_up.name)
        except Exception as e:
            st.error(f"Failed to read taxonomy: {e}")
            st.stop()
        st.caption(f"Taxonomy rows: {len(df_taxo_raw)}, columns: {list(df_taxo_raw.columns)}")
        st.dataframe(df_taxo_raw.head(10), use_container_width=True)

        taxo_level_cols = st.multiselect("Select Level columns in order (Level-1 → Level-2 → ...)", options=list(df_taxo_raw.columns))
        taxo_desc_col = st.selectbox("(Optional) Description column", options=["(none)"] + list(df_taxo_raw.columns), index=0)

        if st.button("Save/Update Taxonomy (build embeddings)"):
            targ_name = (new_taxo_name or selected_taxo).strip()
            if not targ_name:
                st.error("Provide a taxonomy name (new or existing)."); st.stop()
            if not taxo_level_cols:
                st.error("Select at least one Level column."); st.stop()

            df_use = df_taxo_raw.copy()
            df_use["node_path"] = df_use[taxo_level_cols].apply(
                lambda r: " / ".join([clean_text(v) for v in r.tolist() if clean_text(v)]), axis=1
            )
            if taxo_desc_col and taxo_desc_col != "(none)":
                df_use["node_text"] = df_use["node_path"] + " | " + df_use[taxo_desc_col].astype(str).fillna("").map(clean_text)
            else:
                df_use["node_text"] = df_use["node_path"]

            df_use = df_use[df_use["node_text"].astype(str).str.strip() != ""].reset_index(drop=True)
            if df_use.empty:
                st.error("No valid taxonomy nodes after processing."); st.stop()

            model = get_model(model_name)
            node_texts = df_use["node_text"].astype(str).tolist()
            node_emb = embed_texts(node_texts, model, batch_size=max(16, batch_size))

            init_taxonomy(targ_name)
            cfg = {
                "embedding_model": model_name,
                "created_at": time.time(),
                "columns": taxo_level_cols,
                "desc_col": None if (taxo_desc_col in [None, "(none)"]) else taxo_desc_col,
            }
            save_cols = list(dict.fromkeys(taxo_level_cols + ([taxo_desc_col] if taxo_desc_col not in [None, "(none)"] else [])))
            df_save = df_use[save_cols + ["node_path","node_text"]] if save_cols else df_use[["node_path","node_text"]]
            save_taxonomy(targ_name, df_save, node_emb, cfg)
            st.success(f"Taxonomy '{targ_name}' saved with {len(df_use)} nodes.")

    # ---- Load chosen taxonomy ----
    active_taxo_name = None
    taxo_df = pd.DataFrame()
    taxo_emb = np.zeros((0,0), dtype=np.float32)
    taxo_cfg: Dict[str, Any] = {}

    if selected_taxo != "(choose/create)":
        active_taxo_name = selected_taxo
    elif (new_taxo_name or "").strip():
        if (TAXO_DIR / (new_taxo_name or "").strip()).exists():
            active_taxo_name = (new_taxo_name or "").strip()

    if active_taxo_name:
        taxo_df, taxo_emb, taxo_cfg = load_taxonomy(active_taxo_name)
        st.info(f"Using taxonomy: **{active_taxo_name}** • Nodes: {len(taxo_df)} • Model lock: {taxo_cfg.get('embedding_model') or '(none)'}")
        if not taxo_df.empty:
            st.dataframe(taxo_df.head(10), use_container_width=True)

    st.markdown("---")
    st.markdown("### Patent List — Upload & Select columns")
    up_pat2 = st.file_uploader("Patent list (.xlsx/.xls)", type=["xlsx","xls"], key="stage1_pat_excel")
    pat_id_col: Optional[str] = None
    pat_text_cols: List[str] = []
    df_pat: Optional[pd.DataFrame] = None

    if up_pat2 is not None:
        df_pat = pd.read_excel(up_pat2)
        st.caption(f"Patent rows: {len(df_pat)}, columns: {list(df_pat.columns)}")
        pat_id_col = st.selectbox("Patent ID column", options=list(df_pat.columns), index=0, key="stage1_pid")
        default_text_cols = list(df_pat.columns)[1:2] if len(df_pat.columns) > 1 else [df_pat.columns[0]]
        pat_text_cols = st.multiselect(
            "Patent text columns (concatenate in order)",
            options=list(df_pat.columns),
            default=default_text_cols,
            key="stage1_ptext_cols"
        )

    st.markdown("---")
    st.markdown("### Matching Settings")
    st.caption("Embeddings are cached by file hash + chosen text columns + model.")
    thr1 = st.slider("Similarity threshold", 0.0, 1.0, 0.50, 0.01, key="stage1_thr")

    def _embed_patents_cached_multi(df: pd.DataFrame, id_col: str, text_cols: List[str], model_name: str) -> Tuple[np.ndarray, List[str], str]:
        if not text_cols:
            raise ValueError("Select at least one patent text column.")
        sig = "||COLS=" + "##".join(text_cols) + "||DATA=" + "|||".join(
            (df[id_col].astype(str) + "||" + df[text_cols].astype(str).apply(lambda r: " | ".join(r.values.tolist()), axis=1)).tolist()
        )
        fhash = sha256_text(sig)
        key = ("stage1_pats_multi", fhash, model_name)
        if key in st.session_state:
            return st.session_state[key]
        model = get_model(model_name)
        texts = df[text_cols].astype(str).apply(lambda r: " | ".join([clean_text(v) for v in r.values.tolist() if clean_text(v)]), axis=1).tolist()
        emb = embed_texts(texts, model, batch_size=max(16, batch_size))
        st.session_state[key] = (emb, texts, fhash)
        return emb, texts, fhash

    run_stage1 = st.button("Run Stage 1 Matching")

    if run_stage1:
        if not active_taxo_name:
            st.error("Select or create a taxonomy, and ensure it has nodes."); st.stop()
        if taxo_emb.size == 0 or taxo_df.empty:
            st.error("Active taxonomy has no embeddings or nodes. Upload & save a taxonomy first."); st.stop()
        if taxo_cfg.get("embedding_model") and taxo_cfg["embedding_model"] != model_name:
            st.error(f"Taxonomy locked to model '{taxo_cfg['embedding_model']}', but you selected '{model_name}'."); st.stop()
        if up_pat2 is None or df_pat is None or pat_id_col is None or not pat_text_cols:
            st.error("Upload a patent list and select ID and at least one Text column."); st.stop()

        patent_emb, patent_texts, pat_cache_hash = _embed_patents_cached_multi(df_pat, pat_id_col, pat_text_cols, model_name)

        if patent_emb.shape[0] != len(df_pat):
            st.error("Patent embeddings size mismatch."); st.stop()

        scores = np.matmul(patent_emb.astype(np.float32), taxo_emb.astype(np.float32).T)
        best_idx = np.argmax(scores, axis=1)
        best_scores = scores[np.arange(scores.shape[0]), best_idx]

        node_paths = taxo_df["node_path"].astype(str).tolist()
        node_texts = taxo_df["node_text"].astype(str).tolist()

        out_rows, review_rows = [], []
        for i in range(len(df_pat)):
            pid = clean_text(df_pat.loc[i, pat_id_col])
            best_j = int(best_idx[i])
            sim = float(best_scores[i])
            node_path = node_paths[best_j] if 0 <= best_j < len(node_paths) else ""
            node_text = node_texts[best_j] if 0 <= best_j < len(node_texts) else ""
            row = {
                "PatentID": pid,
                "Selected_Taxonomy": active_taxo_name,
                "Node_Path": node_path,
                "Node_Text": node_text,
                "Similarity": round(sim, 6),
            }
            if sim >= float(thr1):
                out_rows.append(row)
            else:
                review_rows.append({**row, "Patent_Text": patent_texts[i]})

        df_assign = pd.DataFrame(out_rows)
        df_review = pd.DataFrame(review_rows)

        st.markdown("### Assignments (≥ threshold)")
        st.dataframe(df_assign.head(50), use_container_width=True)
        st.caption(f"Total assigned: {len(df_assign)}")

        st.markdown("### Review Queue (< threshold)")
        st.dataframe(df_review.head(50), use_container_width=True)
        st.caption(f"Total to review: {len(df_review)}")

        out_xbuf = io.BytesIO()
        with pd.ExcelWriter(out_xbuf, engine="openpyxl") as writer:
            sanitize_df_for_excel(df_assign).to_excel(writer, index=False, sheet_name="Assignments")
            sanitize_df_for_excel(df_review).to_excel(writer, index=False, sheet_name="Review_Queue")
        st.download_button(
            "Download Stage1 Mapping (Excel)",
            data=out_xbuf.getvalue(),
            file_name=f"stage1_patent_to_taxonomy_{active_taxo_name}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        st.success("Stage 1 matching complete. You can adjust the threshold and re-run quickly; embeddings are cached for the selected text columns.")

# =========================================
# ========= Workspace Studio (NEW) ========
# =========================================
# Implemented in Part 3/3.
with workspace_tab:
    st.subheader("Workspace Studio (Multi-Pool) — will load here in Part 3")
    st.info("Continue pasting Part 3/3 to enable multi-pool datasets, pool builder, per-pool matching, saved runs, and run comparisons.")

# ===========================
# app.py (Part 3/3)
# Workspace Studio (Multi-Pool):
# - create/select workspace
# - upload dataset (once)
# - set ID column
# - build multiple text pools (each = set of columns)
# - filters
# - run per-pool matching against repos (+ optional taxonomy)
# - save runs, view/export, compare runs per pool
# ===========================

with workspace_tab:
    st.subheader("Workspace Studio — Create, run, filter & preserve multi-pool flows")

    # ---------- Workspace header: create/select ----------
    c1, c2, c3 = st.columns([2,2,1])
    with c1:
        existing_ws = list_workspaces()
        selected_ws = st.selectbox("Open workspace", options=["(choose/create)"] + existing_ws, key="ws_sel")
    with c2:
        new_ws = st.text_input("New workspace name", key="ws_new")
    with c3:
        if st.button("Create Workspace", key="ws_btn_create"):
            nn = (new_ws or "").strip()
            if nn:
                init_workspace(nn)
                st.success(f"Workspace '{nn}' created.")
            else:
                st.warning("Enter a valid workspace name.")

    if selected_ws != "(choose/create)":
        ws_name = selected_ws
        init_workspace(ws_name)
        ws_cfg = load_workspace(ws_name)
        st.caption(f"Workspace: **{ws_name}** — Created: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ws_cfg.get('created_at', time.time())))}")

        # -------- Workspace dataset upload/preview --------
        st.markdown("### Patent Dataset")
        up_ws = st.file_uploader("Upload patent list (.xlsx/.xls/.csv)", type=["xlsx","xls","csv"], key="ws_upload")

        col_u1, col_u2 = st.columns([1,3])
        with col_u1:
            if up_ws is not None and st.button("Save/Replace dataset in workspace", key="ws_btn_save_ds"):
                up_ws.seek(0)
                fbytes = up_ws.read()
                try:
                    if up_ws.name.lower().endswith((".xlsx",".xls")):
                        df_tmp = pd.read_excel(io.BytesIO(fbytes))
                    else:
                        df_tmp = pd.read_csv(io.BytesIO(fbytes))
                except Exception as e:
                    st.error(f"Failed to read dataset: {e}")
                    st.stop()
                df_tmp.to_csv(ws_dataset_path(ws_name), index=False)
                ws_cfg["dataset_file"] = str(ws_dataset_path(ws_name).name)
                save_workspace(ws_name, ws_cfg)
                st.success("Dataset saved into workspace.")
        with col_u2:
            st.caption("Once saved, the dataset is stored as `dataset.csv` inside the workspace and reused across runs.")

        # Load dataset if present
        dataset_file = ws_cfg.get("dataset_file")
        df_ws: Optional[pd.DataFrame] = None
        if dataset_file:
            try:
                df_ws = pd.read_csv(ws_path(ws_name) / dataset_file)
            except Exception as e:
                st.error(f"Failed to load saved dataset: {e}")
                df_ws = None

        if df_ws is not None and not df_ws.empty:
            st.caption(f"Rows: {len(df_ws)}, Columns: {list(df_ws.columns)}")
            st.dataframe(df_ws.head(10), use_container_width=True)

            # ---------- ID column ----------
            st.markdown("#### Column Mapping")
            id_col_default = ws_cfg.get("id_col") or (df_ws.columns[0] if len(df_ws.columns) else "")
            id_col = st.selectbox("Unique ID column (e.g., publication number)", options=list(df_ws.columns), index=list(df_ws.columns).index(id_col_default) if id_col_default in df_ws.columns else 0, key="ws_idcol")

            col_m1, col_m2 = st.columns([1,3])
            with col_m1:
                if st.button("Save ID mapping", key="ws_btn_save_id"):
                    ws_cfg["id_col"] = id_col
                    if ws_cfg.get("embedding_model") is None:
                        ws_cfg["embedding_model"] = model_name
                    save_workspace(ws_name, ws_cfg)
                    st.success("ID mapping saved.")
            with col_m2:
                st.caption("The embedding model is remembered in the workspace once first saved.")

            # ---------- Multi-pool builder ----------
            st.markdown("---")
            st.markdown("### Text Pools (build multiple concatenations once)")
            pools: List[Dict[str, Any]] = ws_cfg.get("text_pools", [])

            # Back-compat: if old config has text_cols but no pools, offer quick import
            if ws_cfg.get("text_cols") and not pools:
                with st.expander("Quick import legacy selection as a pool", expanded=True):
                    if st.button("Create Pool from legacy text_cols", key="ws_btn_import_legacy"):
                        pools = [{"name": "Pool-1 (legacy)", "cols": ws_cfg["text_cols"], "enabled": True}]
                        ws_cfg["text_pools"] = pools
                        save_workspace(ws_name, ws_cfg)
                        st.success("Imported legacy text_cols as Pool-1.")

            # Show existing pools
            if pools:
                for idx, pool in enumerate(pools):
                    with st.expander(f"Pool #{idx+1}: {pool.get('name','(unnamed)')}", expanded=False):
                        p_name = st.text_input("Pool name", value=pool.get("name",""), key=f"ws_pool_name_{idx}")
                        p_cols = st.multiselect("Columns to concatenate (order matters)", options=list(df_ws.columns), default=[c for c in pool.get("cols", []) if c in df_ws.columns], key=f"ws_pool_cols_{idx}")
                        p_enabled = st.checkbox("Enabled", value=bool(pool.get("enabled", True)), key=f"ws_pool_enabled_{idx}")
                        c_upd1, c_upd2, c_upd3 = st.columns([1,1,2])
                        with c_upd1:
                            if st.button("Update Pool", key=f"ws_btn_update_pool_{idx}"):
                                pools[idx] = {"name": (p_name or f"Pool-{idx+1}").strip(), "cols": p_cols, "enabled": p_enabled}
                                ws_cfg["text_pools"] = pools
                                save_workspace(ws_name, ws_cfg)
                                st.success("Pool updated.")
                        with c_upd2:
                            if st.button("Delete Pool", key=f"ws_btn_delete_pool_{idx}"):
                                pools.pop(idx)
                                ws_cfg["text_pools"] = pools
                                save_workspace(ws_name, ws_cfg)
                                st.success("Pool deleted.")
                        with c_upd3:
                            st.caption("Tip: Use meaningful names, e.g., 'Title+Abstract' or 'Claims+Desc'.")

            with st.expander("Add a new pool", expanded=True):
                new_pool_name = st.text_input("New pool name", value="Pool-1" if not pools else f"Pool-{len(pools)+1}", key="ws_new_pool_name")
                new_pool_cols = st.multiselect("Columns to concatenate (in order)", options=list(df_ws.columns), default=[], key="ws_new_pool_cols")
                new_pool_enabled = st.checkbox("Enabled (on by default)", value=True, key="ws_new_pool_enabled")
                if st.button("Add Pool", key="ws_btn_add_pool"):
                    pools.append({"name": (new_pool_name or f"Pool-{len(pools)+1}").strip(), "cols": new_pool_cols, "enabled": new_pool_enabled})
                    ws_cfg["text_pools"] = pools
                    save_workspace(ws_name, ws_cfg)
                    st.success(f"Added pool '{new_pool_name or f'Pool-{len(pools)}'}'.")

            col_ctrl1, col_ctrl2 = st.columns([1,1])
            with col_ctrl1:
                if st.button("Enable all pools", key="ws_btn_enable_all"):
                    for p in pools: p["enabled"] = True
                    ws_cfg["text_pools"] = pools; save_workspace(ws_name, ws_cfg); st.success("All pools enabled.")
            with col_ctrl2:
                if st.button("Disable all pools", key="ws_btn_disable_all"):
                    for p in pools: p["enabled"] = False
                    ws_cfg["text_pools"] = pools; save_workspace(ws_name, ws_cfg); st.success("All pools disabled.")

            enabled_pools = [p for p in pools if p.get("enabled") and p.get("cols")]
            
            # ---------- Template Configuration (Admin) ----------
            with st.expander("Template Configuration (Publish to Users)", expanded=False):
                t_is_tmpl = st.checkbox("Publish as Template", value=ws_cfg.get("is_template", False))
                t_name = st.text_input("Template Name", value=ws_cfg.get("template_name", ""))
                
                st.caption("Default settings for users:")
                t_repos = st.multiselect("Default Repositories", options=list_repos(), default=ws_cfg.get("default_repos", []))
                t_taxo = st.selectbox("Default Taxonomy", options=["(none)"] + list_taxonomies(), index=0 if ws_cfg.get("default_taxonomy") == "(none)" else (["(none)"] + list_taxonomies()).index(ws_cfg.get("default_taxonomy")) if ws_cfg.get("default_taxonomy") in ["(none)"] + list_taxonomies() else 0)
                t_thr = st.slider("Default Threshold", 0.0, 1.0, float(ws_cfg.get("default_threshold", 0.6)), 0.01)
                t_topk = st.number_input("Default Top-K", 1, 100, int(ws_cfg.get("default_top_k", 20)))
                
                if st.button("Save Template Settings"):
                    ws_cfg["is_template"] = t_is_tmpl
                    ws_cfg["template_name"] = t_name
                    ws_cfg["default_repos"] = t_repos
                    ws_cfg["default_taxonomy"] = t_taxo
                    ws_cfg["default_threshold"] = t_thr
                    ws_cfg["default_top_k"] = t_topk
                    save_workspace(ws_name, ws_cfg)
                    st.success("Template settings saved.")

            # ---------- Operations: Select repos/taxonomy and run ----------
            st.markdown("---")
            st.markdown("### Run: Semantic Scoring / Matching (per enabled pool)")

            repos_list = list_repos()
            # Default to template defaults if available and not set
            def_repos = ws_cfg.get("default_repos", []) if ws_cfg.get("default_repos") else repos_list[:1]
            sel_repos = st.multiselect("Select repository/repositories to score against", options=repos_list, default=def_repos, key="ws_repos")

            taxos = list_taxonomies()
            def_taxo_idx = 0
            if ws_cfg.get("default_taxonomy") and ws_cfg.get("default_taxonomy") in taxos:
                def_taxo_idx = (["(none)"] + taxos).index(ws_cfg.get("default_taxonomy"))
            
            sel_taxo = st.selectbox("(Optional) Also map to a taxonomy", options=["(none)"] + taxos, index=def_taxo_idx, key="ws_taxo")

            top_k = st.number_input("Top-K per patent (repo chunks, internal expand only)", 1, 50, int(ws_cfg.get("default_top_k", top_k_default)), key="ws_topk")
            thr = st.slider("Similarity threshold (repo chunk must meet to be considered)", 0.0, 1.0, float(ws_cfg.get("default_threshold", threshold_default)), 0.01, key="ws_thr")


            # Pagination controls
            pg_c1, pg_c2, pg_c3 = st.columns([1,1,1])
            with pg_c1:
                page_size = st.number_input("Rows per page", 10, 200, PAGE_SIZE_DEFAULT, 5, key="ws_page_size")
            with pg_c2:
                page_num = st.number_input("Page # (combined view)", 1, 100000, 1, 1, key="ws_page_num")
            with pg_c3:
                show_full = st.checkbox("Show full best-chunk text (heavy)", value=False, key="ws_show_full")

            # Dynamic filter builder — based on dataset columns
            st.markdown("#### Filters (from dataset columns)")
            filter_cols = st.multiselect("Choose columns to filter by", options=list(df_ws.columns), default=[], key="ws_filter_cols")
            active_filters: Dict[str, Any] = {}
            for c in filter_cols:
                col_series = df_ws[c]
                if pd.api.types.is_numeric_dtype(col_series):
                    try:
                        mn, mx = float(np.nanmin(col_series.astype(float))), float(np.nanmax(col_series.astype(float)))
                    except Exception:
                        mn, mx = 0.0, 0.0
                    f_min, f_max = st.slider(f"{c} range", mn, mx, (mn, mx), key=f"ws_filter_range_{c}")
                    active_filters[c] = (f_min, f_max)
                else:
                    uniq = sorted([str(u) for u in col_series.dropna().astype(str).unique().tolist()])[:200]
                    chosen = st.multiselect(f"{c} values", options=uniq, default=[], key=f"ws_filter_vals_{c}")
                    if chosen:
                        active_filters[c] = set(chosen)

            def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
                if not active_filters:
                    return df
                out = df.copy()
                for c, val in active_filters.items():
                    if isinstance(val, tuple) and len(val) == 2:
                        lo, hi = val
                        with np.errstate(all='ignore'):
                            out = out[(pd.to_numeric(out[c], errors="coerce") >= lo) & (pd.to_numeric(out[c], errors="coerce") <= hi)]
                    elif isinstance(val, set):
                        out = out[out[c].astype(str).isin(val)]
                return out

            run_now = st.button("Run semantic scoring/matching for all enabled pools and save run", key="ws_btn_run")

            if run_now:
                if not id_col:
                    st.error("Select and save a valid ID column."); st.stop()
                if not enabled_pools:
                    st.error("Define at least one enabled pool with columns."); st.stop()
                if not sel_repos and sel_taxo == "(none)":
                    st.error("Select at least one repository or a taxonomy."); st.stop()

                df_filtered = apply_filters(df_ws)
                if df_filtered.empty:
                    st.warning("After filtering, no rows remain."); st.stop()

                # Optional taxonomy load
                taxo_pack = None
                if sel_taxo != "(none)":
                    taxo_df, taxo_emb, taxo_cfg = load_taxonomy(sel_taxo)
                    if taxo_emb.size == 0 or taxo_df.empty:
                        st.error("Selected taxonomy has no embeddings/nodes."); st.stop()
                    if taxo_cfg.get("embedding_model") and taxo_cfg["embedding_model"] != model_name:
                        st.error(f"Taxonomy locked to model '{taxo_cfg['embedding_model']}', but you selected '{model_name}'."); st.stop()
                    taxo_pack = (taxo_df, taxo_emb, taxo_cfg)

                # Repo cache NOT needed here anymore, handled in function
                
                try:
                    run_id, combined_df, rows_by_pool = run_workspace_analysis(
                        ws_name=ws_name,
                        df=df_filtered,
                        id_col=id_col,
                        pools=enabled_pools,
                        repos=sel_repos,
                        taxo=sel_taxo,
                        model_name=model_name,
                        threshold=thr,
                        top_k=top_k,
                        batch_size=batch_size,
                        filters=active_filters
                    )
                    st.success(f"Run {run_id} saved in workspace.")
                    st.session_state["__last_run_id__"] = run_id
                except Exception as e:
                    st.error(f"Run failed: {e}")


                # --- Immediate views + export ---
                st.markdown("### Combined Results (all pools)")
                total = len(combined_df)
                if total == 0:
                    st.info("No results found across pools (check threshold or repositories).")
                else:
                    max_page = max(1, int(np.ceil(total / page_size)))
                    page_num_local = min(page_num, max_page)
                    start = (page_num_local - 1) * page_size
                    end = min(total, start + page_size)
                    st.caption(f"Showing rows {start+1} to {end} of {total} (Run {run_id})")
                    st.dataframe(combined_df.iloc[start:end], use_container_width=True)

                    csv_buf_all = io.StringIO(); combined_df.to_csv(csv_buf_all, index=False)
                    st.download_button(
                        "Download combined results (CSV)",
                        data=csv_buf_all.getvalue().encode("utf-8"),
                        file_name=f"workspace_{ws_name}_{run_id}_combined.csv",
                        mime="text/csv",
                        key=f"dl_ws_combined_{ws_name}_{run_id}"
                    )

                # Per-pool exports
                st.markdown("### Per-Pool Tables & Exports")
                for p_name, rows in rows_by_pool.items():
                    dfp = pd.DataFrame(rows)
                    st.markdown(f"**Pool: {p_name}** — Rows: {len(dfp)}")
                    st.dataframe(dfp.head(50), use_container_width=True)
                    b = io.StringIO(); dfp.to_csv(b, index=False)
                    st.download_button(
                        f"Download {p_name} (CSV)",
                        data=b.getvalue().encode("utf-8"),
                        file_name=f"workspace_{ws_name}_{run_id}_{_safe_pool_tag(p_name)}.csv",
                        mime="text/csv",
                        key=f"dl_ws_pool_{_safe_pool_tag(p_name)}_{run_id}"
                    )

                st.session_state["__last_run_id__"] = run_id

            # ---------- View runs and compare ----------
            st.markdown("---")
            st.markdown("### View/Compare Saved Runs")
            runs = list_workspace_runs(ws_name)
            if not runs:
                st.info("No saved runs yet.")
            else:
                # Open a run
                sel_run = st.selectbox("Open a run", options=[""] + runs, key="ws_open_run")
                if sel_run:
                    run_obj = load_workspace_run(ws_name, sel_run)
                    rows_by_pool = run_obj.get("rows_by_pool", {})
                    # Build combined on the fly
                    combined_rows = []
                    for p_name, rows in rows_by_pool.items():
                        for r in rows:
                            combined_rows.append(r)
                    df_combined = pd.DataFrame(combined_rows)

                    view_mode = st.radio("View mode", ["Combined", "Per Pool"], index=0, horizontal=True, key="ws_view_mode")
                    sort_by = st.selectbox("Sort by", options=["BestScore","PatentID","Pool"], index=0, key="ws_view_sort")
                    asc = st.checkbox("Ascending", value=False, key="ws_view_asc")

                    if view_mode == "Combined":
                        dfv = df_combined.copy()
                        if not dfv.empty:
                            if sort_by in dfv.columns:
                                dfv = dfv.sort_values(by=[sort_by], ascending=asc)
                            total = len(dfv)
                            max_page = max(1, int(np.ceil(total / page_size)))
                            page_num_view = min(page_num, max_page)
                            start = (page_num_view - 1) * page_size
                            end = min(total, start + page_size)
                            st.caption(f"Showing rows {start+1} to {end} of {total}")
                            st.dataframe(dfv.iloc[start:end], use_container_width=True)
                            exp_buf = io.StringIO(); dfv.to_csv(exp_buf, index=False)
                            st.download_button(
                                "Download current combined view (CSV)",
                                data=exp_buf.getvalue().encode("utf-8"),
                                file_name=f"workspace_{ws_name}_{sel_run}_combined_view.csv",
                                mime="text/csv",
                                key="ws_dl_view_combined"
                            )
                        else:
                            st.info("No rows in combined view.")
                    else:
                        pool_names = list(rows_by_pool.keys())
                        if not pool_names:
                            st.info("Run has no pools stored.")
                        else:
                            sel_pool_view = st.selectbox("Select pool", options=pool_names, key="ws_sel_pool_view")
                            dfp = pd.DataFrame(rows_by_pool.get(sel_pool_view, []))
                            if not dfp.empty:
                                if sort_by in dfp.columns:
                                    dfp = dfp.sort_values(by=[sort_by], ascending=asc)
                                total = len(dfp)
                                max_page = max(1, int(np.ceil(total / page_size)))
                                page_num_view = min(page_num, max_page)
                                start = (page_num_view - 1) * page_size
                                end = min(total, start + page_size)
                                st.caption(f"Showing rows {start+1} to {end} of {total}")
                                st.dataframe(dfp.iloc[start:end], use_container_width=True)
                                exp_buf = io.StringIO(); dfp.to_csv(exp_buf, index=False)
                                st.download_button(
                                    "Download current pool view (CSV)",
                                    data=exp_buf.getvalue().encode("utf-8"),
                                    file_name=f"workspace_{ws_name}_{sel_run}_{_safe_pool_tag(sel_pool_view)}_view.csv",
                                    mime="text/csv",
                                    key="ws_dl_view_pool"
                                )
                            else:
                                st.info("Selected pool has no rows.")

                # Compare two runs per pool
                st.markdown("#### Compare two runs (per pool)")
                c_run1, c_run2 = st.columns(2)
                with c_run1:
                    run1 = st.selectbox("Run A", options=[""] + runs, key="ws_cmp_run1")
                with c_run2:
                    run2 = st.selectbox("Run B", options=[""] + runs, key="ws_cmp_run2")

                if run1 and run2 and run1 != run2:
                    A = load_workspace_run(ws_name, run1)
                    B = load_workspace_run(ws_name, run2)
                    pools_A = set((A.get("rows_by_pool") or {}).keys())
                    pools_B = set((B.get("rows_by_pool") or {}).keys())
                    common_pools = sorted(list(pools_A & pools_B))
                    if not common_pools:
                        st.info("The two runs share no common pool names.")
                    else:
                        sel_pool_cmp = st.selectbox("Pool to compare", options=common_pools, key="ws_cmp_pool")
                        dfA = pd.DataFrame((A.get("rows_by_pool") or {}).get(sel_pool_cmp, []))
                        dfB = pd.DataFrame((B.get("rows_by_pool") or {}).get(sel_pool_cmp, []))
                        idc = A.get("id_col") or "PatentID"
                        if not dfA.empty and not dfB.empty and idc in dfA.columns and idc in dfB.columns:
                            merged = dfA[[idc, "BestScore", "BestRepo"]].merge(
                                dfB[[idc, "BestScore", "BestRepo"]],
                                on=idc, how="outer", suffixes=("_A","_B")
                            )
                            merged["Delta"] = merged["BestScore_B"].fillna(0) - merged["BestScore_A"].fillna(0)
                            st.dataframe(merged.sort_values("Delta", ascending=False).head(200), use_container_width=True)
                            xbuf = io.StringIO(); merged.to_csv(xbuf, index=False)
                            st.download_button(
                                f"Download comparison (CSV) — {sel_pool_cmp}",
                                data=xbuf.getvalue().encode("utf-8"),
                                file_name=f"compare_{ws_name}_{run1}_vs_{run2}_{_safe_pool_tag(sel_pool_cmp)}.csv",
                                mime="text/csv",
                                key="ws_dl_cmp"
                            )
                        else:
                            st.info("Missing rows or ID column not present in one of the runs.")
        else:
            st.info("Upload and save a dataset to begin.")
