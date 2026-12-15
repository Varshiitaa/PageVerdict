import os
import shutil
import sys
import threading
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import fitz

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from analyzer import GenericPDFAnalyzer

app = FastAPI(title="PageVerdict Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_WRITABLE_DIR = "/tmp" if os.environ.get("VERCEL") else "."
UPLOAD_DIR = os.path.abspath(os.path.join(BASE_WRITABLE_DIR, "uploads"))
CACHE_DIR = os.path.join(UPLOAD_DIR, "cache")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

render_lock = threading.Lock()
active_analyzer: Optional[GenericPDFAnalyzer] = None
active_pdf_path: Optional[str] = None


class QueryRequest(BaseModel):
    question: str

class LoadPackageRequest(BaseModel):
    package_id: str



def _ensure_active_analyzer():
    global active_analyzer, active_pdf_path
    if active_analyzer is not None:
        return active_analyzer
    state_file = os.path.join(BASE_WRITABLE_DIR, "active_pdf_path.txt")
    candidate = None
    if os.path.exists(state_file):
        with open(state_file, "r", encoding="utf-8") as sf:
            p = sf.read().strip()
            if p and os.path.exists(p):
                candidate = p
    if not candidate:
        fallback = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", "sample_bank_doc", "package.pdf")
        if os.path.exists(fallback):
            candidate = fallback
    if candidate:
        active_pdf_path = candidate
        active_analyzer = GenericPDFAnalyzer(
            active_pdf_path,
            api_key=os.environ.get("GROQ_API_KEY"),
            gemini_key=os.environ.get("GEMINI_API_KEY"),
            openai_key=os.environ.get("OPENAI_API_KEY"),
        )
    return active_analyzer


def _apply_keys(
    analyzer: GenericPDFAnalyzer,
    groq_key: Optional[str],
    gemini_key: Optional[str],
    openai_key: Optional[str],
):
    analyzer.update_keys(
        groq_key=groq_key,
        gemini_key=gemini_key,
        openai_key=openai_key,
    )


@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "PageVerdict Backend"}


@app.get("/api/packages")
def list_available_packages():
    """List all pre-indexed loan packages for 1-click zero-latency loading."""
    import glob
    local_dataset = r"C:\Users\chauh\Downloads\Bank\loan-packages-dataset-final"
    samples_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
    base_dir = local_dataset if os.path.exists(local_dataset) else samples_dir
    pkgs = sorted(glob.glob(os.path.join(base_dir, "*")))
    results = []
    for p in pkgs:
        pid = os.path.basename(p)
        pdf_path = os.path.join(p, "package.pdf")
        if os.path.exists(pdf_path):
            size_mb = os.path.getsize(pdf_path) / (1024 * 1024)
            results.append({
                "package_id": pid,
                "label": f"{pid} ({size_mb:.1f} MB)",
                "size_mb": round(size_mb, 1)
            })
    return {"packages": results}


@app.post("/api/load-package")
def load_existing_package(
    request: LoadPackageRequest,
    x_api_key: Optional[str] = Header(None),
    x_gemini_key: Optional[str] = Header(None),
    x_openai_key: Optional[str] = Header(None),
):
    """Direct instant load of an existing package without browser re-upload delay."""
    global active_analyzer, active_pdf_path
    local_dataset = r"C:\Users\chauh\Downloads\Bank\loan-packages-dataset-final"
    samples_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
    base_dir = local_dataset if os.path.exists(local_dataset) else samples_dir
    pkg_dir = os.path.join(base_dir, request.package_id)
    pdf_path = os.path.join(pkg_dir, "package.pdf")

    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail=f"Package {request.package_id} not found")

    active_pdf_path = os.path.abspath(pdf_path)
    pdf_name = request.package_id
    file_cache_dir = os.path.join(CACHE_DIR, pdf_name)
    os.makedirs(file_cache_dir, exist_ok=True)

    active_analyzer = GenericPDFAnalyzer(
        active_pdf_path,
        api_key=os.environ.get("GROQ_API_KEY") or x_api_key,
        gemini_key=os.environ.get("GEMINI_API_KEY") or x_gemini_key,
        openai_key=os.environ.get("OPENAI_API_KEY") or x_openai_key,
    )
    return active_analyzer.get_summary()


@app.post("/api/upload")
async def upload_pdf(
    files: List[UploadFile] = File(...),
    x_api_key: Optional[str] = Header(None),
    x_gemini_key: Optional[str] = Header(None),
    x_openai_key: Optional[str] = Header(None),
):
    """Support single or multiple PDF file uploads by merging them seamlessly into a package."""
    global active_analyzer, active_pdf_path

    valid_files = [
        f for f in files 
        if f.filename and f.filename.lower().endswith(".pdf") and not os.path.basename(f.filename).startswith("._")
    ]

    if not valid_files:
        raise HTTPException(status_code=400, detail="No valid PDF files provided")

    try:
        if len(valid_files) == 1:
            single_f = valid_files[0]
            file_path = os.path.abspath(os.path.join(UPLOAD_DIR, single_f.filename))
            file_bytes = await single_f.read()
            with open(file_path, "wb") as buffer:
                buffer.write(file_bytes)
            active_pdf_path = file_path
        else:
            # Merge multiple files into a combined package PDF
            merged_doc = fitz.open()
            for f in valid_files:
                f_bytes = await f.read()
                sub_doc = fitz.open(stream=f_bytes, filetype="pdf")
                merged_doc.insert_pdf(sub_doc)
                sub_doc.close()

            merged_filename = f"combined_package_{len(valid_files)}_files.pdf"
            file_path = os.path.abspath(os.path.join(UPLOAD_DIR, merged_filename))
            merged_doc.save(file_path)
            merged_doc.close()
            active_pdf_path = file_path

        pdf_name = os.path.splitext(os.path.basename(active_pdf_path))[0]
        file_cache_dir = os.path.join(CACHE_DIR, pdf_name)
        if os.path.exists(file_cache_dir):
            shutil.rmtree(file_cache_dir)
        os.makedirs(file_cache_dir, exist_ok=True)

        active_analyzer = GenericPDFAnalyzer(
            active_pdf_path,
            api_key=os.environ.get("GROQ_API_KEY") or x_api_key,
            gemini_key=os.environ.get("GEMINI_API_KEY") or x_gemini_key,
            openai_key=os.environ.get("OPENAI_API_KEY") or x_openai_key,
        )
        return active_analyzer.get_summary()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.get("/api/summary")
def get_summary(
    x_api_key: Optional[str] = Header(None),
    x_gemini_key: Optional[str] = Header(None),
    x_openai_key: Optional[str] = Header(None),
):
    global active_analyzer
    active_analyzer = _ensure_active_analyzer()
    if not active_analyzer:
        raise HTTPException(status_code=400, detail="No active document uploaded")

    _apply_keys(active_analyzer, x_api_key, x_gemini_key, x_openai_key)
    return active_analyzer.get_summary()


@app.get("/api/evidence")
def get_evidence(page: Optional[int] = None):
    global active_analyzer
    active_analyzer = _ensure_active_analyzer()
    if not active_analyzer:
        raise HTTPException(status_code=400, detail="No active document uploaded")
    return {"evidence": active_analyzer.get_evidence(page)}


@app.post("/api/query")
def query_document(
    request: QueryRequest,
    x_api_key: Optional[str] = Header(None),
    x_gemini_key: Optional[str] = Header(None),
    x_openai_key: Optional[str] = Header(None),
):
    global active_analyzer
    active_analyzer = _ensure_active_analyzer()
    if not active_analyzer:
        raise HTTPException(status_code=400, detail="No active document uploaded")

    try:
        groq_key = os.environ.get("GROQ_API_KEY") or x_api_key
        gemini_key = os.environ.get("GEMINI_API_KEY") or x_gemini_key
        openai_key = os.environ.get("OPENAI_API_KEY") or x_openai_key
        _apply_keys(active_analyzer, groq_key, gemini_key, openai_key)
        return active_analyzer.answer_question(request.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/page/{page_index}/render")
def render_pdf_page(page_index: int):
    global active_pdf_path
    if not active_pdf_path or not os.path.exists(active_pdf_path):
        _ensure_active_analyzer()
    if not active_pdf_path or not os.path.exists(active_pdf_path):
        raise HTTPException(status_code=400, detail="No active document uploaded")

    pdf_name = os.path.splitext(os.path.basename(active_pdf_path))[0]
    file_cache_dir = os.path.join(CACHE_DIR, pdf_name)
    os.makedirs(file_cache_dir, exist_ok=True)
    cache_file_path = os.path.join(file_cache_dir, f"page_{page_index}.png")

    if os.path.exists(cache_file_path):
        return FileResponse(cache_file_path, media_type="image/png")

    with render_lock:
        if os.path.exists(cache_file_path):
            return FileResponse(cache_file_path, media_type="image/png")

        try:
            from extractors import page_to_png_bytes

            png_data = page_to_png_bytes(active_pdf_path, page_index, dpi=150)
            if not png_data:
                raise HTTPException(status_code=404, detail="Page index out of bounds")

            with open(cache_file_path, "wb") as f:
                f.write(png_data)

            return FileResponse(cache_file_path, media_type="image/png")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Render error: {str(e)}")


# Serve built React frontend in production / single-port mode
FRONTEND_DIST = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
if os.path.exists(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
