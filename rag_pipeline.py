"""
Giai đoạn 3: Pipeline hỏi đáp RAG với 2 hàm độc lập retrieve() và answer().
- Embedding: intfloat/multilingual-e5-small (CPU, tiền tố 'query: ', chuẩn hóa L2)
- Vector DB: FAISS IndexFlatIP (Cosine Similarity)
- LLM: Gemini API (google-genai, đọc GEMINI_API_KEY từ .env)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from sentence_transformers import SentenceTransformer

import config

# Đảm bảo in tiếng Việt không lỗi mã hóa trên terminal Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# System Prompt ép LLM chỉ trả lời theo ngữ cảnh, gắn dẫn chứng đúng mẫu và từ chối khi thiếu thông tin
SYSTEM_PROMPT = f"""Bạn là trợ lý AI chuyên hỏi đáp tài liệu học tập và quy chế đào tạo bằng tiếng Việt.
Hãy tuân thủ NGHIÊM NGẶT các quy tắc sau:
1. CHỈ trả lời dựa trên các đoạn ngữ cảnh được cung cấp bên dưới. Tuyệt đối KHÔNG suy diễn, KHÔNG tự bổ sung và KHÔNG sử dụng kiến thức ngoài tài liệu.
2. BẮT BUỘC gắn dẫn chứng nguồn ngay cuối mỗi ý theo đúng mẫu [quychedaotao.pdf - Trang X] hoặc [quychetuyensinh.pdf - Trang X] (khớp chính xác tên tệp và số trang ghi ở tiêu đề từng đoạn ngữ cảnh).
3. Nếu các đoạn ngữ cảnh không chứa thông tin để trả lời câu hỏi, hãy trả lời ĐÚNG NGUYÊN VĂN câu sau và không giải thích gì thêm:
"{config.NO_INFO_RESPONSE}"
4. Trình bày ngắn gọn, rõ ràng, trung thực với đúng số liệu và nội dung trong tài liệu."""

# Cache mức module để tránh nạp lại mô hình và FAISS nhiều lần khi gọi CLI/evaluate
_EMBEDDER_CACHE: SentenceTransformer | None = None
_STORE_CACHE: dict[tuple[str, str], tuple[faiss.Index, list[dict]]] = {}


def load_embedder() -> SentenceTransformer:
    """Tải mô hình embedding E5 trên CPU (ưu tiên cache cục bộ, tự tải online nếu chưa có)."""
    try:
        return SentenceTransformer(
            config.EMBEDDING_MODEL,
            device=config.EMBEDDING_DEVICE,
            local_files_only=True,
        )
    except Exception:
        return SentenceTransformer(
            config.EMBEDDING_MODEL,
            device=config.EMBEDDING_DEVICE,
        )


def load_index_and_chunks(
    index_path: Path = config.FAISS_INDEX_PATH,
    chunks_path: Path = config.CHUNKS_PATH,
) -> tuple[faiss.Index, list[dict]]:
    """Đọc chỉ mục FAISS và metadata chunks từ đĩa."""
    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy chỉ mục tại {index_path} hoặc {chunks_path}. "
            "Hãy chạy `python ingest.py` trước."
        )

    index = faiss.read_index(str(index_path))
    with chunks_path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)
    return index, chunks


def _get_default_embedder() -> SentenceTransformer:
    global _EMBEDDER_CACHE
    if _EMBEDDER_CACHE is None:
        _EMBEDDER_CACHE = load_embedder()
    return _EMBEDDER_CACHE


def _get_store(
    index_path: Path = config.FAISS_INDEX_PATH,
    chunks_path: Path = config.CHUNKS_PATH,
) -> tuple[faiss.Index, list[dict]]:
    key = (str(index_path.resolve()), str(chunks_path.resolve()))
    if key not in _STORE_CACHE:
        _STORE_CACHE[key] = load_index_and_chunks(index_path, chunks_path)
    return _STORE_CACHE[key]


def _create_gemini_client() -> genai.Client:
    """Nạp GEMINI_API_KEY từ file .env ở thư mục gốc và khởi tạo client google-genai."""
    load_dotenv(dotenv_path=config.BASE_DIR / ".env", override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "Chưa cấu hình GEMINI_API_KEY hợp lệ. "
            "Hãy kiểm tra lại biến GEMINI_API_KEY trong tệp `.env` ở thư mục gốc dự án."
        )
    return genai.Client(api_key=api_key)


def retrieve(
    query: str,
    top_k: int = config.TOP_K,
    *,
    embedder: SentenceTransformer | None = None,
    index: faiss.Index | None = None,
    chunks: list[dict] | None = None,
    index_path: Path = config.FAISS_INDEX_PATH,
    chunks_path: Path = config.CHUNKS_PATH,
) -> list[dict]:
    """
    Truy hồi top-k đoạn văn bản liên quan nhất bằng FAISS IndexFlatIP (Cosine Similarity).
    Trả về danh sách dict gồm: rank, chunk_id, file_name, page_label, score, text.
    """
    clean_query = query.strip()
    if not clean_query:
        return []

    model = embedder if embedder is not None else _get_default_embedder()
    if index is None or chunks is None:
        index, chunks = _get_store(index_path, chunks_path)

    k = max(1, min(int(top_k), index.ntotal))

    # Gắn tiền tố 'query: ' bắt buộc của họ mô hình E5 và chuẩn hóa L2
    prefixed_query = f"{config.E5_QUERY_PREFIX}{clean_query}"
    query_vec = model.encode(
        [prefixed_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_vec = np.asarray(query_vec, dtype=np.float32)
    faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, k)

    results: list[dict] = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = chunks[idx]
        results.append(
            {
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "file_name": chunk["file_name"],
                "page_label": str(chunk["page_label"]),
                "score": float(score),
                "text": chunk["text"],
            }
        )
    return results


def format_context(sources: list[dict]) -> str:
    """Định dạng các đoạn ngữ cảnh theo đúng mẫu `[Tên_file - Trang X]\\n<nội dung>`."""
    blocks = [
        f"[{src['file_name']} - Trang {src['page_label']}]\n{src['text']}"
        for src in sources
    ]
    return "\n\n---\n\n".join(blocks)


def answer(
    query: str,
    top_k: int = config.TOP_K,
    *,
    embedder: SentenceTransformer | None = None,
    index: faiss.Index | None = None,
    chunks: list[dict] | None = None,
    index_path: Path = config.FAISS_INDEX_PATH,
    chunks_path: Path = config.CHUNKS_PATH,
    llm_model: str = config.LLM_MODEL,
) -> dict:
    """
    Truy hồi top-k đoạn nguồn và gọi Gemini API sinh câu trả lời có dẫn chứng.
    Trả về dict gồm: question, answer, sources.
    """
    sources = retrieve(
        query,
        top_k=top_k,
        embedder=embedder,
        index=index,
        chunks=chunks,
        index_path=index_path,
        chunks_path=chunks_path,
    )

    if not sources:
        return {
            "question": query,
            "answer": config.NO_INFO_RESPONSE,
            "sources": [],
        }

    context_text = format_context(sources)
    user_prompt = (
        f"NGỮ CẢNH TÀI LIỆU:\n{context_text}\n\n"
        f"CÂU HỎI: {query.strip()}\n\n"
        "TRẢ LỜI:"
    )

    client = _create_gemini_client()
    try:
        response = client.models.generate_content(
            model=llm_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=config.LLM_TEMPERATURE,
            ),
        )
        answer_text = (response.text or "").strip() or config.NO_INFO_RESPONSE
    except genai_errors.APIError as exc:
        err_msg = str(exc)
        status_code = getattr(exc, "code", None)
        if status_code in (400, 401, 403) and any(
            kw in err_msg.upper()
            for kw in ("API_KEY", "API KEY", "PERMISSION", "UNAUTHENTICATED", "INVALID")
        ):
            raise RuntimeError(
                "Lỗi xác thực Gemini API! Vui lòng kiểm tra lại giá trị GEMINI_API_KEY "
                "trong tệp `.env` ở thư mục gốc dự án (đảm bảo khóa còn hiệu lực và không dư khoảng trắng)."
            ) from exc
        raise RuntimeError(
            f"Lỗi khi gọi Gemini API (model={llm_model}, code={status_code}): {err_msg}"
        ) from exc

    return {
        "question": query,
        "answer": answer_text,
        "sources": sources,
    }


def _run_cli_demo() -> None:
    """Chạy kiểm thử 3 câu hỏi mẫu (2 trong tài liệu, 1 ngoài tài liệu) phục vụ mục 4.3–4.4."""
    demo_questions = [
        "Khối lượng học tập tối thiểu và tối đa sinh viên phải đăng ký trong mỗi học kỳ chính là bao nhiêu tín chỉ?",
        "Thí sinh được đăng ký tối đa bao nhiêu nguyện vọng xét tuyển đại học và ngành đào tạo giáo viên có quy định gì?",
        "Mức học phí một tín chỉ ngành Công nghệ thông tin tại Trường Đại học Công nghiệp Hà Nội năm học 2026 là bao nhiêu tiền?",
    ]

    if len(sys.argv) > 1:
        demo_questions = [" ".join(sys.argv[1:])]

    print(
        f"=== KIỂM THỬ PIPELINE RAG (Embedding: {config.EMBEDDING_MODEL} | "
        f"LLM: {config.LLM_MODEL} | top_k={config.TOP_K}) ==="
    )

    for idx, question in enumerate(demo_questions, start=1):
        print(f"\n{'=' * 80}")
        print(f"CÂU HỎI {idx}: {question}")
        print("-" * 80)

        result = answer(question, top_k=config.TOP_K)

        print("Top-3 đoạn truy hồi:")
        for src in result["sources"][:3]:
            print(
                f"  #{src['rank']}: {src['file_name']} | Trang {src['page_label']} "
                f"| score = {src['score']:.4f} | chunk_id = {src['chunk_id']}"
            )

        print("\nCâu trả lời của LLM:")
        print(result["answer"])


if __name__ == "__main__":
    try:
        _run_cli_demo()
    except RuntimeError as err:
        print(f"\n[LỖI] {err}", file=sys.stderr)
        sys.exit(1)
