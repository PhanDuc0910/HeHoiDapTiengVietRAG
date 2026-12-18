"""
Giai đoạn 4: Đánh giá định lượng hệ thống RAG trên bộ kiểm thử eval/test_set.json (40 câu)
và thực nghiệm so sánh Recall@k giữa 2 cấu hình CHUNK_SIZE (300/60 vs 500/100).

Đầu ra phục vụ Chương 5 báo cáo:
- outputs/eval_details.csv      : Chi tiết từng câu hỏi (40 câu) trên cấu hình mặc định (500/100)
- outputs/eval_summary.csv      : Bảng tổng hợp các chỉ số đánh giá & so sánh 2 cấu hình
- outputs/recall_comparison.png : Biểu đồ cột so sánh Recall@1, Recall@3, Recall@5
"""

from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import faiss
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Backend không cần cửa sổ GUI để xuất PNG ổn định
import matplotlib.pyplot as plt

import config
import ingest
import rag_pipeline

# Đảm bảo in tiếng Việt không lỗi mã hóa trên terminal Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Định dạng trích dẫn chuẩn bắt buộc: [tên_file.pdf - Trang X]
CITATION_PATTERN = re.compile(
    r"\[([^\[\]]+?\.(?:pdf|docx))\s*-\s*Trang\s*(\d+)\]",
    re.IGNORECASE,
)

# Các cụm từ thể hiện mô hình từ chối trả lời khi không có thông tin trong tài liệu
REFUSAL_PHRASES = (
    "không tìm thấy",
    "không có thông tin",
    "không được đề cập",
    "không đề cập",
    "không chứa thông tin",
    "tài liệu không nêu",
    "tài liệu không quy định",
)

# Nghỉ giữa các lần gọi Gemini API để tránh vượt giới hạn tốc độ (RPM) gói miễn phí
API_DELAY_SECONDS = 2.0
MAX_API_RETRIES = 4


def normalize_for_match(text: str) -> str:
    """Chuẩn hóa chuỗi tiếng Việt để so khớp từ khóa ổn định (NFC, viết thường, số 06 -> 6, dấu thập phân)."""
    text = unicodedata.normalize("NFC", text or "").lower()
    # Chuẩn hóa dấu phẩy/chấm thập phân giữa các chữ số: 3,60 -> 3.60
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)
    # Chuẩn hóa số có số 0 đứng đầu (02 -> 2, 05 -> 5, 06 -> 6), giữ nguyên 0.xx
    text = re.sub(r"\b0+(\d+)\b", r"\1", text)
    # Gộp khoảng trắng thừa
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_citations(answer_text: str) -> list[tuple[str, str]]:
    """Trích xuất toàn bộ nguồn trích dẫn dạng [tên_file - Trang X] trong câu trả lời."""
    matches = CITATION_PATTERN.findall(answer_text or "")
    return [(fname.strip(), page.strip()) for fname, page in matches]


def is_refusal_answer(answer_text: str) -> bool:
    """Kiểm tra câu trả lời có từ chối rõ ràng do không có thông tin trong tài liệu hay không."""
    norm = normalize_for_match(answer_text)
    return any(phrase in norm for phrase in REFUSAL_PHRASES)


def check_keyword_match(
    answer_text: str, keywords: list[str], is_out_of_doc: bool
) -> bool:
    """
    Kiểm tra khớp từ khóa đáp án:
    - Nhóm out_of_doc: đúng khi câu trả lời từ chối rõ ràng (chứa 'không tìm thấy' hoặc cụm từ chối).
    - Nhóm in_doc: đúng khi không từ chối và khớp >= 50% số từ khóa chuẩn hóa duy nhất.
    """
    if is_out_of_doc:
        return is_refusal_answer(answer_text)

    if is_refusal_answer(answer_text) or not keywords:
        return False

    norm_ans = normalize_for_match(answer_text)
    # Khử trùng lặp các biến thể số tương đương sau chuẩn hóa (ví dụ '06 năm' và '6 năm')
    unique_norm_kws = list(dict.fromkeys(normalize_for_match(kw) for kw in keywords if kw.strip()))
    if not unique_norm_kws:
        return False

    matched = sum(1 for kw in unique_norm_kws if kw in norm_ans)
    return (matched / len(unique_norm_kws)) >= 0.5


def check_retrieval_hit(
    sources: list[dict], expected_file: str | None, expected_page: str | None, k: int
) -> bool:
    """Kiểm tra (expected_file, expected_page) có xuất hiện trong top-k kết quả truy hồi hay không."""
    if not expected_file or expected_page is None:
        return False
    target_file = expected_file.strip().lower()
    target_page = str(expected_page).strip()
    for src in sources[:k]:
        if (
            src["file_name"].strip().lower() == target_file
            and str(src["page_label"]).strip() == target_page
        ):
            return True
    return False


def format_top5_sources(sources: list[dict]) -> str:
    """Định dạng danh sách top-5 nguồn thành chuỗi gọn để ghi vào eval_details.csv."""
    return " ; ".join(
        f"#{s['rank']} {s['file_name']} - Trang {s['page_label']} ({s['score']:.4f})"
        for s in sources[:5]
    )


def call_answer_with_retry(
    question: str,
    top_k: int,
    embedder,
    index: faiss.Index,
    chunks: list[dict],
) -> dict:
    """Gọi rag_pipeline.answer() kèm cơ chế retry khi gặp giới hạn tốc độ (429 / RESOURCE_EXHAUSTED)."""
    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            return rag_pipeline.answer(
                question,
                top_k=top_k,
                embedder=embedder,
                index=index,
                chunks=chunks,
            )
        except RuntimeError as exc:
            err_upper = str(exc).upper()
            is_rate_limit = any(
                token in err_upper
                for token in ("429", "RESOURCE_EXHAUSTED", "RATE", "QUOTA", "503", "UNAVAILABLE")
            )
            if is_rate_limit and attempt < MAX_API_RETRIES:
                wait_sec = 15 * attempt
                print(
                    f"      [Cảnh báo giới hạn API/tạm bận - lần {attempt}] "
                    f"Chờ {wait_sec}s rồi thử lại..."
                )
                time.sleep(wait_sec)
                continue
            raise


def build_in_memory_index(
    pages: list[dict],
    chunk_size: int,
    chunk_overlap: int,
    embedder,
) -> tuple[faiss.Index, list[dict]]:
    """Tạo chỉ mục FAISS tạm trong RAM cho cấu hình thử nghiệm (không ghi đè index_store/)."""
    chunks = ingest.split_into_chunks(
        pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_chars=config.MIN_CHUNK_CHARS,
    )
    passages = [f"{config.E5_PASSAGE_PREFIX}{c['text']}" for c in chunks]
    embeddings = embedder.encode(
        passages,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, chunks


def evaluate_retrieval_only(
    test_items: list[dict],
    embedder,
    index: faiss.Index,
    chunks: list[dict],
) -> dict[str, float]:
    """Đánh giá riêng khâu truy hồi (Recall@1, Recall@3, Recall@5) trên nhóm in_doc."""
    in_doc_items = [item for item in test_items if item["type"] == "in_doc"]
    hits_1, hits_3, hits_5 = [], [], []

    for item in in_doc_items:
        sources = rag_pipeline.retrieve(
            item["question"],
            top_k=5,
            embedder=embedder,
            index=index,
            chunks=chunks,
        )
        hits_1.append(
            check_retrieval_hit(sources, item.get("expected_file"), item.get("expected_page"), 1)
        )
        hits_3.append(
            check_retrieval_hit(sources, item.get("expected_file"), item.get("expected_page"), 3)
        )
        hits_5.append(
            check_retrieval_hit(sources, item.get("expected_file"), item.get("expected_page"), 5)
        )

    total = max(len(in_doc_items), 1)
    return {
        "recall@1": round(100.0 * sum(hits_1) / total, 2),
        "recall@3": round(100.0 * sum(hits_3) / total, 2),
        "recall@5": round(100.0 * sum(hits_5) / total, 2),
    }


def evaluate_full_pipeline(
    test_items: list[dict],
    embedder,
    index: faiss.Index,
    chunks: list[dict],
) -> tuple[pd.DataFrame, dict]:
    """Đánh giá đầy đủ cả truy hồi và sinh câu trả lời LLM trên toàn bộ 40 câu hỏi."""
    detail_rows: list[dict] = []
    total = len(test_items)

    in_doc_count = 0
    out_of_doc_count = 0
    hit1_count = 0
    hit3_count = 0
    hit5_count = 0
    valid_citation_count = 0
    citation_match_retrieved_count = 0
    keyword_match_in_doc_count = 0
    refusal_correct_count = 0
    suspected_hallucination_count = 0

    for idx, item in enumerate(test_items, start=1):
        qid = item["id"]
        qtype = item["type"]
        question = item["question"]
        expected_file = item.get("expected_file")
        expected_page = item.get("expected_page")
        expected_keywords = item.get("expected_answer_keywords") or []

        print(f"  [{idx:02d}/{total}] {qid} ({qtype}): {question[:72]}...")
        result = call_answer_with_retry(
            question,
            top_k=5,
            embedder=embedder,
            index=index,
            chunks=chunks,
        )
        answer_text = result["answer"]
        sources = result["sources"]

        top5_str = format_top5_sources(sources)
        retrieved_pairs = {
            (s["file_name"].strip().lower(), str(s["page_label"]).strip())
            for s in sources[:5]
        }
        citations = extract_citations(answer_text)
        has_valid_citation = len(citations) > 0
        citation_matches_retrieved = has_valid_citation and all(
            (fname.lower(), page) in retrieved_pairs for fname, page in citations
        )
        refused = is_refusal_answer(answer_text)

        if qtype == "in_doc":
            in_doc_count += 1
            expected_source = f"{expected_file} - Trang {expected_page}"
            hit1 = check_retrieval_hit(sources, expected_file, expected_page, 1)
            hit3 = check_retrieval_hit(sources, expected_file, expected_page, 3)
            hit5 = check_retrieval_hit(sources, expected_file, expected_page, 5)
            kw_match = check_keyword_match(answer_text, expected_keywords, is_out_of_doc=False)

            hit1_count += int(hit1)
            hit3_count += int(hit3)
            hit5_count += int(hit5)
            valid_citation_count += int(has_valid_citation)
            citation_match_retrieved_count += int(citation_matches_retrieved)
            keyword_match_in_doc_count += int(kw_match)

            # Nghi ngờ hallucination ở nhóm in_doc khi LLM không từ chối nhưng:
            # - thiếu trích dẫn chuẩn, hoặc trích dẫn nguồn không nằm trong top-5 truy hồi,
            # - hoặc truy hồi trượt cả top-5 mà vẫn trả lời sai từ khóa.
            suspected_hallucination = (not refused) and (
                (not has_valid_citation)
                or (not citation_matches_retrieved)
                or ((not hit5) and (not kw_match))
            )
        else:
            out_of_doc_count += 1
            expected_source = "N/A (out_of_doc)"
            hit1 = None
            hit3 = None
            hit5 = None
            kw_match = check_keyword_match(answer_text, expected_keywords, is_out_of_doc=True)
            refusal_correct_count += int(refused)

            # Nhóm out_of_doc: nếu không từ chối thì bị gắn cờ nghi ngờ hallucination (bịa thông tin)
            suspected_hallucination = not refused

        suspected_hallucination_count += int(suspected_hallucination)

        detail_rows.append(
            {
                "id": qid,
                "type": qtype,
                "question": question,
                "expected_source": expected_source,
                "top5_sources": top5_str,
                "hit@1": hit1,
                "hit@3": hit3,
                "hit@5": hit5,
                "has_valid_citation": has_valid_citation,
                "citation_matches_retrieved": citation_matches_retrieved,
                "answer": answer_text,
                "keyword_match": kw_match,
                "suspected_hallucination": suspected_hallucination,
            }
        )

        if idx < total:
            time.sleep(API_DELAY_SECONDS)

    details_df = pd.DataFrame(detail_rows)

    in_doc_denom = max(in_doc_count, 1)
    out_doc_denom = max(out_of_doc_count, 1)

    metrics = {
        "config_name": f"chunk_{config.CHUNK_SIZE}_overlap_{config.CHUNK_OVERLAP}",
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "num_chunks": len(chunks),
        "recall@1 (%)": round(100.0 * hit1_count / in_doc_denom, 2),
        "recall@3 (%)": round(100.0 * hit3_count / in_doc_denom, 2),
        "recall@5 (%)": round(100.0 * hit5_count / in_doc_denom, 2),
        "valid_citation_rate (%)": round(100.0 * valid_citation_count / in_doc_denom, 2),
        "citation_match_retrieved_rate (%)": round(
            100.0 * citation_match_retrieved_count / in_doc_denom, 2
        ),
        "keyword_match_rate (%)": round(100.0 * keyword_match_in_doc_count / in_doc_denom, 2),
        "out_of_doc_refusal_rate (%)": round(100.0 * refusal_correct_count / out_doc_denom, 2),
        "suspected_hallucination_count": suspected_hallucination_count,
    }
    return details_df, metrics


def plot_recall_comparison(
    recall_300: dict[str, float],
    recall_500: dict[str, float],
    output_path: Path = config.RECALL_CHART_PATH,
) -> None:
    """Vẽ biểu đồ cột so sánh Recall@1, Recall@3, Recall@5 giữa chunk_size=300 và chunk_size=500."""
    plt.rcParams["font.family"] = "DejaVu Sans"

    labels = ["Recall@1", "Recall@3", "Recall@5"]
    values_300 = [recall_300["recall@1"], recall_300["recall@3"], recall_300["recall@5"]]
    values_500 = [recall_500["recall@1"], recall_500["recall@3"], recall_500["recall@5"]]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=300)
    bars_300 = ax.bar(
        x - width / 2,
        values_300,
        width,
        label="chunk_size = 300 (overlap = 60)",
        color="#3B82F6",
        edgecolor="#1D4ED8",
        linewidth=0.8,
    )
    bars_500 = ax.bar(
        x + width / 2,
        values_500,
        width,
        label="chunk_size = 500 (overlap = 100)",
        color="#10B981",
        edgecolor="#047857",
        linewidth=0.8,
    )

    ax.set_title(
        "So sánh hiệu quả truy hồi (Recall@k) theo kích thước đoạn (CHUNK_SIZE)\n"
        "Trên 32 câu hỏi trong tài liệu (intfloat/multilingual-e5-small + FAISS IndexFlatIP)",
        fontsize=11.5,
        fontweight="bold",
        pad=32,
    )
    ax.set_ylabel("Tỷ lệ truy hồi đúng (%)", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=2,
        fontsize=9.5,
    )

    for bars in (bars_300, bars_500):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#111827",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config.ensure_directories()

    if not config.TEST_SET_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy bộ kiểm thử tại {config.TEST_SET_PATH}")

    with config.TEST_SET_PATH.open("r", encoding="utf-8") as f:
        test_items = json.load(f)

    in_doc_total = sum(1 for item in test_items if item["type"] == "in_doc")
    out_of_doc_total = sum(1 for item in test_items if item["type"] == "out_of_doc")
    print(
        f"=== GIAI ĐOẠN 4: ĐÁNH GIÁ HỆ THỐNG RAG ({len(test_items)} câu: "
        f"{in_doc_total} in_doc, {out_of_doc_total} out_of_doc) ==="
    )

    print("\n[1/4] Đang nạp mô hình embedding và chỉ mục FAISS hiện tại (chunk_size=500, overlap=100)...")
    embedder = rag_pipeline.load_embedder()
    index_500, chunks_500 = rag_pipeline.load_index_and_chunks()

    print(
        f"\n[2/4] Đang chạy đánh giá đầy đủ 40 câu qua Gemini API ({config.LLM_MODEL})..."
    )
    details_df, metrics_500 = evaluate_full_pipeline(
        test_items, embedder=embedder, index=index_500, chunks=chunks_500
    )
    details_df.to_csv(config.EVAL_DETAILS_PATH, index=False, encoding="utf-8-sig")
    print(f"      Đã lưu chi tiết đánh giá: {config.EVAL_DETAILS_PATH}")

    print(
        "\n[3/4] Đang chạy thí nghiệm so sánh truy hồi với chunk_size=300, overlap=60 "
        "(tạo chỉ mục tạm trong RAM, không ghi đè index_store/)..."
    )
    pages, _ = ingest.load_documents(config.DATA_DIR)
    index_300, chunks_300 = build_in_memory_index(
        pages, chunk_size=300, chunk_overlap=60, embedder=embedder
    )
    recall_300 = evaluate_retrieval_only(
        test_items, embedder=embedder, index=index_300, chunks=chunks_300
    )
    recall_500 = {
        "recall@1": metrics_500["recall@1 (%)"],
        "recall@3": metrics_500["recall@3 (%)"],
        "recall@5": metrics_500["recall@5 (%)"],
    }

    metrics_300 = {
        "config_name": "chunk_300_overlap_60",
        "chunk_size": 300,
        "chunk_overlap": 60,
        "num_chunks": len(chunks_300),
        "recall@1 (%)": recall_300["recall@1"],
        "recall@3 (%)": recall_300["recall@3"],
        "recall@5 (%)": recall_300["recall@5"],
        "valid_citation_rate (%)": None,
        "citation_match_retrieved_rate (%)": None,
        "keyword_match_rate (%)": None,
        "out_of_doc_refusal_rate (%)": None,
        "suspected_hallucination_count": None,
    }

    summary_df = pd.DataFrame([metrics_300, metrics_500])
    summary_df.to_csv(config.EVAL_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    print(f"      Đã lưu bảng tổng hợp: {config.EVAL_SUMMARY_PATH}")

    print("\n[4/4] Đang vẽ biểu đồ so sánh Recall@k...")
    plot_recall_comparison(recall_300, recall_500, config.RECALL_CHART_PATH)
    print(f"      Đã xuất biểu đồ: {config.RECALL_CHART_PATH}")

    # === In báo cáo tóm tắt ra màn hình ===
    print("\n" + "=" * 95)
    print("BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM (outputs/eval_summary.csv)")
    print("=" * 95)
    print(summary_df.to_string(index=False))

    # Liệt kê các câu bị trượt truy hồi (hit@5 == False)
    missed_df = details_df[(details_df["type"] == "in_doc") & (details_df["hit@5"] == False)]
    print("\n" + "=" * 95)
    print(f"CÁC CÂU BỊ TRƯỢT TRUY HỒI TOP-5 (hit@5 == False): {len(missed_df)} câu")
    print("=" * 95)
    if missed_df.empty:
        print("Không có câu nào bị trượt truy hồi ở Top-5 (Recall@5 = 100%).")
    else:
        for _, row in missed_df.iterrows():
            print(f"- {row['id']}: {row['question']}")
            print(f"  Nguồn kỳ vọng : {row['expected_source']}")
            print(f"  Top-5 truy hồi: {row['top5_sources']}")
            print(f"  Trả lời LLM   : {row['answer']}\n")

    # Liệt kê các câu nghi ngờ hallucination
    hall_df = details_df[details_df["suspected_hallucination"] == True]
    print("=" * 95)
    print(f"CÁC CÂU BỊ NGHI NGỜ HALLUCINATION: {len(hall_df)} câu")
    print("=" * 95)
    if hall_df.empty:
        print("Không có câu nào bị gắn cờ nghi ngờ hallucination.")
    else:
        for _, row in hall_df.iterrows():
            print(f"- {row['id']} ({row['type']}): {row['question']}")
            print(f"  Nguồn kỳ vọng : {row['expected_source']}")
            print(f"  Top-5 truy hồi: {row['top5_sources']}")
            print(f"  Trích dẫn hợp lệ: {row['has_valid_citation']} | Khớp nguồn truy hồi: {row['citation_matches_retrieved']} | Khớp từ khóa: {row['keyword_match']}")
            print(f"  Trả lời LLM   : {row['answer']}\n")

    # In thêm các câu in_doc không khớp từ khóa (nếu có) để dễ phân tích sâu ở Mục 5.4
    kw_miss_df = details_df[(details_df["type"] == "in_doc") & (details_df["keyword_match"] == False)]
    if not kw_miss_df.empty:
        print("=" * 95)
        print(f"CÁC CÂU IN_DOC CHƯA KHỚP TỪ KHÓA ĐÁP ÁN (keyword_match == False): {len(kw_miss_df)} câu")
        print("=" * 95)
        for _, row in kw_miss_df.iterrows():
            print(f"- {row['id']} (hit@5={row['hit@5']}): {row['question']}")
            print(f"  Nguồn kỳ vọng : {row['expected_source']}")
            print(f"  Trả lời LLM   : {row['answer']}\n")


if __name__ == "__main__":
    main()
