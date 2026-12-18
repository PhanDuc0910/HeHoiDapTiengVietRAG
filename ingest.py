"""
Giai đoạn 2: Đọc tài liệu PDF/DOCX theo từng trang, làm sạch văn bản tiếng Việt,
cắt đoạn kèm metadata, nhúng vector theo chuẩn E5 trên CPU và lưu FAISS IndexFlatIP.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import docx
import faiss
import numpy as np
import pandas as pd
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

import config

# Đảm bảo in tiếng Việt không lỗi mã hóa trên terminal Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def clean_text(text: str) -> str:
    """Làm sạch văn bản trích xuất từ PDF/DOCX tiếng Việt."""
    if not text:
        return ""

    # 1. Chuẩn hóa Unicode NFC và loại bỏ ký tự lỗi encoding / ký tự vô hình
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\ufffd", "").replace("\ufeff", "").replace("\x00", "")
    text = re.sub(r"[\u200b-\u200d\u2060\xad]", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # 2. Xóa chuỗi dấu chấm lặp dài (....., ….., . . . .) và gạch ngang trang trí ở biểu mẫu/mục lục
    # Chỉ gộp khoảng trắng ngang ([ \t]) để không nuốt ký tự xuống dòng (\n)
    text = re.sub(r"(?:(?:\.[ \t]*){3,}|(?:…[ \t]*[\.…]|\.[ \t]*…)[\.… \t]*)", " ", text)
    text = re.sub(r"[-_–—=─~*]{4,}", " ", text)

    # 3. Chuẩn hóa xuống dòng và gộp khoảng trắng thừa trên từng dòng
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = re.sub(r"[ \t\xa0]+", " ", raw_line).strip()
        if not line:
            cleaned_lines.append("")
            continue
        # Bỏ các dòng chỉ toàn ký tự trang trí/dấu câu, không chứa chữ cái hoặc chữ số
        if not re.search(r"[0-9A-Za-zÀ-ỹ]", line):
            continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    # Gộp nhiều dòng trống liên tiếp thành tối đa 1 dòng trống
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_pdf_pages(file_path: Path) -> tuple[list[dict], int]:
    """Đọc file PDF theo từng trang, giữ page_label bắt đầu từ '1'."""
    reader = PdfReader(str(file_path))
    num_pages = len(reader.pages)
    pages: list[dict] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if cleaned:
            pages.append(
                {
                    "file_name": file_path.name,
                    "page_label": str(page_idx),
                    "text": cleaned,
                }
            )
    return pages, num_pages


def read_docx_pages(file_path: Path) -> tuple[list[dict], int]:
    """Đọc file DOCX (tách trang theo ngắt trang thủ công nếu có, mặc định trang '1')."""
    document = docx.Document(str(file_path))
    page_blocks: list[list[str]] = [[]]

    for para in document.paragraphs:
        has_page_break = any(
            br.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type")
            == "page"
            for br in para._element.findall(
                ".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br"
            )
        )
        if para.text.strip():
            page_blocks[-1].append(para.text.strip())
        if has_page_break:
            page_blocks.append([])

    # Đọc thêm nội dung trong các bảng (nếu có)
    table_lines: list[str] = []
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                table_lines.append(" | ".join(cells))
    if table_lines:
        page_blocks[-1].extend(table_lines)

    # Loại bỏ block rỗng cuối nếu file kết thúc bằng ngắt trang
    non_empty_blocks = [b for b in page_blocks if b] or [[]]
    pages: list[dict] = []
    for page_idx, lines in enumerate(non_empty_blocks, start=1):
        cleaned = clean_text("\n".join(lines))
        if cleaned:
            pages.append(
                {
                    "file_name": file_path.name,
                    "page_label": str(page_idx),
                    "text": cleaned,
                }
            )
    return pages, len(non_empty_blocks)


def load_documents(data_dir: Path = config.DATA_DIR) -> tuple[list[dict], dict[str, int]]:
    """Đọc toàn bộ file PDF/DOCX trong thư mục data/."""
    files = sorted(
        p
        for p in data_dir.iterdir()
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(
            f"Không tìm thấy file {config.SUPPORTED_EXTENSIONS} nào trong thư mục {data_dir}"
        )

    all_pages: list[dict] = []
    file_page_counts: dict[str, int] = {}

    for file_path in files:
        if file_path.suffix.lower() == ".pdf":
            pages, num_pages = read_pdf_pages(file_path)
        else:
            pages, num_pages = read_docx_pages(file_path)

        file_page_counts[file_path.name] = num_pages
        all_pages.extend(pages)

    return all_pages, file_page_counts


def split_into_chunks(
    pages: list[dict],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    min_chunk_chars: int = config.MIN_CHUNK_CHARS,
) -> list[dict]:
    """Cắt đoạn bằng LlamaIndex SentenceSplitter và lọc bỏ đoạn rác quá ngắn."""
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    documents = [
        Document(
            text=page["text"],
            metadata={
                "file_name": page["file_name"],
                "page_label": page["page_label"],
            },
        )
        for page in pages
    ]

    nodes = splitter.get_nodes_from_documents(documents)
    chunks: list[dict] = []
    per_page_counter: dict[tuple[str, str], int] = {}

    for node in nodes:
        text = clean_text(node.text)
        if len(text) < min_chunk_chars:
            continue

        file_name = str(node.metadata["file_name"])
        page_label = str(node.metadata["page_label"])
        key = (file_name, page_label)
        per_page_counter[key] = per_page_counter.get(key, 0) + 1
        chunk_idx = per_page_counter[key]

        chunk_id = f"{Path(file_name).stem}_p{page_label}_c{chunk_idx}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "file_name": file_name,
                "page_label": page_label,
                "text": text,
            }
        )

    return chunks


def compute_data_stats(
    chunks: list[dict], file_page_counts: dict[str, int]
) -> pd.DataFrame:
    """Tính bảng thống kê số trang, số chunk và độ dài chunk (ký tự) theo từng file."""
    rows: list[dict] = []
    for file_name, num_pages in file_page_counts.items():
        lengths = [len(c["text"]) for c in chunks if c["file_name"] == file_name]
        if lengths:
            rows.append(
                {
                    "file_name": file_name,
                    "num_pages": num_pages,
                    "num_chunks": len(lengths),
                    "avg_chunk_len": round(sum(lengths) / len(lengths), 1),
                    "min_chunk_len": min(lengths),
                    "max_chunk_len": max(lengths),
                }
            )
        else:
            rows.append(
                {
                    "file_name": file_name,
                    "num_pages": num_pages,
                    "num_chunks": 0,
                    "avg_chunk_len": 0.0,
                    "min_chunk_len": 0,
                    "max_chunk_len": 0,
                }
            )
    return pd.DataFrame(rows)


def load_embedder() -> SentenceTransformer:
    """Tải mô hình embedding (ưu tiên cache cục bộ, tự tải online nếu chưa có)."""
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


def build_index(
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    index_path: Path = config.FAISS_INDEX_PATH,
    chunks_path: Path = config.CHUNKS_PATH,
    save_stats: bool = True,
    stats_path: Path = config.DATA_STATS_PATH,
    embedder: SentenceTransformer | None = None,
) -> tuple[list[dict], pd.DataFrame]:
    """Chạy toàn bộ pipeline xử lý dữ liệu và tạo chỉ mục FAISS."""
    config.ensure_directories()
    index_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Đang đọc tài liệu trong {config.DATA_DIR} ...")
    pages, file_page_counts = load_documents(config.DATA_DIR)
    print(
        f"      Đã đọc {len(file_page_counts)} file ({sum(file_page_counts.values())} trang, "
        f"{len(pages)} trang có nội dung)."
    )

    print(
        f"[2/4] Đang cắt đoạn (chunk_size={chunk_size}, chunk_overlap={chunk_overlap}, "
        f"min_chars={config.MIN_CHUNK_CHARS}) ..."
    )
    chunks = split_into_chunks(
        pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_chars=config.MIN_CHUNK_CHARS,
    )
    if not chunks:
        raise ValueError("Không tạo được chunk hợp lệ nào sau khi làm sạch văn bản.")
    print(f"      Tổng số chunk hợp lệ: {len(chunks)}")

    print(
        f"[3/4] Đang nhúng vector với {config.EMBEDDING_MODEL} "
        f"(device={config.EMBEDDING_DEVICE}) ..."
    )
    if embedder is None:
        embedder = load_embedder()

    # Thêm tiền tố 'passage: ' cho họ mô hình E5 (không lưu tiền tố vào chunks.json)
    passages = [f"{config.E5_PASSAGE_PREFIX}{chunk['text']}" for chunk in chunks]
    embeddings = embedder.encode(
        passages,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(embeddings)

    print(f"[4/4] Đang lưu FAISS IndexFlatIP và metadata ...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(index_path))

    with chunks_path.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    stats_df = compute_data_stats(chunks, file_page_counts)
    if save_stats:
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")

    print(f"      Đã lưu chỉ mục: {index_path} ({index.ntotal} vectors, dim={dim})")
    print(f"      Đã lưu metadata: {chunks_path}")
    if save_stats:
        print(f"      Đã xuất thống kê: {stats_path}")

    return chunks, stats_df


def pick_sample_chunks(chunks: list[dict], n: int = 3) -> list[dict]:
    """Chọn n chunk mẫu đại diện (trải đều các file và vị trí) để kiểm tra chất lượng."""
    if len(chunks) <= n:
        return chunks

    files = list(dict.fromkeys(c["file_name"] for c in chunks))
    samples: list[dict] = []

    if len(files) >= 2 and n == 3:
        first_file_chunks = [c for c in chunks if c["file_name"] == files[0]]
        second_file_chunks = [c for c in chunks if c["file_name"] == files[1]]
        samples.append(first_file_chunks[len(first_file_chunks) // 4])
        samples.append(second_file_chunks[len(second_file_chunks) // 3])
        samples.append(second_file_chunks[-1])
        return samples

    indices = [int(i * (len(chunks) - 1) / max(n - 1, 1)) for i in range(n)]
    return [chunks[idx] for idx in indices]


def main() -> None:
    chunks, stats_df = build_index()

    print("\n=== BẢNG THỐNG KÊ DỮ LIỆU (outputs/data_stats.csv) ===")
    print(stats_df.to_string(index=False))

    print("\n=== 3 CHUNK MẪU KIỂM TRA CHẤT LƯỢNG TIẾNG VIỆT ===")
    for i, chunk in enumerate(pick_sample_chunks(chunks, n=3), start=1):
        print(f"\n--- Mẫu #{i} ---")
        print(f"chunk_id  : {chunk['chunk_id']}")
        print(f"file_name : {chunk['file_name']}")
        print(f"page_label: {chunk['page_label']}")
        print(f"length    : {len(chunk['text'])} ký tự")
        print(f"text      :\n{chunk['text']}")


if __name__ == "__main__":
    main()
