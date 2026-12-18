"""
Giai đoạn 3: Giao diện demo hỏi đáp tài liệu học tập bằng RAG (Streamlit).
Chạy bằng lệnh: streamlit run app.py
"""

from __future__ import annotations

import time
from collections import Counter

import streamlit as st

import config
import rag_pipeline

st.set_page_config(
    page_title="Hệ hỏi đáp tài liệu học tập bằng RAG (Tiếng Việt)",
    page_icon="📚",
    layout="wide",
)

SAMPLE_QUESTIONS = [
    (
        "📘 Tín chỉ tối thiểu & tối đa mỗi học kỳ",
        "Khối lượng học tập tối thiểu và tối đa sinh viên phải đăng ký trong mỗi học kỳ chính là bao nhiêu tín chỉ?",
    ),
    (
        "🎓 Số nguyện vọng & ngành đào tạo giáo viên",
        "Thí sinh được đăng ký tối đa bao nhiêu nguyện vọng xét tuyển đại học và ngành đào tạo giáo viên có quy định gì?",
    ),
    (
        "🚫 Ngoài tài liệu: Học phí CNTT 2026",
        "Mức học phí một tín chỉ ngành Công nghệ thông tin tại Trường Đại học Công nghiệp Hà Nội năm học 2026 là bao nhiêu tiền?",
    ),
]


@st.cache_resource(show_spinner="Đang tải mô hình embedding và chỉ mục FAISS...")
def load_rag_resources():
    """Chỉ nạp mô hình multilingual-e5-small và FAISS index một lần duy nhất."""
    embedder = rag_pipeline.load_embedder()
    index, chunks = rag_pipeline.load_index_and_chunks()
    return embedder, index, chunks


def _select_sample_question(question_text: str) -> None:
    """Điền nhanh câu hỏi mẫu vào ô nhập."""
    st.session_state["question_input"] = question_text


def main() -> None:
    st.title("📚 Hệ hỏi đáp tài liệu học tập bằng RAG (Tiếng Việt)")
    st.caption(
        "Truy hồi ngữ nghĩa với `multilingual-e5-small` + `FAISS (Cosine)` "
        f"và sinh câu trả lời có dẫn chứng bằng `{config.LLM_MODEL}`."
    )

    try:
        embedder, index, chunks = load_rag_resources()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    file_chunk_counts = Counter(c["file_name"] for c in chunks)
    num_files = len(file_chunk_counts)
    num_chunks = len(chunks)

    # === Thanh bên (Sidebar) ===
    with st.sidebar:
        st.header("⚙️ Cấu hình truy hồi")
        top_k = st.slider(
            "Số đoạn ngữ cảnh truy hồi (Top-K)",
            min_value=1,
            max_value=10,
            value=config.TOP_K,
            step=1,
            help="Số lượng đoạn văn bản tương đồng nhất được đưa vào ngữ cảnh cho LLM.",
        )

        st.divider()
        st.header("📂 Thông tin kho tài liệu")
        col_m1, col_m2 = st.columns(2)
        col_m1.metric("Số tệp PDF", num_files)
        col_m2.metric("Tổng số đoạn", num_chunks)

        for fname, count in sorted(file_chunk_counts.items()):
            st.markdown(f"- `{fname}`: **{count}** đoạn")

        st.divider()
        st.caption(
            f"**Embedding:** `{config.EMBEDDING_MODEL}` (CPU)\n\n"
            f"**Vector DB:** FAISS `IndexFlatIP`\n\n"
            f"**LLM:** `{config.LLM_MODEL}`"
        )

    # === Câu hỏi mẫu để demo nhanh ===
    st.markdown("**Câu hỏi mẫu (bấm để tự điền nhanh):**")
    btn_cols = st.columns(len(SAMPLE_QUESTIONS))
    for col, (label, q_text) in zip(btn_cols, SAMPLE_QUESTIONS):
        col.button(
            label,
            use_container_width=True,
            on_click=_select_sample_question,
            args=(q_text,),
        )

    # === Ô nhập câu hỏi ===
    if "question_input" not in st.session_state:
        st.session_state["question_input"] = ""

    with st.form(key="qa_form", clear_on_submit=False):
        query = st.text_area(
            "Nhập câu hỏi về quy chế đào tạo hoặc quy chế tuyển sinh:",
            key="question_input",
            height=90,
            placeholder="Ví dụ: Sinh viên bị cảnh báo học tập khi điểm trung bình học kỳ dưới mức nào?",
        )
        submitted = st.form_submit_button(
            "🔍 Hỏi đáp", type="primary", use_container_width=False
        )

    # === Xử lý và hiển thị kết quả ===
    if submitted:
        if not query.strip():
            st.warning("Vui lòng nhập câu hỏi trước khi bấm Hỏi đáp.")
        else:
            start_time = time.perf_counter()
            try:
                with st.spinner("Đang truy hồi tài liệu và tổng hợp câu trả lời..."):
                    result = rag_pipeline.answer(
                        query.strip(),
                        top_k=top_k,
                        embedder=embedder,
                        index=index,
                        chunks=chunks,
                    )
                st.session_state["last_result"] = result
                st.session_state["last_elapsed"] = time.perf_counter() - start_time
                st.session_state["last_top_k"] = top_k
            except RuntimeError as exc:
                st.error(str(exc))

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        elapsed = st.session_state.get("last_elapsed", 0.0)
        used_k = st.session_state.get("last_top_k", top_k)

        st.subheader("💬 Câu trả lời")
        with st.container(border=True):
            is_refusal = config.NO_INFO_RESPONSE in result["answer"]
            if is_refusal:
                st.warning(result["answer"])
            else:
                st.markdown(result["answer"])
            st.caption(
                f"Thời gian xử lý: {elapsed:.2f}s | Ngữ cảnh sử dụng: Top-{used_k} đoạn"
            )

        st.subheader(f"📑 Nguồn tài liệu truy hồi (Top-{len(result['sources'])})")
        for src in result["sources"]:
            header = (
                f"Top {src['rank']} | {src['file_name']} — Trang {src['page_label']} "
                f"| Score: {src['score']:.4f}"
            )
            with st.expander(header, expanded=(src["rank"] == 1)):
                st.caption(
                    f"`chunk_id`: `{src['chunk_id']}`  •  "
                    f"`file_name`: `{src['file_name']}`  •  "
                    f"`page_label`: `{src['page_label']}`  •  "
                    f"`score`: **{src['score']:.4f}**"
                )
                st.text(src["text"])


if __name__ == "__main__":
    main()
