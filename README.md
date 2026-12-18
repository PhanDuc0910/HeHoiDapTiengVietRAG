# Hệ Hỏi Đáp Tài Liệu Học Tập Bằng RAG (Tiếng Việt)

Bài tập lớn môn **Trí tuệ nhân tạo** — Xây dựng hệ thống Hỏi Đáp (Question Answering) trên tài liệu học tập và văn bản quy chế tiếng Việt (PDF/DOCX) theo kiến trúc **Retrieval-Augmented Generation (RAG)** tối giản, chạy hoàn toàn trên CPU (không yêu cầu GPU), tự động trích dẫn nguồn theo trang `[Tên_file - Trang X]` và từ chối trung thực khi câu hỏi nằm ngoài tài liệu.

Kho tài liệu thử nghiệm gồm 2 tệp PDF tiếng Việt (60 trang):
- `data/quychedaotao.pdf` (28 trang — Quy chế đào tạo trình độ đại học tại ĐH Công nghiệp Hà Nội)
- `data/quychetuyensinh.pdf` (32 trang — Quy chế tuyển sinh đại học)

---

## 1. Kiến trúc hệ thống

```mermaid
flowchart TD
    subgraph OFFLINE["1. Luồng xử lý dữ liệu và Tạo chỉ mục (Offline - ingest.py)"]
        D1["Tài liệu PDF / DOCX (data/)"]
        D2["Đọc theo từng trang và Làm sạch văn bản tiếng Việt (pypdf / python-docx)"]
        D3["Cắt đoạn và gắn Metadata: chunk_id, file_name, page_label (llama-index-core)"]
        D4["Thêm tiền tố 'passage: ' và Mã hóa Vector (multilingual-e5-small - CPU)"]
        D5["Chuẩn hóa L2 và Nạp chỉ mục (FAISS IndexFlatIP - Cosine Similarity)"]
        D6["Thống kê dữ liệu (outputs/data_stats.csv)"]

        D1 --> D2 --> D3 --> D4 --> D5
        D3 --> D6
    end

    STORE[("Kho Vector và Metadata\nindex_store/faiss.index\nindex_store/chunks.json")]
    D5 --> STORE

    subgraph ONLINE["2. Luồng hỏi đáp trực tuyến (Online - rag_pipeline.py và app.py)"]
        Q1["Câu hỏi người dùng (Giao diện Streamlit / Terminal)"]
        Q2["Thêm tiền tố 'query: ', Mã hóa Vector và Chuẩn hóa L2"]
        Q3["Truy hồi Top-K đoạn văn bản tương đồng nhất - retrieve()"]
        Q4["Ghép Ngữ cảnh Top-K + System Prompt ràng buộc trích dẫn"]
        Q5["Sinh câu trả lời - answer() (Gemini API - google-genai)"]
        Q6["Kết quả: Câu trả lời có nguồn [Tên_file - Trang X] + Top-K đoạn nguồn và Score"]

        Q1 --> Q2 --> Q3 --> Q4 --> Q5 --> Q6
    end

    STORE --> Q3

    subgraph EVAL["3. Luồng thực nghiệm và Đánh giá (Evaluation - evaluate.py)"]
        E1["Bộ 40 câu kiểm thử: 32 in_doc và 8 out_of_doc (eval/test_set.json)"]
        E2["Chạy tự động retrieve() và answer() trên tập test"]
        E3["So sánh cấu hình CHUNK_SIZE (300/60 vs 500/100)"]
        E4["Xuất báo cáo: eval_summary.csv, eval_details.csv, recall_comparison.png"]

        E1 --> E2 --> E3 --> E4
    end

    Q3 -.-> E2
    Q5 -.-> E2
```

**Công nghệ sử dụng:** Python 3.10+, `llama-index-core`, `pypdf`, `python-docx`, `sentence-transformers` (`intfloat/multilingual-e5-small` trên CPU), `faiss-cpu` (`IndexFlatIP`), `google-genai` (`gemini-3.5-flash-lite`), `streamlit`, `pandas`, `matplotlib`.

---

## 2. Cấu trúc thư mục

```text
RAG/
├── data/
│   ├── quychedaotao.pdf           # Quy chế đào tạo ĐH Công nghiệp Hà Nội (28 trang)
│   └── quychetuyensinh.pdf        # Quy chế tuyển sinh đại học (32 trang)
├── eval/
│   └── test_set.json              # Bộ 40 câu kiểm thử (32 in_doc, 8 out_of_doc)
├── index_store/                   # Chỉ mục FAISS và chunks.json (sinh bởi ingest.py, bị gitignore)
├── outputs/
│   ├── data_stats.csv             # Thống kê trang và kích thước chunk theo tài liệu
│   ├── eval_summary.csv           # Bảng tổng hợp kết quả thực nghiệm
│   ├── eval_details.csv           # Chi tiết kết quả từng câu hỏi (40 câu)
│   └── recall_comparison.png      # Biểu đồ so sánh Recall@1, Recall@3, Recall@5
├── config.py                      # Tham số cấu hình tập trung
├── ingest.py                      # Đọc tài liệu, làm sạch, cắt đoạn, tạo chỉ mục FAISS
├── rag_pipeline.py                # 2 hàm độc lập retrieve() và answer() + test CLI
├── app.py                         # Giao diện web demo hỏi đáp bằng Streamlit
├── evaluate.py                    # Đánh giá tự động 40 câu và vẽ biểu đồ so sánh
├── requirements.txt               # Danh sách thư viện Python cần cài đặt
├── .env.example                   # Mẫu khai báo GEMINI_API_KEY
├── .gitignore                     # Chặn .env, .venv/, __pycache__/, index_store/
└── README.md                      # Tài liệu hướng dẫn và kết quả thực nghiệm
```

---

## 3. Hướng dẫn cài đặt & cấu hình `.env`

### Bước 1: Tạo và kích hoạt môi trường ảo (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Bước 2: Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### Bước 3: Tạo tệp `.env` chứa Gemini API Key
```powershell
Copy-Item .env.example .env
```
Mở tệp `.env` vừa tạo và điền khóa API lấy miễn phí tại [Google AI Studio](https://aistudio.google.com/apikey):
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```
> **Lưu ý bảo mật:** Tệp `.env` đã được khai báo trong `.gitignore` — tuyệt đối không commit khóa API thật lên GitHub.

---

## 4. Hướng dẫn chạy hệ thống

1. **Tạo chỉ mục vector và thống kê dữ liệu (`outputs/data_stats.csv`):**
   ```powershell
   python ingest.py
   ```
2. **Kiểm thử nhanh pipeline hỏi đáp trên terminal (3 câu mẫu):**
   ```powershell
   python rag_pipeline.py
   ```
3. **Khởi chạy giao diện demo Streamlit:**
   ```powershell
   streamlit run app.py
   ```
   Mở trình duyệt tại `http://localhost:8501`.
4. **Chạy đánh giá định lượng 40 câu và xuất biểu đồ so sánh `CHUNK_SIZE`:**
   ```powershell
   python evaluate.py
   ```

---

## 5. Kết quả thực nghiệm (`outputs/eval_summary.csv`)

Đánh giá trên bộ kiểm thử `eval/test_set.json` gồm **32 câu trong tài liệu (`in_doc`)** và **8 câu ngoài tài liệu (`out_of_doc`)** với mô hình nhúng `intfloat/multilingual-e5-small` (CPU), `faiss.IndexFlatIP` và LLM `gemini-3.5-flash-lite` (`TOP_K = 5`):

| Cấu hình | Số chunk | Recall@1 | Recall@3 | Recall@5 | Dẫn chứng đúng định dạng (`in_doc`) | Dẫn chứng khớp nguồn truy hồi | Khớp từ khóa (`in_doc`) | Từ chối đúng (`out_of_doc`) | Cờ nghi ngờ Hallucination |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `chunk_300_overlap_60` *(so sánh truy hồi)* | 294 | 84.38% | **96.88%** | **96.88%** | — | — | — | — | — |
| `chunk_500_overlap_100` *(đánh giá đầy đủ)* | 178 | 84.38% | 93.75% | 93.75% | **96.88%** | **96.88%** | **93.75%** | **100.00%** | 1 (`Q16`) |

![So sánh Recall@k theo CHUNK_SIZE](outputs/recall_comparison.png)

- **Chống bịa đặt (Hallucination):** Đạt **100% (8/8)** từ chối chính xác trên các câu hỏi ngoài tài liệu; **100%** nguồn trích dẫn trong các câu trả lời đều khớp với ngữ cảnh truy hồi.
- **Ảnh hưởng của `CHUNK_SIZE`:** Chia đoạn nhỏ hơn (`300 / 60`) cải thiện `Recall@3` và `Recall@5` thêm **+3,13 điểm %** (`96.88%` so với `93.75%`) nhờ giảm pha trộn ngữ nghĩa giữa các điều khoản ngắn trong văn bản quy chế.
