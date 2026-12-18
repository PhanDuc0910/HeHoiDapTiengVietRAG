"""
Cấu hình trung tâm cho hệ thống hỏi đáp tài liệu học tập bằng RAG (tiếng Việt).
Chỉnh sửa các tham số tại đây để chạy thực nghiệm so sánh (ví dụ: CHUNK_SIZE, TOP_K).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Nạp biến môi trường từ file .env (nếu có)
load_dotenv()

# === 1. Đường dẫn thư mục & file ===
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index_store"
EVAL_DIR = BASE_DIR / "eval"
OUTPUT_DIR = BASE_DIR / "outputs"

FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
DATA_STATS_PATH = OUTPUT_DIR / "data_stats.csv"

TEST_SET_PATH = EVAL_DIR / "test_set.json"
EVAL_SUMMARY_PATH = OUTPUT_DIR / "eval_summary.csv"
EVAL_DETAILS_PATH = OUTPUT_DIR / "eval_details.csv"
RECALL_CHART_PATH = OUTPUT_DIR / "recall_comparison.png"

# Định dạng tài liệu hỗ trợ
SUPPORTED_EXTENSIONS = (".pdf", ".docx")

# === 2. Cấu hình Embedding (họ mô hình E5 chạy trên CPU) ===
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DEVICE = "cpu"
# Họ E5 yêu cầu tiền tố bắt buộc để đạt độ chính xác truy hồi tối ưu
E5_PASSAGE_PREFIX = "passage: "
E5_QUERY_PREFIX = "query: "

# === 3. Cấu hình cắt đoạn (Chunking) ===
# SentenceSplitter của LlamaIndex tính theo token; multilingual-e5-small giới hạn 512 subword token
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MIN_CHUNK_CHARS = 60  # Bỏ qua các đoạn rác quá ngắn sau khi làm sạch
# Các cấu hình (CHUNK_SIZE, CHUNK_OVERLAP) dùng để chạy thực nghiệm so sánh ở Giai đoạn 4
EXPERIMENT_CONFIGS = [(300, 60), (500, 100)]

# === 4. Cấu hình Truy hồi (Retrieval) ===
TOP_K = 5

# === 5. Cấu hình LLM (Gemini API) ===
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# Lưu ý: Gemini API trả 404 cho gemini-2.5-flash với khóa mới và khuyến nghị dùng gemini-3.5-flash-lite
LLM_MODEL = "gemini-3.5-flash-lite"  # Dễ thay đổi khi thử nghiệm các phiên bản Gemini khác
LLM_TEMPERATURE = 0.1  # Nhiệt độ thấp để hạn chế hallucination và giữ trích dẫn chính xác

# Câu trả lời chuẩn khi tài liệu không chứa thông tin
NO_INFO_RESPONSE = "Tôi không tìm thấy thông tin này trong tài liệu được cung cấp."


def ensure_directories() -> None:
    """Đảm bảo các thư mục làm việc cần thiết đã tồn tại."""
    for directory in (DATA_DIR, INDEX_DIR, EVAL_DIR, OUTPUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
