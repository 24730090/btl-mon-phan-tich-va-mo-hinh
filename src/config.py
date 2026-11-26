"""Đường dẫn và tham số dùng chung cho toàn bộ pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# BioSNAP (Stanford SNAP): bộ dữ liệu mạng sinh học đa quan hệ của Decagon (Zitnik và cộng sự, 2018).
BIOSNAP_BASE = "https://snap.stanford.edu/biodata/datasets"
RAW_FILES = {
    # tên file: đường dẫn tương đối tính từ BIOSNAP_BASE
    "ppi": ("PP-Decagon_ppi.csv.gz", "10008/files/PP-Decagon_ppi.csv.gz"),
    "targets": ("ChG-TargetDecagon_targets.csv.gz", "10015/files/ChG-TargetDecagon_targets.csv.gz"),
    "polypharmacy": ("ChChSe-Decagon_polypharmacy.csv.gz", "10017/files/ChChSe-Decagon_polypharmacy.csv.gz"),
}

# Giữ loại tác dụng phụ có ít nhất MIN_PAIRS_PER_RELATION cặp thuốc (như bài báo Decagon),
# để mỗi loại đủ cạnh khi chia train / validation / test cho bài toán dự đoán liên kết.
MIN_PAIRS_PER_RELATION = 500

# Betweenness trên đồ thị lớn tính xấp xỉ bằng cách lấy mẫu K_BETWEENNESS đỉnh nguồn.
K_BETWEENNESS = 300
TOP_N = 10
TOP_RELATIONS = 5

SEED = 42

# --- Mô hình (src/train.py)
MODEL_REPORTS_DIR = REPORTS_DIR / "model"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"     # nằm trong data/, không đưa lên repo
TOP_SIDE_EFFECTS = 50      # số loại tác dụng phụ phổ biến nhất đưa vào mô hình (đủ 963 loại: ~27 s mỗi epoch)
EPOCHS = 100
