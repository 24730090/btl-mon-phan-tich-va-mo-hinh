"""Đường dẫn và tham số dùng chung cho toàn bộ pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# MovieLens 100K: 100.000 đánh giá, 943 người dùng, 1.682 phim, có thông tin phụ
# của người dùng (tuổi, giới tính, nghề nghiệp) và thể loại phim.
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATASET_NAME = "ml-100k"

# Lọc k-core: giữ người dùng và phim có ít nhất K_CORE tương tác (lặp tới khi ổn định).
K_CORE = 5

# Tỉ lệ chia train / validation / test theo thời gian (theo mốc timestamp toàn cục).
SPLIT_RATIOS = (0.8, 0.1, 0.1)

# Ngưỡng rating coi là phản hồi tích cực khi chuyển sang bài toán xếp hạng (implicit).
POSITIVE_RATING = 4

# Betweenness tính xấp xỉ bằng cách lấy mẫu K_BETWEENNESS đỉnh nguồn.
K_BETWEENNESS = 300
TOP_N_CENTRALITY = 10

SEED = 42
