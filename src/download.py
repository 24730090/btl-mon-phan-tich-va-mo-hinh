"""Tải ba file của bộ dữ liệu Decagon từ BioSNAP vào data/raw."""

import gzip
import urllib.request

from .config import BIOSNAP_BASE, RAW_DIR, RAW_FILES


def download_biosnap(force: bool = False):
    """Tải các file chưa có về data/raw; trả về dict {khoá: đường dẫn file}."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, (name, relative) in RAW_FILES.items():
        target = RAW_DIR / name
        paths[key] = target
        if target.exists() and not force:
            print(f"Đã có: {name}")
            continue
        url = f"{BIOSNAP_BASE}/{relative}"
        print(f"Đang tải {url} ...")
        partial = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(url, partial)
        # Đọc hết file gzip để chắc không bị cắt giữa chừng rồi mới đổi tên.
        with gzip.open(partial, "rb") as handle:
            while handle.read(1 << 20):
                pass
        partial.rename(target)
        print(f"Xong {name} ({target.stat().st_size / 1e6:.1f} MB)")
    return paths


if __name__ == "__main__":
    download_biosnap()
