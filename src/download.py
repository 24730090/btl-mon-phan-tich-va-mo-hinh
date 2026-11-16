"""Tải và giải nén MovieLens 100K từ GroupLens."""

import urllib.request
import zipfile

from .config import DATASET_NAME, DATASET_URL, RAW_DIR


def download_movielens(force: bool = False):
    """Tải ml-100k.zip về data/raw và giải nén; trả về thư mục chứa các file u.*."""
    target_dir = RAW_DIR / DATASET_NAME
    if target_dir.exists() and not force:
        print(f"Dữ liệu đã có sẵn: {target_dir}")
        return target_dir

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / f"{DATASET_NAME}.zip"
    print(f"Đang tải {DATASET_URL} ...")
    urllib.request.urlretrieve(DATASET_URL, zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            # Chặn đường dẫn đi ra ngoài thư mục đích khi giải nén.
            if member.startswith("/") or ".." in member.split("/"):
                raise ValueError(f"Đường dẫn không hợp lệ trong file zip: {member}")
        archive.extractall(RAW_DIR)

    print(f"Đã giải nén vào {target_dir}")
    return target_dir


if __name__ == "__main__":
    download_movielens()
