"""Tải dữ liệu đã xử lý và checkpoint cho demo từ GitHub Release, kiểm sha256, giải nén vào `data/`.

  python -m demo.fetch_assets            # bỏ qua file đã có
  python -m demo.fetch_assets --force    # ghi đè file đã có
Chỉ dùng thư viện chuẩn.
"""

import argparse
import hashlib
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/24730090/btl-mon-phan-tich-va-mo-hinh/releases/download/demo-data-v1/demo-data-v1.zip"
SHA256 = "fb1a6c47f76da2c13e924693f201e85e20280f92959c4384ff1a6d1159c5539d"
ROOT = Path(__file__).resolve().parent.parent


def download(url, dest):
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if total:
                print(f"\r  đã tải {done / 1e6:.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="ghi đè file đã có")
    args = parser.parse_args()
    print(f"Tải {URL}")
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "demo-data-v1.zip"
        try:
            got = download(URL, zip_path)
        except (urllib.error.URLError, OSError) as e:
            sys.exit(f"Lỗi mạng khi tải file: {e}. Kiểm tra kết nối hoặc tải tay từ trang Releases rồi giải nén vào thư mục gốc repo.")
        if got != SHA256:
            sys.exit(f"Sai sha256: nhận {got}, cần {SHA256}. Không giải nén.")
        print("  sha256 khớp.")
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                target = (ROOT / info.filename).resolve()
                if ROOT not in target.parents or not info.filename.startswith("data/"):
                    sys.exit(f"File lạ trong zip: {info.filename}")
                if info.is_dir():
                    continue
                if target.exists() and not args.force:
                    print(f"  giữ nguyên {info.filename} (đã có; dùng --force để ghi đè)")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info))
                print(f"  đã ghi {info.filename}")
    print("Xong. Chạy: python -m demo.app")


if __name__ == "__main__":
    main()
