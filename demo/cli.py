"""Chạy các ví dụ của demo ở dạng chữ (phương án dự phòng khi trình bày).

  python -m demo.cli                 # ba ví dụ: điểm, top 10, diễn giải
  python -m demo.cli --kiem-tra      # so diễn giải nhanh với `src.explain.pair_logit` chạy cả đồ thị
"""

import argparse
import sys
import time

import numpy as np

from .core import Demo


def bar(p, width=20):
    return "#" * round(p * width) + "." * (width - round(p * width))


def print_score(res):
    print(f"  {res['subject']} – {res['object']}  [{res['relation']}]  vị trí trong dữ liệu: {res['split_label']}")
    for row in res["scores"]:
        print(f"    {row['label']:<32} logit {row['logit']:7.3f}  xác suất {row['probability']:.3f}  {bar(row['probability'])}")
    print(f"  ({res['ms']:.1f} ms)")


def print_top(res):
    print(f"  Top {len(res['rows'])} đối tượng cho ({res['subject']}, {res['relation']}, ?) theo {res['model']}; "
          f"{res['candidates']} ứng viên, {res['hidden_total']} cạnh bị giấu trong số đó")
    for row in res["rows"]:
        mark = f"  <- cạnh {row['split']} bị giấu" if row["hidden_edge"] else ""
        print(f"    {row['rank']:>2}. {row['node']:<14} logit {row['logit']:7.3f}  xác suất {row['probability']:.3f}{mark}")
    print(f"  ({res['ms']:.1f} ms)")


def print_explain(res):
    print(f"  {res['subject']} – {res['object']} [{res['relation']}] theo {res['model']}: logit {res['logit']:.3f}, "
          f"xác suất {res['probability']:.3f}; thử bỏ {res['candidate_edges']} cạnh láng giềng")
    for row in res["rows"]:
        print(f"    tụt {row['logit_drop']:6.3f}  {row['attached_to']:<9} {row['neighbor_type']} {row['neighbor']:<14} qua «{row['relation']}»  {row['note']}")
    print(f"  ({res['ms']:.0f} ms)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kiem-tra", action="store_true", help="đối chiếu diễn giải nhanh với chạy cả đồ thị")
    args = parser.parse_args()
    t0 = time.perf_counter()
    print("Nạp đồ thị và checkpoint (không huấn luyện lại) ...")
    demo = Demo()
    print(f"Khởi động xong sau {time.perf_counter() - t0:.1f} s: " + ", ".join(f"{k} {v:.1f}" for k, v in demo.timing.items()))
    examples = demo.examples()
    ids = [(demo.node_id(e["subject"], "drug" if demo.relations()[e["relation"]]["subject_type"] == "drug" else "protein"),
            e["relation"], demo.node_id(e["object"], demo.relations()[e["relation"]]["object_type"])) for e in examples]

    if args.kiem_tra:
        from src import explain
        s, r, o = ids[0]
        res = demo.explain(s, r, o)
        print_explain(res)
        gae = demo.models["gae"]
        print("Đối chiếu với src.explain.pair_logit trên cả đồ thị (chậm, mỗi lần khoảng 1 giây):")
        base = explain.pair_logit(gae, demo.graph, demo.graph.train, (s, r, o), demo.device)
        print(f"  logit cả đồ thị {base:.5f}, logit demo {res['logit']:.5f}")
        for row in res["rows"][:3]:
            tr = demo.graph.train
            slow = base - explain.pair_logit(gae, demo.graph, np.delete(tr, row["train_row"], axis=0), (s, r, o), demo.device)
            print(f"  {row['neighbor']:<14} {row['relation']:<28} tụt (demo) {row['logit_drop']:.5f}  tụt (cả đồ thị) {slow:.5f}")
        return

    for e, (s, r, o) in zip(examples, ids):
        print(f"\n== {e['title']}")
        print_score(demo.score(s, r, o))
        if e["action"] in ("top", "explain"):
            print_top(demo.top_k(s, r, "gae", 10))
        if e["action"] == "explain":
            print_explain(demo.explain(s, r, o))


if __name__ == "__main__":
    sys.exit(main())
