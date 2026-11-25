"""Đọc và tiền xử lý Decagon: kiểm tra thiếu, trùng, vòng lặp, cạnh hai chiều; lọc loại tác dụng phụ hiếm;
chuyển thành bảng bộ ba (chủ thể, quan hệ, đối tượng) cho bài toán dự đoán liên kết đa quan hệ.
"""

import pandas as pd

from .config import MIN_PAIRS_PER_RELATION, PROCESSED_DIR


def drug_node(cid):
    return f"drug:{cid}"


def protein_node(gene_id):
    return f"protein:{gene_id}"


def load_raw(paths):
    ppi = pd.read_csv(paths["ppi"], header=None, names=["gene_1", "gene_2"])
    targets = pd.read_csv(paths["targets"], header=None, comment="#", names=["drug", "gene"])
    polypharmacy = pd.read_csv(
        paths["polypharmacy"], header=0, names=["drug_1", "drug_2", "se_id", "se_name"]
    )
    return ppi, targets, polypharmacy


def canonical_pairs(frame, a, b, extra=()):
    """Đưa cạnh vô hướng về dạng (nhỏ, lớn) rồi bỏ trùng; trả về (bảng, số vòng lặp, số trùng)."""
    frame = frame.copy()
    self_loops = int((frame[a] == frame[b]).sum())
    frame = frame[frame[a] != frame[b]]
    low = frame[[a, b]].min(axis=1)
    high = frame[[a, b]].max(axis=1)
    frame[a], frame[b] = low, high
    before = len(frame)
    frame = frame.drop_duplicates(subset=[a, b, *extra])
    return frame.reset_index(drop=True), self_loops, before - len(frame)


def preprocess(paths):
    ppi_raw, targets_raw, poly_raw = load_raw(paths)
    stats = {
        "raw_ppi_edges": len(ppi_raw),
        "raw_target_edges": len(targets_raw),
        "raw_polypharmacy_rows": len(poly_raw),
        "raw_polypharmacy_pairs": int(poly_raw[["drug_1", "drug_2"]].drop_duplicates().shape[0]),
        "raw_drugs_polypharmacy": int(pd.concat([poly_raw["drug_1"], poly_raw["drug_2"]]).nunique()),
        "raw_side_effects": int(poly_raw["se_id"].nunique()),
        "missing_values": int(ppi_raw.isna().sum().sum() + targets_raw.isna().sum().sum()
                              + poly_raw.isna().sum().sum()),
    }

    # --- protein – protein (vô hướng)
    ppi, loops, dups = canonical_pairs(ppi_raw, "gene_1", "gene_2")
    stats.update(ppi_self_loops_removed=loops, ppi_duplicates_removed=dups)

    # --- thuốc → protein đích (có hướng)
    targets = targets_raw.drop_duplicates().reset_index(drop=True)
    stats["target_duplicates_removed"] = len(targets_raw) - len(targets)

    # --- thuốc – thuốc theo loại tác dụng phụ (vô hướng, mỗi loại là một quan hệ)
    poly, loops, dups = canonical_pairs(poly_raw, "drug_1", "drug_2", extra=("se_id",))
    stats.update(poly_self_loops_removed=loops, poly_duplicates_removed=dups)
    names = poly.groupby("se_id")["se_name"].agg(lambda s: s.mode().iloc[0])
    pairs_per_se = poly.groupby("se_id").size()
    keep_se = pairs_per_se[pairs_per_se >= MIN_PAIRS_PER_RELATION].index
    stats["min_pairs_per_relation"] = MIN_PAIRS_PER_RELATION
    stats["side_effects_removed_rare"] = int(len(pairs_per_se) - len(keep_se))
    stats["rare_side_effect_rows_removed"] = int((~poly["se_id"].isin(keep_se)).sum())
    poly = poly[poly["se_id"].isin(keep_se)].reset_index(drop=True)

    # --- thống kê nút sau xử lý
    poly_drugs = set(poly["drug_1"]) | set(poly["drug_2"])
    target_drugs = set(targets["drug"])
    ppi_genes = set(ppi["gene_1"]) | set(ppi["gene_2"])
    target_genes = set(targets["gene"])
    drugs = sorted(poly_drugs | target_drugs)
    genes = sorted(ppi_genes | target_genes)
    stats.update(
        drugs=len(drugs),
        proteins=len(genes),
        drugs_with_targets=len(target_drugs),
        target_drugs_not_in_polypharmacy=len(target_drugs - poly_drugs),
        target_genes_not_in_ppi=len(target_genes - ppi_genes),
        ppi_edges=len(ppi),
        target_edges=len(targets),
        polypharmacy_rows=len(poly),
        polypharmacy_pairs=int(poly[["drug_1", "drug_2"]].drop_duplicates().shape[0]),
        side_effects=int(poly["se_id"].nunique()),
    )

    # --- bảng bộ ba (subject, relation, object)
    triples = pd.concat([
        pd.DataFrame({
            "subject": ppi["gene_1"].map(protein_node), "relation": "ppi",
            "object": ppi["gene_2"].map(protein_node)}),
        pd.DataFrame({
            "subject": targets["drug"].map(drug_node), "relation": "drug_target",
            "object": targets["gene"].map(protein_node)}),
        pd.DataFrame({
            "subject": poly["drug_1"].map(drug_node), "relation": "se:" + poly["se_id"],
            "object": poly["drug_2"].map(drug_node)}),
    ], ignore_index=True)

    relations = pd.concat([
        pd.DataFrame([
            {"relation": "ppi", "kind": "protein-protein", "name": "protein-protein interaction",
             "edges": len(ppi)},
            {"relation": "drug_target", "kind": "drug-protein", "name": "drug target",
             "edges": len(targets)},
        ]),
        pd.DataFrame({
            "relation": "se:" + pairs_per_se.loc[keep_se].index,
            "kind": "drug-drug",
            "name": names.loc[keep_se].values,
            "edges": pairs_per_se.loc[keep_se].values,
        }),
    ], ignore_index=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    triples.to_csv(PROCESSED_DIR / "triples.csv.gz", index=False)
    relations.to_csv(PROCESSED_DIR / "relations.csv", index=False)
    return {"ppi": ppi, "targets": targets, "poly": poly, "relations": relations,
            "drugs": drugs, "genes": genes}, stats
