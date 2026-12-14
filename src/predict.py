"""Demo đề xuất TSSS từ mô hình đã lưu, không cần nhãn hay giá TSTĐ.

python -m src.predict --query-id SIM_TD_00401
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np

from .data import DEFAULT_DATA, FEATURES, candidates, load_data, pair_features
from .final_experiment import FINAL_DIR, sha256


def load_ranker(directory=FINAL_DIR):
    directory = Path(directory)
    protocol = json.loads((directory / "final_protocol.json").read_text())
    paths = {"model8": directory / "models/lambdarank_8.txt",
             "vectorizer": directory / "models/tfidf.joblib"}
    for name, path in paths.items():
        if sha256(path) != protocol["model_sha256"][name]:
            raise ValueError("Artifact mô hình không khớp bản đã lưu")
    return lgb.Booster(model_file=str(paths["model8"])), joblib.load(paths["vectorizer"])


def recommend(query, kho, model, vectorizer, limit=3):
    if not isinstance(limit, int) or not 1 <= limit <= 3:
        raise ValueError("Số đề xuất phải từ 1 đến 3")
    for col in ("dien_tich", "mat_tien", "ngo"):
        if not np.isfinite(query[col]) or query[col] <= 0:
            raise ValueError(f"TSTĐ thiếu/không hợp lệ: {col}")
    if not np.isfinite(query["kc"]) or query["kc"] < 0:
        raise ValueError("KC của TSTĐ không hợp lệ")
    uv = candidates(query, kho)
    if uv.empty:
        result = uv.copy()
        for col in ["diem_model", *FEATURES]:
            result[col] = np.array([], dtype=float)
        return result
    f = pair_features(query, uv, vectorizer)
    result = uv.copy()
    result["diem_model"] = model.predict(f[FEATURES])
    for name in FEATURES:
        result[name] = f[name]
    result = result.sort_values(["diem_model", "ma_kho"], ascending=[False, True], kind="stable").head(limit)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-id", default="SIM_TD_00401")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--models", type=Path, default=FINAL_DIR)
    args = parser.parse_args()
    tstd, kho, _ = load_data(args.data)
    matches = tstd.loc[tstd.ma_kho.eq(args.query_id)]
    if matches.empty:
        raise ValueError("Không tìm thấy mã TSTĐ")
    query = matches.iloc[0]
    if query.tap == "test":
        raise ValueError("Demo chỉ dùng train/dev; đọc kết quả test đã lưu cho báo cáo cuối")
    model, vec = load_ranker(args.models)
    # Loại giá TSTĐ để chứng minh API đề xuất không cần giá mục tiêu hay nhãn.
    query = query.drop(labels=["gia_m2", "tap"])
    result = recommend(query, kho, model, vec)
    print(result[["ma_kho", "xa", "duong", "dien_tich", "mat_tien", "kc", "ngo",
                  "diem_model", "cung_duong", "ct_sim"]].round(4).to_string(index=False))
    print(f"Đề xuất {len(result)}/3 tài sản. Điểm là điểm xếp hạng, không phải đơn giá hoặc xác suất.")


if __name__ == "__main__":
    main()
