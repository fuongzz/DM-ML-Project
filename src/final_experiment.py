"""Thí nghiệm cuối kì với dữ liệu và cấu hình đóng băng trước khi mở test.

python -m src.final_experiment --stage dev
python -m src.final_experiment --stage test

Lần gọi test tiếp theo đọc kết quả đã lưu, không dự đoán/đánh giá lại test.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from .data import DEFAULT_DATA, FEATURES, ROOT, build_pairs, fit_text, load_data, validate_data
from .experiment import MODEL_PARAMS, evaluate, group_sizes, score_order, simple_order

FINAL_DIR = ROOT / "reports/final"
FEATURES_NO_TEXT = [c for c in FEATURES if c != "ct_sim"]
METHODS = ["Ngẫu nhiên (seed 8)", "Luật đơn giản", "Lọc POC + luật đơn giản",
           "LambdaRank (7 đặc trưng, bỏ văn bản)", "Lọc POC + LambdaRank (8 đặc trưng)",
           "LambdaRank (8 đặc trưng)"]
MAIN = METHODS[-1]
COMPARISONS = [(MAIN, METHODS[1]), (MAIN, METHODS[3]), (MAIN, METHODS[4])]


def timestamp():
    return datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def input_fingerprints(data_dir):
    return {name: sha256(Path(data_dir) / name) for name in ("tstd.csv", "kho.csv", "gui.csv")}


def code_fingerprints():
    return {name: sha256(ROOT / "src" / name)
            for name in ("data.py", "experiment.py", "final_experiment.py")}


def versions():
    import platform
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "lightgbm": lgb.__version__}


def _model_paths(directory):
    return {"model8": Path(directory) / "models/lambdarank_8.txt",
            "model7": Path(directory) / "models/lambdarank_7.txt",
            "vectorizer": Path(directory) / "models/tfidf.joblib"}


def verify_frozen(directory, data_dir, *, check_code=True):
    directory = Path(directory)
    protocol = json.loads((directory / "final_protocol.json").read_text())
    if input_fingerprints(data_dir) != protocol["data_sha256"]:
        raise ValueError("Dữ liệu khác bản đã đóng băng; không mở/chạy lại test")
    if check_code and code_fingerprints() != protocol["code_sha256"]:
        raise ValueError("Code đánh giá khác bản đã đóng băng; không mở/chạy lại test")
    for name, path in _model_paths(directory).items():
        if sha256(path) != protocol["model_sha256"][name]:
            raise ValueError(f"Mô hình khác bản đóng băng: {name}")
    return protocol


def rank_methods(pairs, model8, model7):
    """Hai predict trên cùng bảng; POC chỉ thay bộ lọc, không huấn luyện lại."""
    p8 = model8.predict(pairs[FEATURES])
    p7 = model7.predict(pairs[FEATURES_NO_TEXT])
    poc = pairs.cung_nhom_kc.eq(1) & pairs.ngo_ratio.between(.7, 1.5)
    ordered8 = score_order(pairs, p8)
    ordered_poc8 = ordered8.loc[
        ordered8.cung_nhom_kc.eq(1) & ordered8.ngo_ratio.between(.7, 1.5)]
    return {
        METHODS[0]: score_order(pairs, np.random.default_rng(8).random(len(pairs))),
        METHODS[1]: simple_order(pairs),
        METHODS[2]: simple_order(pairs.loc[poc]),
        METHODS[3]: score_order(pairs, p7),
        METHODS[4]: ordered_poc8,
        METHODS[5]: ordered8,
    }


def evaluate_methods(orders, queries, directory, split):
    results, details, selected = [], [], []
    for name in METHODS:
        metrics, detail = evaluate(orders[name], queries)
        results.append({"phuong_an": name, **metrics})
        details.append(detail.assign(phuong_an=name))
        top = orders[name].groupby("so_bc", sort=False).head(3).copy()
        top["hang"] = top.groupby("so_bc", sort=False).cumcount() + 1
        top["phuong_an"] = name
        selected.append(top)
    result = pd.DataFrame(results)
    detail = pd.concat(details, ignore_index=True)
    top3 = pd.concat(selected, ignore_index=True)
    result.to_csv(Path(directory) / f"{split}_results.csv", index=False, encoding="utf-8-sig")
    detail.to_csv(Path(directory) / f"{split}_per_query.csv", index=False, encoding="utf-8-sig")
    top3.to_csv(Path(directory) / f"{split}_top3.csv", index=False, encoding="utf-8-sig")
    return result, detail, top3


def paired_intervals(detail, comparisons=COMPARISONS, n_bootstrap=2000, seed=20261213):
    """Bootstrap ghép cặp theo query trên dự đoán đã có; không chạy lại mô hình."""
    rows = []
    for a, b in comparisons:
        aa = detail.loc[detail.phuong_an.eq(a)].set_index("so_bc")
        bb = detail.loc[detail.phuong_an.eq(b)].set_index("so_bc").reindex(aa.index)
        if aa.empty or bb[["hit3", "ndcg3"]].isna().any().any():
            raise ValueError("Thiếu query khi đối chiếu ghép cặp")
        sample = np.random.default_rng(seed).integers(0, len(aa), (n_bootstrap, len(aa)))
        for metric in ("hit3", "ndcg3"):
            diff = aa[metric].to_numpy() - bb[metric].to_numpy()
            scale = 100 if metric == "hit3" else 1
            means = diff[sample].mean(axis=1) * scale
            low, high = np.quantile(means, [.025, .975])
            rows.append({"phuong_an_A": a, "phuong_an_B": b, "metric": metric,
                         "chenh_lech_A_tru_B": diff.mean() * scale,
                         "ci95_thap": low, "ci95_cao": high, "n_query": len(aa),
                         "bootstrap": n_bootstrap, "seed": seed})
    return pd.DataFrame(rows)


def prepare_dev(data_dir=DEFAULT_DATA, output_dir=FINAL_DIR):
    """Đo dev và đóng băng cấu hình; không đọc bảng cặp hoặc dự đoán test."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final_protocol.json").exists():
        verify_frozen(out, data_dir)
        return pd.read_csv(out / "dev_results.csv")
    if (out / "test_started.json").exists():
        raise RuntimeError("Test đã được mở; không tạo lại cấu hình")
    if (out / "dev_started.json").exists():
        raise RuntimeError("Lượt dev trước chưa hoàn thành; kiểm tra log, không ghi đè tự động")
    write_json(out / "dev_started.json", {
        "created_at": timestamp(), "questions": ["8 đặc trưng so với bỏ văn bản",
            "Bộ lọc POC làm thay đổi độ phủ/trần/Hit@3 thế nào"],
        "params": MODEL_PARAMS, "features": FEATURES, "label_rule": "simulation-v1 giữ nguyên",
        "hypotheses": ["Giữ văn bản giúp khớp nhãn mô phỏng hơn", "POC có thể loại mất nhãn"],
        "test_prediction_performed": False})
    tstd, kho, gui = load_data(data_dir)
    summary = validate_data(tstd, kho, gui)
    vec = fit_text(tstd)
    train = build_pairs(tstd, kho, gui, vec, "train")
    dev = build_pairs(tstd, kho, gui, vec, "dev")
    model_dir = out / "models"
    model_dir.mkdir(exist_ok=True)
    model8 = lgb.LGBMRanker(**MODEL_PARAMS)
    model7 = lgb.LGBMRanker(**MODEL_PARAMS)
    model8.fit(train[FEATURES], train.y, group=group_sizes(train))
    model7.fit(train[FEATURES_NO_TEXT], train.y, group=group_sizes(train))
    paths = _model_paths(out)
    model8.booster_.save_model(str(paths["model8"]))
    model7.booster_.save_model(str(paths["model7"]))
    joblib.dump(vec, paths["vectorizer"])
    result, detail, _ = evaluate_methods(rank_methods(dev, model8, model7),
                                          tstd.loc[tstd.tap.eq("dev")], out, "dev")
    paired_intervals(detail).to_csv(out / "dev_paired_ci.csv", index=False)
    for name, model, features in (("8", model8, FEATURES), ("7", model7, FEATURES_NO_TEXT)):
        imp = pd.DataFrame({"dac_trung": features,
                            "gain": model.booster_.feature_importance(importance_type="gain")})
        imp["gain_%"] = imp.gain / imp.gain.sum() * 100
        imp.sort_values("gain", ascending=False).to_csv(out / f"feature_importance_{name}.csv", index=False)
    summary.to_csv(out / "data_summary.csv", encoding="utf-8-sig")
    write_json(out / "versions.json", versions())
    # Protocol này được ghi sau dev và TRƯỚC bất kỳ dự đoán nào trên test.
    protocol = {
        "version": "final-v1", "frozen_at": timestamp(), "test_opened_at_freeze": False,
        "data_sha256": input_fingerprints(data_dir), "code_sha256": code_fingerprints(),
        "model_sha256": {name: sha256(path) for name, path in paths.items()},
        "training_split": "train (400 TSTĐ), không refit train+dev",
        "evaluation_split": "test (200 TSTĐ T10/2026)", "main_method": MAIN,
        "methods": METHODS, "params": MODEL_PARAMS, "features": FEATURES,
        "ablation_features": FEATURES_NO_TEXT, "data_and_label_rule": "simulation-v1, không sửa seed/luật",
        "question": "Mô hình 8 đặc trưng có vượt luật đơn giản trên thời gian giữ riêng?",
        "hypothesis": "LambdaRank 8 đặc trưng có Hit@3/NDCG@3 tốt hơn luật đơn giản",
        "success_criteria": {"Hit@3_delta_vs_simple_min_pp": 5.0,
                             "NDCG@3_not_lower_than_simple": True, "coverage_main_min_%": 99.0},
        "secondary_questions": ["Tác động bỏ văn bản", "Tác động chỉ thay bộ lọc bằng POC"],
        "bootstrap": {"unit": "TSTĐ ghép cặp", "samples": 2000, "seed": 20261213,
                      "note": "Kho cố định dùng chung; CI không chứng minh khái quát ra dữ liệu thật"},
        "test_policy": "Một lượt dự đoán/đánh giá, các lần gọi sau chỉ đọc cache. Không điều chỉnh theo test.",
        "limitations": "Nhãn do luật trên cùng đặc trưng tạo ra; giá mô phỏng; không phải chất lượng nghiệp vụ thực tế",
    }
    write_json(out / "final_protocol.json", protocol)
    return result


def run_final_test(data_dir=DEFAULT_DATA, output_dir=FINAL_DIR):
    out = Path(output_dir)
    protocol = verify_frozen(out, data_dir)
    if (out / "test_complete.json").exists():
        complete = json.loads((out / "test_complete.json").read_text())
        for name, digest in complete["result_sha256"].items():
            if sha256(out / name) != digest:
                raise ValueError("Kết quả test đã bị thay đổi; không chạy lại tự động")
        return pd.read_csv(out / "test_results.csv")
    if (out / "test_started.json").exists():
        raise RuntimeError("Đã mở test nhưng chưa hoàn tất. Kiểm tra log; không chạy lại tự động")
    paths = _model_paths(out)
    vec = joblib.load(paths["vectorizer"])
    model8, model7 = lgb.Booster(model_file=str(paths["model8"])), lgb.Booster(model_file=str(paths["model7"]))
    tstd, kho, gui = load_data(data_dir)
    with (out / "test_started.json").open("x") as f:
        json.dump({"opened_at": timestamp(), "protocol_sha256": sha256(out / "final_protocol.json"),
                   "methods": METHODS}, f, ensure_ascii=False, indent=2)
    test = build_pairs(tstd, kho, gui, vec, "test", allow_final_test=True)
    queries = tstd.loc[tstd.tap.eq("test")]
    result, detail, top3 = evaluate_methods(rank_methods(test, model8, model7), queries, out, "test")
    paired_intervals(detail).to_csv(out / "test_paired_ci.csv", index=False)
    main_details = detail.loc[detail.phuong_an.eq(MAIN)].sort_values(["hit3", "so_bc"])
    worst = main_details.head(2).so_bc.tolist()
    best = main_details.sort_values(["hit3", "so_bc"], ascending=[False, True]).head(2).so_bc.tolist()
    top3.loc[top3.phuong_an.eq(MAIN) & top3.so_bc.isin(worst + best)].to_csv(
        out / "case_studies.csv", index=False, encoding="utf-8-sig")
    by_method = result.set_index("phuong_an")
    delta_hit = float(by_method.loc[MAIN, "Hit@3"] - by_method.loc[METHODS[1], "Hit@3"])
    criteria = protocol["success_criteria"]
    achieved = (delta_hit >= criteria["Hit@3_delta_vs_simple_min_pp"]
                and by_method.loc[MAIN, "NDCG@3"] >= by_method.loc[METHODS[1], "NDCG@3"]
                and by_method.loc[MAIN, "phu_3_uv_%"] >= criteria["coverage_main_min_%"])
    artifact_names = ["test_results.csv", "test_per_query.csv", "test_top3.csv",
                      "test_paired_ci.csv", "case_studies.csv"]
    write_json(out / "test_complete.json", {
        "completed_at": timestamp(), "test_evaluated": True, "n_test_queries": len(queries),
        "criteria_achieved": bool(achieved), "Hit@3_delta_vs_simple_pp": delta_hit,
        "result_sha256": {name: sha256(out / name) for name in artifact_names},
        "note": "Các lần chạy sau đọc kết quả lưu; không huấn luyện/chọn lại cấu hình theo test"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["dev", "test"], required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=FINAL_DIR)
    args = parser.parse_args()
    fn = prepare_dev if args.stage == "dev" else run_final_test
    print(fn(args.data, args.output).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
