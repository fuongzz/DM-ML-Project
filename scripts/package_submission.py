"""Đóng gói bản cuối bằng allowlist; không nén toàn bộ repo làm việc."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ("dev_results.csv", "dev_per_query.csv", "dev_top3.csv", "dev_paired_ci.csv",
           "test_results.csv", "test_per_query.csv", "test_top3.csv", "test_paired_ci.csv",
           "case_studies.csv", "feature_importance_8.csv", "feature_importance_7.csv",
           "data_summary.csv", "versions.json", "dev_started.json", "final_protocol.json",
           "test_started.json", "test_complete.json")


def main():
    destination = ROOT / "dist/Group18_FinalProject"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    files = [ROOT / name for name in ("README.md", "requirements.txt", "requirements-report.txt",
                                      "requirements-reproduce.txt")]
    for folder, pattern in (("src", "*.py"), ("tests", "*.py"), ("scripts", "*.py"),
                            ("notebooks", "*.ipynb")):
        files.extend(p for p in (ROOT / folder).rglob(pattern)
                     if not any(part.startswith('.') or part == "__pycache__" for part in p.relative_to(ROOT).parts))
    files.append(ROOT / "templates/report_format.docx")
    files.extend(ROOT / "data/gia_lap" / name
                 for name in ("tstd.csv", "kho.csv", "gui.csv", "manifest.json"))
    files.extend(ROOT / "reports/final" / name for name in RESULTS)
    files.extend(ROOT / "reports/final/models" / name
                 for name in ("lambdarank_8.txt", "lambdarank_7.txt", "tfidf.joblib"))
    files.extend(ROOT / "output/results" / name for name in (*RESULTS, "presentation_notes.json"))
    files.extend(ROOT / "output/pdf" / name for name in ("Group18_Baocao.pdf", "Group18_Slide.pdf"))
    files.append(ROOT / "output/docx/Group18_Baocao.docx")
    # Giữ demo tiến độ tái lập được; chỉ lấy các bảng đã công bố, không lấy backup riêng.
    files.extend(ROOT / "reports/progress" / name for name in (
        "dev_results.csv", "data_summary.csv", "feature_importance.csv", "protocol.json", "versions.json"))
    for source in files:
        if not source.is_file():
            raise FileNotFoundError(f"Thiếu file cần đóng gói: {source.relative_to(ROOT)}")
        relative = source.relative_to(ROOT)
        assert not any(part.lower() in {"agents.md", "claude.md", "tham_khao", ".env", ".git", ".venv"}
                       for part in relative.parts)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    manifest = {p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(destination.rglob('*')) if p.is_file()}
    (destination / "submission_manifest.json").write_text(json.dumps({
        "group": 18, "data": "simulation-v1 only", "files_sha256": manifest
    }, ensure_ascii=False, indent=2) + "\n")
    archive = ROOT / "dist/Group18_FinalProject.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for source in sorted(destination.rglob('*')):
            if source.is_file():
                bundle.write(source, "Group18_FinalProject/" + source.relative_to(destination).as_posix())
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert len(bundle.namelist()) == len(files) + 1
    print(f"{archive}: {len(files)+1} file, {archive.stat().st_size:,} byte")


if __name__ == "__main__":
    main()
