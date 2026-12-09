"""Audit and prepare the Mendeley four-class external dataset (leakage-hardened).

Pemeriksaan anti-kebocoran menyeluruh:
  1. Exact SHA-256 overlap terhadap BRISC2025 + duplikat internal Mendeley.
  2. Perceptual hash (pHash) overlap terhadap BRISC2025.
  3. Kemiripan visual citra otak ter-preprocess 48x48 (normal + horizontal flip) terhadap
     BRISC2025 (ambang >= NEAR_DUP_THRESHOLD).
  4. Evaluasi strict tetap diblokir sampai metadata T1-kontras, bebas augmentasi, dan
     patient/group ID terverifikasi.
  5. Re-run otomatis menghapus hasil komputasi lama di ``--output-dir`` via ``run_manager``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import GroupKFold

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import data_pipeline as dp  # noqa: E402
import run_manager as rm  # noqa: E402


CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]
CLASS_ALIASES = {
    "glioma": "glioma",
    "healthy": "no_tumor",
    "healthy_brain": "no_tumor",
    "no_tumor": "no_tumor",
    "normal": "no_tumor",
    "meningioma": "meningioma",
    "pituitary": "pituitary",
    "pituitary_macroadenoma": "pituitary",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
AUGMENTATION_TOKENS = (
    "aug",
    "flip",
    "rotate",
    "rotated",
    "noise",
    "blur",
    "synthetic",
    "generated",
    "mixup",
    "cutmix",
)
MODALITY_TOKENS = {
    "t1": "t1_candidate",
    "t1c": "t1_candidate",
    "t1ce": "t1_candidate",
    "contrast": "t1_candidate",
    "gad": "t1_candidate",
    "t2": "not_t1",
    "flair": "not_t1",
    "dwi": "not_t1",
    "adc": "not_t1",
}


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dct_2d(values: np.ndarray) -> np.ndarray:
    size = values.shape[0]
    positions = np.arange(size, dtype=np.float32)
    frequencies = np.arange(size, dtype=np.float32)[:, None]
    basis = np.cos(np.pi / size * (positions + 0.5) * frequencies)
    return basis @ values @ basis.T


def phash_hex(path: Path, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    size = hash_size * highfreq_factor
    with Image.open(path) as image:
        gray = ImageOps.grayscale(image).resize((size, size), Image.Resampling.LANCZOS)
    values = np.asarray(gray, dtype=np.float32)
    coefficients = _dct_2d(values)[:hash_size, :hash_size]
    low_frequency = coefficients[1:, 1:]
    median = float(np.median(low_frequency))
    bits = (low_frequency > median).reshape(-1)
    bit_string = "".join("1" if bit else "0" for bit in bits)
    return f"{int(bit_string, 2):0{(hash_size * hash_size - 1 + 3) // 4}x}"


def phash_distance(first: str, second: str) -> int:
    return (int(first, 16) ^ int(second, 16)).bit_count()


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def find_class_root(root: Path) -> Path:
    candidates = [root, *[path for path in root.rglob("*") if path.is_dir()]]
    for candidate in candidates:
        names = {normalize_name(path.name) for path in candidate.iterdir() if path.is_dir()}
        if len(names & set(CLASS_ALIASES)) >= 3:
            return candidate
    raise FileNotFoundError(f"Folder kelas tidak ditemukan di {root}")


def modality_status(path: Path) -> str:
    tokens = re.split(r"[^a-z0-9]+", path.stem.lower())
    for token in tokens:
        if token in MODALITY_TOKENS:
            return MODALITY_TOKENS[token]
    return "unknown"


def augmentation_status(path: Path) -> str:
    text = path.as_posix().lower()
    return "suspected_augmentation" if any(token in text for token in AUGMENTATION_TOKENS) else "not_detected"


def scan_external(root: Path) -> pd.DataFrame:
    class_root = find_class_root(root)
    records: list[dict] = []
    for class_dir in sorted(class_root.iterdir()):
        if not class_dir.is_dir():
            continue
        label = CLASS_ALIASES.get(normalize_name(class_dir.name))
        if label is None:
            continue
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
                records.append(
                    {
                        "dataset": "mendeley_82mtzd8x72_v1",
                        "image_path": str(path.resolve()),
                        "filename": path.name,
                        "label": label,
                        "modality_status": modality_status(path),
                        "augmentation_status": augmentation_status(path),
                        "group_id": "unknown",
                        "group_status": "missing_patient_id",
                        "sha256": file_sha256(path),
                        "phash": phash_hex(path),
                    }
                )
            except Exception as error:
                print(f"File dilewati karena rusak: {path} ({error})")
    columns = [
        "dataset",
        "image_path",
        "filename",
        "label",
        "modality_status",
        "augmentation_status",
        "group_id",
        "group_status",
        "sha256",
        "phash",
    ]
    frame = pd.DataFrame(records, columns=columns)
    frame["internal_exact_duplicate"] = frame.duplicated("sha256", keep="first") if not frame.empty else pd.Series(dtype=bool)
    return frame


def scan_brisc(manifest_path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    is_mask = manifest["is_mask"].astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})
    manifest = manifest[(manifest["task"] == "classification") & (~is_mask)].copy()
    root = manifest_path.parent
    records: list[dict] = []
    for row in manifest.itertuples(index=False):
        path = root / str(row.relative_path).replace("\\", "/")
        if not path.exists():
            continue
        records.append(
            {
                "dataset": "BRISC2025",
                "image_path": str(path.resolve()),
                "filename": path.name,
                "label": str(row.tumor_label),
                "modality_status": "t1_verified",
                "augmentation_status": "not_detected",
                "group_id": "unknown",
                "group_status": "missing_patient_id",
                "sha256": str(row.sha256),
                "phash": phash_hex(path),
            }
        )
    columns = [
        "dataset",
        "image_path",
        "filename",
        "label",
        "modality_status",
        "augmentation_status",
        "group_id",
        "group_status",
        "sha256",
        "phash",
    ]
    return pd.DataFrame(records, columns=columns)


def audit_phash(
    external: pd.DataFrame,
    brisc: pd.DataFrame,
    threshold: int = 6,
    visual_threshold: float = dp.NEAR_DUP_THRESHOLD,
) -> pd.DataFrame:
    """Match each external image to BRISC by SHA-256, pHash, and prep48+hflip cosine similarity."""
    result = external.copy()
    if "internal_exact_duplicate" not in result.columns:
        result["internal_exact_duplicate"] = result.duplicated("sha256", keep="first")
    if external.empty or brisc.empty:
        result["nearest_phash_distance"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
        result["exact_sha256_overlap"] = False
        result["phash_overlap"] = False
        result["nearest_brisc_cos_sim"] = pd.Series(dtype=float)
        result["visual_overlap"] = False
        result["eligible_after_overlap"] = True
        result["eligible_for_strict_eval"] = False
        return result

    internal_hashes = brisc["phash"].tolist()
    internal_sha = set(brisc["sha256"])
    distances: list[int] = []
    exact: list[bool] = []
    near: list[bool] = []
    for row in external.itertuples(index=False):
        best = min(phash_distance(row.phash, candidate) for candidate in internal_hashes)
        distances.append(best)
        exact.append(row.sha256 in internal_sha)
        near.append(best <= threshold)

    v_ext, _ = dp.compute_descriptors(external["image_path"], grid=dp.DESCRIPTOR_GRID)
    v_brisc, vf_brisc = dp.compute_descriptors(brisc["image_path"], grid=dp.DESCRIPTOR_GRID)
    max_cos, _ = dp.max_pairwise_similarity(v_ext, v_brisc, vf_brisc)

    result["nearest_phash_distance"] = distances
    result["exact_sha256_overlap"] = exact
    result["phash_overlap"] = near
    result["nearest_brisc_cos_sim"] = max_cos
    result["visual_overlap"] = max_cos >= visual_threshold
    result["eligible_after_overlap"] = ~(
        result["exact_sha256_overlap"]
        | result["phash_overlap"]
        | result["visual_overlap"]
        | result["internal_exact_duplicate"]
    )
    result["eligible_for_strict_eval"] = (
        result["eligible_after_overlap"]
        & result["modality_status"].eq("t1_verified")
        & result["augmentation_status"].eq("not_detected")
        & result["group_status"].eq("verified_patient_id")
    )
    return result


def apply_verified_metadata(frame: pd.DataFrame, metadata_path: Path | None) -> pd.DataFrame:
    result = frame.copy()
    if metadata_path is None:
        return result
    metadata = pd.read_csv(metadata_path)
    required = {"image_path", "modality_status", "group_id"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(
            "Metadata verifikasi wajib memiliki kolom: "
            + ", ".join(sorted(required))
            + ". Kurang: "
            + ", ".join(sorted(missing))
        )
    metadata = metadata.drop_duplicates("image_path", keep="last").copy()
    metadata["image_path"] = metadata["image_path"].map(lambda value: str(Path(value).resolve()))
    result["image_path"] = result["image_path"].map(lambda value: str(Path(value).resolve()))
    result = result.drop(columns=["modality_status", "group_id", "group_status"], errors="ignore")
    result = result.merge(
        metadata[
            ["image_path", "modality_status", "group_id"]
            + (["augmentation_status"] if "augmentation_status" in metadata else [])
        ],
        on="image_path",
        how="left",
        suffixes=("", "_verified"),
    )
    result["modality_status"] = (
        result["modality_status"]
        .astype(object)
        .where(result["modality_status"].notna(), np.nan)
        .map(lambda v: np.nan if pd.isna(v) or not str(v).strip() else str(v).strip())
        .fillna("unknown")
    )
    result["group_id"] = (
        result["group_id"]
        .astype(object)
        .where(result["group_id"].notna(), np.nan)
        .map(lambda v: np.nan if pd.isna(v) or not str(v).strip() else str(v).strip())
        .fillna("unknown")
    )
    result["group_status"] = np.where(result["group_id"].eq("unknown"), "missing_patient_id", "verified_patient_id")
    if "augmentation_status_verified" in result:
        result["augmentation_status"] = result["augmentation_status_verified"].fillna(result["augmentation_status"])
        result = result.drop(columns=["augmentation_status_verified"])
    return result


def mark_strict_eligibility(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    required_overlap = result.get("eligible_after_overlap", pd.Series(False, index=result.index))
    result["eligible_for_strict_eval"] = (
        required_overlap
        & result["modality_status"].eq("t1_verified")
        & result["augmentation_status"].eq("not_detected")
        & result["group_status"].eq("verified_patient_id")
    )

    def reasons(row: pd.Series) -> str:
        values = []
        if row.get("augmentation_status") == "suspected_augmentation":
            values.append("suspected_augmentation")
        if row.get("modality_status") != "t1_verified":
            values.append("t1_contrast_not_verified")
        if bool(row.get("internal_exact_duplicate", False)):
            values.append("internal_exact_duplicate")
        if bool(row.get("exact_sha256_overlap", False)) or bool(row.get("phash_overlap", False)) or bool(row.get("visual_overlap", False)):
            values.append("overlap_with_brisc")
        if row.get("group_status") != "verified_patient_id":
            values.append("patient_group_missing")
        return ";".join(values)

    result["keep_for_evaluation"] = result["eligible_for_strict_eval"]
    result["exclusion_reason"] = result.apply(reasons, axis=1)
    return result


crop_brain_pad_square = dp.crop_brain_pad_square
normalize_intensity = dp.preprocess_brain_image


def make_group_kfold(frame: pd.DataFrame, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    if "group_id" not in frame or frame["group_id"].eq("unknown").any():
        raise ValueError("GroupKFold diblokir: patient_id/group_id belum tersedia untuk semua gambar.")
    if frame["group_id"].nunique() < n_splits:
        raise ValueError("Jumlah group unik lebih kecil daripada jumlah fold.")
    splitter = GroupKFold(n_splits=n_splits)
    return list(splitter.split(frame, frame["label"], groups=frame["group_id"]))


def write_reports(external: pd.DataFrame, output_dir: Path) -> None:
    managed = rm.prepare_managed_output(output_dir, with_images=False)
    output_dir = managed.compute_dir
    external.to_csv(output_dir / "mendeley_manifest.csv", index=False)
    if external.empty:
        template = pd.DataFrame(
            columns=["image_path", "label", "modality_status", "group_id", "augmentation_status", "keep_for_evaluation"]
        )
        template.to_csv(output_dir / "verified_metadata_template.csv", index=False)
        report = pd.DataFrame(
            columns=[
                "dataset",
                "label",
                "raw_count",
                "valid_image_count",
                "after_augmentation_filter",
                "after_overlap_filter",
                "suspected_augmentation",
                "t1_verified",
                "phash_overlap",
                "visual_overlap",
                "exact_sha256_overlap",
                "internal_exact_duplicate",
                "strict_eval_eligible",
                "strict_eval_excluded",
            ]
        )
        report.to_csv(output_dir / "report_per_dataset_per_class.csv", index=False)
        modality_counts = {}
        augmentation_count = 0
        strict_count = 0
        patient_id_available = False
    else:
        template = external[["image_path", "label"]].copy()
        template["modality_status"] = "unknown"
        template["group_id"] = "unknown"
        template["augmentation_status"] = external["augmentation_status"]
        template["keep_for_evaluation"] = external.get("keep_for_evaluation", False)
        template.to_csv(output_dir / "verified_metadata_template.csv", index=False)
        grouped = external.groupby(["dataset", "label"], dropna=False)
        report = grouped.size().rename("raw_count").reset_index()
        report["valid_image_count"] = report["raw_count"]
        report["after_augmentation_filter"] = (
            grouped["augmentation_status"].apply(lambda values: (values != "suspected_augmentation").sum()).to_numpy()
        )
        report["after_overlap_filter"] = grouped["eligible_after_overlap"].sum().to_numpy()
        report["suspected_augmentation"] = (
            grouped["augmentation_status"].apply(lambda values: (values == "suspected_augmentation").sum()).to_numpy()
        )
        report["t1_verified"] = (
            grouped["modality_status"].apply(lambda values: (values == "t1_verified").sum()).to_numpy()
        )
        report["phash_overlap"] = grouped["phash_overlap"].sum().to_numpy()
        report["visual_overlap"] = grouped["visual_overlap"].sum().to_numpy()
        report["exact_sha256_overlap"] = grouped["exact_sha256_overlap"].sum().to_numpy()
        report["internal_exact_duplicate"] = grouped["internal_exact_duplicate"].sum().to_numpy()
        report["strict_eval_eligible"] = grouped["eligible_for_strict_eval"].sum().to_numpy()
        report["strict_eval_excluded"] = report["raw_count"] - report["strict_eval_eligible"]
        report.to_csv(output_dir / "report_per_dataset_per_class.csv", index=False)
        modality_counts = external["modality_status"].value_counts(dropna=False).to_dict()
        augmentation_count = int((external["augmentation_status"] == "suspected_augmentation").sum())
        strict_count = int(external.get("eligible_for_strict_eval", pd.Series(False, index=external.index)).sum())
        patient_id_available = bool(external["group_status"].eq("verified_patient_id").all())

    summary = {
        "source": "https://data.mendeley.com/datasets/82mtzd8x72/1",
        "doi": "10.17632/82mtzd8x72.1",
        "raw_images_scanned": int(len(external)),
        "classes": CLASS_NAMES,
        "modality_counts": {str(key): int(value) for key, value in modality_counts.items()},
        "t1_verified": int(modality_counts.get("t1_verified", 0)),
        "t1_candidates": int(modality_counts.get("t1_candidate", 0)),
        "modality_unknown": int(modality_counts.get("unknown", 0)),
        "augmentation_suspected": augmentation_count,
        "internal_exact_duplicates": int(external["internal_exact_duplicate"].sum()) if not external.empty else 0,
        "visual_overlap_with_brisc": int(external["visual_overlap"].sum()) if "visual_overlap" in external else 0,
        "strict_evaluation_eligible": strict_count,
        "patient_id_available": patient_id_available,
        "evaluation_status": (
            "eligible_for_strict_evaluation"
            if strict_count > 0
            else "blocked_until_T1_and_patient_metadata_are_verified"
        ),
    }
    (output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--brisc-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phash-threshold", type=int, default=6)
    parser.add_argument("--visual-threshold", type=float, default=dp.NEAR_DUP_THRESHOLD)
    parser.add_argument(
        "--verified-metadata",
        type=Path,
        default=None,
        help="CSV manual berisi image_path, modality_status=t1_verified, group_id, dan opsional augmentation_status.",
    )
    args = parser.parse_args()

    external = scan_external(args.external_root)
    external = apply_verified_metadata(external, args.verified_metadata)
    brisc = scan_brisc(args.brisc_manifest)
    audited = audit_phash(external, brisc, args.phash_threshold, args.visual_threshold)
    audited = mark_strict_eligibility(audited)
    write_reports(audited, args.output_dir)
    print(f"Mendeley images terbaca: {len(audited)}")
    print(audited.groupby("label").size().to_string())
    print(f"Internal SHA-256 duplicates: {int(audited['internal_exact_duplicate'].sum())}")
    print(f"SHA-256 overlap w/ BRISC   : {int(audited['exact_sha256_overlap'].sum())}")
    print(f"pHash overlap <= {args.phash_threshold}        : {int(audited['phash_overlap'].sum())}")
    print(f"Visual overlap >= {args.visual_threshold}     : {int(audited['visual_overlap'].sum())}")
    eligible_count = int(audited.get("eligible_for_strict_eval", pd.Series(dtype=bool)).sum())
    print(f"Eligible strict evaluation : {eligible_count}")
    if eligible_count > 0:
        print("Sebagian/seluruh data lolos verifikasi untuk evaluasi strict.")
    else:
        print("Evaluasi strict tetap diblokir sampai T1 kontras dan group pasien diverifikasi.")


if __name__ == "__main__":
    main()
