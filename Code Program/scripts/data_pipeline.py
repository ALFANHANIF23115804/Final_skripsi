"""Pipeline data & pencegahan data leakage terpusat untuk EdgeNeXt BRISC2025.

Seluruh script (notebook, evaluate_per_class.py, audit_kebocoran.py, smote_images.py,
visualisasi_preprocessing.py) memakai definisi preprocessing, deskriptor kemiripan,
aturan deduplikasi, dan validasi nol-kebocoran dari modul ini agar tidak pernah
terjadi ketidakkonsistenan antar script.

Pencegahan data leakage sampai ke akar:
  1. Deduplikasi exact SHA-256 antara train dan test (test resmi tidak diubah) serta
     deduplikasi internal train. Konflik label pada hash identik langsung diblokir.
  2. Deteksi near-duplicate pada tampilan citra ter-preprocess (crop otak + pad persegi +
     normalisasi persentil 1-99, grid 48x48) mencakup citra normal MAUPUN horizontal flip
     (mirror), karena training & TTA memakai horizontal flip.
  3. Penghapusan klaster transitif terhadap test: seluruh komponen terhubung di train yang
     memiliki kemiripan >= NEAR_DUP_THRESHOLD dengan test dikeluarkan dari train agar irisan
     pasien yang sama tidak ikut masuk train atau validation.
  4. Pembagian train/validation menggunakan StratifiedGroupKFold berbasis komponen terhubung
     kemiripan (normal + horizontal flip), sehingga gambar mirip / proksi pasien sama tidak
     pernah terpecah antara train dan validation.
  5. Asersi keras (assert_zero_leakage) dijalankan otomatis sebelum training/evaluasi.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, ImageOps
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

ImageFile.LOAD_TRUNCATED_IMAGES = False

CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Ambang kemiripan kosinus pada deskriptor citra otak ter-preprocess 48x48 (normal + hflip).
# Pada BRISC2025, ambang 0.95 menghilangkan seluruh kembaran visual dan irisan berdekatan
# dari pasien yang sama (max val->train < 0.95, max test->train < 0.95, max test->val < 0.95)
# sambil menjaga ukuran klaster tetap sehat (max group size <= 8) dan kelas tetap seimbang.
NEAR_DUP_THRESHOLD = 0.95
DESCRIPTOR_GRID = 48
CHECK_HFLIP = True
REMOVE_TRANSITIVE_TEST_CLUSTERS = True


def resolve_project_root(hint: str | Path | None = None) -> Path:
    """Temukan folder Code Program secara dinamis tanpa hardcode kaku."""
    candidates: list[Path] = []
    if hint is not None:
        candidates.append(Path(hint))
    here = Path(__file__).resolve()
    candidates.extend([here.parents[1], Path.cwd(), Path.cwd().parent])
    for cand in candidates:
        cand = cand.resolve()
        if (cand / "scripts").is_dir() and (
            (cand / "brisc2025-v6").is_dir() or (cand.parent / "brisc2025-v6").is_dir()
        ):
            return cand
    return here.parents[1]


def resolve_data_dir(project_root: str | Path | None = None) -> Path:
    root = resolve_project_root(project_root)
    candidates = [
        root / "brisc2025-v6" / "brisc2025" / "classification_task",
        root.parent / "brisc2025-v6" / "brisc2025" / "classification_task",
    ]
    for candidate in candidates:
        if (candidate / "train").is_dir() and (candidate / "test").is_dir():
            return candidate.resolve()
    checked = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Dataset classification_task tidak ditemukan. Lokasi yang diperiksa:\n" + checked
    )


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_plane(filename: str) -> str:
    name = filename.lower()
    tokens = set(re.split(r"[_\-.]+", name))
    if "axial" in name or "ax" in tokens:
        return "axial"
    if "coronal" in name or "co" in tokens:
        return "coronal"
    if "sagittal" in name or "sa" in tokens:
        return "sagittal"
    return "unknown"


def brain_crop_box(image: Image.Image) -> tuple[int, int, int, int] | None:
    gray = np.asarray(ImageOps.grayscale(image), dtype=np.float32)
    low, high = np.percentile(gray, [5, 99])
    threshold = max(3.0, low + 0.12 * (high - low))
    foreground = gray > threshold
    rows = np.flatnonzero(foreground.any(axis=1))
    cols = np.flatnonzero(foreground.any(axis=0))
    if len(rows) and len(cols):
        return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)
    return None


def crop_brain_pad_square(image: Image.Image) -> Image.Image:
    box = brain_crop_box(image)
    if box is not None:
        image = image.crop(box)
    side = max(image.size)
    left = (side - image.width) // 2
    top = (side - image.height) // 2
    return ImageOps.expand(
        image,
        border=(left, top, side - image.width - left, side - image.height - top),
        fill=0,
    ).convert("RGB")


def preprocess_brain_image(image: Image.Image, image_size: int = 224) -> Image.Image:
    """Preprocessing deterministik per gambar (tanpa statistik lintas-sampel -> nol leakage)."""
    image = crop_brain_pad_square(image).resize(
        (int(image_size), int(image_size)), Image.Resampling.LANCZOS
    )
    array = np.asarray(ImageOps.grayscale(image), dtype=np.float32)
    low, high = np.percentile(array, [1, 99])
    if high <= low:
        normalized = np.zeros_like(array, dtype=np.uint8)
    else:
        normalized = np.clip((array - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(normalized, mode="L").convert("RGB")


def mask_to_model_view(image: Image.Image, mask: Image.Image, image_size: int) -> np.ndarray:
    mask = mask.convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    box = brain_crop_box(image)
    if box is not None:
        mask = mask.crop(box)
    side = max(mask.size)
    left = (side - mask.width) // 2
    top = (side - mask.height) // 2
    mask = ImageOps.expand(
        mask, border=(left, top, side - mask.width - left, side - mask.height - top), fill=0
    ).resize((int(image_size), int(image_size)), Image.Resampling.NEAREST)
    return np.asarray(mask) > 127


def brain_descriptor_pair(image_path: str | Path, grid: int = DESCRIPTOR_GRID) -> tuple[np.ndarray, np.ndarray]:
    """Deskriptor citra otak ter-preprocess (normal & horizontal flip), ternormalisasi L2.

    Menerapkan crop otak + pad persegi + resize ``grid x grid`` + normalisasi persentil 1-99
    agar deteksi near-duplicate selaras dengan citra yang benar-benar dilihat model.
    """
    with Image.open(image_path) as source:
        gray = np.asarray(ImageOps.grayscale(source), dtype=np.float32)
    low, high = np.percentile(gray, [5, 99])
    threshold = max(3.0, low + 0.12 * (high - low))
    foreground = gray > threshold
    rows = np.flatnonzero(foreground.any(axis=1))
    cols = np.flatnonzero(foreground.any(axis=0))
    if len(rows) and len(cols):
        gray = gray[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    h, w = gray.shape
    side = max(h, w)
    padded = np.zeros((side, side), dtype=np.float32)
    top = (side - h) // 2
    left = (side - w) // 2
    padded[top : top + h, left : left + w] = gray
    small = np.asarray(
        Image.fromarray(np.clip(padded, 0, 255).astype(np.uint8), mode="L").resize(
            (grid, grid), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    p1, p99 = np.percentile(small, [1, 99])
    if p99 > p1:
        small = np.clip((small - p1) / (p99 - p1), 0.0, 1.0)
    else:
        small = np.zeros_like(small)

    v = small.ravel()
    v = v - v.mean()
    v = v / (np.linalg.norm(v) + 1e-6)

    vf = np.fliplr(small).ravel()
    vf = vf - vf.mean()
    vf = vf / (np.linalg.norm(vf) + 1e-6)
    return v.astype(np.float32), vf.astype(np.float32)


def compute_descriptors(
    paths: list[str] | pd.Series, grid: int = DESCRIPTOR_GRID
) -> tuple[np.ndarray, np.ndarray]:
    """Hitung matriks deskriptor (normal, hflip) berbentuk (N, grid*grid)."""
    path_list = [str(p) for p in paths]
    if not path_list:
        empty = np.empty((0, grid * grid), dtype=np.float32)
        return empty, empty
    pairs = [brain_descriptor_pair(p, grid=grid) for p in path_list]
    return (
        np.stack([normal for normal, _ in pairs]),
        np.stack([flipped for _, flipped in pairs]),
    )


def max_pairwise_similarity(
    query_vec: np.ndarray,
    ref_vec: np.ndarray,
    ref_flip_vec: np.ndarray | None = None,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Hitung kemiripan maksimum & indeks terdekat tiap query terhadap ref (normal + hflip)."""
    n = len(query_vec)
    if n == 0 or len(ref_vec) == 0:
        return np.empty(n, dtype=np.float32), np.empty(n, dtype=np.int64)
    best_sim = np.empty(n, dtype=np.float32)
    best_idx = np.empty(n, dtype=np.int64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        q = query_vec[start:end]
        sim = q @ ref_vec.T
        if ref_flip_vec is not None:
            sim = np.maximum(sim, q @ ref_flip_vec.T)
        best_idx[start:end] = sim.argmax(axis=1)
        best_sim[start:end] = sim.max(axis=1)
    return best_sim, best_idx


def scan_split(
    data_dir: str | Path,
    split_name: str,
    class_names: list[str] = CLASS_NAMES,
    verify_images: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Baca manifest satu split (train/test) sekaligus verifikasi integritas file."""
    split_dir = Path(data_dir) / split_name
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Folder split tidak ditemukan: {split_dir}")

    records: list[dict[str, Any]] = []
    corrupt: list[dict[str, Any]] = []
    for label_id, class_name in enumerate(class_names):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Folder kelas {class_name!r} tidak ditemukan: {class_dir}")
        for image_path in sorted(class_dir.iterdir()):
            if not (image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS):
                continue
            resolved = image_path.resolve()
            try:
                with Image.open(resolved) as img:
                    img_w, img_h = img.size
                    if verify_images:
                        img.verify()
            except Exception as error:
                if verify_images:
                    corrupt.append({"image_path": str(resolved), "split": split_name, "error": str(error)})
                    continue
                raise
            records.append(
                {
                    "image_path": str(resolved),
                    "split": split_name,
                    "label": class_name,
                    "label_id": label_id,
                    "filename": resolved.name,
                    "plane": detect_plane(resolved.name),
                    "width": int(img_w),
                    "height": int(img_h),
                    "file_sha256": file_sha256(resolved),
                }
            )
    if not records:
        raise RuntimeError(f"Tidak ada gambar valid di {split_dir}")
    return pd.DataFrame(records).reset_index(drop=True), pd.DataFrame(corrupt)


@dataclass
class SplitBundle:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_all_clean_df: pd.DataFrame
    removed_exact_test_dup_df: pd.DataFrame
    removed_internal_dup_df: pd.DataFrame
    removed_near_test_cluster_df: pd.DataFrame
    corrupt_df: pd.DataFrame
    quality_report_df: pd.DataFrame
    audit_report: dict[str, Any]


def build_leakage_free_splits(
    data_dir: str | Path,
    *,
    class_names: list[str] = CLASS_NAMES,
    val_size: float = 0.20,
    seed: int = 42,
    near_dup_threshold: float = NEAR_DUP_THRESHOLD,
    descriptor_grid: int = DESCRIPTOR_GRID,
    check_hflip: bool = CHECK_HFLIP,
    remove_transitive_test_clusters: bool = REMOVE_TRANSITIVE_TEST_CLUSTERS,
    verify_images: bool = True,
    skip_visual_dedup: bool = False,
) -> SplitBundle:
    """Bangun pembagian train/validation/test yang terverifikasi bebas data leakage."""
    if not (0.0 < float(val_size) < 1.0):
        raise ValueError(f"val_size harus berada di antara 0 dan 1, bukan {val_size}")
    raw_train_df, corrupt_train = scan_split(
        data_dir, "train", class_names=class_names, verify_images=verify_images
    )
    test_df, corrupt_test = scan_split(
        data_dir, "test", class_names=class_names, verify_images=verify_images
    )
    corrupt_df = pd.concat([corrupt_train, corrupt_test], ignore_index=True)
    if not corrupt_df.empty:
        raise RuntimeError(
            f"Ditemukan {len(corrupt_df)} file gambar rusak. Perbaiki dataset sebelum training."
        )

    # Cek konflik label pada hash yang identik
    train_conflicts = raw_train_df.groupby("file_sha256")["label"].nunique()
    if (train_conflicts > 1).any():
        bad = train_conflicts[train_conflicts > 1].index.tolist()
        raise RuntimeError(f"Konflik label pada hash identik di train: {len(bad)} hash ({bad[:3]})")
    test_conflicts = test_df.groupby("file_sha256")["label"].nunique()
    if (test_conflicts > 1).any():
        bad = test_conflicts[test_conflicts > 1].index.tolist()
        raise RuntimeError(f"Konflik label pada hash identik di test: {len(bad)} hash ({bad[:3]})")

    # Tandai duplikat internal di test (test resmi tetap utuh, tetapi juga dilacak untuk metrik bersih)
    test_df = test_df.copy()
    test_df["is_internal_test_duplicate"] = test_df.duplicated("file_sha256", keep="first")

    # 1. Hapus duplikat exact SHA-256 terhadap test & internal train
    test_hashes = set(test_df["file_sha256"])
    removed_exact_test_dup_df = raw_train_df[raw_train_df["file_sha256"].isin(test_hashes)].copy()
    no_test_dup_df = raw_train_df[~raw_train_df["file_sha256"].isin(test_hashes)].copy()
    removed_internal_dup_df = no_test_dup_df[
        no_test_dup_df.duplicated("file_sha256", keep="first")
    ].copy()
    clean_train_df = no_test_dup_df.drop_duplicates("file_sha256", keep="first").reset_index(drop=True)

    # 2. Deteksi near-duplicate (normal + hflip) + penghapusan klaster transitif terhadap test
    if skip_visual_dedup:
        removed_near_test_cluster_df = clean_train_df.iloc[0:0].copy()
        clean_train_df["group_id"] = np.arange(len(clean_train_df), dtype=int)
        direct_near_count = 0
        vt = vtf = vs = vsf = None
    else:
        vt, vtf = compute_descriptors(clean_train_df["image_path"], grid=descriptor_grid)
        vs, vsf = compute_descriptors(test_df["image_path"], grid=descriptor_grid)

        sim_tr_te_max, nearest_te_idx = max_pairwise_similarity(
            vt, vs, vsf if check_hflip else None
        )
        direct_leak_mask = sim_tr_te_max >= near_dup_threshold
        direct_near_count = int(direct_leak_mask.sum())

        # Bangun graf kemiripan internal train (normal + hflip) untuk proxy pasien
        sim_tr_tr = vt @ vt.T
        if check_hflip:
            sim_tr_tr = np.maximum(sim_tr_tr, vt @ vtf.T)
        sim_tr_tr = np.maximum(sim_tr_tr, sim_tr_tr.T)
        _, raw_groups = connected_components(
            csr_matrix(sim_tr_tr >= near_dup_threshold), directed=False
        )

        if remove_transitive_test_clusters:
            leaked_group_ids = set(raw_groups[direct_leak_mask])
            cluster_leak_mask = np.isin(raw_groups, list(leaked_group_ids))
        else:
            cluster_leak_mask = direct_leak_mask

        removed_near_test_cluster_df = clean_train_df[cluster_leak_mask].copy()
        removed_near_test_cluster_df["max_test_similarity"] = sim_tr_te_max[cluster_leak_mask]
        removed_near_test_cluster_df["nearest_test_filename"] = (
            test_df["filename"].iloc[nearest_te_idx[cluster_leak_mask]].to_numpy()
        )
        removed_near_test_cluster_df["removal_reason"] = np.where(
            direct_leak_mask[cluster_leak_mask],
            "direct_near_duplicate_of_test",
            "transitive_same_cluster_with_test_near_duplicate",
        )

        clean_train_df = clean_train_df[~cluster_leak_mask].reset_index(drop=True)
        if clean_train_df.empty:
            raise RuntimeError(
                f"Seluruh data train tersaring pada near_dup_threshold={near_dup_threshold}. "
                "Periksa dataset atau ambang kemiripan."
            )
        clean_train_df["group_id"] = raw_groups[~cluster_leak_mask]
        vt = vt[~cluster_leak_mask]
        vtf = vtf[~cluster_leak_mask]

    # 3. StratifiedGroupKFold (train/val bebas kebocoran grup)
    n_splits = max(2, round(1.0 / val_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(
        sgkf.split(clean_train_df, clean_train_df["label"], groups=clean_train_df["group_id"])
    )
    train_df = clean_train_df.iloc[train_idx].reset_index(drop=True)
    val_df = clean_train_df.iloc[val_idx].reset_index(drop=True)
    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df = test_df.reset_index(drop=True)

    # 4. Asersi keras bebas data leakage
    audit_report = assert_zero_leakage(
        train_df,
        val_df,
        test_df,
        near_dup_threshold=near_dup_threshold,
        check_hflip=check_hflip,
        precomputed_vectors=None
        if skip_visual_dedup
        else (vt[train_idx], vtf[train_idx], vt[val_idx], vtf[val_idx], vs, vsf),
        skip_visual_check=skip_visual_dedup,
    )
    audit_report["direct_near_test_removed"] = direct_near_count
    audit_report["transitive_cluster_removed"] = int(len(removed_near_test_cluster_df) - direct_near_count)
    audit_report["near_dup_threshold"] = float(near_dup_threshold)
    audit_report["descriptor_grid"] = int(descriptor_grid)
    audit_report["check_hflip"] = bool(check_hflip)
    audit_report["remove_transitive_test_clusters"] = bool(remove_transitive_test_clusters)

    quality_report_df = pd.DataFrame(
        {
            "item": [
                "train_original",
                "train_test_exact_duplicates_removed",
                "train_internal_exact_duplicates_removed",
                "train_test_direct_near_duplicates_removed",
                "train_test_transitive_cluster_removed",
                "train_test_total_near_cluster_removed",
                "train_after_cleanup",
                "train_split_final",
                "validation_split_final",
                "test_original_unchanged",
                "test_internal_exact_duplicates_flagged",
            ],
            "count": [
                len(raw_train_df),
                len(removed_exact_test_dup_df),
                len(removed_internal_dup_df),
                direct_near_count,
                len(removed_near_test_cluster_df) - direct_near_count,
                len(removed_near_test_cluster_df),
                len(clean_train_df),
                len(train_df),
                len(val_df),
                len(test_df),
                int(test_df["is_internal_test_duplicate"].sum()),
            ],
        }
    )

    return SplitBundle(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_all_clean_df=clean_train_df,
        removed_exact_test_dup_df=removed_exact_test_dup_df,
        removed_internal_dup_df=removed_internal_dup_df,
        removed_near_test_cluster_df=removed_near_test_cluster_df,
        corrupt_df=corrupt_df,
        quality_report_df=quality_report_df,
        audit_report=audit_report,
    )


def assert_zero_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    near_dup_threshold: float = NEAR_DUP_THRESHOLD,
    check_hflip: bool = CHECK_HFLIP,
    descriptor_grid: int = DESCRIPTOR_GRID,
    precomputed_vectors: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    skip_visual_check: bool = False,
) -> dict[str, Any]:
    """Verifikasi keras bahwa tidak ada kebocoran path, hash, group, maupun kemiripan visual."""
    p_tr = {str(Path(p).resolve()) for p in train_df["image_path"]}
    p_va = {str(Path(p).resolve()) for p in val_df["image_path"]}
    p_te = {str(Path(p).resolve()) for p in test_df["image_path"]}

    path_overlaps = {
        "train_val_path_overlap": len(p_tr & p_va),
        "train_test_path_overlap": len(p_tr & p_te),
        "val_test_path_overlap": len(p_va & p_te),
    }
    for k, v in path_overlaps.items():
        if v != 0:
            raise AssertionError(f"DATA LEAKAGE TERDETEKSI ({k}={v})!")

    h_tr = {str(x) for x in train_df["file_sha256"] if str(x).strip()}
    h_va = {str(x) for x in val_df["file_sha256"] if str(x).strip()}
    h_te = {str(x) for x in test_df["file_sha256"] if str(x).strip()}

    hash_overlaps = {
        "train_val_sha256_overlap": len(h_tr & h_va),
        "train_test_sha256_overlap": len(h_tr & h_te),
        "val_test_sha256_overlap": len(h_va & h_te),
    }
    for k, v in hash_overlaps.items():
        if v != 0:
            raise AssertionError(f"DATA LEAKAGE TERDETEKSI ({k}={v})!")

    group_overlap = 0
    if "group_id" in train_df.columns and "group_id" in val_df.columns:
        g_tr = set(train_df["group_id"].dropna())
        g_va = set(val_df["group_id"].dropna())
        group_overlap = len(g_tr & g_va)
        if group_overlap != 0:
            raise AssertionError(f"DATA LEAKAGE TERDETEKSI (train_val_group_overlap={group_overlap})!")

    report: dict[str, Any] = {
        **path_overlaps,
        **hash_overlaps,
        "train_val_group_overlap": group_overlap,
        "visual_check_performed": not skip_visual_check,
    }

    if not skip_visual_check:
        if precomputed_vectors is not None:
            v_tr, vf_tr, v_va, vf_va, v_te, vf_te = precomputed_vectors
        else:
            # Hanya evaluasi sampel asli (non-sintetis) pada cek visual antar split
            tr_real = train_df[~train_df["synthetic"].astype(bool)] if "synthetic" in train_df.columns else train_df
            v_tr, vf_tr = compute_descriptors(tr_real["image_path"], grid=descriptor_grid)
            v_va, vf_va = compute_descriptors(val_df["image_path"], grid=descriptor_grid)
            v_te, vf_te = compute_descriptors(test_df["image_path"], grid=descriptor_grid)

        sim_va_tr, _ = max_pairwise_similarity(v_va, v_tr, vf_tr if check_hflip else None)
        sim_te_tr, _ = max_pairwise_similarity(v_te, v_tr, vf_tr if check_hflip else None)
        sim_te_va, _ = max_pairwise_similarity(v_te, v_va, vf_va if check_hflip else None)

        leak_va_tr = int((sim_va_tr >= near_dup_threshold).sum())
        leak_te_tr = int((sim_te_tr >= near_dup_threshold).sum())
        leak_te_va = int((sim_te_va >= near_dup_threshold).sum())

        report.update(
            {
                "val_to_train_max_sim": float(sim_va_tr.max()) if len(sim_va_tr) else 0.0,
                "val_to_train_median_sim": float(np.median(sim_va_tr)) if len(sim_va_tr) else 0.0,
                "val_to_train_near_dup_count": leak_va_tr,
                "test_to_train_max_sim": float(sim_te_tr.max()) if len(sim_te_tr) else 0.0,
                "test_to_train_median_sim": float(np.median(sim_te_tr)) if len(sim_te_tr) else 0.0,
                "test_to_train_near_dup_count": leak_te_tr,
                "test_to_val_max_sim": float(sim_te_va.max()) if len(sim_te_va) else 0.0,
                "test_to_val_median_sim": float(np.median(sim_te_va)) if len(sim_te_va) else 0.0,
                "test_to_val_near_dup_count": leak_te_va,
            }
        )
        if leak_va_tr > 0 or leak_te_tr > 0 or leak_te_va > 0:
            raise AssertionError(
                f"DATA LEAKAGE VISUAL TERDETEKSI (>= {near_dup_threshold}): "
                f"val->train={leak_va_tr}, test->train={leak_te_tr}, test->val={leak_te_va}"
            )

    report["status"] = "PASS_ZERO_LEAKAGE"
    return report


def assert_smote_zero_leakage(
    smote_sources_df: pd.DataFrame,
    train_real_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Pastikan 100% induk gambar SMOTE hanya berasal dari train_real_df (bukan val/test)."""
    if smote_sources_df is None or smote_sources_df.empty:
        return {"synthetic_count": 0, "status": "PASS_NO_SMOTE"}

    parents = {
        str(Path(p).resolve())
        for p in set(smote_sources_df["parent_a"]).union(set(smote_sources_df["parent_b"]))
    }
    train_paths = {str(Path(p).resolve()) for p in train_real_df["image_path"]}
    val_paths = {str(Path(p).resolve()) for p in val_df["image_path"]}
    test_paths = {str(Path(p).resolve()) for p in test_df["image_path"]}

    in_val = len(parents & val_paths)
    in_test = len(parents & test_paths)
    outside_train = len(parents - train_paths)
    if in_val > 0 or in_test > 0 or outside_train > 0:
        raise AssertionError(
            f"DATA LEAKAGE SMOTE TERDETEKSI: in_val={in_val}, in_test={in_test}, outside_train={outside_train}"
        )

    return {
        "synthetic_count": int(len(smote_sources_df)),
        "unique_parents": int(len(parents)),
        "parents_in_val": in_val,
        "parents_in_test": in_test,
        "parents_outside_train": outside_train,
        "status": "PASS_ZERO_LEAKAGE",
    }
