"""SMOTE untuk citra MRI (hanya dipakai pada data TRAIN setelah split bebas-leakage).

Perbaikan anti-leakage & kualitas:
  1. Memverifikasi bahwa train_df tidak memiliki irisan path/hash dengan val_df/test_df
     (jika diberikan) sebelum membuat satu pun gambar sintetis.
  2. Menghapus isi folder output_dir SMOTE sebelumnya secara otomatis agar gambar sintetis
     lama tidak bercampur dengan run baru.
  3. Menandai baris sintetis dengan ``already_preprocessed=True`` sehingga DataLoader
     TIDAK menerapkan ``preprocess_brain_image`` dua kali pada citra sintetis.
  4. Menghitung SHA-256 nyata untuk tiap file PNG sintetis dan mencatat ``group_id`` induk.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.neighbors import NearestNeighbors

from data_pipeline import file_sha256


def _vector(path: str, preprocess_fn: Callable, image_size: int) -> np.ndarray:
    with Image.open(path) as source:
        image = preprocess_fn(source.convert("RGB"), image_size)
    return np.asarray(image.convert("L"), dtype=np.float32).ravel() / 255.0


def smote_oversample(
    train_df: pd.DataFrame,
    preprocess_fn: Callable,
    output_dir: str | Path,
    class_names: list[str],
    image_size: int = 224,
    k_neighbors: int = 5,
    same_plane: bool = True,
    max_lambda: float = 0.3,
    max_dist_percentile: float = 50.0,
    seed: int = 42,
    val_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kembalikan (train_df + sintetis, tabel_sumber_sintetis)."""
    if train_df.empty:
        raise ValueError("train_df kosong; tidak dapat menjalankan SMOTE.")

    # Cegah SMOTE ganda jika cell dijalankan ulang tanpa sengaja
    if "synthetic" in train_df.columns and train_df["synthetic"].astype(bool).any():
        raise ValueError(
            "train_df sudah berisi sampel sintetis! Jalankan SMOTE hanya pada data train asli (train_real_df)."
        )

    # Guard anti-leakage terhadap val_df dan test_df
    train_paths = {str(Path(p).resolve()) for p in train_df["image_path"]}
    train_hashes = set(train_df["file_sha256"]) if "file_sha256" in train_df.columns else set()
    for split_label, other_df in [("validation", val_df), ("test", test_df)]:
        if other_df is None or other_df.empty:
            continue
        other_paths = {str(Path(p).resolve()) for p in other_df["image_path"]}
        if train_paths & other_paths:
            raise AssertionError(f"SMOTE diblokir: terdapat irisan image_path antara train dan {split_label}.")
        if train_hashes and "file_sha256" in other_df.columns:
            other_hashes = set(other_df["file_sha256"])
            if train_hashes & other_hashes:
                raise AssertionError(f"SMOTE diblokir: terdapat irisan file_sha256 antara train dan {split_label}.")

    rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = train_df["label"].value_counts()
    target = int(counts.max())

    new_rows: list[dict] = []
    sources: list[dict] = []
    for class_name in class_names:
        class_frame = train_df[train_df["label"] == class_name].reset_index(drop=True)
        need = target - len(class_frame)
        if need <= 0:
            continue
        if class_frame.empty:
            raise RuntimeError(f"{class_name}: tidak ada gambar pada train_df untuk SMOTE.")
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        vectors = np.stack([_vector(p, preprocess_fn, image_size) for p in class_frame["image_path"]])

        use_plane = same_plane and "plane" in class_frame.columns
        groups = (
            {plane: idx.to_numpy() for plane, idx in class_frame.groupby("plane").groups.items()}
            if use_plane
            else {"semua": np.arange(len(class_frame))}
        )
        usable = {g: idx for g, idx in groups.items() if len(idx) >= 2}
        if not usable:
            raise RuntimeError(f"{class_name}: tidak ada kelompok dengan >= 2 gambar untuk SMOTE.")

        pair_a: list[int] = []
        pair_b: list[int] = []
        pair_group: list[str] = []
        for g, idx in usable.items():
            k = min(k_neighbors, len(idx) - 1)
            nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute").fit(vectors[idx])
            dist, neigh = nn.kneighbors(vectors[idx])
            dist, neigh = dist[:, 1:], neigh[:, 1:]
            limit = np.percentile(dist, max_dist_percentile)
            for a in range(len(idx)):
                for col in range(neigh.shape[1]):
                    if dist[a, col] <= limit:
                        pair_a.append(int(idx[a]))
                        pair_b.append(int(idx[neigh[a, col]]))
                        pair_group.append(g)
        if not pair_a:
            raise RuntimeError(f"{class_name}: tidak ada pasangan tetangga yang lolos penyaringan jarak.")

        has_group = "group_id" in class_frame.columns
        for n in range(need):
            p = int(rng.integers(len(pair_a)))
            a, b, g = pair_a[p], pair_b[p], pair_group[p]
            lam = float(rng.random()) * max_lambda
            vec = vectors[a] + lam * (vectors[b] - vectors[a])
            array = np.clip(vec.reshape(image_size, image_size) * 255.0, 0, 255).astype(np.uint8)
            path = class_dir / f"smote_{class_name}_{n:04d}.png"
            Image.fromarray(array, mode="L").save(path)
            resolved_path = path.resolve()
            parent_a = class_frame.loc[a, "image_path"]
            parent_b = class_frame.loc[b, "image_path"]
            group_a = int(class_frame.loc[a, "group_id"]) if has_group else -1
            group_b = int(class_frame.loc[b, "group_id"]) if has_group else -1
            new_rows.append(
                {
                    "image_path": str(resolved_path),
                    "split": "train",
                    "label": class_name,
                    "label_id": class_names.index(class_name),
                    "filename": resolved_path.name,
                    "plane": g if g != "semua" else "unknown",
                    "file_sha256": file_sha256(resolved_path),
                    "group_id": group_a,
                    "synthetic": True,
                    "already_preprocessed": True,
                }
            )
            sources.append(
                {
                    "synthetic": resolved_path.name,
                    "label": class_name,
                    "parent_a": parent_a,
                    "parent_b": parent_b,
                    "parent_a_group_id": group_a,
                    "parent_b_group_id": group_b,
                    "lambda": round(lam, 4),
                }
            )

    base = train_df.copy()
    base["synthetic"] = False
    base["already_preprocessed"] = False
    if not new_rows:
        return base, pd.DataFrame(
            columns=["synthetic", "label", "parent_a", "parent_b", "parent_a_group_id", "parent_b_group_id", "lambda"]
        )
    combined = pd.concat([base, pd.DataFrame(new_rows)], ignore_index=True)
    return combined, pd.DataFrame(sources)
