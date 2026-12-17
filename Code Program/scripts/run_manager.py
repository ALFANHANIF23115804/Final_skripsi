"""Manajemen output komputasi otomatis dan arsip gambar berurutan (folder_1, folder_2, ...).

Aturan utama saat kode dijalankan ulang:
  1. Jika masih ada gambar lama yang tercecer di luar folder ``gambar/`` pada direktori
     output target, gambar lama tersebut otomatis dipindahkan dulu ke ``gambar/folder_1``
     (atau nomor folder berikutnya) agar tidak ikut terhapus.
  2. Seluruh hasil komputasi lama (checkpoint ``.pt``, ``.csv``, ``.json``, ``.txt``,
     ``.md``, ``.pdf``, folder ``smote_train``, folder run lama, dsb.) di direktori
     output target otomatis dihapus bersih sebelum komputasi baru dimulai.
  3. Folder ``gambar/`` beserta seluruh ``folder_1``, ``folder_2``, ... TIDAK PERNAH
     dihapus. Run baru selalu mendapatkan folder gambar baru dengan nomor urut berikutnya
     (``folder_1`` -> ``folder_2`` -> ``folder_3`` -> dst.).
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

IMAGE_ARCHIVE_DIRNAME = "gambar"
IMAGE_FOLDER_PREFIX = "folder_"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".svg"}
# Folder input sintetis/cache bukan gambar hasil visualisasi, sehingga ikut dibersihkan
# bersama hasil komputasi saat re-run.
COMPUTATION_ONLY_DIRNAMES = {"smote_train", "__pycache__", ".ipynb_checkpoints"}
PROTECTED_DIRNAMES = {"brisc2025", "brisc2025-v6", "classification_task", "segmentation_task", "scripts", "notebooks", "Code Program"}


@dataclass(frozen=True)
class ManagedOutput:
    """Pasangan folder komputasi aktif dan folder gambar berurutan untuk satu run."""

    base_dir: Path
    compute_dir: Path
    image_archive_root: Path
    image_dir: Path | None
    image_run_number: int | None
    migrated_legacy_image_dir: Path | None
    deleted_items: tuple[str, ...]


def _existing_folder_numbers(archive_root: Path) -> list[int]:
    if not archive_root.is_dir():
        return []
    numbers: list[int] = []
    for child in archive_root.iterdir():
        if child.is_dir():
            match = re.fullmatch(rf"{re.escape(IMAGE_FOLDER_PREFIX)}(\d+)", child.name)
            if match:
                numbers.append(int(match.group(1)))
    return sorted(numbers)


def _next_image_folder(archive_root: Path) -> tuple[Path, int]:
    existing = _existing_folder_numbers(archive_root)
    next_num = (existing[-1] + 1) if existing else 1
    folder = archive_root / f"{IMAGE_FOLDER_PREFIX}{next_num}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder, next_num


def _is_under_excluded_compute_dir(rel_parts: tuple[str, ...]) -> bool:
    return any(part in COMPUTATION_ONLY_DIRNAMES for part in rel_parts[:-1])


def _migrate_loose_images(base_dir: Path, archive_root: Path) -> Path | None:
    """Pindahkan gambar lama yang ada di luar ``gambar/`` ke ``gambar/folder_<k>``."""
    if not base_dir.is_dir():
        return None

    loose_images: list[tuple[Path, Path]] = []
    for path in sorted(base_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base_dir)
        if rel.parts and rel.parts[0] == IMAGE_ARCHIVE_DIRNAME:
            continue
        if _is_under_excluded_compute_dir(rel.parts):
            continue
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            loose_images.append((path, rel))

    if not loose_images:
        return None

    archive_root.mkdir(parents=True, exist_ok=True)
    target_folder, _ = _next_image_folder(archive_root)
    for src, rel in loose_images:
        dst = target_folder / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    return target_folder


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path)


def prepare_managed_output(
    base_dir: str | Path,
    *,
    compute_subdir: str | None = None,
    with_images: bool = True,
    preserve_names: set[str] | None = None,
) -> ManagedOutput:
    """Bersihkan hasil komputasi lama dan siapkan folder gambar berurutan untuk run baru.

    Parameters
    ----------
    base_dir:
        Direktori utama output (mis. ``hasil_edgenext`` atau ``results/per_class_evaluation``).
    compute_subdir:
        Jika diisi (mis. ``"current"``), hasil komputasi baru ditulis di ``base_dir/current``
        sementara seluruh file/folder komputasi lama di ``base_dir`` (termasuk ``current`` lama
        dan run bertimestamp lama) tetap dihapus otomatis.
    with_images:
        Jika ``True``, buat folder baru ``base_dir/gambar/folder_<N>`` untuk menyimpan seluruh
        gambar hasil run ini tanpa menghapus folder gambar sebelumnya.
    preserve_names:
        Nama entri tingkat atas di ``base_dir`` yang tidak boleh dihapus (``gambar`` selalu
        dipertahankan otomatis).
    """
    base = Path(base_dir).resolve()
    if base.name in PROTECTED_DIRNAMES:
        raise ValueError(f"Direktori terproteksi tidak boleh dibersihkan otomatis: {base}")
    base.mkdir(parents=True, exist_ok=True)
    archive_root = base / IMAGE_ARCHIVE_DIRNAME

    # 1. Selamatkan gambar lama yang belum berada di folder gambar/ -> gambar/folder_1 (dst.)
    migrated_dir = _migrate_loose_images(base, archive_root)

    # 2. Hapus seluruh hasil komputasi lama kecuali folder gambar/ (dan preserve_names)
    keep = {IMAGE_ARCHIVE_DIRNAME}
    if preserve_names:
        keep.update(preserve_names)

    deleted: list[str] = []
    for child in sorted(base.iterdir()):
        if child.name in keep:
            continue
        _remove_path(child)
        deleted.append(child.name)

    # 3. Siapkan direktori komputasi aktif
    compute_dir = (base / compute_subdir) if compute_subdir else base
    compute_dir.mkdir(parents=True, exist_ok=True)

    # 4. Siapkan folder gambar baru berurutan: folder_1, folder_2, folder_3, ...
    image_dir: Path | None = None
    image_run_number: int | None = None
    if with_images:
        archive_root.mkdir(parents=True, exist_ok=True)
        image_dir, image_run_number = _next_image_folder(archive_root)
        (compute_dir / "latest_image_folder.txt").write_text(str(image_dir) + "\n", encoding="utf-8")

    return ManagedOutput(
        base_dir=base,
        compute_dir=compute_dir,
        image_archive_root=archive_root,
        image_dir=image_dir,
        image_run_number=image_run_number,
        migrated_legacy_image_dir=migrated_dir,
        deleted_items=tuple(deleted),
    )


def resolve_active_run_dir(output_root: str | Path) -> Path:
    """Temukan folder run komputasi aktif di ``hasil_edgenext`` (prioritas: ``current``)."""
    root = Path(output_root).resolve()
    current = root / "current"
    if current.is_dir():
        return current
    if not root.is_dir():
        raise FileNotFoundError(f"Folder output training tidak ditemukan: {root}")
    timestamped = [
        p
        for p in root.iterdir()
        if p.is_dir() and re.fullmatch(r"\d{8}_\d{6}", p.name)
    ]
    if not timestamped:
        raise FileNotFoundError(
            f"Tidak ada folder run di {root} (baik 'current' maupun 'YYYYMMDD_HHMMSS'). "
            "Jalankan notebook training terlebih dahulu."
        )
    return max(timestamped, key=lambda p: p.name)


def discover_all_run_dirs(output_root: str | Path) -> list[Path]:
    """Kembalikan daftar seluruh folder run yang ada (``current`` dan/atau timestamped)."""
    root = Path(output_root).resolve()
    if not root.is_dir():
        return []
    runs: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name == IMAGE_ARCHIVE_DIRNAME:
            continue
        if child.name == "current" or re.fullmatch(r"\d{8}_\d{6}", child.name):
            runs.append(child)
    return runs


def latest_image_folder(base_dir: str | Path) -> Path | None:
    """Kembalikan folder gambar terbaru (``gambar/folder_N``) jika ada."""
    archive_root = Path(base_dir).resolve() / IMAGE_ARCHIVE_DIRNAME
    nums = _existing_folder_numbers(archive_root)
    if not nums:
        return None
    return archive_root / f"{IMAGE_FOLDER_PREFIX}{nums[-1]}"
