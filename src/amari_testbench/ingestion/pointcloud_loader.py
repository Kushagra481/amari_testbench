"""Load point clouds from PLY or NumPy files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

from ..errors import InputError


def load_point_cloud(path: Path) -> tuple[o3d.geometry.PointCloud, list[str]]:
    """Load a point cloud, in metres.

    ``.ply`` files may be ordinary clouds or 3D Gaussian Splatting exports. For
    the latter only the Gaussian centres are used: opacity, scale and spherical
    harmonics are ignored. ``.npy`` files hold (N, 3) positions, or (N, 6)
    positions and normals.

    Returns:
        The cloud and a list of non-fatal warnings.
    """
    if path.suffix == ".ply":
        # Open3D reports unreadable files by returning an empty cloud.
        cloud = o3d.io.read_point_cloud(str(path))
    elif path.suffix == ".npy":
        cloud = _read_numpy(path)
    else:
        raise InputError(f"{path}: unsupported point-cloud format '{path.suffix}'")

    if cloud.is_empty():
        raise InputError(f"{path}: point cloud is empty or unreadable")

    warnings: list[str] = []
    finite = np.isfinite(np.asarray(cloud.points)).all(axis=1)

    if not finite.any():
        raise InputError(f"{path}: point cloud contains no finite points")

    if not finite.all():
        cloud = cloud.select_by_index(np.flatnonzero(finite).tolist())
        warnings.append(f"{path.name}: dropped {np.sum(~finite)} non-finite point(s)")

    if cloud.has_normals() and not _normals_are_usable(cloud):
        # 3DGS exports write nx,ny,nz as zeros. Those are not real normals.
        cloud.normals = o3d.utility.Vector3dVector()
        warnings.append(f"{path.name}: ignoring zero or non-finite normals")

    return cloud, warnings


def make_point_cloud(points: np.ndarray, normals: np.ndarray | None = None) -> o3d.geometry.PointCloud:
    """Build an Open3D cloud from NumPy arrays."""
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, dtype=float)))

    if normals is not None:
        cloud.normals = o3d.utility.Vector3dVector(np.asarray(normals, dtype=float))

    return cloud


def _read_numpy(path: Path) -> o3d.geometry.PointCloud:
    try:
        values = np.load(path, allow_pickle=False).astype(float)
    except (ValueError, OSError) as error:
        raise InputError(f"{path}: cannot parse point cloud: {error}") from error

    if values.ndim != 2 or values.shape[1] not in (3, 6):
        raise InputError(f"{path}: expected shape (N, 3) or (N, 6), got {values.shape}")

    return make_point_cloud(values[:, :3], values[:, 3:] if values.shape[1] == 6 else None)


def _normals_are_usable(cloud: o3d.geometry.PointCloud) -> bool:
    """Return whether every normal is finite and has a direction."""
    lengths = np.linalg.norm(np.asarray(cloud.normals), axis=1)
    return bool(np.isfinite(lengths).all() and (lengths > 1e-6).all())
