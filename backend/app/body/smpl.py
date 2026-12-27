"""Loading the SMPL body model and posing it (linear blend skinning), in PyTorch."""

import pickle
import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

N_JOINTS = 24
# Parent of each SMPL joint (joint 0, the pelvis, is the root).
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]


class _Stub:
    """Stands in for chumpy objects inside the official .pkl files, so chumpy (unmaintained) is not needed."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"state": state})


def _array(value) -> np.ndarray:
    if isinstance(value, _Stub):
        for key in ("x", "_x", "a", "state"):
            inner = value.__dict__.get(key)
            if inner is not None:
                return _array(inner)
        raise ValueError("Could not read an array from the SMPL file.")
    if hasattr(value, "toarray"):  # scipy sparse matrix
        return value.toarray()
    return np.asarray(value)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _Stub
        return super().find_class(module, name)


def _install_chumpy_stub() -> None:
    # Some files reference chumpy modules by import as well as by class.
    for name in ("chumpy", "chumpy.ch", "chumpy.reordering", "chumpy.utils"):
        sys.modules.setdefault(name, types.ModuleType(name))


class SMPL:
    def __init__(self, path: Path, n_betas: int = 10):
        _install_chumpy_stub()
        with open(path, "rb") as f:
            data = _Unpickler(f, encoding="latin1").load()
        self.v_template = torch.tensor(_array(data["v_template"]), dtype=torch.float32)
        shapedirs = _array(data["shapedirs"])[:, :, :n_betas]
        self.shapedirs = torch.tensor(shapedirs, dtype=torch.float32)
        self.posedirs = torch.tensor(_array(data["posedirs"]).reshape(-1, 3, 207), dtype=torch.float32)
        self.j_regressor = torch.tensor(_array(data["J_regressor"]), dtype=torch.float32)
        self.weights = torch.tensor(_array(data["weights"]), dtype=torch.float32)
        self.faces = _array(data["f"]).astype(np.int64)
        self.n_betas = n_betas
        self.n_vertices = self.v_template.shape[0]

    def smooth_head(self, iterations: int = 150) -> None:
        """Smooth the face away: a plain, featureless head (no nose, eyes, mouth or ears), like a mannequin's.

        Taubin smoothing (which keeps the volume) of the template, moving each vertex as much as it belongs to
        the head, so the neck blends in; the shape and pose corrections of the head are dropped with it.
        """
        from scipy import sparse

        head = self.weights[:, 15].numpy().astype(np.float64)
        move = np.clip((head - 0.3) / 0.6, 0.0, 1.0)[:, None]
        if not move.any():
            return
        f = self.faces
        rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
        cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
        adj = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.n_vertices,) * 2).tocsr()
        adj.data[:] = 1.0
        mean = sparse.diags(1.0 / np.maximum(adj.sum(axis=1).A1, 1)) @ adj
        v = self.v_template.numpy().astype(np.float64)
        for _ in range(iterations):
            for step in (0.5, -0.53):
                v = v + step * move * (mean @ v - v)
        self.v_template = torch.tensor(v, dtype=torch.float32)
        keep = torch.tensor(1.0 - move, dtype=torch.float32)
        self.shapedirs = self.shapedirs * keep[:, :, None]
        self.posedirs = self.posedirs * keep[:, :, None]

    def joints_rest(self, betas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Shaped template vertices and rest-pose joints for shape `betas` (n_betas,)."""
        v_shaped = self.v_template + torch.einsum("vcb,b->vc", self.shapedirs, betas)
        return v_shaped, self.j_regressor @ v_shaped

    def forward(self, betas, pose, transl, vertices: torch.Tensor | None = None):
        """Pose the body. betas (B,), pose (N, 24, 3) axis-angle, transl (N, 3).

        Returns (joints (N, 24, 3), verts (N, V, 3)) where verts are the vertices with ids `vertices`
        (all of them when None).
        """
        n = pose.shape[0]
        v_shaped, j_rest = self.joints_rest(betas)
        rot = rodrigues(pose.reshape(-1, 3)).reshape(n, N_JOINTS, 3, 3)

        # World transform of each joint.
        rel = j_rest.clone()
        rel[1:] = j_rest[1:] - j_rest[PARENTS[1:]]
        local = torch.zeros(n, N_JOINTS, 4, 4)
        local[:, :, :3, :3] = rot
        local[:, :, :3, 3] = rel
        local[:, :, 3, 3] = 1
        chain = [local[:, 0]]
        for j in range(1, N_JOINTS):
            chain.append(chain[PARENTS[j]] @ local[:, j])
        world = torch.stack(chain, dim=1)
        joints = world[:, :, :3, 3]

        # Skinning transforms: remove the rest position of each joint.
        rest_h = torch.cat([j_rest, torch.zeros(N_JOINTS, 1)], dim=1)
        skin = world.clone()
        skin[:, :, :, 3] = world[:, :, :, 3] - torch.einsum("njab,jb->nja", world, rest_h)

        ids = slice(None) if vertices is None else vertices
        pose_feature = (rot[:, 1:] - torch.eye(3)).reshape(n, 207)
        v_posed = v_shaped[ids][None] + torch.einsum("vck,nk->nvc", self.posedirs[ids], pose_feature)
        blend = torch.einsum("vj,njab->nvab", self.weights[ids], skin)
        v_h = torch.cat([v_posed, torch.ones(*v_posed.shape[:2], 1)], dim=2)
        verts = torch.einsum("nvab,nvb->nva", blend, v_h)[:, :, :3]
        return joints + transl[:, None], verts + transl[:, None]


def rodrigues(axis_angle: torch.Tensor) -> torch.Tensor:
    """Axis-angle vectors (M, 3) to rotation matrices (M, 3, 3)."""
    angle = torch.linalg.norm(axis_angle + 1e-8, dim=1, keepdim=True)
    axis = axis_angle / angle
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = torch.zeros_like(x)
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=1).reshape(-1, 3, 3)
    s = torch.sin(angle)[:, :, None]
    c = torch.cos(angle)[:, :, None]
    return torch.eye(3) + s * k + (1 - c) * (k @ k)


def matrix_to_axis_angle(r: np.ndarray) -> np.ndarray:
    """A rotation matrix (3, 3) to an axis-angle vector (3,)."""
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))
    if angle < 1e-6:
        return np.zeros(3)
    if np.pi - angle < 1e-4:
        # Near 180°: the axis is the column of R + I with the largest norm.
        m = r + np.eye(3)
        axis = m[:, np.argmax(np.linalg.norm(m, axis=0))]
        return axis / np.linalg.norm(axis) * angle
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * np.sin(angle))
    return axis * angle


@lru_cache
def load(path: str) -> SMPL:
    return SMPL(Path(path))


class PosePrior:
    """SMPLify's pose prior: a mixture of 8 Gaussians over the 69 body-pose values, learned from motion capture.

    Scores a pose by its best-fitting component (lower is more natural), as SMPLify does.
    """

    def __init__(self, path: Path):
        _install_chumpy_stub()
        with open(path, "rb") as f:
            data = _Unpickler(f, encoding="latin1").load()
        means = np.asarray(_array(data["means"]), dtype=np.float64)
        covars = np.asarray(_array(data["covars"]), dtype=np.float64)
        weights = np.asarray(_array(data["weights"]), dtype=np.float64)
        self.means = torch.tensor(means, dtype=torch.float32)
        self.precisions = torch.tensor(np.linalg.inv(covars), dtype=torch.float32)
        const = -np.log(weights) + 0.5 * np.linalg.slogdet(covars)[1]
        self.const = torch.tensor(const - const.min(), dtype=torch.float32)

    def __call__(self, pose: torch.Tensor) -> torch.Tensor:
        """pose (N, 69) → (N,) score."""
        d = pose[:, None, :] - self.means[None]
        quad = 0.5 * torch.einsum("nki,kij,nkj->nk", d, self.precisions, d)
        return (quad + self.const[None]).min(dim=1).values


@lru_cache
def load_pose_prior(path: str) -> PosePrior:
    return PosePrior(Path(path))
