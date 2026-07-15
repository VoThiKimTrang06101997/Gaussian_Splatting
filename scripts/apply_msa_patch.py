#!/usr/bin/env python3
"""Patch the official GraphDeco 3DGS repository with a practical Msa-Splatting-style
multi-fold densification strategy.

The patch implements the training-side component that can be reproduced from the
paper without its unreleased CUDA code:
  * multi-fold cloning/splitting (up to N children),
  * split scale factor phi=1.6,
  * a hard Gaussian budget for Colab GPUs,
  * a 200-iteration density-control interval configured by the notebook.

Weighted circular sampling is implemented in the separate inference pipeline,
where six sub-pixel renders are blended. The official GraphDeco anti-aliasing
rasterizer is also enabled by the notebook.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if new in text:
        print(f"[skip] {label}: already patched")
        return text
    if old not in text:
        raise RuntimeError(f"Cannot patch {label}: marker not found")
    return text.replace(old, new, 1)


def patch_arguments(repo: Path) -> None:
    path = repo / "arguments" / "__init__.py"
    src = path.read_text(encoding="utf-8")
    marker = "        self.densify_grad_threshold = 0.0002\n"
    block = marker + (
        "        # Msa-Splatting-style adaptive density control. Disabled by default.\n"
        "        self.msa_enabled = False\n"
        "        self.msa_max_fold = 5\n"
        "        self.msa_split_phi = 1.6\n"
        "        self.msa_clone_offset = 0.25\n"
        "        self.msa_max_points = 1100000\n"
    )
    src = replace_once(src, marker, block, "OptimizationParams MSA arguments")
    path.write_text(src, encoding="utf-8")


def patch_train(repo: Path) -> None:
    path = repo / "train.py"
    src = path.read_text(encoding="utf-8")

    # Current official repository call (Oct-2025 code line). Keep a fallback
    # regular expression for minor whitespace changes.
    old = (
        "gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, "
        "scene.cameras_extent, size_threshold, radii)"
    )
    new = (
        "gaussians.densify_and_prune(\n"
        "                        opt.densify_grad_threshold, 0.005, scene.cameras_extent,\n"
        "                        size_threshold, radii, opt.msa_enabled, opt.msa_max_fold,\n"
        "                        opt.msa_split_phi, opt.msa_clone_offset, opt.msa_max_points\n"
        "                    )"
    )
    if new not in src:
        if old in src:
            src = src.replace(old, new, 1)
        else:
            pattern = re.compile(
                r"gaussians\.densify_and_prune\(\s*opt\.densify_grad_threshold\s*,\s*0\.005\s*,\s*"
                r"scene\.cameras_extent\s*,\s*size_threshold\s*,\s*radii\s*\)"
            )
            src, n = pattern.subn(new, src, count=1)
            if n != 1:
                raise RuntimeError("Cannot patch train.py densify_and_prune call")
        print("[ok] train.py densify call")
    else:
        print("[skip] train.py already patched")

    # PyTorch 2.6+ defaults torch.load(weights_only=True), which cannot load
    # the tuple/object checkpoint emitted by GraphDeco. Make resume explicit.
    if "torch.load(checkpoint, weights_only=False)" not in src:
        src = src.replace("torch.load(checkpoint)", "torch.load(checkpoint, weights_only=False)")

    path.write_text(src, encoding="utf-8")


MSA_METHODS = r'''    @staticmethod
    def _msa_fold_count(grad_mag, grad_threshold, max_fold):
        """Map a gradient magnitude to 1..max_fold children.

        Msa-Splatting describes dynamically adjusted thresholds tau_n.  The
        implementation uses integer multiples of the base 3DGS densification
        threshold, which is deterministic and exposes max_fold as a CLI option.
        """
        ratio = grad_mag / max(float(grad_threshold), 1e-12)
        return torch.clamp(torch.floor(ratio).long(), min=1, max=max(1, int(max_fold)))

    @staticmethod
    def _msa_repeat_ranks(folds):
        if folds.numel() == 0:
            return folds, folds
        starts = torch.repeat_interleave(torch.cumsum(folds, dim=0) - folds, folds)
        ranks = torch.arange(int(folds.sum().item()), device=folds.device) - starts + 1
        return starts, ranks

    @staticmethod
    def _msa_budget_candidates(indices, folds, scores, budget, split_mode=False):
        """Keep highest-gradient candidates without exceeding the final model budget.

        Cloning keeps the parent, so each child costs one point. Splitting removes
        the parent, so N children have net cost N-1.  Treating both operations as
        child-only costs can either waste budget or exceed it after candidate
        truncation.
        """
        if indices.numel() == 0 or budget <= 0:
            return indices[:0], folds[:0]
        order = torch.argsort(scores, descending=True)
        indices = indices[order]
        folds = folds[order]
        costs = torch.clamp(folds - 1, min=0) if split_mode else folds
        cumulative = torch.cumsum(costs, dim=0)
        keep = cumulative <= int(budget)
        if torch.any(keep):
            return indices[keep], folds[keep]

        # If the best split can be reduced to fit, retain one useful operation.
        if split_mode and budget >= 1:
            allowed = min(int(folds[0].item()), int(budget) + 1)
            return indices[:1], torch.full_like(folds[:1], max(2, allowed))
        if (not split_mode) and budget >= 1:
            allowed = min(int(folds[0].item()), int(budget))
            return indices[:1], torch.full_like(folds[:1], max(1, allowed))
        return indices[:0], folds[:0]

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2,
                          msa_enabled=False, msa_max_fold=5,
                          msa_split_phi=1.6, msa_max_points=1100000):
        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device="cuda")
        grad_mag = torch.norm(grads, dim=-1)
        padded_grad[:grad_mag.shape[0]] = grad_mag
        selected = padded_grad >= grad_threshold
        selected = torch.logical_and(
            selected,
            torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent,
        )
        indices = torch.nonzero(selected, as_tuple=False).squeeze(1)
        if indices.numel() == 0:
            return

        if msa_enabled:
            folds = self._msa_fold_count(padded_grad[indices], grad_threshold, msa_max_fold)
            if int(msa_max_fold) >= 2:
                folds = torch.clamp(folds, min=2)
        else:
            folds = torch.full_like(indices, int(N), dtype=torch.long)

        # Splitting removes each selected parent; net growth is folds-1.
        current = int(self.get_xyz.shape[0])
        growth_budget = max(0, int(msa_max_points) - current)
        indices, folds = self._msa_budget_candidates(
            indices, folds, padded_grad[indices], growth_budget, split_mode=True
        )
        if indices.numel() == 0:
            return

        repeat_idx = torch.repeat_interleave(indices, folds)
        stds = self.get_scaling[repeat_idx]
        samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
        rots = build_rotation(self._rotation[repeat_idx])
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[repeat_idx]

        if msa_enabled:
            # Equation/setting reported by Msa-Splatting: scale / phi, phi=1.6.
            new_scaling = self.scaling_inverse_activation(
                self.get_scaling[repeat_idx] / float(msa_split_phi)
            )
        else:
            new_scaling = self.scaling_inverse_activation(
                self.get_scaling[repeat_idx] / (0.8 * int(N))
            )

        new_rotation = self._rotation[repeat_idx]
        new_features_dc = self._features_dc[repeat_idx]
        new_features_rest = self._features_rest[repeat_idx]
        new_opacity = self._opacity[repeat_idx]
        new_tmp_radii = self.tmp_radii[repeat_idx]
        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest, new_opacity,
            new_scaling, new_rotation, new_tmp_radii
        )

        parent_mask = torch.zeros((n_init_points,), device="cuda", dtype=torch.bool)
        parent_mask[indices] = True
        prune_filter = torch.cat((
            parent_mask,
            torch.zeros((repeat_idx.shape[0],), device="cuda", dtype=torch.bool),
        ))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent,
                          msa_enabled=False, msa_max_fold=5,
                          msa_clone_offset=0.25, msa_max_points=1100000):
        grad_mag = torch.norm(grads, dim=-1)
        selected = grad_mag >= grad_threshold
        selected = torch.logical_and(
            selected,
            torch.max(self.get_scaling[:grad_mag.shape[0]], dim=1).values
            <= self.percent_dense * scene_extent,
        )
        indices = torch.nonzero(selected, as_tuple=False).squeeze(1)
        if indices.numel() == 0:
            return

        if msa_enabled:
            folds = self._msa_fold_count(grad_mag[indices], grad_threshold, msa_max_fold)
        else:
            folds = torch.ones_like(indices, dtype=torch.long)

        budget = max(0, int(msa_max_points) - int(self.get_xyz.shape[0]))
        indices, folds = self._msa_budget_candidates(
            indices, folds, grad_mag[indices], budget, split_mode=False
        )
        if indices.numel() == 0:
            return
        repeat_idx = torch.repeat_interleave(indices, folds)

        new_xyz = self._xyz[repeat_idx].clone()
        if msa_enabled and float(msa_clone_offset) > 0:
            # The official 3DGS accumulator stores gradient magnitudes, not a
            # stable world-space gradient vector. Distribute children in the
            # Gaussian local tangent plane, with radius proportional to scale.
            # This realizes the paper's displaced multi-clone coverage while
            # remaining numerically stable in GraphDeco's data structure.
            _, ranks = self._msa_repeat_ranks(folds)
            repeated_folds = torch.repeat_interleave(folds, folds)
            angle = 2.0 * torch.pi * (ranks.float() - 1.0) / repeated_folds.float()
            local = torch.stack((torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)), dim=1)
            local_radius = (
                self.get_scaling[repeat_idx].max(dim=1).values
                * float(msa_clone_offset)
                * ranks.float() / repeated_folds.float()
            )
            local = local * local_radius[:, None]
            rots = build_rotation(self._rotation[repeat_idx])
            new_xyz = new_xyz + torch.bmm(rots, local.unsqueeze(-1)).squeeze(-1)

        new_features_dc = self._features_dc[repeat_idx]
        new_features_rest = self._features_rest[repeat_idx]
        new_opacities = self._opacity[repeat_idx]
        new_scaling = self._scaling[repeat_idx]
        new_rotation = self._rotation[repeat_idx]
        new_tmp_radii = self.tmp_radii[repeat_idx]
        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest, new_opacities,
            new_scaling, new_rotation, new_tmp_radii
        )

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, radii,
                          msa_enabled=False, msa_max_fold=5, msa_split_phi=1.6,
                          msa_clone_offset=0.25, msa_max_points=1100000):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        self.tmp_radii = radii

        if int(self.get_xyz.shape[0]) < int(msa_max_points):
            self.densify_and_clone(
                grads, max_grad, extent, msa_enabled, msa_max_fold,
                msa_clone_offset, msa_max_points
            )
            self.densify_and_split(
                grads, max_grad, extent, 2, msa_enabled, msa_max_fold,
                msa_split_phi, msa_max_points
            )

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)
        self.tmp_radii = None
        torch.cuda.empty_cache()

    def add_densification_stats'''


def patch_gaussian_model(repo: Path) -> None:
    path = repo / "scene" / "gaussian_model.py"
    src = path.read_text(encoding="utf-8")
    if "_msa_fold_count" in src:
        print("[skip] gaussian_model.py already patched")
        return

    pattern = re.compile(
        r"    def densify_and_split\(.*?\n    def add_densification_stats",
        flags=re.DOTALL,
    )
    src, n = pattern.subn(MSA_METHODS, src, count=1)
    if n != 1:
        raise RuntimeError(
            "Cannot locate the densification block in scene/gaussian_model.py. "
            "Use the official GraphDeco main branch dated 2025-10 or adjust the patch."
        )
    path.write_text(src, encoding="utf-8")
    print("[ok] scene/gaussian_model.py multi-fold densification")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path, help="Path to cloned graphdeco gaussian-splatting repo")
    args = parser.parse_args()
    repo = args.repo.resolve()
    for required in [repo / "train.py", repo / "scene" / "gaussian_model.py", repo / "arguments" / "__init__.py"]:
        if not required.exists():
            raise FileNotFoundError(required)

    patch_arguments(repo)
    patch_train(repo)
    patch_gaussian_model(repo)

    # Syntax validation catches indentation/string-replacement problems before a long Colab job.
    import py_compile
    for py in [repo / "train.py", repo / "scene" / "gaussian_model.py", repo / "arguments" / "__init__.py"]:
        py_compile.compile(str(py), doraise=True)
    print("[done] MSA patch applied and Python syntax validated")


if __name__ == "__main__":
    main()
