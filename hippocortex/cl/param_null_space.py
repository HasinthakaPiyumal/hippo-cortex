"""
Per-parameter null-space projection (Mamba-CL), for the HippoCortex trainer.

OWNER: Praveen Dedigama

Port of baselines/inf-ssm/mamba_cl.py (NullSpace), which follows Mamba-CL's
get_interm_tensor_dict / get_update_projection_dict / ModAdam (baselines/mamba-cl/train_eval.py):

- Every projected parameter has an IntermReader in front of its input. The readers exist on
  Vim-small (baselines/mamba-cl/utils/vim_mamba.py) and De-focus Mamba base (mamba_block.py)
  after reload_params(): per block x_proj_{step,B,C} of each direction, A_log / A_b_log and
  out_proj.weight, i.e. every trainable backbone parameter (Mamba-CL's --training_string).
- collect(): after a task, the readers' inputs over the task's train images (eval transform,
  eval mode, every parameter frozen) are added to one uncentred covariance per parameter,
  summed over all tasks so far.
- update(): SVD of each covariance; Mamba-CL's adaptive threshold (the knee of the singular
  values) picks the null space; P = eta * N / ||N||_F + (1 - eta) * I with N = basis^T basis.
- project(name, update): the change a parameter received in one optimizer step, multiplied by P
  on the right (x_proj_*, out_proj: the input dimension) or on the left (A_log, A_b_log: rows,
  one per channel). The trainer projects the optimizer update, not the gradient: Adam rescales
  every element, which would move a projected gradient out of the null space again.

On eta: ||N||_F = sqrt(k) for a k-dimensional null space, so P scales null-space directions by
eta / sqrt(k) + 1 - eta and the other directions by 1 - eta. With eta = 0.95 every update shrinks
and the null space is preferred, not exclusive. This is Mamba-CL's formula, kept unchanged.
"""
from __future__ import annotations

import numpy as np
import torch
from einops import rearrange
from torch import Tensor, nn
from torch.utils.data import DataLoader

from hippocortex.models.backbone import MambaBackbone, _load_mamba_cl_module

# reader name -> which side of a parameter's update P multiplies (ModAdam: A on the left)
READER_SIDE = {
    "interm_reader_step": "right",
    "interm_reader_B": "right",
    "interm_reader_C": "right",
    "interm_reader_out": "right",
    "interm_reader_A": "left",
}


def adaptive_threshold(svals: Tensor) -> Tensor:
    """
    Mamba-CL's adaptive threshold (get_update_projection_dict, offset 0): True for the singular
    directions that form the null space, from the knee of the spectrum on.
    """
    import scipy.ndimage  # here, so that the feature mode does not need scipy

    points: np.ndarray = svals.cpu().numpy()
    if len(points) >= 128:
        fil_points = scipy.ndimage.gaussian_filter1d(points, sigma=10)
        diff_o1 = fil_points[:-1] - fil_points[1:]
        diff_o2 = diff_o1[:-1] - diff_o1[1:]
        drop_num = int(len(points) * 0.03 / 2)
        assert len(points) - drop_num >= 10
        valid_o2 = diff_o2[drop_num:-drop_num]
        thres_val = points[np.argmax(valid_o2) + int((len(points) - len(valid_o2)) / 2)]
    else:
        diff_o1 = points[:-1] - points[1:]
        diff_o2 = diff_o1[:-1] - diff_o1[1:]
        thres_val = points[np.argmax(diff_o2) + int((len(points) - len(diff_o2)) / 2)]
    i_thres = np.arange(len(points))[points >= thres_val].max()
    zero_idx = np.zeros(len(points), dtype=bool)
    zero_idx[i_thres:] = True
    return torch.from_numpy(zero_idx).to(svals.device)


def batch_cov(reader_name: str, x: Tensor) -> Tensor:
    """Mamba-CL's per-batch statistic of one reader input (get_interm_tensor_dict)."""
    x = x.float()
    if reader_name == "interm_reader_A":  # delta (b, d_inner, l): rows are (b, l), columns d_inner
        x = rearrange(x, "b l d -> (b d) l")
    else:
        x = rearrange(x, "b l d -> (b l) d")
    return x.T @ x / x.shape[0]


class ParamNullSpace:
    """
    Covariances of the projected parameters' inputs over all tasks so far, and the projection
    applied to each parameter's optimizer update. Parameter names are those of ``model``
    (MambaBackbone.model), e.g. "layers.0.mixer.x_proj_step.weight".
    """

    def __init__(self, model: nn.Module, eta: float) -> None:
        if not 0.0 <= eta <= 1.0:
            raise ValueError(f"null_eta must be in [0, 1], got {eta}")
        reader_cls = _load_mamba_cl_module("interm_reader").IntermReader
        names = {id(p): n for n, p in model.named_parameters()}
        self.readers: dict[str, tuple[str, str]] = {}  # module name -> (parameter name, reader name)
        for n, m in model.named_modules():
            if isinstance(m, reader_cls):
                self.readers[n] = (names[m.dst_param_id], m.module_name)
        if not self.readers:
            raise ValueError(
                "The model has no IntermReaders, so there is nothing to build a per-parameter null "
                "space from (Vim-small and De-focus Mamba base have them after reload_params(); "
                "the TinyDefocus stand-in does not). Use training.null_space: feature."
            )
        self.eta = eta
        self.side = {pn: READER_SIDE[rn] for pn, rn in self.readers.values()}
        self.cov: dict[str, Tensor] = {}       # parameter name -> covariance summed over tasks
        self.proj: dict[str, Tensor] = {}      # parameter name -> P
        self.null_dims: dict[str, int] = {}    # parameter name -> size of its null space

    @torch.no_grad()
    def collect(self, backbone: MambaBackbone, loader: DataLoader) -> None:
        """
        Add one task's covariances. ``loader``: the task's train images with the eval transform.
        The backbone runs in eval mode with every parameter frozen (vim_mamba feeds the A and B
        readers only then) and in full precision, as the reference; its state is restored after.
        """
        model = backbone.model
        modules = dict(model.named_modules())
        device = next(model.parameters()).device
        new: dict[str, Tensor] = {}

        def hook(module_name: str):
            pname, rname = self.readers[module_name]

            def _hook(module, args, output):
                c = batch_cov(rname, args[0])
                new[pname] = new[pname] + c if pname in new else c

            return _hook

        handles = [modules[n].register_forward_hook(hook(n)) for n in self.readers]
        was_training = backbone.training
        grad_state = {n: p.requires_grad for n, p in backbone.named_parameters()}
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)
        try:
            for images, _ in loader:
                backbone.extract_hidden(images.to(device))
        finally:
            for h in handles:
                h.remove()
            for n, p in backbone.named_parameters():
                p.requires_grad_(grad_state[n])
            backbone.train(was_training)

        silent = set(self.side) - set(new)
        if silent:
            raise RuntimeError(f"IntermReaders that never fired: {sorted(silent)[:4]}")
        for pname, c in new.items():  # Mamba-CL's default --null_interm_accum sum
            self.cov[pname] = self.cov[pname] + c if pname in self.cov else c

    @torch.no_grad()
    def update(self) -> None:
        """Null space and projection of every parameter from its summed covariance."""
        for pname, c in self.cov.items():
            _, S, Vt = torch.linalg.svd(c, full_matrices=True)
            zero_idx = adaptive_threshold(S)
            basis = Vt[zero_idx]
            proj = basis.T @ basis
            proj = proj / torch.norm(proj)
            eye = torch.eye(proj.shape[0], device=proj.device, dtype=proj.dtype)
            self.proj[pname] = self.eta * proj + (1 - self.eta) * eye
            self.null_dims[pname] = int(zero_idx.sum())

    def project(self, name: str, update: Tensor) -> Tensor:
        """The update of parameter ``name`` multiplied by its P, on the parameter's side."""
        P = self.proj[name].to(update.dtype)
        return P @ update if self.side[name] == "left" else update @ P
