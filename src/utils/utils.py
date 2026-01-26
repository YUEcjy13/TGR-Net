import os
import warnings
import numpy as np
import math
import torch
import torch.optim as optim
from torch.autograd import Function

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    """ Atomic implementation of truncated normal initialization """
    def norm_cdf(x): return (1. + math.erf(x / math.sqrt(2.))) / 2.
    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b]")
    with torch.no_grad():
        l, u = norm_cdf((a - mean) / std), norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.)).add_(mean).clamp_(min=a, max=b)
        return 

def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)

class GradReverse(Function):
    """ Gradient Reversal Layer for adversarial training """
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return torch.neg(ctx.lambda_*grad_output.clone()), None

def grad_reverse(x, LAMBDA):
    return GradReverse.apply(x, LAMBDA)

def create_dict_texts(texts):
    """ Map class name strings to unique integer indices """
    return {l: i for i, l in enumerate(texts)}

def get_lr(optimizer):
    """ Retrieve current learning rate from optimizer """
    for param_group in optimizer.param_groups: return param_group['lr']

def save_checkpoint(state, directory, save_name, last_chkpt=None):
    """ Atomic checkpoint saving with old file cleanup """
    os.makedirs(directory, exist_ok=True)
    new_path, tmp_path = os.path.join(directory, f"{save_name}.pth"), os.path.join(directory, f"{save_name}.pth.tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, new_path)
    if last_chkpt and last_chkpt != 'init':
        old_path = os.path.join(directory, f"{last_chkpt}.pth")
        if os.path.exists(old_path):
            try: os.remove(old_path)
            except Exception as e: print(f"Could not remove old ckpt: {e}")
    print(f"[CKPT] Saved: {new_path}")
    return new_path

def _canon_cls_name(name: str) -> str:
    """ Normalize directory names or paths to clean class strings """
    base = os.path.basename(str(name))
    if "_" in base:
        prefix, rest = base.split("_", 1)
        if prefix.isdigit(): return rest.replace("_", " ")
    return base.replace("_", " ")

def _build_name2idx(dict_clss):
    """ Build name-to-index mapping from various input formats """
    if isinstance(dict_clss, (list, tuple)): return {str(n): i for i, n in enumerate(dict_clss)}
    if isinstance(dict_clss, dict):
        if all(isinstance(k, str) for k in dict_clss.keys()): return {str(k): int(v) for k, v in dict_clss.items()}
        return {str(v): int(k) for k, v in dict_clss.items()}
    return {str(n): i for i, n in enumerate(list(dict_clss))}

def numeric_classes(cls_batch, dict_clss):
    """ Map a batch of class names or file paths to index arrays """
    name2idx = _build_name2idx(dict_clss)
    def _one(c):
        s = str(c)
        if s in name2idx: return name2idx[s]
        sc = _canon_cls_name(s)
        if sc in name2idx: return name2idx[sc]
        if "." in sc and sc.rsplit(".", 1)[0] in name2idx: return name2idx[sc.rsplit(".", 1)[0]]
        raise KeyError(f'Class "{c}" not found')
    return np.asarray([_one(c) for c in cls_batch], dtype=np.int64) if isinstance(cls_batch, (list, tuple, np.ndarray)) else np.asarray([_one(cls_batch)], dtype=np.int64)