# -*- coding: utf-8 -*-
import os
import csv
from typing import List, Optional, Sequence, Tuple, Union
import numpy as np
import torch

def _as_long_1d(x) -> torch.Tensor:
    """ Normalize input to 1D Long tensor for index/label operations """
    t = torch.as_tensor(x)
    if t.dim() == 2:
        if t.size(1) == 1:
            t = t[:, 0]
        else:
            t = t.argmax(dim=1)
    else:
        t = t.view(-1)
    return t.to(dtype=torch.long)

def _parse_crm_args(*args) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """ Validate and align features/labels for metric computation """
    if len(args) < 4:
        raise TypeError("compute_retrieval_metrics needs at least 4 positional arguments.")
    a0, a1, a2, a3 = args[:4]

    def _is_feat(t):
        return (torch.is_tensor(t) and t.dim() == 2 and t.dtype in (torch.float16, torch.float32, torch.float64))

    if _is_feat(a0) and _is_feat(a1):
        Q, G = a0, a1
        q_ids, g_ids = _as_long_1d(a2), _as_long_1d(a3)
    else:
        Q, G = a0, a2
        q_ids, g_ids = _as_long_1d(a1), _as_long_1d(a3)

    if Q.size(0) != q_ids.numel() or G.size(0) != g_ids.numel():
        raise ValueError("Feature and label size mismatch")

    if Q.device != G.device:
        G = G.to(Q.device, non_blocking=True)
    return Q, G, q_ids.to(Q.device), g_ids.to(Q.device)

@torch.no_grad()
def compute_retrieval_metrics(*args, topk: int = 200, normalize: bool = False) -> dict:
    """ Compute GPU-vectorized mAP@K and Precision@K """
    Q, G, q_ids, g_ids = _parse_crm_args(*args)
    device = Q.device
    k = min(int(topk), int(G.size(0)))
    sim = Q @ G.t()
    rel_mat = (q_ids.view(-1, 1) == g_ids.view(1, -1)).to(torch.float32)

    topk_idx = torch.topk(sim, k=k, dim=1, largest=True, sorted=True).indices
    rel_topk = torch.gather(rel_mat, 1, topk_idx)

    prec200 = (rel_topk.sum(dim=1) / float(k)).mean().item()
    csum  = torch.cumsum(rel_topk, dim=1)
    ranks = torch.arange(1, k + 1, device=device, dtype=torch.float32)
    apk_num = torch.sum((csum / ranks) * rel_topk, dim=1)
    pos_cnt = torch.clamp(rel_topk.sum(dim=1), min=1.0)
    map200 = (apk_num / pos_cnt).mean().item()
    return {'mAP@200': map200, 'prec@200': prec200}

def load_multilabels_from_manifest(domaincoco_root: str,
                                   file_list: Sequence[str]) -> Optional[List[Optional[set]]]:
    """ Load secondary category labels from dataset manifest for weighted scoring """
    if not os.path.isdir(domaincoco_root):
        return None
    manifests = {}
    for dom in os.listdir(domaincoco_root):
        dom_root = os.path.join(domaincoco_root, dom)
        if os.path.isdir(dom_root) and os.path.isfile(os.path.join(dom_root, "manifest.csv")):
            manifests[dom] = os.path.join(dom_root, "manifest.csv")

    global_map = os.path.join(domaincoco_root, "_manifests", "file_mapping.csv")
    use_global = os.path.isfile(global_map) and len(manifests) == 0
    mapping = {}

    def _parse_labels(raw: str) -> set:
        if raw is None: return set()
        for sp in [';', '|', ',', ' ']:
            if sp in raw:
                try: return set(int(x) for x in raw.split(sp) if x.strip() != '')
                except: continue
        try: return {int(raw)}
        except: return set()

    if use_global:
        with open(global_map, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader: mapping[os.path.normpath(row['path'])] = _parse_labels(row['labels'])
    else:
        for dom, csv_path in manifests.items():
            with open(csv_path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    mapping[os.path.normpath(os.path.join(dom, row['dst_rel_path']))] = _parse_labels(row['category_ids'])

    out: List[Optional[set]] = []
    for f in file_list:
        dom = os.path.basename(os.path.dirname(os.path.dirname(f)))
        rel = os.path.join(dom, os.path.basename(os.path.dirname(f)), os.path.basename(f))
        out.append(mapping.get(os.path.normpath(rel), None))
    return out

def _ensure_sets_from_labels(labels_tensor: torch.Tensor,
                             multi_labels_list: Optional[List[Optional[set]]]) -> List[set]:
    """ Normalize single labels or multi-label lists into sets """
    if multi_labels_list is not None:
        return [set(int(x) for x in ml) if ml is not None else {int(labels_tensor[i].item())} 
                for i, ml in enumerate(multi_labels_list)]
    return [{int(x)} for x in labels_tensor.detach().cpu().tolist()]

def _primary_gain_for_pair(main_id: int, other_ids: set, gallery_set: set) -> float:
    """ Reward logic: 1.0 for primary match, 0.5 for auxiliary match """
    if main_id in gallery_set: return 1.0
    if other_ids and (len(other_ids & gallery_set) > 0): return 0.5
    return 0.0

@torch.no_grad()
def weighted_topk_score(Q, G, q_ids, g_ids, query_multi_labels=None, db_multi_labels=None, topk=200) -> float:
    """ Sum of weighted gains for the top-K retrieved items """
    device = Q.device
    q_ids = _as_long_1d(q_ids).to(device)
    g_ids = _as_long_1d(g_ids).to(device)
    sim = Q @ G.t()
    topk = min(topk, G.shape[0])
    _, topk_idx = torch.topk(sim, k=topk, dim=1, largest=True, sorted=True)
    q_sets, g_sets = _ensure_sets_from_labels(q_ids, query_multi_labels), _ensure_sets_from_labels(g_ids, db_multi_labels)

    scores = []
    for i in range(Q.shape[0]):
        q_main = int(q_ids[i].item())
        q_other = set(q_sets[i]) - {q_main}
        s = sum([_primary_gain_for_pair(q_main, q_other, g_sets[int(topk_idx[i, r].item())]) for r in range(topk)])
        scores.append(s)
    return float(np.mean(scores))

@torch.no_grad()
def weighted_topk_ndcg_score(Q, G, q_ids, g_ids, query_multi_labels=None, db_multi_labels=None, topk=200) -> float:
    """ Normalized Discounted Cumulative Gain with primary/auxiliary weighting """
    device = Q.device
    q_ids, g_ids = _as_long_1d(q_ids).to(device), _as_long_1d(g_ids).to(device)
    sim = Q @ G.t()
    topk = min(topk, G.shape[0])
    _, topk_idx = torch.topk(sim, k=topk, dim=1, largest=True, sorted=True)
    q_sets, g_sets = _ensure_sets_from_labels(q_ids, query_multi_labels), _ensure_sets_from_labels(g_ids, db_multi_labels)

    r = torch.arange(1, topk + 1, dtype=torch.float32, device=device)
    discount = 1.0 / torch.log2(r + 1.0)
    ndcgs = []
    for i in range(Q.shape[0]):
        q_main = int(q_ids[i].item())
        q_other = set(q_sets[i]) - {q_main}
        gains = torch.tensor([_primary_gain_for_pair(q_main, q_other, g_sets[int(topk_idx[i, r_idx].item())]) 
                             for r_idx in range(topk)], dtype=torch.float32, device=device)
        dcg = torch.sum(gains * discount).item()
        
        m, o = min(topk, sum(1 for s in g_sets if q_main in s)), min(topk - min(topk, sum(1 for s in g_sets if q_main in s)), sum(1 for s in g_sets if q_other and (len(q_other & s) > 0)))
        ideal = torch.cat([torch.ones(m, device=device), 0.5 * torch.ones(o, device=device), torch.zeros(topk - m - o, device=device)])
        idcg = torch.sum(ideal * discount).item()
        ndcgs.append((dcg / idcg) if idcg > 0 else 0.0)
    return float(np.mean(ndcgs))