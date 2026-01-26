import numpy as np
import torch
import warnings
from tqdm import tqdm

def _mAP_NP(database_hash, test_hash, database_labels, test_labels, args):
    """ NumPy implementation of mean Average Precision (mAP) """
    R = args.R
    T = args.T
    database_hash = database_hash.astype(np.int32) * 2 - 1
    test_hash = test_hash.astype(np.int32) * 2 - 1

    query_num = test_hash.shape[0]
    sim = np.dot(database_hash, test_hash.T)
    ids = np.argsort(-sim, axis=0)
    
    APx = []
    Recall = []

    for i in tqdm(range(query_num), desc="mAP", leave=False, ncols=50, bar_format="{desc}|{bar}|{percentage:3.0f}% {elapsed}"):
        label = test_labels[i, :]
        if np.sum(label) == 0:
            continue
        label[label == 0] = -1
        idx = ids[:, i]
        imatch = np.sum(database_labels[idx[0:R], :] == label, axis=1) > 0
        relevant_num = np.sum(imatch)
        Lx = np.cumsum(imatch)
        Px = Lx.astype(float) / np.arange(1, R + 1, 1)

        if relevant_num != 0:
            APx.append(np.sum(Px * imatch) / relevant_num)
        if relevant_num == 0:
            APx.append(0)

        all_relevant = np.sum(database_labels == label, axis=1) > 0
        all_num = np.sum(all_relevant)
        r = relevant_num / all_num.astype(float)
        Recall.append(r)

    return np.mean(np.array(APx)), np.mean(np.array(Recall)), APx

def my_mean_average_precision(database_hash: torch.FloatTensor, database_hash2: torch.FloatTensor,
                              test_hash: torch.FloatTensor, test_hash2: torch.FloatTensor,
                           database_labels: torch.BoolTensor, test_labels: torch.BoolTensor, K):
    """ mAP calculation for dual-head features """
    AP_200 = list()
    AP_all = list()
    Precision_100 = list()
    Precision_200 = list()
    apPerClass = {}
    for i in range(400):
        apPerClass[i] = []
    vis = [0 for i in range(400)]
    count = 0
    ranklist_per_class = {}
    for queryX, queryX2, queryLabels in tqdm(zip(test_hash, test_hash2, test_labels), desc='Caluate mAP', total=len(
            test_hash)):
        thisAP_200, thisAP_all, thisPrecision_100, thisPrecision_200, ids = _my_partedMAP_all(database_hash, database_hash2,
                                                                                           queryX[None, :], queryX2[None, :],
                                                                                           database_labels,
                                                                                           queryLabels[None, :], K)
        AP_200.append(thisAP_200)
        AP_all.append(thisAP_all)
        if queryLabels.nonzero().item() == 390:
            ranklist_per_class[count] = ids[:10]
        apPerClass[queryLabels.nonzero().item()].append(thisAP_200.item())
        Precision_100.append(thisPrecision_100)
        Precision_200.append(thisPrecision_200)
        count = count + 1
    for i in apPerClass:
        if len(apPerClass[i]) != 0:
            apPerClass[i] = np.mean(apPerClass[i])

    AP_200 = torch.cat(AP_200)
    AP_all = torch.cat(AP_all)
    Precision_100 = torch.cat(Precision_100)
    Precision_200 = torch.cat(Precision_200)
    return AP_200.mean(), AP_all.mean(), Precision_100.mean(), Precision_200.mean(), apPerClass, ranklist_per_class

def mean_average_precision(database_hash: torch.FloatTensor, test_hash: torch.FloatTensor, database_labels: torch.BoolTensor, test_labels: torch.BoolTensor, K):
    """ Standard mAP and Precision calculation with class-wise statistics """
    AP_200 = list()
    AP_all = list()
    Precision_100 = list()
    Precision_200 = list()
    apPerClass = {}
    for i in range(400):
        apPerClass[i] = []
    vis = [0 for i in range(400)]
    count = 0
    ranklist_per_class = {}
    for queryX, queryLabels in tqdm(zip(test_hash, test_labels), desc='Caluate mAP', total= len(test_hash)):
        thisAP_200, thisAP_all, thisPrecision_100,thisPrecision_200, ids  = _partedMAP_all(database_hash, queryX[None, :], database_labels, queryLabels[None, :], K)
        AP_200.append(thisAP_200)
        AP_all.append(thisAP_all)
        if queryLabels.nonzero().item() == 390:
            ranklist_per_class[count] = ids[:10]
        apPerClass[queryLabels.nonzero().item()].append(thisAP_200.item())
        Precision_100.append(thisPrecision_100)
        Precision_200.append(thisPrecision_200)
        count = count + 1
    for i in apPerClass:
        if len(apPerClass[i])!=0:
            apPerClass[i] = np.mean(apPerClass[i])
    
    AP_200 = torch.cat(AP_200)
    AP_all = torch.cat(AP_all)
    Precision_100 = torch.cat(Precision_100)
    Precision_200 = torch.cat(Precision_200)
    return AP_200.mean(), AP_all.mean(), Precision_100.mean(),Precision_200.mean(), apPerClass, ranklist_per_class

def _partedMAP(database_hash: torch.FloatTensor, test_hash: torch.FloatTensor, database_labels: torch.BoolTensor, test_labels: torch.BoolTensor, K):
    """ Partitioned mAP calculation optimized for GPU tensors """
    R = K
    sim = -((test_hash - database_hash) ** 2).sum(-1)
    _, ids = torch.topk(sim, R, -1, largest=True, sorted=True)
    queried_labels = database_labels[ids]
    matched = (torch.logical_and(queried_labels, test_labels[:, None]).sum(-1) > 0).float()
    hasMatched = matched.sum(-1)
    L = torch.cumsum(matched, -1)
    P = L / torch.arange(1, R + 1, 1, device=L.device, dtype=torch.float)
    AP = (P * matched).sum(-1) / hasMatched
    AP[hasMatched < 1] = 0
    allRelevent = (torch.logical_and(test_labels[:, None], database_labels).sum(-1) > 0).sum(-1).float()
    Recall = hasMatched / allRelevent
    Precision = P[:, -1]
    return AP, Recall, Precision

def _my_partedMAP_all(database_hash: torch.FloatTensor, database_hash2: torch.FloatTensor,
                      test_hash: torch.FloatTensor, test_hash2: torch.FloatTensor,
                      database_labels: torch.BoolTensor, test_labels: torch.BoolTensor, K):
    """ Composite similarity calculation for multiple feature heads """
    R = K
    sim = -((test_hash - database_hash) ** 2).sum(-1)
    sim = sim.reshape(-1)
    sim2 = -((test_hash2 - database_hash2) ** 2).sum(-1)
    sim2 = sim2.reshape(-1)
    sim = sim + sim2
    _, ids = torch.topk(sim, sim.shape[-1], -1, largest=True, sorted=True)
    queried_labels = database_labels[ids]

    matched_100 = (torch.logical_and(queried_labels[:100], test_labels[:, None]).sum(-1) > 0).float()
    matched_200 = (torch.logical_and(queried_labels[:200], test_labels[:, None]).sum(-1) > 0).float()
    matched_all = (torch.logical_and(queried_labels, test_labels[:, None]).sum(-1) > 0).float()
    hasMatched_100 = matched_100.sum(-1)
    hasMatched_200 = matched_200.sum(-1)
    hasMatched_all = matched_all.sum(-1)
    L_100 = torch.cumsum(matched_100, -1)
    L_200 = torch.cumsum(matched_200, -1)
    L_all = torch.cumsum(matched_all, -1)
    P_100 = L_100 / torch.arange(1, 100 + 1, 1, device=L_100.device, dtype=torch.float)
    P_200 = L_200 / torch.arange(1, 200 + 1, 1, device=L_200.device, dtype=torch.float)
    P_all = L_all / torch.arange(1, sim.shape[-1] + 1, 1, device=L_all.device, dtype=torch.float)

    AP_100 = (P_100 * matched_100).sum(-1) / hasMatched_100
    AP_200 = (P_200 * matched_200).sum(-1) / hasMatched_200
    AP_all = (P_all * matched_all).sum(-1) / hasMatched_all
    AP_100[hasMatched_100 < 1] = 0
    AP_200[hasMatched_200 < 1] = 0
    AP_all[hasMatched_all < 1] = 0

    allRelevent = (torch.logical_and(test_labels[:, None], database_labels).sum(-1) > 0).sum(-1).float()
    Precision_100 = P_100[:, -1]
    Precision_200 = P_200[:, -1]
    return AP_200, AP_all, Precision_100, Precision_200, ids

def _partedMAP_all(database_hash: torch.FloatTensor, test_hash: torch.FloatTensor, database_labels: torch.BoolTensor, test_labels: torch.BoolTensor, K):
    """ Vectorized calculation for AP@100/200/All and Precision metrics """
    R = K
    sim = -((test_hash - database_hash) ** 2).sum(-1)
    sim = sim.reshape(-1)
    _, ids = torch.topk(sim, sim.shape[-1], -1, largest=True, sorted=True)
    queried_labels = database_labels[ids]
   
    matched_100 = (torch.logical_and(queried_labels[:100], test_labels[:, None]).sum(-1) > 0).float()
    matched_200 = (torch.logical_and(queried_labels[:200], test_labels[:, None]).sum(-1) > 0).float()
    matched_all = (torch.logical_and(queried_labels, test_labels[:, None]).sum(-1) > 0).float()
    hasMatched_100 = matched_100.sum(-1)
    hasMatched_200 = matched_200.sum(-1)
    hasMatched_all = matched_all.sum(-1)
    L_100 = torch.cumsum(matched_100, -1)
    L_200 = torch.cumsum(matched_200, -1)
    L_all = torch.cumsum(matched_all, -1)
    P_100 = L_100 / torch.arange(1, 100 + 1, 1, device=L_100.device, dtype=torch.float)
    P_200 = L_200 / torch.arange(1, 200 + 1, 1, device=L_200.device, dtype=torch.float)
    P_all = L_all / torch.arange(1, sim.shape[-1] + 1, 1, device=L_all.device, dtype=torch.float)

    AP_100 = (P_100 * matched_100).sum(-1) / hasMatched_100
    AP_200 = (P_200 * matched_200).sum(-1) / hasMatched_200
    AP_all = (P_all * matched_all).sum(-1) / hasMatched_all
    AP_100[hasMatched_100 < 1] = 0
    AP_200[hasMatched_200 < 1] = 0
    AP_all[hasMatched_all < 1] = 0

    allRelevent = (torch.logical_and(test_labels[:, None], database_labels).sum(-1) > 0).sum(-1).float()
    Precision_100 = P_100[:, -1]
    Precision_200 = P_200[:, -1]
    return AP_200, AP_all, Precision_100, Precision_200, ids

@torch.no_grad()
def get_rank_list(database_hash: torch.BoolTensor, test_hash: torch.BoolTensor, database_labels: torch.BoolTensor, test_labels: torch.BoolTensor):
    """ Generate precision-recall curve data and rank lists """
    precisions = list()
    recalls = list()
    pAtH2s = list()
    database_hash = database_hash.float() * 2 - 1
    for queryX, queryLabels in tqdm(zip(test_hash, test_labels), leave=False, desc='MAP', ncols=50, bar_format="{desc}|{bar}|{percentage:3.0f}% {elapsed}"):
        precision, recall, pAtH2 = _partedRank(database_hash, queryX[None, :], database_labels, queryLabels[None, :])
        precisions.append(precision)
        recalls.append(recall)
        pAtH2s.append(pAtH2)
    return torch.cat(precisions).mean(0), torch.cat(recalls).mean(0), float(torch.tensor(pAtH2s).mean())

def _partedRank(database_hash: torch.FloatTensor, test_hash: torch.BoolTensor, database_labels: torch.BoolTensor, test_labels: torch.BoolTensor):
    """ Rank-based precision/recall calculation using Hamming distance logic """
    sim = (test_hash.float() * 2 - 1) @ database_hash.T
    bits = test_hash.shape[-1]
    h2 = bits - 4
    values, ids = torch.sort(sim, -1, descending=True)
    rankinsideH2 = torch.nonzero((values < h2)[0])[0]
    queried_labels = database_labels[ids]
    matched = (torch.logical_and(queried_labels, test_labels[:, None]).sum(-1) > 0).float()
    cumsum = matched.cumsum(-1)
    precision = (cumsum / torch.arange(1, matched.shape[-1] + 1, 1, device=matched.device, dtype=torch.float))
    recall = (cumsum / matched.sum(-1, keepdim=True))
    return precision, recall, float(precision[0, rankinsideH2])