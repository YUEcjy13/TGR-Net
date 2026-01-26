# -*- coding: utf-8 -*-
import os, glob, json
import numpy as np

def _detect_root_dir(dataset_path: str) -> str:
    """ Resolves the absolute root directory for DomainCOCO """
    if dataset_path.endswith("DomainCOCO"):
        root = dataset_path
    else:
        root = os.path.join(dataset_path, "DomainCOCO")
    return os.path.abspath(root)

def _load_or_fallback(base_root, fname, fallback=None):
    """ Helper to load split files or return fallback value """
    p1 = os.path.join(base_root, fname)
    if os.path.exists(p1):
        if fname.endswith('.npy'):
            return np.load(p1, allow_pickle=True).tolist()
        if fname.endswith('.txt'):
            return [l.strip() for l in open(p1, 'r', encoding='utf-8').read().splitlines() if l.strip()]
        if fname.endswith('.json'):
            return json.load(open(p1, 'r', encoding='utf-8'))
    return fallback

def _list_domains(root):
    """ Lists valid domains in DomainCOCO root """
    valid = {'clipart', 'infograph', 'painting', 'quickdraw', 'real', 'sketch'}
    return sorted([d for d in os.listdir(root)
                   if os.path.isdir(os.path.join(root, d)) and d in valid])

def trvalte_per_domain(args, domain, gzs, seen_classes, va_classes, te_classes):
    """ Performs domain-level split: 92/8 split for seen classes if gzs=1 """
    droot = os.path.join(_detect_root_dir(args.dataset_path), domain)
    all_fls = np.array(glob.glob(os.path.join(droot, '*/*.*')))
    all_clss = np.array([f.split('/')[-2] for f in all_fls])

    fls_tr, fls_va, fls_te_unseen_cls, fls_te_seen_cls = [], [], [], []

    for c in te_classes:
        fls_te_unseen_cls += all_fls[np.where(all_clss == c)[0]].tolist()

    for i, c in enumerate(seen_classes):
        sample_c = all_fls[np.where(all_clss == c)[0]]
        if gzs:
            np.random.seed(i)
            if len(sample_c) > 0:
                tr_samples = np.random.choice(sample_c, int(0.92 * len(sample_c)), replace=False)
            else:
                tr_samples = []
            te_seen_cls_samples = np.setdiff1d(sample_c, tr_samples)
            fls_te_seen_cls += te_seen_cls_samples.tolist()
        else:
            tr_samples = sample_c.tolist()
        fls_tr += (tr_samples if isinstance(tr_samples, list) else tr_samples.tolist())

    for c in va_classes:
        fls_va += all_fls[np.where(all_clss == c)[0]].tolist()

    return {
        'tr': fls_tr,
        'va': fls_va,
        'te_seen_cls': fls_te_seen_cls,
        'te_unseen_cls': fls_te_unseen_cls,
        'te': fls_te_seen_cls + fls_te_unseen_cls
    }

def create_trvalte_splits(args):
    """ Main entry point to create DomainCOCO data splits for training and evaluation """
    droot = _detect_root_dir(args.dataset_path)

    tr_classes = _load_or_fallback(droot, 'train_classes.npy', [])
    va_classes = _load_or_fallback(droot, 'val_classes.npy', [])
    te_classes = _load_or_fallback(droot, 'test_classes.npy', [])
    if not (tr_classes and va_classes and te_classes):
        real_root = os.path.join(droot, 'real')
        all_classes = sorted([d for d in os.listdir(real_root)
                              if os.path.isdir(os.path.join(real_root, d))])
        rng = np.random.RandomState(2025)
        idx = rng.permutation(len(all_classes))
        tr_classes = sorted([all_classes[i] for i in idx[:100]])
        va_classes = sorted([all_classes[i] for i in idx[100:125]])
        te_classes = sorted([all_classes[i] for i in idx[125:150]])

    seen_classes = tr_classes + va_classes
    all_domains = _list_domains(droot)
    unseen_domain = getattr(args, 'holdout_domain', 'sketch')
    seen_domain = getattr(args, 'seen_domain', 'quickdraw')
    gallery_domain = getattr(args, 'gallery_domain', 'real')
    aux = [d for d in all_domains if d not in (unseen_domain, seen_domain, gallery_domain)]

    query_domains_to_train = [seen_domain]
    if getattr(args, 'include_auxillary_domains', 0):
        query_domains_to_train += aux

    splits_gallery_va = trvalte_per_domain(args, gallery_domain, 1, seen_classes, va_classes, te_classes)
    
    fls_train = splits_gallery_va['tr']
    for dom in query_domains_to_train:
        dom_root = os.path.join(droot, dom)
        for c in seen_classes:
            fls_train += glob.glob(os.path.join(dom_root, c, '*.*'))
    splits = {'tr': np.array(fls_train)}

    splits_query = trvalte_per_domain(args, unseen_domain, 0, seen_classes, va_classes, te_classes)
    q_unseen_full = np.array(splits_query['te_unseen_cls'])
    splits['query_va_unseen'] = q_unseen_full
    splits['query_va'] = splits['query_va_unseen']
    splits['query_te_unseen'] = q_unseen_full
    splits['query_te'] = splits['query_te_unseen']

    splits['gallery_va_unseen'] = np.array(splits_gallery_va['te_unseen_cls'])
    splits['gallery_va_mixed']  = np.array(splits_gallery_va['te'])
    splits['gallery_te_unseen'] = splits['gallery_va_unseen']
    splits['gallery_te_mixed']  = splits['gallery_va_mixed']
    splits['gallery_te']        = splits['gallery_te_mixed']

    return {
        'tr_classes': tr_classes,
        'va_classes': va_classes,
        'te_classes': te_classes,
        'semantic_vec': {},
        'splits': splits
    }