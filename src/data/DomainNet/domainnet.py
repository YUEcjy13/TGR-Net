import os
import numpy as np
import glob

def create_trvalte_splits(args):
    """ Main entry point for DomainNet dataset splits with seen/unseen domain logic """
    _BASE_PATH = args.dataset_path
    tr_classes = np.load(os.path.join(_BASE_PATH, 'DomainNet', 'train_classes.npy')).tolist()
    va_classes = np.load(os.path.join(_BASE_PATH, 'DomainNet', 'val_classes.npy')).tolist()
    te_classes = np.load(os.path.join(_BASE_PATH, 'DomainNet', 'test_classes.npy')).tolist()
    semantic_vec = np.load(os.path.join(_BASE_PATH, 'DomainNet', 'w2v_domainnet.npy'),
                           allow_pickle=True, encoding='latin1').item()
    tr_classes += va_classes

    all_domains = []
    for f in os.listdir(os.path.join(args.dataset_path, "DomainNet")):
        if os.path.isdir(os.path.join(args.dataset_path, "DomainNet", f)):
            all_domains.append(f)

    unseen_domain = args.holdout_domain
    query_domains_to_train = [args.seen_domain]
    aux_domains = np.setdiff1d(all_domains, [unseen_domain, args.seen_domain, args.gallery_domain]).tolist()

    if args.include_auxillary_domains:
        query_domains_to_train += aux_domains

    splits_gallery_va = trvalte_per_domain(args, args.gallery_domain, 1, tr_classes, va_classes, te_classes)
    
    fls_train = splits_gallery_va['tr']
    for dom in query_domains_to_train:
        for cl in tr_classes:
            domain_cl_path = os.path.join(args.dataset_path, "DomainNet", dom, cl)
            fls_train += glob.glob(os.path.join(domain_cl_path, '*.*'))
    
    splits = {}
    splits['tr'] = np.array(fls_train)

    splits_query_va = trvalte_per_domain(args, args.holdout_domain, 1, tr_classes, va_classes, te_classes)
    splits['query_va_unseen'] = np.array(splits_query_va['te_unseen_cls'])
    splits['query_va'] = splits['query_va_unseen']
    splits['gallery_va_unseen'] = np.array(splits_gallery_va['te_unseen_cls'])
    splits['gallery_va_mixed']  = np.array(splits_gallery_va['te'])

    va_seen_8pct = np.array(splits_gallery_va['te_seen_cls'])

    splits_query_te = trvalte_per_domain(args, args.holdout_domain, 0, tr_classes, va_classes, te_classes)
    splits_gallery_te = trvalte_per_domain(args, args.gallery_domain, 0, tr_classes, va_classes, te_classes)
    te_unseen_only = np.array(splits_gallery_te['te_unseen_cls'])
    te_mixed = np.concatenate([va_seen_8pct, te_unseen_only], axis=0)

    splits["query_te_unseen"] = np.array(splits_query_te['te_unseen_cls'])
    splits["query_te"] = splits["query_te_unseen"]
    splits["gallery_te"] = te_mixed
    splits["gallery_te_unseen"] = te_unseen_only
    splits["gallery_te_mixed"]  = te_mixed

    return {
        'tr_classes': tr_classes,
        'va_classes': va_classes,
        'te_classes': te_classes,
        'semantic_vec': semantic_vec,
        'splits': splits
    }

def trvalte_per_domain(args, domain, gzs, tr_classes, va_classes, te_classes):
    """ Domain-specific file collection based on class splits """
    domain_path = os.path.join(args.dataset_path, "DomainNet", domain)
    all_fls = np.array(glob.glob(os.path.join(domain_path, '*/*.*')))
    all_clss = np.array([f.split('/')[-2] for f in all_fls])

    fls_tr, fls_va, fls_te_unseen_cls, fls_te_seen_cls = [], [], [], []

    for c in te_classes:
        fls_te_unseen_cls += all_fls[np.where(all_clss == c)[0]].tolist()

    for i, c in enumerate(tr_classes):
        sample_c = all_fls[np.where(all_clss == c)[0]]
        if gzs:
            np.random.seed(i)
            if len(sample_c) == 0:
                tr_samples = sample_c
                te_seen_cls_samples = np.array([], dtype=object)
            else:
                k = int(0.92 * len(sample_c))
                tr_samples = np.random.choice(sample_c, k if k > 0 else len(sample_c), replace=False)
                te_seen_cls_samples = np.setdiff1d(sample_c, tr_samples)
            fls_te_seen_cls += te_seen_cls_samples.tolist()
        else:
            tr_samples = sample_c
        fls_tr += tr_samples.tolist()

    for c in va_classes:
        fls_va += all_fls[np.where(all_clss == c)[0]].tolist()

    return {
        'tr': fls_tr,
        'va': fls_va,
        'te_seen_cls': fls_te_seen_cls,
        'te_unseen_cls': fls_te_unseen_cls,
        'te': fls_te_seen_cls + fls_te_unseen_cls
    }

def seen_cls_te_samples(args, domain, tr_classes, pc_per_cls=0.1):
    """ Utility to sample seen classes from the test set """
    domain_path = os.path.join(args.dataset_path, "DomainNet", domain)
    all_fls = np.array(glob.glob(os.path.join(domain_path, '*/*.*')))
    all_clss = np.array([f.split('/')[-2] for f in all_fls])
    fls_te_seen_cls = []
    tr_classes = tr_classes[:45]
    for i, c in enumerate(tr_classes):
        sample_c = all_fls[np.where(all_clss == c)[0]]
        np.random.seed(i)
        te_seen_cls_samples = np.random.choice(sample_c, int(pc_per_cls * len(sample_c)), replace=False)
        fls_te_seen_cls += te_seen_cls_samples.tolist()
    return fls_te_seen_cls