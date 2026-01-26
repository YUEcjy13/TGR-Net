import random
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Iterable, Optional, Set
import numpy as np
from tqdm import tqdm
from torch.utils.data import sampler

def _safe_int(x, default=1):
    try:
        v = int(x)
        return v if v > 0 else default
    except Exception:
        return default

def _cap_iters(iters, minimum=1):
    iters = _safe_int(iters, minimum)
    return max(iters, minimum)

class BalancedSampler(sampler.Sampler):
    """ Ensures balanced sampling of domains within each batch """
    def __init__(self,
                 domain_ids: List[int],
                 samples_per_domain: int,
                 domains_per_batch: int = 5,
                 iters: str = 'min',
                 allow_fallback: bool = True):
        super().__init__(None)
        self.n_doms = domains_per_batch
        self.domain_ids = domain_ids
        self.dpb = domains_per_batch
        self.dbs = max(1, int(samples_per_domain))
        self.bs = self.dpb * self.dbs
        self.allow_fallback = allow_fallback
        random.seed(0)

        self.dict_domains: Dict[int, List[int]] = {i: [] for i in range(self.n_doms)}
        self.indeces: Dict[int, int] = {i: 0 for i in range(self.n_doms)}
        for idx, d in enumerate(self.domain_ids):
            dd = int(d) % self.n_doms
            self.dict_domains[dd].append(idx)

        sizes = [len(self.dict_domains[i]) for i in range(self.n_doms)]
        min_dom = min(sizes) if sizes else 0
        max_dom = max(sizes) if sizes else 0

        if iters == 'min':
            self.iters = _cap_iters(min_dom // max(1, self.dbs), minimum=1)
        elif iters == 'max':
            self.iters = _cap_iters(max_dom // max(1, self.dbs), minimum=1)
        else:
            self.iters = _cap_iters(iters, minimum=1)

        for idx in range(self.n_doms):
            random.shuffle(self.dict_domains[idx])

    def _sampling(self, d_idx, n):
        if len(self.dict_domains[d_idx]) == 0:
            if self.allow_fallback: return []
            raise RuntimeError(f"Domain {d_idx} has no samples.")
        if self.indeces[d_idx] + n > len(self.dict_domains[d_idx]):
            times = ((self.indeces[d_idx] + n) // max(1, len(self.dict_domains[d_idx]))) + 1
            self.dict_domains[d_idx] = self.dict_domains[d_idx] * times
        start = self.indeces[d_idx]
        end = start + n
        self.indeces[d_idx] = end
        return self.dict_domains[d_idx][start:end]

    def _shuffle(self):
        sIdx = []
        for _ in range(self.iters):
            for j in range(self.n_doms):
                part = self._sampling(j, self.dbs)
                if len(part) < self.dbs and self.allow_fallback:
                    need = self.dbs - len(part)
                    pool = []
                    for k in range(self.n_doms):
                        if k == j: continue
                        pool.extend(self.dict_domains[k])
                    if len(pool) == 0:
                        pool = sum([self.dict_domains[k] for k in range(self.n_doms)], [])
                    random.shuffle(pool)
                    part += pool[:need]
                sIdx += part
        return np.array(sIdx, dtype=np.int64)

    def __iter__(self):
        return iter(self._shuffle())

    def __len__(self):
        return self.iters * self.bs

class MoreBalancedSampler(sampler.Sampler):
    """ Samples balance domains, classes, and samples per class """
    def __init__(self,
                 domain_ids: List[int],
                 cls_ids: List[int],
                 clss_per_domain: int = 3,
                 domains_per_batch: int = 5,
                 samples_per_cls: int = 4,
                 iters: str = 'min',
                 allow_fallback: bool = True):
        super().__init__(None)
        self.n_doms = domains_per_batch
        self.domain_ids, self.cls_ids = domain_ids, cls_ids
        self.dpb, self.cpd, self.spc = domains_per_batch, max(1, int(clss_per_domain)), max(1, int(samples_per_cls))
        self.bs, self.allow_fallback = self.dpb * self.cpd * self.spc, allow_fallback
        random.seed(0)

        nested_list = lambda: defaultdict(list)
        self.dict_domains_clss_samples = defaultdict(nested_list)
        self.dict_domains_clss, self.dict_domains_samples = defaultdict(list), defaultdict(list)

        for i in range(len(domain_ids)):
            d, c = int(domain_ids[i]) % self.n_doms, int(cls_ids[i])
            self.dict_domains_clss_samples[d][c].append(i)
            self.dict_domains_samples[d].append(i)

        for d in range(self.n_doms):
            cls_list = list(self.dict_domains_clss_samples[d].keys())
            random.shuffle(cls_list)
            self.dict_domains_clss[d] = cls_list

        sizes = [len(self.dict_domains_samples[d]) for d in range(self.n_doms)]
        if iters == 'min': self.iters = _cap_iters(min(sizes) // max(1, (self.cpd * self.spc)), minimum=1)
        elif iters == 'max': self.iters = _cap_iters(max(sizes) // max(1, (self.cpd * self.spc)), minimum=1)
        else: self.iters = _cap_iters(iters, minimum=1)

        for d in self.dict_domains_clss_samples.keys():
            for c in self.dict_domains_clss_samples[d].keys(): random.shuffle(self.dict_domains_clss_samples[d][c])
        for d in self.dict_domains_clss.keys(): random.shuffle(self.dict_domains_clss[d])

        self.domain_cls_indices = {d: 0 for d in range(self.n_doms)}
        nested_int = lambda: defaultdict(int)
        self.domain_cls_sample_indices = defaultdict(nested_int)
        for d in range(self.n_doms):
            for c in self.dict_domains_clss[d]: self.domain_cls_sample_indices[d][c] = 0

    def _take_cls(self, d_idx, cls_id, k):
        buf = self.dict_domains_clss_samples[d_idx][cls_id]
        if len(buf) == 0: return []
        cur = self.domain_cls_sample_indices[d_idx][cls_id]
        if cur + k > len(buf):
            self.dict_domains_clss_samples[d_idx][cls_id] = buf * (((cur + k) // max(1, len(buf))) + 1)
            buf = self.dict_domains_clss_samples[d_idx][cls_id]
        self.domain_cls_sample_indices[d_idx][cls_id] = cur + k
        return buf[cur:cur+k]

    def _sampling(self, d_idx):
        cls_list = self.dict_domains_clss[d_idx]
        if len(cls_list) == 0:
            if not self.allow_fallback: raise RuntimeError(f"Domain {d_idx} has no classes.")
            pool = sum([self.dict_domains_samples[k] for k in range(self.n_doms)], [])
            random.shuffle(pool)
            return pool[:self.cpd * self.spc]

        if self.domain_cls_indices[d_idx] + self.cpd > len(cls_list):
            self.dict_domains_clss[d_idx] = cls_list * (((self.domain_cls_indices[d_idx] + self.cpd) // max(1, len(cls_list))) + 1)
            cls_list = self.dict_domains_clss[d_idx]
        start, end = self.domain_cls_indices[d_idx], self.domain_cls_indices[d_idx] + self.cpd
        self.domain_cls_indices[d_idx] = end

        s = []
        for cls_id in cls_list[start:end]:
            part = self._take_cls(d_idx, cls_id, self.spc)
            if len(part) < self.spc and self.allow_fallback:
                pool = []
                for c2 in self.dict_domains_clss_samples[d_idx].keys():
                    if c2 != cls_id: pool.extend(self.dict_domains_clss_samples[d_idx][c2])
                if len(pool) == 0: pool = sum([self.dict_domains_samples[dd] for dd in range(self.n_doms) if dd != d_idx], [])
                random.shuffle(pool)
                part += pool[:(self.spc - len(part))]
            s.extend(part)
        return s

    def _shuffle(self):
        sIdx = []
        for _ in tqdm(range(self.iters)):
            for j in range(self.n_doms): sIdx += self._sampling(j)
        return np.array(sIdx, dtype=np.int64)

    def __iter__(self): return iter(self._shuffle())
    def __len__(self): return self.iters * self.bs

class MoreMoreBalancedSampler(sampler.Sampler):
    """ Strictly balanced sampler used for specific triplet training sessions """
    def __init__(self,
                 domain_ids: List[int],
                 cls_ids: List[int],
                 clss_per_domain: int = 3,
                 domains_per_batch: int = 2,
                 samples_per_cls: int = 4,
                 iters: str = "min",
                 allow_fallback: bool = True):
        super().__init__(None)
        self.n_doms, self.domain_ids, self.cls_ids = domains_per_batch, domain_ids, cls_ids
        self.dpb, self.cpd, self.spc = domains_per_batch, max(1, int(clss_per_domain)), max(1, int(samples_per_cls))
        self.bs, self.allow_fallback = self.dpb * self.cpd * self.spc, allow_fallback
        random.seed(0)

        nested_list = lambda: defaultdict(list)
        self.dict_domains_clss_samples = defaultdict(nested_list)
        self.dict_domains_clss, self.dict_domains_samples = defaultdict(list), defaultdict(list)

        for i in range(len(domain_ids)):
            d, c = int(domain_ids[i]) % self.n_doms, int(cls_ids[i])
            self.dict_domains_clss_samples[d][c].append(i)
            self.dict_domains_samples[d].append(i)

        for d in range(self.n_doms):
            cl = sorted(list(self.dict_domains_clss_samples[d].keys()))
            self.dict_domains_clss[d] = cl

        sizes = [len(self.dict_domains_samples[d]) for d in range(self.n_doms)]
        if iters == 'min': self.iters = _cap_iters(min(sizes) // max(1, (self.cpd * self.spc)), minimum=1)
        elif iters == 'max': self.iters = _cap_iters(max(sizes) // max(1, (self.cpd * self.spc)), minimum=1)
        else: self.iters = _cap_iters(iters, minimum=1)

        for d in self.dict_domains_clss_samples.keys():
            for c in self.dict_domains_clss_samples[d].keys(): random.shuffle(self.dict_domains_clss_samples[d][c])

        self.domain_cls_indices = {d: 0 for d in range(self.n_doms)}
        nested_int = lambda: defaultdict(int)
        self.domain_cls_sample_indices = defaultdict(nested_int)
        for d in range(self.n_doms):
            for c in self.dict_domains_clss[d]: self.domain_cls_sample_indices[d][c] = 0

    def _take_cls(self, d_idx, cls_id, k):
        buf = self.dict_domains_clss_samples[d_idx][cls_id]
        if len(buf) == 0: return []
        cur = self.domain_cls_sample_indices[d_idx][cls_id]
        if cur + k > len(buf):
            self.dict_domains_clss_samples[d_idx][cls_id] = buf * (((cur + k) // max(1, len(buf))) + 1)
            buf = self.dict_domains_clss_samples[d_idx][cls_id]
        self.domain_cls_sample_indices[d_idx][cls_id] = cur + k
        return buf[cur:cur+k]

    def _sampling(self, d_idx):
        cls_list = self.dict_domains_clss[d_idx]
        if len(cls_list) == 0:
            if not self.allow_fallback: raise RuntimeError(f"Domain {d_idx} has no classes.")
            pool = sum([self.dict_domains_samples[k] for k in range(self.n_doms)], [])
            random.shuffle(pool)
            return pool[:self.cpd * self.spc]

        if self.domain_cls_indices[d_idx] + self.cpd > len(cls_list):
            self.dict_domains_clss[d_idx] = cls_list * (((self.domain_cls_indices[d_idx] + self.cpd) // max(1, len(cls_list))) + 1)
            cls_list = self.dict_domains_clss[d_idx]

        start, end = self.domain_cls_indices[d_idx], self.domain_cls_indices[d_idx] + self.cpd
        self.domain_cls_indices[d_idx] = end

        s = []
        for cls_id in cls_list[start:end]:
            part = self._take_cls(d_idx, cls_id, self.spc)
            if len(part) < self.spc and self.allow_fallback:
                pool = []
                for c2 in self.dict_domains_clss_samples[d_idx].keys():
                    if c2 != cls_id: pool.extend(self.dict_domains_clss_samples[d_idx][c2])
                if len(pool) == 0: pool = sum([self.dict_domains_samples[dd] for dd in range(self.n_doms) if dd != d_idx], [])
                random.shuffle(pool)
                part += pool[:(self.spc - len(part))]
            s.extend(part)
        return s

    def _shuffle(self):
        sIdx = []
        for _ in tqdm(range(self.iters)):
            for j in range(self.n_doms): sIdx += self._sampling(j)
        return np.array(sIdx, dtype=np.int64)

    def __iter__(self): return iter(self._shuffle())
    def __len__(self): return self.iters * self.bs

class DPKSampler(sampler.Sampler):
    """ Domain-aware P-K Sampler for domain invariant feature learning """
    def __init__(self,
                 domain_ids: List[int],
                 cls_ids: List[int],
                 domains_per_batch: int = 5,
                 classes_per_domain: int = 3,
                 samples_per_class: int = 4,
                 iters: str = 'min',
                 allow_fallback: bool = True):
        super().__init__(None)
        self.allow_fallback = allow_fallback
        uniq_domains = sorted(list(set(int(d) for d in domain_ids)))
        self.dom_map = {d: i for i, d in enumerate(uniq_domains)}
        nd = len(uniq_domains)
        self.D, self.P, self.K = max(1, int(domains_per_batch)), max(1, int(classes_per_domain)), max(1, int(samples_per_class))
        self.bs = self.D * self.P * self.K

        nested_list = lambda: defaultdict(list)
        self.dom_cls_samples, self.dom_samples, self.dom_classes = defaultdict(nested_list), defaultdict(list), defaultdict(list)

        for i in range(len(domain_ids)):
            d, c = self.dom_map[int(domain_ids[i])], int(cls_ids[i])
            self.dom_cls_samples[d][c].append(i)
            self.dom_samples[d].append(i)

        for d in range(nd):
            cl = list(self.dom_cls_samples[d].keys())
            random.shuffle(cl)
            self.dom_classes[d] = cl
            for c in self.dom_cls_samples[d].keys(): random.shuffle(self.dom_cls_samples[d][c])

        dom_sizes = [len(self.dom_samples[d]) for d in range(nd)]
        need_per_dom = max(1, self.P * self.K)
        if iters == 'min': self.iters = _cap_iters((min(dom_sizes) // need_per_dom) if nd > 0 else 1, minimum=1)
        elif iters == 'max': self.iters = _cap_iters((max(dom_sizes) // need_per_dom) if nd > 0 else 1, minimum=1)
        else: self.iters = _cap_iters(iters, minimum=1)

        self.nd, self.dom_ptr, self.dom_cls_ptr = nd, 0, {d: 0 for d in range(nd)}
        self.dom_cls_s_ptr = {(d, c): 0 for d in range(nd) for c in self.dom_classes[d]}

    def _take_domains(self) -> List[int]:
        if self.nd == 0: return []
        doms = [(self.dom_ptr + i) % self.nd for i in range(self.D)]
        self.dom_ptr += self.D
        return doms

    def _take_classes(self, d: int) -> List[int]:
        cl = self.dom_classes[d]
        if len(cl) == 0: return []
        if self.dom_cls_ptr[d] + self.P > len(cl):
            self.dom_classes[d] = cl * (((self.dom_cls_ptr[d] + self.P) // max(1, len(cl))) + 1)
            cl = self.dom_classes[d]
        out = cl[self.dom_cls_ptr[d] : self.dom_cls_ptr[d] + self.P]
        self.dom_cls_ptr[d] += self.P
        if len(out) < self.P and self.allow_fallback:
            pool = sum([self.dom_classes[dd] for dd in range(self.nd) if dd != d], [])
            random.shuffle(pool)
            out += pool[:(self.P - len(out))]
        return out[:self.P]

    def _take_samples(self, d: int, c: int) -> List[int]:
        buf = self.dom_cls_samples[d].get(c, [])
        out = []
        if len(buf) > 0:
            cur = self.dom_cls_s_ptr.get((d, c), 0)
            if cur + self.K > len(buf):
                self.dom_cls_samples[d][c] = buf * (((cur + self.K) // max(1, len(buf))) + 1)
                buf = self.dom_cls_samples[d][c]
            out = buf[cur : cur + self.K]
            self.dom_cls_s_ptr[(d, c)] = cur + self.K

        if len(out) < self.K and self.allow_fallback:
            pool = [idx for cc, samples in self.dom_cls_samples[d].items() if cc != c for idx in samples]
            if len(pool) == 0: pool = sum([self.dom_samples[dd] for dd in range(self.nd) if dd != d], [])
            random.shuffle(pool)
            out += pool[:(self.K - len(out))]
        return out[:self.K]

    def _one_batch(self) -> List[int]:
        batch_idx = []
        doms = self._take_domains()
        if len(doms) == 0: return batch_idx
        for d in doms:
            cls_list = self._take_classes(d)
            if len(cls_list) == 0 and self.allow_fallback:
                pool_all = sum([self.dom_samples[dd] for dd in range(self.nd)], [])
                random.shuffle(pool_all)
                batch_idx.extend(pool_all[:self.P * self.K])
                continue
            for c in cls_list: batch_idx.extend(self._take_samples(d, c))
        return batch_idx[:self.bs]

    def __iter__(self):
        for _ in range(self.iters):
            for idx in self._one_batch(): yield idx

    def __len__(self): return self.iters * self.bs