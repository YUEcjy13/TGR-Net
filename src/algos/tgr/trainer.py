import sys
import os
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch import optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm
from PIL import Image

from DePro import depro
from src.data.dataloaders import CuMixloader, BaselineDataset
from src.data.sampler import BalancedSampler, MoreMoreBalancedSampler
from src.utils import utils, GPUmanager
from src.utils.logger import AverageMeter
from src.utils.logging import Logger

from src.data.DomainNet import domainnet
from src.data.DomainCOCO import domaincoco
from src.data.DomainCOCO.domaincoco import _detect_root_dir

from src.utils.metrics import (
    compute_retrieval_metrics, 
    weighted_topk_score,      
    weighted_topk_ndcg_score, 
    load_multilabels_from_manifest
)

from src.losses.sup_con_loss import soft_sup_con_loss, domain_aware_triplet_loss_v2

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

gm = GPUmanager.GPUManager()
gpu_index = gm.auto_choice()
device = torch.device(f'cuda:{gpu_index}' if torch.cuda.is_available() else 'cpu')

def set_seed(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        cudnn.benchmark = True
        torch.cuda.manual_seed_all(args.seed)

class Trainer:
    """ Training and Validation Pipeline """
    def __init__(self, args):
        self.args = args
        self.triplet = args.triplet
        self.log_name = args.log_name
        
        print('\nLoading data...')
        data_input = None
        if args.dataset == 'Sketchy':
            from src.data.Sketchy import sketchy_extended
            data_input = sketchy_extended.create_trvalte_splits(args)
        elif args.dataset == 'DomainNet':
            data_input = domainnet.create_trvalte_splits(args)
        elif args.dataset == 'TUBerlin':
            from src.data.TUBerlin import tuberlin_extended
            data_input = tuberlin_extended.create_trvalte_splits(args)
        elif args.dataset == 'DomainCOCO':
            data_input = domaincoco.create_trvalte_splits(args)

        self.tr_classes = data_input['tr_classes']
        self.va_classes = data_input['va_classes']
        self.te_classes = data_input['te_classes']
        self.data_splits = data_input['splits']

        set_seed(args)

        im_mean = [0.485, 0.456, 0.406]
        im_std = [0.229, 0.224, 0.225]
        
        self.image_transforms = {
            'train': transforms.Compose([
                transforms.RandomResizedCrop((args.image_size, args.image_size), (0.8, 1.0)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.4),
                transforms.ToTensor(),
                transforms.Normalize(im_mean, im_std)
            ]),
            'eval': transforms.Compose([
                transforms.Resize(args.image_size, interpolation=BICUBIC),
                transforms.CenterCrop(args.image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ])
        }

        seen_classes_pool = sorted(list(set(self.tr_classes + self.va_classes)))
        self.dict_clss = utils.create_dict_texts(seen_classes_pool)
        
        all_classes_sorted = sorted(list(set(seen_classes_pool + self.te_classes)))
        self.te_dict_class = utils.create_dict_texts(all_classes_sorted)

        fls_tr = self.data_splits['tr']
        cls_tr = np.array([f.split('/')[-2] for f in fls_tr])
        dom_tr = np.array([f.split('/')[-3] for f in fls_tr])
        tr_domains_unique = np.unique(dom_tr)

        self.dict_doms = utils.create_dict_texts(tr_domains_unique)
        domain_ids = utils.numeric_classes(dom_tr, self.dict_doms)
        
        data_train = CuMixloader(fls_tr, cls_tr, dom_tr, self.dict_doms, transforms=self.image_transforms['train'])

        if self.triplet:
            cls_ids = utils.numeric_classes(cls_tr, self.dict_clss)
            train_sampler = MoreMoreBalancedSampler(domain_ids, cls_ids, domains_per_batch=len(tr_domains_unique))
        else:
            train_sampler = BalancedSampler(domain_ids, args.batch_size // len(tr_domains_unique),
                                            domains_per_batch=len(tr_domains_unique))

        self.train_loader = DataLoader(dataset=data_train, batch_size=args.batch_size, sampler=train_sampler,
                                       num_workers=args.num_workers, pin_memory=True)

        data_va_query = BaselineDataset(self.data_splits.get('query_va', []), transforms=self.image_transforms['eval'])
        data_va_gallery = BaselineDataset(self.data_splits.get('gallery_va', []), transforms=self.image_transforms['eval'])
        self.va_loader_query = DataLoader(dataset=data_va_query, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        self.va_loader_gallery = DataLoader(dataset=data_va_gallery, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        print(f'#Tr samples:{len(data_train)}; Loading Done\n')

        self.model = depro(self.args, self.dict_clss, self.dict_doms, device).to(device)

        if args.dataset == 'DomainNet':
            self.save_folder_name = 'seen-' + args.seen_domain + '_unseen-' + args.holdout_domain + '_x_' + args.gallery_domain
            if not args.include_auxillary_domains:
                self.save_folder_name += '_noaux'
        elif args.dataset == 'Sketchy':
            self.save_folder_name = 'eccv_split' if args.is_eccv_split else 'random_split'
        else:
            self.save_folder_name = f'seen-{args.seen_domain}_unseen-{args.holdout_domain}'

        if args.dataset == 'DomainNet' or (args.dataset == 'Sketchy' and args.is_eccv_split) or args.dataset == 'DomainCOCO':
            self.map_metric = 'mAP@200'
            self.prec_metric = 'prec@200'
        else:
            self.map_metric = 'mAP@all'
            self.prec_metric = 'prec@100'

        self.suffix = '-e-' + str(args.epochs) + '_es-' + str(args.early_stop) + '_opt-' + args.optimizer + \
                      '_bs-' + str(args.batch_size) + '_lr-' + str(args.lr)

        output_root = args.output_dir
        if not os.path.isabs(output_root):
            output_root = os.path.join(args.code_path, output_root)
        self.path_cp = os.path.join(output_root, args.dataset, self.save_folder_name)
        if not os.path.exists(self.path_cp): os.makedirs(self.path_cp)
        
        log_file = os.path.join(self.path_cp, args.log_name + ".txt")
        sys.stdout = Logger(log_file)

        self.start_epoch = 0
        self.best_map = 0
        self.early_stop_counter = 0
        self.last_ckpt_name = 'init'

        self._print_settings()

    def _print_settings(self):
        print("================Parameters Settings=================")
        print(f'Parameters:\t{str(self.args)}')
        print("----------------Training Settings-------------------")
        print(f"lr = {self.args.lr}")
        print(f"batch_size = {self.args.batch_size}")
        print("---------------- TGR-Net Settings ----------------")
        print(f"Beta: {self.args.rectify_beta}, Consistency: {self.args.enable_consistency}")
        print(f"Multi-scale: {self.args.test_multiscale}")
        print("==================================================")

    def training_set(self):
        tot = 0
        for name, param in self.model.named_parameters():
            tot += param.numel()
        
        train_parameters = [
            'text_prompt_learner.ctx', 
            'text_encoder.text_projection',
            'visual_encoder.proj', 
            'visual_encoder.class_embedding',
            'visual_encoder.prompt_embeddings', 
            'visual_encoder.meta_net', 
            'visual_udp_generator',
            'rectifier' 
        ]

        train_part = 0
        for name, param in self.model.named_parameters():
            flag = 0
            if self.args.ln_trick and "ln" in name:
                param.requires_grad_(True)
                train_part += param.numel()
                flag = 1
            else:
                for prefix in train_parameters:
                    if name.startswith(prefix):
                        param.requires_grad_(True)
                        train_part += param.numel()
                        flag = 1
                        break
            if flag == 0:
                param.requires_grad_(False)
        
        print(f"tot={tot}, train = {train_part}")
        
        if self.args.optimizer == 'sgd':
            opt = optim.SGD(filter(lambda p: p.requires_grad, self.model.parameters()),
                            weight_decay=self.args.l2_reg, momentum=self.args.momentum, nesterov=False, lr=self.args.lr)
        else:
            opt = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.args.lr,
                             betas=(0.9, 0.999), eps=1e-8, weight_decay=self.args.l2_reg)
        return opt

    def post_precess(self, result_unnorm, result_unnorm1, result_unnorm2, result_norm, result_norm1, result_norm2):
        map_unnorm, map_unnorm1, map_unnorm2 = result_unnorm[self.map_metric], \
                                               result_unnorm1[self.map_metric], result_unnorm2[self.map_metric]
        map_norm, map_norm1, map_norm2 = result_norm[self.map_metric], \
                                         result_norm1[self.map_metric], result_norm2[self.map_metric]
        prec_unnorm, prec_unnorm1, prec_unnorm2 = result_unnorm[self.prec_metric], \
                                                  result_unnorm1[self.prec_metric], result_unnorm2[self.prec_metric]
        prec_norm, prec_norm1, prec_norm2 = result_norm[self.prec_metric], \
                                            result_norm1[self.prec_metric], result_norm2[self.prec_metric]
        print("un-norm situation:")
        print(f"learned: map: {map_unnorm}, prec: {prec_unnorm}")
        print(f"11fixed: map: {map_unnorm1}, prec: {prec_unnorm1}")
        print(f"combine: map: {map_unnorm2}, prec: {prec_unnorm2}")

        print("norm situation:")
        print(f"learned: map: {map_norm}, prec: {prec_norm}")
        print(f"11fixed: map: {map_norm1}, prec: {prec_norm1}")
        print(f"combine: map: {map_norm2}, prec: {prec_norm2}")

        return map_norm2, prec_norm2

    def adjust_learning_rate(self, optimizer, current_epoch, min_lr=1e-6):
        lr = self.args.lr * math.pow(1e-3, float(current_epoch) / 20)
        lr = max(lr, min_lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

    def do_training(self):
        optimizer = self.training_set()
        beta_target = getattr(self.args, 'rectify_beta', 0.3)
        warmup_epochs = 5
        beta_start = 0.0

        for current_epoch in range(self.start_epoch, self.args.epochs):
            start = time.time()
            if hasattr(self.model, 'rectify_beta'):
                if beta_target > 0 and (not self.args.disable_beta_warmup) and (current_epoch < warmup_epochs):
                    progress = float(current_epoch) / float(warmup_epochs)
                    new_beta = beta_start + (beta_target - beta_start) * progress
                else:
                    new_beta = beta_target
                
                if isinstance(self.model, torch.nn.DataParallel):
                    self.model.module.rectify_beta = new_beta
                else:
                    self.model.rectify_beta = new_beta

            self.adjust_learning_rate(optimizer, current_epoch)

            metrics = self.do_epoch_with_triplet(optimizer, current_epoch)

            print('\n***Validation***')
            all_classes_sorted = sorted(list(set(self.tr_classes + self.va_classes + self.te_classes)))
            self.model.update_class_names(all_classes_sorted)

            if self.args.dataset == 'DomainNet':
                print("udcdr == 0")
                domain = self.args.holdout_domain
                map_, prec_ = 0.0, 0.0
                for includeSeenClassinTestGallery in [0, 1]:
                    test_head_str = 'Query:' + domain + '; Gallery:' + self.args.gallery_domain + '; Generalized:' + str(
                        includeSeenClassinTestGallery)
                    print(test_head_str)

                    splits_query = domainnet.trvalte_per_domain(self.args, domain, 0, self.tr_classes, self.va_classes, self.te_classes)
                    splits_gallery = domainnet.trvalte_per_domain(self.args, self.args.gallery_domain, includeSeenClassinTestGallery, self.tr_classes, self.va_classes, self.te_classes)

                    data_te_query = BaselineDataset(np.array(splits_query['te']), transforms=self.image_transforms['eval'])
                    data_te_gallery = BaselineDataset(np.array(splits_gallery['te']), transforms=self.image_transforms['eval'])

                    te_loader_query = DataLoader(dataset=data_te_query, batch_size=self.args.batch_size * 5, shuffle=False, num_workers=self.args.num_workers, pin_memory=True)
                    te_loader_gallery = DataLoader(dataset=data_te_gallery, batch_size=self.args.batch_size * 5, shuffle=False, num_workers=self.args.num_workers, pin_memory=True)

                    result_unnorm, result_unnorm1, result_unnorm2, result_norm, result_norm1, result_norm2, extras \
                        = evaluate(te_loader_query, te_loader_gallery, self.model, self.te_dict_class, self.dict_doms, 4, self.args)
                    
                    map_, prec_ = self.post_precess(result_unnorm, result_unnorm1, result_unnorm2, result_norm, result_norm1, result_norm2)

            elif self.args.dataset == 'DomainCOCO':
                droot = _detect_root_dir(self.args.dataset_path)
                q_files = self.data_splits.get('query_va_unseen')

                protocols = [
                    ('Unseen Gallery (Standard ZSL)', 'gallery_va_unseen'),
                    ('Mixed Gallery (Generalized ZSL)', 'gallery_va_mixed')
                ]
                
                map_, prec_ = 0.0, 0.0

                for protocol_name, g_key in protocols:
                    print(f"\n>>> Evaluating Protocol: {protocol_name} <<<")
                    g_files = self.data_splits.get(g_key)
                    if g_files is None:
                        continue
                    
                    data_te_query = BaselineDataset(q_files, transforms=self.image_transforms['eval'])
                    data_te_gallery = BaselineDataset(g_files, transforms=self.image_transforms['eval'])
                    
                    te_loader_query = DataLoader(dataset=data_te_query, batch_size=self.args.batch_size * 5, shuffle=False, num_workers=self.args.num_workers, pin_memory=True)
                    te_loader_gallery = DataLoader(dataset=data_te_gallery, batch_size=self.args.batch_size * 5, shuffle=False, num_workers=self.args.num_workers, pin_memory=True)

                    result_unnorm, result_unnorm1, result_unnorm2, result_norm, result_norm1, result_norm2, extras \
                        = evaluate(te_loader_query, te_loader_gallery, self.model, self.te_dict_class, self.dict_doms, 4, self.args, 
                                   files_query=q_files, files_gallery=g_files, dataset_root=droot)
                    
                    map_val, prec_val = self.post_precess(result_unnorm, result_unnorm1, result_unnorm2, result_norm, result_norm1, result_norm2)
                    
                    if 'Weighted_Score' in extras:
                        print(f"[{protocol_name}] Weighted Score (Total Gain): {extras['Weighted_Score']:.4f}")
                    if 'nDCG@200' in extras:
                        print(f"[{protocol_name}] nDCG@200 (Normalized): {extras['nDCG@200']:.4f}")
                        map_val = extras['nDCG@200']
                    
                    map_ = map_val
                    prec_ = prec_val

            else:
                data_te_query = BaselineDataset(self.data_splits['query_te'], transforms=self.image_transforms['eval'])
                data_te_gallery = BaselineDataset(self.data_splits['gallery_te'], transforms=self.image_transforms['eval'])

                te_loader_query = DataLoader(dataset=data_te_query, batch_size=self.args.batch_size * 5, shuffle=False, num_workers=self.args.num_workers, pin_memory=True)
                te_loader_gallery = DataLoader(dataset=data_te_gallery, batch_size=self.args.batch_size * 5, shuffle=False, num_workers=self.args.num_workers, pin_memory=True)

                result_unnorm, result_unnorm1, result_unnorm2, result_norm, result_norm1, result_norm2, extras \
                    = evaluate(te_loader_query, te_loader_gallery, self.model, self.te_dict_class, self.dict_doms, 4, self.args)
                
                map_, prec_ = self.post_precess(result_unnorm, result_unnorm1, result_unnorm2, result_norm, result_norm1, result_norm2)

            end = time.time()
            elapsed = end - start
            print(f"Epoch Time:{elapsed // 60:.0f}m{elapsed % 60:.0f}s lr:{utils.get_lr(optimizer):.7f} mAP:{map_:.4f} prec:{prec_:.4f}\n")

            if map_ > self.best_map:
                self.best_map = map_
                self.early_stop_counter = 0
                model_save_name = 'val_map-' + '{0:.4f}'.format(map_) + self.suffix
                utils.save_checkpoint({
                    'epoch': current_epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_map': self.best_map,
                }, directory=self.path_cp, save_name=model_save_name, last_chkpt=self.last_ckpt_name)
                self.last_ckpt_name = model_save_name
            else:
                self.early_stop_counter += 1
                if self.args.early_stop == self.early_stop_counter:
                    print(f"Early stopping by {self.args.epochs - current_epoch - 1} epochs.")
                    break
                print(f"Val mAP hasn't improved from {self.best_map:.4f} for {self.early_stop_counter} epoch(s)!\n")

            print('\n***Training and Validation complete***')

    def do_epoch_with_triplet(self, custom_optimizer, current_epoch):
        self.model.train()
        
        batch_time = AverageMeter()
        loss_clss = AverageMeter()
        loss_triplets = AverageMeter()
        loss_mses = AverageMeter() 
        losss = AverageMeter()
        loss_cons_meter = AverageMeter()
        loss_kd_meter = AverageMeter()

        time_start = time.time()
        
        for i, (im, cls, dom) in enumerate(self.train_loader):
            im = im.float().to(device, non_blocking=True)
            cls_numeric = torch.from_numpy(utils.numeric_classes(cls, self.dict_clss)).long().to(device)
            dom_numeric = torch.from_numpy(utils.numeric_classes(dom, self.dict_doms)).long().to(device)

            custom_optimizer.zero_grad()

            features, text_features = self.model(im, dom, cls, stage=0)
            f0, f1, f2 = features
            text_fixed = text_features[1] 
            
            loss_cls, _ = soft_sup_con_loss(f2, text_fixed, cls_numeric, device=device)
            loss_triplet, _, _ = domain_aware_triplet_loss_v2(f2, cls_numeric, dom_numeric)
            
            loss_cons = getattr(self.model, 'last_cons_loss', torch.tensor(0.0, device=device))
            if self.args.enable_consistency:
                loss_cons = loss_cons * self.args.consistency_weight
            
            loss_kd = getattr(self.model, 'last_kd_loss', torch.tensor(0.0, device=device))

            with torch.no_grad():
                mse_fn = nn.MSELoss()
                loss_mse = mse_fn(f2, f1.detach())

            loss = loss_cls + loss_triplet + loss_cons + loss_kd
            loss.backward()
            custom_optimizer.step()
            
            bs = im.size(0)
            losss.update(loss.item(), bs)
            loss_clss.update(loss_cls.item(), bs)
            loss_triplets.update(loss_triplet.item(), bs)
            loss_mses.update(loss_mse.item(), bs)
            loss_cons_meter.update(loss_cons.item(), bs)
            loss_kd_meter.update(loss_kd.item(), bs)
            
            time_end = time.time()
            batch_time.update(time_end - time_start)
            time_start = time_end
            
            if (i + 1) % self.args.log_interval == 0:
                print('[Train] Epoch: [{0}/{1}][{2}/{3}]  '
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})  '
                      'cls {net1.val:.4f} ({net1.avg:.4f})  '
                      'triplet {net2.val:.4f} ({net2.avg:.4f})  '
                      'mse {net3.val:.4f} ({net3.avg:.4f})  '
                      'tot {net4.val:.4f} ({net4.avg:.4f})  '
                      'cons {net5.val:.4f} ({net5.avg:.4f})  '
                      'kd {net6.val:.4f} ({net6.avg:.4f})  '
                      .format(current_epoch + 1, self.args.epochs, i + 1, len(self.train_loader), batch_time=batch_time,
                              net1=loss_clss, net2=loss_triplets, net3=loss_mses, net4=losss,
                              net5=loss_cons_meter, net6=loss_kd_meter))

        return losss.avg

@torch.no_grad()
def evaluate(loader_query, loader_gallery, model: depro, dict_clss, dict_doms, stage, args,
             files_query=None, files_gallery=None, dataset_root=None):
    """ Feature Extraction and Retrieval Evaluation """
    model.eval()

    q_learned, q_fixed = [], []
    q_labels = []

    for i, batch in tqdm(enumerate(loader_query), desc='Extract query', total=len(loader_query)):
        sk = batch[0].float().to(device)
        cls_sk = batch[1]
        dom = batch[2]
        bs = sk.size(0)
        if len(batch) < 3: dom = ['real']*bs

        ret_vals = model(sk, dom, cls_sk, stage=1)
        f2 = ret_vals[0][2]
        f1 = ret_vals[0][1]
        
        q_learned.append(f2.cpu())
        q_fixed.append(f1.cpu())
        
        cls_id = utils.numeric_classes(cls_sk, dict_clss)
        if isinstance(cls_id, np.ndarray) and cls_id.ndim > 1: cls_id = np.argmax(cls_id, axis=1)
        q_labels.append(torch.from_numpy(cls_id).long())

    Q_learned = torch.cat(q_learned, 0).to(device)
    Q_fixed = torch.cat(q_fixed, 0).to(device)
    Q_labels = torch.cat(q_labels, 0).to(device)

    g_learned, g_fixed = [], []
    g_labels = []
    force_beta_gallery = getattr(args, 'gallery_beta', None)

    for i, batch in tqdm(enumerate(loader_gallery), desc='Extract gallery', total=len(loader_gallery)):
        im = batch[0].float().to(device)
        cls_im = batch[1]
        dom = batch[2]
        
        if args.test_multiscale:
            scale_weights = {224: 0.6, 192: 0.2, 336: 0.2} 
            
            f2_acc, f1_acc = 0.0, 0.0
            w_total = 0.0
            
            for sz, w in scale_weights.items():
                if sz == 224:
                    im_input = im 
                else:
                    im_input = F.interpolate(im, size=(sz, sz), mode='bicubic', align_corners=False)
                
                ret = model(im_input, dom, cls_im, stage=1, force_beta=force_beta_gallery)
                
                f2_acc += F.normalize(ret[0][2], dim=-1) * w
                f1_acc += F.normalize(ret[0][1], dim=-1) * w
                
                w_total += w

            f2 = F.normalize(f2_acc / w_total, dim=-1)
            f1 = F.normalize(f1_acc / w_total, dim=-1)
            
        else:
            ret = model(im, dom, cls_im, stage=1, force_beta=force_beta_gallery)
            f2 = ret[0][2]
            f1 = ret[0][1]

        g_learned.append(f2.cpu())
        g_fixed.append(f1.cpu())
        
        cls_id = utils.numeric_classes(cls_im, dict_clss)
        if isinstance(cls_id, np.ndarray) and cls_id.ndim > 1: cls_id = np.argmax(cls_id, axis=1)
        g_labels.append(torch.from_numpy(cls_id).long())

    G_learned = torch.cat(g_learned, 0).to(device)
    G_fixed = torch.cat(g_fixed, 0).to(device)
    G_labels = torch.cat(g_labels, 0).to(device)

    print(f'\nQuery Emb Dim:{Q_learned.shape}; Gallery Emb Dim:{G_learned.shape}')
    
    print("computing unormed situation")
    res_unnorm_learned = compute_retrieval_metrics(Q_learned, Q_labels, G_learned, G_labels)
    res_unnorm_fixed = compute_retrieval_metrics(Q_fixed, Q_labels, G_fixed, G_labels)
    Q_cat = torch.cat((Q_learned, Q_fixed), 1)
    G_cat = torch.cat((G_learned, G_fixed), 1)
    res_unnorm_comb = compute_retrieval_metrics(Q_cat, Q_labels, G_cat, G_labels)
    
    print(res_unnorm_learned["mAP@200"], res_unnorm_learned["prec@200"])
    print(res_unnorm_fixed["mAP@200"], res_unnorm_fixed["prec@200"])
    print(res_unnorm_comb["mAP@200"], res_unnorm_comb["prec@200"])

    print("computing normed situation")
    def _n(x): return x / (x.norm(dim=-1, keepdim=True) + 1e-12)
    
    Q_learned_n = _n(Q_learned); G_learned_n = _n(G_learned)
    Q_fixed_n   = _n(Q_fixed);   G_fixed_n   = _n(G_fixed)
    
    res_norm_learned = compute_retrieval_metrics(Q_learned_n, Q_labels, G_learned_n, G_labels)
    res_norm_fixed   = compute_retrieval_metrics(Q_fixed_n,   Q_labels, G_fixed_n,   G_labels)
    
    Q_cat_n = torch.cat((Q_learned_n, Q_fixed_n), 1)
    G_cat_n = torch.cat((G_learned_n, G_fixed_n), 1)
    res_norm_comb = compute_retrieval_metrics(Q_cat_n, Q_labels, G_cat_n, G_labels)

    print(res_norm_learned["mAP@200"], res_norm_learned["prec@200"])
    print(res_norm_fixed["mAP@200"], res_norm_fixed["prec@200"])
    print(res_norm_comb["mAP@200"], res_norm_comb["prec@200"])

    extras = {}
    if args.dataset == 'DomainCOCO' and files_query is not None and files_gallery is not None:
        try:
            ml_q = load_multilabels_from_manifest(dataset_root, files_query)
            ml_g = load_multilabels_from_manifest(dataset_root, files_gallery)
            
            w_score = weighted_topk_score(Q_learned_n, G_learned_n, Q_labels, G_labels, ml_q, ml_g)
            extras['Weighted_Score'] = w_score
            
            ndcg_score = weighted_topk_ndcg_score(Q_learned_n, G_learned_n, Q_labels, G_labels, ml_q, ml_g)
            extras['nDCG@200'] = ndcg_score
            
        except Exception as e:
            print(f"[DomainCOCO] Warning: Failed to compute weighted metric: {e}")

    return res_unnorm_learned, res_unnorm_fixed, res_unnorm_comb, res_norm_learned, res_norm_fixed, res_norm_comb, extras
