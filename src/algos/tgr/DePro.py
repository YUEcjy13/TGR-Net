# -*- coding: utf-8 -*-
from typing import Tuple, List, Dict, Any, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random

try:
    from .DePro_textual import FixedEmbeddings, PromptLearner, DomainPromptLearner, TextEncoder, TextDeltaHead
    from .DePro_visual import PromptedViT, VisualUDPGenerator
except ImportError:
    # ``main.py`` is also supported as a direct script entry point.
    from DePro_textual import FixedEmbeddings, PromptLearner, DomainPromptLearner, TextEncoder, TextDeltaHead
    from DePro_visual import PromptedViT, VisualUDPGenerator

from clip import clip
from clip.model import CLIP

def _as_three_heads(feats):
    if isinstance(feats, torch.Tensor):
        return [feats, feats, feats]
    if isinstance(feats, (list, tuple)):
        if len(feats) >= 3: return [feats[0], feats[1], feats[2]]
        if len(feats) == 2: return [feats[0], feats[1], feats[0]]
        if len(feats) == 1: return [feats[0], feats[0], feats[0]]
    return [feats, feats, feats]

def _safe_index(names, name2idx):
    if isinstance(names, torch.Tensor): names = names.detach().cpu().tolist()
    if isinstance(names, np.ndarray): names = names.tolist()
    if isinstance(names, (list, tuple)):
        out = [int(name2idx.get(str(n), 0)) for n in names]
    else:
        out = [int(name2idx.get(str(names), 0))]
    return torch.tensor(out, dtype=torch.long)

def _ensure_batch_index(idx, batch_size, device):
    if isinstance(idx, int):
        return torch.full((batch_size,), idx, dtype=torch.long, device=device)
    if isinstance(idx, torch.Tensor):
        if idx.dim() == 0: return idx.view(1).repeat(batch_size).to(device)
        return idx.long().to(device)
    idx = torch.as_tensor(idx, dtype=torch.long)
    if idx.dim() == 0: return idx.view(1).repeat(batch_size).to(device)
    return idx.to(device)

def _infer_clip_dim(clip_model: CLIP) -> int:
    try:
        if getattr(clip_model.visual, 'proj', None) is not None:
            return int(clip_model.visual.proj.shape[1])
        if hasattr(clip_model, 'embed_dim'):
            return int(clip_model.embed_dim)
    except Exception:
        pass
    return 512

class CrossModalRectifier(nn.Module):
    """ Text-Guided Rectification Module """
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True, dropout=dropout)
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.null_query = nn.Parameter(torch.randn(1, 1, dim))
        nn.init.normal_(self.null_query, std=0.02)
        self.text_proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, visual_grid, text_feat=None):
        B, D, H, W = visual_grid.shape
        kv = visual_grid.flatten(2).transpose(1, 2)
        kv = self.ln_kv(kv)
        
        if text_feat is not None:
            q = self.text_proj(text_feat).unsqueeze(1)
        else:
            q = self.null_query.expand(B, -1, -1)
            
        q = self.ln_q(q)
        out, attn_weights = self.cross_attn(query=q, key=kv, value=kv, need_weights=True)
        self.last_attn = attn_weights.detach() 
        return out.squeeze(1)

class depro(nn.Module):
    """ Main Model Framework """
    def __init__(self, cfg, dict_clss: Dict[str, int], dict_doms: Dict[str, int], device):
        super().__init__()
        self.cfg = cfg
        self.VL_independent = getattr(self.cfg, 'VL_independent', True)
        self.dict_clss = dict_clss
        self.dict_doms = dict_doms
        self.device = device

        clip_model: CLIP = self.load_clip()
        self.clip = clip_model.eval() 
        self.clip_dim = int(_infer_clip_dim(clip_model))

        self._build_text_encoder(clip_model)

        self.visual_udp_generator = VisualUDPGenerator(self.cfg, self.text_prompt_learner, self.device)
        self.visual_encoder = PromptedViT(self.cfg, clip_model, self.device, dict_doms, dict_clss)

        self.rectifier = CrossModalRectifier(dim=self.clip_dim, heads=8, dropout=0.1).to(self.device)
        
        self.rectify_beta = float(getattr(self.cfg, 'rectify_beta', 0.3)) 
        self.text_dropout_rate = float(getattr(self.cfg, 'text_dropout_rate', 0.5))
        self.enable_consistency = getattr(self.cfg, 'enable_consistency', False)
        self.test_pseudo_label = getattr(self.cfg, 'test_pseudo_label', False)

        self.kd_weight = float(getattr(self.cfg, 'kd_weight', 0.0))
        self.kd_tau    = float(getattr(self.cfg, 'kd_tau', 1.0))
        self.kd_on_head = int(getattr(self.cfg, 'kd_on_head', 2))
        
        z = lambda: torch.tensor(0.0, device=self.device)
        self.last_kd_loss = z()
        self.last_cons_loss = z()

    def load_clip(self):
        backbone_name = self.cfg.clip_backbone
        print(f"=======load CLIP:{backbone_name}=========")
        url = clip._MODELS[backbone_name]
        model_path = clip._download(url)
        
        state_dict = None
        model = None
        
        try:
            model = torch.jit.load(model_path, map_location='cpu').eval()
            state_dict = None
        except Exception:
            state_dict = torch.load(model_path, map_location='cpu', weights_only=False)

        if state_dict is None and model is not None:
            state_dict = model.state_dict()
        
        model = clip.build_model(state_dict)
        model = model.float().to(self.device).eval()
        return model

    def _build_text_encoder(self, clip_model):
        self.fixed_text_encoder = FixedEmbeddings(self.cfg, self.dict_clss.keys(), clip_model, device=self.device)
        if self.cfg.text == 'None' or self.cfg.textNumTokens == 0:
            self.text_encoder = FixedEmbeddings(self.cfg, self.dict_clss.keys(), clip_model, device=self.device)
            self.text_prompt_learner = None
            self.tokenized_prompts = None
        else:
            if self.cfg.text == "CoOp":
                self.text_prompt_learner = PromptLearner(self.cfg, self.dict_clss.keys(), clip_model, self.device)
            else:
                self.text_prompt_learner = DomainPromptLearner(self.cfg, self.dict_clss.keys(), clip_model, self.device)
            self.text_encoder = TextEncoder(clip_model)
            self.tokenized_prompts = self.text_prompt_learner.tokenized_prompts

        self.enable_cocoop_text = bool(getattr(self.cfg, 'enable_cocoop_text', False))
        if self.enable_cocoop_text and self.text_prompt_learner is not None:
            ctx_dim = self.clip.ln_final.weight.shape[0]
            hidden = int(getattr(self.cfg, 'text_delta_hidden', 512))
            self.text_delta_head = TextDeltaHead(self.clip_dim, ctx_dim, hidden).to(self.device)
            self.text_delta_alpha = float(getattr(self.cfg, 'text_delta_alpha', 1.0))
        else:
            self.text_delta_head = None
            self.text_delta_alpha = 0.0

    def update_class_names(self, new_class_names):
        """ Update text embeddings for evaluation phase """
        if self.text_prompt_learner is None: return
        print(f"[DePro] Updating classes for inference (count={len(new_class_names)})...")
        
        saved_ctx = self.text_prompt_learner.ctx.data.clone()
        
        if self.cfg.text == "CoOp":
            self.text_prompt_learner = PromptLearner(self.cfg, new_class_names, self.clip, self.device)
        else:
            self.text_prompt_learner = DomainPromptLearner(self.cfg, new_class_names, self.clip, self.device)
        
        if self.text_prompt_learner.ctx.shape == saved_ctx.shape:
            self.text_prompt_learner.ctx.data = saved_ctx
        else:
            self.text_prompt_learner.ctx.data = saved_ctx
            
        self.tokenized_prompts = self.text_prompt_learner.tokenized_prompts
        self.dict_clss = {k: i for i, k in enumerate(new_class_names)}

        self.fixed_text_encoder = FixedEmbeddings(self.cfg, new_class_names, self.clip, device=self.device)
        print(f"[DePro] Fixed text embeddings updated to shape: {self.fixed_text_encoder.text_features.shape}")

    def _compute_kd(self, f_heads, t_learned, t_fixed):
        if self.kd_weight <= 0: return torch.tensor(0.0, device=self.device)
        head_idx = int(max(0, min(2, self.kd_on_head)))
        f = f_heads[head_idx]
        T = max(self.kd_tau, 1e-6)
        s_logits = (f @ t_learned.t()) / T
        t_logits = (f @ t_fixed.t())   / T
        kd = F.kl_div(F.log_softmax(s_logits, dim=1), F.softmax(t_logits, dim=1), reduction='batchmean') * (T * T)
        return self.kd_weight * kd

    def forward(self, image, domain_name=0, class_name=0, stage=0, force_beta=None):
        device = self.device
        B = image.shape[0]

        cls_id = _safe_index(class_name, self.dict_clss)
        dom_id = _safe_index(domain_name, self.dict_doms)
        cls_id = _ensure_batch_index(cls_id, B, device)
        dom_id = _ensure_batch_index(dom_id, B, device)

        visual_prompts = self.visual_udp_generator(image)
        image_features = self.visual_encoder(image, visual_prompts, dom_id, cls_id)
        image_features = _as_three_heads(image_features)
        f0, f1, f2 = [F.normalize(x, dim=-1) for x in image_features]
        
        patch_grid = self.visual_encoder.token_grid_with_prompts(image, visual_prompts, dom_id, cls_id)

        text_features_fixed = self.fixed_text_encoder.return_fixed_embeddings()
        
        if self.cfg.text != 'None' and self.cfg.textNumTokens != 0:
            text_prompts = self.text_prompt_learner()
            if self.enable_cocoop_text and self.text_delta_head is not None:
                delta = self.text_delta_head(f2.detach().mean(dim=0, keepdim=True))
                n_ctx = getattr(self.text_prompt_learner, 'n_ctx', 1)
                if hasattr(self.text_prompt_learner, 'prefix_index'):
                    for i in range(text_prompts.size(0)):
                        st = int(self.text_prompt_learner.prefix_index[i]); ed = st + n_ctx
                        text_prompts[i, st:ed, :] = text_prompts[i, st:ed, :] + self.text_delta_alpha * delta
                else:
                    text_prompts[:, 1:1+n_ctx, :] = text_prompts[:, 1:1+n_ctx, :] + self.text_delta_alpha * delta
            tokenized = self.tokenized_prompts
            text_features_learned = self.text_encoder(text_prompts, tokenized)
        else:
            text_features_learned = self.text_encoder.return_fixed_embeddings()

        text_features = [
            F.normalize(text_features_learned, dim=-1), 
            F.normalize(text_features_fixed,  dim=-1),  
            F.normalize(0.5 * (text_features_learned + text_features_fixed), dim=-1), 
        ]
        
        f_rect = None
        self.last_cons_loss = torch.tensor(0.0, device=device)

        if stage == 0:
            batch_text = text_features[0][cls_id] 
            
            if self.enable_consistency:
                f_rect_text = self.rectifier(patch_grid, batch_text.detach())
                f_rect_null = self.rectifier(patch_grid, None)
                self.last_cons_loss = F.mse_loss(f_rect_null, f_rect_text)
                
                if random.random() > self.text_dropout_rate:
                    f_rect = f_rect_text
                else:
                    f_rect = f_rect_null
            else:
                if random.random() > self.text_dropout_rate:
                    guidance = batch_text.detach()
                    f_rect = self.rectifier(patch_grid, guidance)
                else:
                    f_rect = self.rectifier(patch_grid, None)
                    
        else:
            if self.test_pseudo_label:
                all_texts = text_features[2] 
                with torch.no_grad():
                    sim = f2 @ all_texts.t()
                    pred_idx = sim.argmax(dim=1) 
                    pseudo_text = all_texts[pred_idx]
                f_rect = self.rectifier(patch_grid, pseudo_text)
            else:
                f_rect = self.rectifier(patch_grid, None)

        f_rect = F.normalize(f_rect, dim=-1)
        
        beta = float(force_beta) if force_beta is not None else self.rectify_beta
        f_final = (1.0 - beta) * f2 + beta * f_rect
        f_final = F.normalize(f_final, dim=-1)
        
        f2 = f_final 

        if stage == 0:
            self.last_kd_loss = self._compute_kd([f0, f1, f2], text_features[0], text_features[1])
        else:
            self.last_kd_loss = torch.tensor(0.0, device=device)

        return [f0, f1, f2], text_features
