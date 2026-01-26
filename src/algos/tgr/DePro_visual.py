import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from functools import reduce
from operator import mul
from PIL import Image

from clip.model import CLIP, VisionTransformer
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

_tokenizer = _Tokenizer()

def _resize_pos_embed(posemb, target_len):
    if posemb.shape[0] == target_len:
        return posemb
    
    N_orig, D = posemb.shape
    grid_size_orig = int(math.sqrt(N_orig))
    grid_size_target = int(math.sqrt(target_len))
    
    posemb = posemb.reshape(1, grid_size_orig, grid_size_orig, D).permute(0, 3, 1, 2)
    posemb = F.interpolate(posemb, size=(grid_size_target, grid_size_target), mode='bicubic', align_corners=False)
    posemb = posemb.permute(0, 2, 3, 1).reshape(target_len, D)
    
    return posemb

class VisualGenerator(nn.Module):
    """ Meta-network for Visual Prompt Generation """
    def __init__(self, config, model, device, dict_doms, dict_clss):
        super(VisualGenerator, self).__init__()
        self.config = config
        self.no_domain_specific_trick = not self.config.domain_specific_trick
        self.dict_doms = dict_doms
        self.dict_clss = dict_clss
        self.dom_num_tokens = len(self.dict_doms)
        self.cls_num_tokens = len(self.dict_clss)
        self.device = device
        self.init_method = config.first_init
        self.disable_pre_ln = self.config.disable_first_pre_ln

        self.conv1 = model.visual.conv1
        self.class_embedding = model.visual.class_embedding
        self.positional_embedding = model.visual.positional_embedding
        self.ln_pre = model.visual.ln_pre

        if self.config.generator_layer > 0:
            self.vit = VisionTransformer(224, 32, 768, self.config.generator_layer, 12, 512)
            width = self.vit.conv1.out_channels
            scale = width ** -0.5
            self.proj = nn.Parameter(scale * torch.randn(768, 768))

            sp_cls_prompt_dim = width
            sp_dom_prompt_dim = width
            patch_size = self.conv1.kernel_size
            self.dom_num_tokens = len(self.dict_doms)
            self.cls_num_tokens = len(self.dict_clss)
            val = math.sqrt(6. / float(3 * reduce(mul, patch_size, 1) + sp_dom_prompt_dim))
            self.specific_domain_prompts = nn.Parameter(torch.zeros(self.dom_num_tokens, sp_dom_prompt_dim))
            nn.init.uniform_(self.specific_domain_prompts.data, -val, val)

            val = math.sqrt(6. / float(3 * reduce(mul, patch_size, 1) + sp_cls_prompt_dim))
            self.specific_class_prompts = nn.Parameter(torch.zeros(self.cls_num_tokens, sp_cls_prompt_dim))
            nn.init.uniform_(self.specific_class_prompts.data, -val, val)

        self.num_tokens = self.config.vptNumTokens

    def incorporate_prompt(self, x, prompt_embeddings, dom_id=None, cls_id=None, sdp=None, scp=None):
        B = x.shape[0]
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        
        pos_emb = self.positional_embedding[1:].to(x.dtype)
        if x.shape[1] != pos_emb.shape[0]:
            pos_emb = _resize_pos_embed(pos_emb, x.shape[1])
        x = x + pos_emb
        
        if dom_id is None or self.no_domain_specific_trick:
            x = torch.cat((prompt_embeddings.expand(B, -1, -1), x), dim=1)
        else:
            sdp = self.specific_domain_prompts
            scp = self.specific_class_prompts
            if self.training:
                dom_mask = torch.zeros(B, sdp.shape[0], sdp.shape[1]).type(torch.bool).to(self.device)
                cls_mask = torch.zeros(B, scp.shape[0], scp.shape[1]).type(torch.bool).to(self.device)
                dom_mask[range(B), dom_id, :] = 1
                cls_mask[range(B), cls_id, :] = 1
                sdp = sdp.expand(B, -1, -1).masked_fill(dom_mask, 0)
                scp = scp.expand(B, -1, -1).masked_fill(cls_mask, 0)
            else:
                sdp = sdp.expand(B, -1, -1)
                scp = scp.expand(B, -1, -1)
            x = torch.cat((prompt_embeddings.expand(B, -1, -1), sdp, scp, x), dim=1)
        return x

    def forward(self, x, prompt_embeddings, dom_id=None, cls_id=None, sdp=None, scp=None):
        B = x.shape[0]
        if self.config.generator_layer == 0:
            return prompt_embeddings.expand(B, -1, -1)
        x = self.incorporate_prompt(x, prompt_embeddings, dom_id, cls_id, sdp, scp)
        if not self.disable_pre_ln:
            x = self.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = self.vit.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.vit.ln_post(x[:, :self.num_tokens, :])
        if hasattr(self, "proj") and self.proj is not None:
            x = x @ self.proj
        return x

class VisualUDPGenerator(nn.Module):
    """ Universal Domain Prompt Generator """
    def __init__(self, config, promptLeaner, device):
        super(VisualUDPGenerator, self).__init__()
        self.VL_independent = config.VL_independent
        self.config = config
        self.promptLearner = promptLeaner
        self.device = device

        width = 768
        self.num_tokens = self.config.vptNumTokens
        scale = width ** -0.5

        if not self.VL_independent:
            scale_2 = 512 ** -0.5
            self.prompt_proj = nn.Parameter(scale_2 * torch.randn(512, 768))
            self.text_embeddings = self.promptLearner.ctx if self.promptLearner is not None else nn.Parameter(
                scale * torch.randn(1, self.num_tokens, 512))
            self.proj = nn.Parameter(scale * torch.randn(768, 768))
        else:
            self.prompt_embeddings = nn.Parameter(scale * torch.randn(1, self.num_tokens, width))

    def forward(self, x):
        B = x.shape[0]
        if not self.VL_independent:
            return (self.text_embeddings @ self.prompt_proj).expand(B, -1, -1)
        else:
            return self.prompt_embeddings.expand(B, -1, -1)

class PromptedViT(nn.Module):
    """ Vision Transformer with Multi-level Prompting """
    def __init__(self, config, model: CLIP, device, dict_doms, dict_clss):
        super(PromptedViT, self).__init__()
        self.config = config
        self.out_order = 0 if config.ln_trick else 1
        self.dict_doms = dict_doms
        self.dict_clss = dict_clss

        self.conv1 = model.visual.conv1
        width = self.conv1.out_channels
        self.class_embedding = model.visual.class_embedding
        self.positional_embedding = model.visual.positional_embedding
        self.ln_pre = model.visual.ln_pre
        self.transformer = model.visual.transformer
        self.ln_post = model.visual.ln_post
        self.proj = model.visual.proj

        self.num_tokens = self.config.vptNumTokens

        prompt_dim = width
        scale = width ** -0.5
        self.prompt_embeddings = nn.Parameter(scale * torch.randn(1, self.num_tokens, width))
        self.meta_net = VisualGenerator(self.config, model, device, dict_doms, dict_clss)

    def _no_incorporate(self, x):
        B = x.shape[0]
        x = self.conv1(x)
        x = x.reshape(B, x.shape[1], -1).permute(0, 2, 1)
        
        pos_emb = self.positional_embedding[1:].to(x.dtype)
        if x.shape[1] != pos_emb.shape[0]:
            pos_emb = _resize_pos_embed(pos_emb, x.shape[1])
        x = x + pos_emb
        
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(B, 1, x.shape[-1], dtype=x.dtype, device=x.device),
                       x], dim=1)
        return x

    def _insert_prompts(self, x, text_prompts, visual_prompts):
        if text_prompts is None and visual_prompts is None:
            return self._no_incorporate(x)
        if visual_prompts is None:
            visual_prompts = torch.empty(x.size(0), 0, self.prompt_embeddings.size(-1), device=x.device)

        B = x.shape[0]
        x = self.conv1(x)
        x = x.reshape(B, x.shape[1], -1).permute(0, 2, 1)
        
        pos_emb = self.positional_embedding[1:].to(x.dtype)
        if x.shape[1] != pos_emb.shape[0]:
            pos_emb = _resize_pos_embed(pos_emb, x.shape[1])
        x = x + pos_emb
        
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(B, 1, x.shape[-1], dtype=x.dtype, device=x.device),
                       x], dim=1)

        x = torch.cat((x[:, :1, :],
                       text_prompts if text_prompts is not None else torch.empty(B, 0, x.size(-1), device=x.device),
                       visual_prompts if visual_prompts is not None else torch.empty(B, 0, x.size(-1), device=x.device),
                       x[:, 1:, :]), dim=1)
        return x

    def _vit_forward(self, x):
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_post(x)
        if self.proj is not None:
            x = x @ self.proj
        return x

    def forward(self, x, udps=None, dom_id=0, cls_id=0):
        cps = self.meta_net(x, self.prompt_embeddings, dom_id, cls_id)
        with torch.no_grad():
            x0 = self._no_incorporate(x)
        x1 = self._insert_prompts(x, cps, None)
        x2 = self._insert_prompts(x, cps, udps)

        with torch.no_grad():
            f0 = self._vit_forward(x0)[:, self.out_order, :]
        f1 = self._vit_forward(x1)[:, self.out_order, :]
        f2 = self._vit_forward(x2)[:, self.out_order, :]
        return [f0, f1, f2]

    @torch.no_grad()
    def token_grid_without_prompts(self, image: torch.Tensor) -> torch.Tensor:
        x = self._no_incorporate(image)
        x = self._vit_forward(x)
        tokens = x[:, 1:, :]
        B, N, D = tokens.shape
        grid = int(N ** 0.5)
        return tokens.permute(0, 2, 1).reshape(B, D, grid, grid)

    def token_grid_with_prompts(self, image: torch.Tensor, udps=None, dom_id=None, cls_id=None) -> torch.Tensor:
        cps = self.meta_net(image, self.prompt_embeddings, dom_id, cls_id)
        vps = udps if udps is not None else torch.empty(image.size(0), 0, cps.size(-1), device=image.device)
        x = self._insert_prompts(image, cps, vps)
        x = self._vit_forward(x)
        start = 1 + cps.shape[1] + vps.shape[1]
        patch_tokens = x[:, start:, :]
        B, N, D = patch_tokens.shape
        grid = int(N ** 0.5)
        return patch_tokens.permute(0, 2, 1).reshape(B, D, grid, grid)