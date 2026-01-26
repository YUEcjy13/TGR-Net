# -*- coding: utf-8 -*-
import os
import torch
from clip import clip
from clip.model import CLIP
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC
_tokenizer = _Tokenizer()

class TextEncoder(nn.Module):
    """ CLIP-based Text Encoder Wrapper """
    def __init__(self, clip_model: CLIP):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x

class FixedEmbeddings():
    """ Template-based Fixed Text Embeddings """
    def __init__(self, cfg, classnames, clip_model, device):
        self.device = device
        self.clip_model = clip_model
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = getattr(cfg, "image_size", clip_imsize)
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        templates = None
        if hasattr(cfg, "fixed_templates") and cfg.fixed_templates:
            if isinstance(cfg.fixed_templates, (list, tuple)):
                templates = list(cfg.fixed_templates)
            elif isinstance(cfg.fixed_templates, str):
                if os.path.isfile(cfg.fixed_templates):
                    with open(cfg.fixed_templates, "r", encoding="utf-8") as f:
                        templates = [ln.strip() for ln in f if ln.strip()]
                else:
                    parts = [p.strip() for p in str(cfg.fixed_templates).split("||") if p.strip()]
                    templates = parts if parts else None
        if (not templates) and hasattr(cfg, "fixed_templates_path") and cfg.fixed_templates_path:
            if os.path.isfile(cfg.fixed_templates_path):
                with open(cfg.fixed_templates_path, "r", encoding="utf-8") as f:
                    templates = [ln.strip() for ln in f if ln.strip()]
        if not templates:
            templates = ["a photo of a {class}."]

        classnames = [name.replace("_", " ") for name in classnames]
        all_feats = []
        for tmpl in templates:
            prompts = [tmpl.replace("{class}", name) for name in classnames]
            tokenized = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
            feats = self.clip_model.encode_text(tokenized)
            all_feats.append(feats)
        text_feats = torch.stack(all_feats, dim=0).mean(dim=0).clone().detach()
        self.text_features = text_feats
        self.tokenized_prompts = None

    def return_fixed_embeddings(self):
        return self.text_features

class PromptLearner(nn.Module):
    """ Learned Prompt Component for CoOp """
    def __init__(self, cfg, classnames, clip_model, device):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.textNumTokens
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.image_size
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        print("Initializing a generic context")
        ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype).to(device)
        nn.init.normal_(ctx_vectors, std=0.02)
        prompt_prefix = " ".join(["X"] * n_ctx)
        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = torch.cat([prefix, ctx, suffix], dim=1)
        return prompts

class DomainPromptLearner(nn.Module):
    """ Domain-aware Learned Prompt Component """
    def __init__(self, cfg, classnames, clip_model: CLIP, device):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.textNumTokens
        dtype = clip_model.dtype
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.image_size
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        ctx_vectors = torch.empty(n_ctx, self.ctx_dim, dtype=dtype).to(device)
        nn.init.normal_(ctx_vectors, std=0.02)

        self.ctx = nn.Parameter(ctx_vectors)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = ["a photo of " + name + " from " + "X " * n_ctx + "domain." for name in classnames]
        self.prefix_index = [length + 5 for length in name_lens]
        print("Text Prompt Example:" + prompts[0])
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
        self.n_cls = n_cls
        self.n_ctx = n_ctx

        self.register_buffer("origin_text_embedding", embedding)
        self.tokenized_prompts = tokenized_prompts

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        prompts = [torch.cat([self.origin_text_embedding[i, :self.prefix_index[i]], ctx[i],
                              self.origin_text_embedding[i, self.prefix_index[i] + self.n_ctx:]], dim=0).view(1, -1,
                                                                                                              self.ctx_dim)
                   for i in range(self.n_cls)]
        prompts = torch.cat(prompts, dim=0)
        return prompts

class TextDeltaHead(nn.Module):
    def __init__(self, dim_in: int, dim_ctx: int, hidden: int = 512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim_in, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim_ctx),
        )

    def forward(self, img_feat: torch.Tensor) -> torch.Tensor:
        return self.mlp(img_feat)