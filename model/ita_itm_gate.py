# -*- coding: utf-8 -*-
# model/amnet_adapter/ita_itm_gate.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import resize
from transformers import CLIPModel, CLIPTokenizerFast


_CLIP_IMG_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
_CLIP_IMG_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def _clip_preprocess(pixel_values: torch.Tensor, size=224):
    if pixel_values.size(-1) != size or pixel_values.size(-2) != size:
        pixel_values = resize(pixel_values, [size, size], antialias=True)
    pv = (pixel_values - _CLIP_IMG_MEAN.to(pixel_values.device)) / _CLIP_IMG_STD.to(pixel_values.device)
    return pv


class UnifiedAlignmentGate(nn.Module):
    

    def __init__(self,
                 pretrained: str = "openai/clip-vit-base-patch32",
                 d_align: int = 512,
                 tau: float = 0.07,  # ITA 温度
                 lambda_ita: float = 0.05,
                 lambda_itm: float = 0.10,
                 init_alpha: float = 1.0,
                 init_beta: float = 1.0,
                 init_gamma: float = 1.0,
                 freeze_clip: bool = True):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(pretrained)
        if freeze_clip:
            for p in self.clip.parameters():
                p.requires_grad_(False)

        hid = self.clip.config.projection_dim  # 512 for ViT-B/32
        self.text_proj = nn.Linear(hid, d_align)  # ITA 投影
        self.image_proj = nn.Linear(hid, d_align)
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / tau)))

        self.itm_head = nn.Sequential(  # ITM 判别头
            nn.Linear(hid * 2, hid * 4),
            nn.Tanh(),
            nn.Linear(hid * 4, 2)
        )

        # 门控融合权重（可学习）
        self.alpha = nn.Parameter(torch.tensor(init_alpha))
        self.beta = nn.Parameter(torch.tensor(init_beta))

        # loss 权重
        self.lambda_ita = lambda_ita
        self.lambda_itm = lambda_itm

        self.tokenizer = CLIPTokenizerFast.from_pretrained(pretrained)



    @torch.no_grad()
    def _encode_clip(self, sents, images):
        device = images.device
        # image
        pixel_values = _clip_preprocess(images)  # [B,3,224,224]
        img_feat = self.clip.get_image_features(pixel_values=pixel_values)  # [B,512]
        img_feat = F.normalize(img_feat, dim=-1)
        # text
        tok = self.tokenizer(list(sents), padding=True, truncation=True, return_tensors="pt").to(device)
        txt_feat = self.clip.get_text_features(**tok)  # [B,512]
        txt_feat = F.normalize(txt_feat, dim=-1)
        return txt_feat, img_feat


    def _ita(self, txt_feat, img_feat):
        # 投影并归一化
        t = F.normalize(self.text_proj(txt_feat), dim=-1)  # [B,d]
        v = F.normalize(self.image_proj(img_feat), dim=-1)  # [B,d]
        # 相似度矩阵
        sim = v @ t.t()  # [B,B]
        logit_scale = self.logit_scale.exp().clamp(max=100)
        logits = sim * logit_scale

        B = t.size(0)
        target = torch.arange(B, device=t.device)
        # 对称 InfoNCE
        loss_i2t = F.cross_entropy(logits, target)
        loss_t2i = F.cross_entropy(logits.t(), target)
        loss_ita = (loss_i2t + loss_t2i) * 0.5

        # 每对的对齐相似度（主对角）
        sim_diag = sim.diag()  # [B]
        return loss_ita, sim_diag


    def _itm(self, txt_feat, img_feat):
        B = txt_feat.size(0)
        pair = torch.cat([txt_feat, img_feat], dim=-1)  # [B,1024]
        logits_pos = self.itm_head(pair)  # [B,2]
        margin_pos = logits_pos[:, 1] - logits_pos[:, 0]  # [B]

        # 基于余弦相似度选难负
        with torch.no_grad():
            sim_i2t = img_feat @ txt_feat.t()  # [B,B]
            sim_t2i = sim_i2t.t()
            sim_i2t.fill_diagonal_(-1e4)
            sim_t2i.fill_diagonal_(-1e4)
            neg_i = sim_t2i.max(dim=1).indices
            neg_t = sim_i2t.max(dim=1).indices

        pair_neg1 = torch.cat([txt_feat, img_feat[neg_i]], dim=-1)
        pair_neg2 = torch.cat([txt_feat[neg_t], img_feat], dim=-1)
        all_pair = torch.cat([pair, pair_neg1, pair_neg2], dim=0)  # [3B,1024]
        all_logits = self.itm_head(all_pair)  # [3B,2]
        labels = torch.cat([
            torch.ones(B, dtype=torch.long, device=txt_feat.device),
            torch.zeros(2 * B, dtype=torch.long, device=txt_feat.device)
        ], dim=0)
        loss_itm = F.cross_entropy(all_logits, labels)
        return loss_itm, margin_pos


    def forward(self, sents, images, sim_blip):
        """
        sents: List[str], images: [B,3,H,W], sim_blip: [B] or [B,1]
        返回：gate[B,1], aux(dict)
        """
        txt_feat, img_feat = self._encode_clip(sents, images)  # [B,512],[B,512]

        loss_ita, sim_ita = self._ita(txt_feat, img_feat)  # 标量 loss, [B]
        loss_itm, margin = self._itm(txt_feat, img_feat)  # 标量 loss, [B]

        # sim_blip = sim_blip.view(-1).clamp(min=-10.0, max=10.0)
        # s = self.alpha * sim_blip + self.beta * margin + self.gamma * sim_ita
        s = self.alpha * margin + self.beta * sim_ita



        gate = torch.sigmoid(s).unsqueeze(1)  # [B,1]

        aux_loss = self.lambda_ita * loss_ita + self.lambda_itm * loss_itm
        aux = {
            "loss_ita": loss_ita.detach(),
            "loss_itm": loss_itm.detach(),
            "aux_loss": aux_loss,
            "sim_ita": sim_ita.detach(),
            "itm_margin": margin.detach()
        }
        return gate, aux