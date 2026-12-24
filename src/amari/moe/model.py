"""Weather-adaptive mixture of experts.

Architecture ported unchanged from the project notebook
``acdc_moe_v3_gsslam.ipynb`` (section 5), so checkpoints trained there load
here. Only the constructor differs: it takes plain values, not a config object.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from ..weather import WEATHERS

ROUTE_NAMES = WEATHERS + ["clear"]
CLEAR = ROUTE_NAMES.index("clear")


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, groups=out_channels, bias=False),
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.skip = (
            nn.Identity()
            if (in_channels == out_channels and stride == 1)
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False), nn.BatchNorm2d(out_channels)
            )
        )

    def forward(self, x):
        return self.block(x) + self.skip(x)


def PointwiseBlock(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU(inplace=True))


def _prob_head(c, b=32):
    return nn.Sequential(ConvBlock(c, b), nn.Conv2d(b, 1, 1), nn.Sigmoid())


class BaseWeather(nn.Module):
    def __init__(self, channels=128, bottleneck=32):
        super().__init__()
        self.geometry_head = _prob_head(channels, bottleneck)
        self.appearance_head = _prob_head(channels, bottleneck)
        self.temporal_head = _prob_head(channels, bottleneck)

    def build_output(self, features, condition, **extra):
        out = dict(
            features=features,
            geometry=self.geometry_head(features),
            appearance=self.appearance_head(features),
            temporal=self.temporal_head(features),
            condition=condition,
        )
        out.update(extra)
        return out


class FogExpert(BaseWeather):
    def __init__(self, c=128):
        super().__init__(c)
        self.contrast_branch = nn.Sequential(ConvBlock(c, 64), PointwiseBlock(64, 64), nn.Conv2d(64, c, 1))
        self.haze_estimator = _prob_head(c)
        self.fusion = nn.Sequential(ConvBlock(c * 2, c), PointwiseBlock(c, c))

    def forward(self, x):
        haze = self.haze_estimator(x)
        f = x + self.fusion(torch.cat([x, self.contrast_branch(x)], 1))
        return self.build_output(f, haze, fog_level=haze)


class NightExpert(BaseWeather):
    def __init__(self, c=128):
        super().__init__(c)
        self.illumination_branch = nn.Sequential(
            ConvBlock(c, 64), PointwiseBlock(64, 64), nn.Conv2d(64, c, 1)
        )
        self.noise_estimator = _prob_head(c)
        self.glare_estimator = _prob_head(c)
        self.condition_fusion = nn.Sequential(nn.Conv2d(2, 16, 1), nn.SiLU(inplace=True), nn.Conv2d(16, c, 1))

    def forward(self, x):
        noise, glare = self.noise_estimator(x), self.glare_estimator(x)
        f = x + self.illumination_branch(x) + self.condition_fusion(torch.cat([noise, glare], 1))
        return self.build_output(f, noise, noise_level=noise, glare_level=glare)


class RainExpert(BaseWeather):
    def __init__(self, c=128):
        super().__init__(c)
        self.streak_branch = nn.Sequential(ConvBlock(c, 64), PointwiseBlock(64, 64), nn.Conv2d(64, c, 1))
        self.transient_estimator = _prob_head(c)
        self.reflection_estimator = _prob_head(c)
        self.fusion = nn.Sequential(ConvBlock(c * 2, c), PointwiseBlock(c, c))

    def forward(self, x):
        tr, refl = self.transient_estimator(x), self.reflection_estimator(x)
        f = x + self.fusion(torch.cat([x, self.streak_branch(x)], 1))
        return self.build_output(f, tr, rain_streak=tr, reflection=refl)


class SnowExpert(BaseWeather):
    def __init__(self, c=128):
        super().__init__(c)
        self.texture_branch = nn.Sequential(ConvBlock(c, 64), PointwiseBlock(64, 64), nn.Conv2d(64, c, 1))
        self.occlusion_estimator = _prob_head(c)
        self.texture_reliability_estimator = _prob_head(c)
        self.fusion = nn.Sequential(ConvBlock(c * 2, c), PointwiseBlock(c, c))

    def forward(self, x):
        occ, tex = self.occlusion_estimator(x), self.texture_reliability_estimator(x)
        f = x + self.fusion(torch.cat([x, self.texture_branch(x)], 1))
        return self.build_output(f, occ, snow_occlusion=occ, texture_reliability=tex)


class ClearExpert(BaseWeather):
    def forward(self, x):
        return self.build_output(x, torch.zeros_like(x[:, :1]))


class Backbone(nn.Module):
    """ResNet-18 to layer2 (stride 8, 128 ch) + upsampled layer3 context (stride 16)."""

    def __init__(self, dim=128, pretrained=True):
        super().__init__()
        weights = None
        if pretrained:
            try:
                weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
                r = torchvision.models.resnet18(weights=weights)
            except Exception as e:  # no internet
                warnings.warn(f"Could not load ImageNet weights ({e}); training from scratch.")
                r = torchvision.models.resnet18(weights=None)
        else:
            r = torchvision.models.resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
        self.layer3 = r.layer3
        self.lateral = nn.Conv2d(256, 128, 1)
        self.out = ConvBlock(128, dim)

    def forward(self, x):
        c2 = self.stem(x)
        c3 = self.layer3(c2)
        f = c2 + F.interpolate(self.lateral(c3), size=c2.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(f)


class GeM(nn.Module):
    def __init__(self, p=3.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))

    def forward(self, x):
        p = self.p.clamp(1.0, 8.0)
        return x.float().clamp(min=1e-6).pow(p).mean((2, 3)).pow(1.0 / p)


class Router(nn.Module):
    def __init__(self, c, n=5):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(c, 64, 1), nn.SiLU(inplace=True))
        self.mlp = nn.Sequential(nn.Linear(128, 64), nn.SiLU(inplace=True), nn.Linear(64, n))

    def forward(self, f):
        z = self.reduce(f)
        return self.mlp(torch.cat([z.mean((2, 3)), z.std((2, 3))], 1))


MIX_KEYS = ["features", "geometry", "appearance", "temporal", "condition"]


class WeatherMoE(nn.Module):
    def __init__(self, dim=128, global_dim=256, pretrained=True):
        super().__init__()
        d = dim
        self.backbone = Backbone(d, pretrained)
        self.router = Router(d, len(ROUTE_NAMES))
        self.experts = nn.ModuleList(
            [FogExpert(d), NightExpert(d), RainExpert(d), SnowExpert(d), ClearExpert(d)]
        )
        self.desc_head = nn.Conv2d(d, d, 1)
        self.global_conv = nn.Sequential(nn.Conv2d(d, d, 1), nn.ReLU(inplace=True))
        self.gem = GeM()
        self.global_proj = nn.Linear(d, global_dim)

    def _routed(self, f, route):
        idxs, outs = [], []
        for k in route.unique().tolist():
            idx = (route == k).nonzero(as_tuple=True)[0]
            o = self.experts[k](f[idx])
            idxs.append(idx)
            outs.append({key: o[key] for key in MIX_KEYS})
        order = torch.cat(idxs)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)
        return {k: torch.cat([o[k] for o in outs])[inv] for k in MIX_KEYS}

    def forward(self, x, route=None, mode="top1"):
        f = self.backbone(x)
        logits = self.router(f.detach())  # routing should not pull the shared features toward weather cues
        if route is None and mode == "soft":
            p = logits.float().softmax(1)
            outs = [e(f) for e in self.experts]
            mixed = {
                k: sum(p[:, i].view(-1, 1, 1, 1).to(outs[i][k].dtype) * outs[i][k] for i in range(len(outs)))
                for k in MIX_KEYS
            }
        else:
            if route is None:
                route = logits.argmax(1)
            mixed = self._routed(f, route)
        feat = mixed["features"]
        desc = F.normalize(self.desc_head(feat).float(), dim=1)
        g = F.normalize(self.global_proj(self.gem(self.global_conv(feat))), dim=1)
        return dict(
            desc=desc,
            global_=g,
            geometry=mixed["geometry"],
            appearance=mixed["appearance"],
            temporal=mixed["temporal"],
            condition=mixed["condition"],
            router_logits=logits,
        )
