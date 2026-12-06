"""Standalone EyelidCurveUNet (eyelid_convnextv2_v2.pt) architecture & inference helper.

Pure PyTorch (no timm required at runtime) using ConvNeXtV2-Atto + SCSE U-Net (256x256).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import savgol_filter
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LetterboxTransform:
    scale_x: float
    scale_y: float
    pad_left: int
    pad_top: int
    scaled_w: int
    scaled_h: int
    target_size: int
    orig_w: int
    orig_h: int
    flipped_horizontal: bool


def prepare_letterbox_rgb_tensor(
    crop_bgr: np.ndarray,
    size: int,
    flip_horizontal: bool = False,
) -> Tuple[np.ndarray, LetterboxTransform]:
    orig_h, orig_w = crop_bgr.shape[:2]
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    if flip_horizontal:
        rgb = cv2.flip(rgb, 1)

    factor = min(float(size) / max(orig_w, 1), float(size) / max(orig_h, 1))
    scaled_w = max(1, int(round(orig_w * factor)))
    scaled_h = max(1, int(round(orig_h * factor)))
    pad_left = (size - scaled_w) // 2
    pad_top = (size - scaled_h) // 2

    interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (scaled_w, scaled_h), interpolation=interp)

    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[pad_top : pad_top + scaled_h, pad_left : pad_left + scaled_w] = (
        resized.astype(np.float32) / 255.0
    )
    chw = np.ascontiguousarray(canvas.transpose(2, 0, 1))
    tf = LetterboxTransform(
        scale_x=scaled_w / float(max(orig_w, 1)),
        scale_y=scaled_h / float(max(orig_h, 1)),
        pad_left=pad_left,
        pad_top=pad_top,
        scaled_w=scaled_w,
        scaled_h=scaled_h,
        target_size=size,
        orig_w=orig_w,
        orig_h=orig_h,
        flipped_horizontal=flip_horizontal,
    )
    return chw, tf


def _append_normalized_coord_channels(x: torch.Tensor) -> torch.Tensor:
    height, width = x.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype),
        torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    coordinates = torch.stack((xx, yy))[None].expand(x.shape[0], -1, -1, -1)
    return torch.cat((x, coordinates), dim=1)


def _conv_gn_gelu_block(
    in_channels: int,
    out_channels: int,
    stride: int = 1,
    groups: int = 4,
) -> nn.Sequential:
    gn_groups = min(groups, out_channels)
    while out_channels % gn_groups != 0 and gn_groups > 1:
        gn_groups -= 1
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
        nn.GroupNorm(gn_groups, out_channels),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(gn_groups, out_channels),
        nn.GELU(),
    )


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_perm = x.permute(0, 2, 3, 1)
        out = F.layer_norm(x_perm, (x.shape[1],), self.weight, self.bias, self.eps)
        return out.permute(0, 3, 1, 2)


class GlobalResponseNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        gx = torch.norm(x_f, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        w = self.weight.view(1, -1, 1, 1)
        b = self.bias.view(1, -1, 1, 1)
        out = w * (x_f * nx) + b + x_f
        return out.to(x.dtype)


class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim, eps=1e-6)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(4 * dim)
        self.pwconv2 = nn.Conv2d(4 * dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv_dw(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        return residual + x


class _ConvNeXtV2Stage(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, depth: int, downsample: bool):
        super().__init__()
        if downsample:
            self.downsample: nn.Module = nn.Sequential(
                LayerNorm2d(in_dim),
                nn.Conv2d(in_dim, out_dim, kernel_size=2, stride=2),
            )
        else:
            self.downsample = nn.Identity()
        self.blocks = nn.Sequential(*[ConvNeXtV2Block(out_dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.downsample(x))


class ConvNeXtV2AttoBackbone(nn.Module):
    DEPTHS = (2, 2, 6, 2)
    DIMS = (40, 80, 160, 320)

    def __init__(self) -> None:
        super().__init__()
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("rgb_mean", mean, persistent=False)
        self.register_buffer("rgb_std", std, persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(3, self.DIMS[0], kernel_size=4, stride=4),
            LayerNorm2d(self.DIMS[0]),
        )
        stages = []
        for idx, (depth, dim) in enumerate(zip(self.DEPTHS, self.DIMS)):
            in_dim = self.DIMS[idx - 1] if idx > 0 else dim
            stages.append(_ConvNeXtV2Stage(in_dim, dim, depth, downsample=(idx > 0)))
        self.stages = nn.ModuleList(stages)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        normed = (x - self.rgb_mean.to(dtype=x.dtype, device=x.device)) / self.rgb_std.to(
            dtype=x.dtype, device=x.device
        )
        feat = self.stem(normed)
        outputs = []
        for stage in self.stages:
            feat = stage(feat)
            outputs.append(feat)
        return outputs[0], outputs[1], outputs[2], outputs[3]


class SCSEBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        reduced = max(4, channels // 4)
        self.channel_se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, 1),
            nn.ReLU(),
            nn.Conv2d(reduced, channels, 1),
            nn.Sigmoid(),
        )
        self.spatial_se = nn.Sequential(
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.channel_se(x) + x * self.spatial_se(x)


class EyelidCurveUNet(nn.Module):
    INPUT_SIZE = 256

    def __init__(self) -> None:
        super().__init__()
        self.s0 = _conv_gn_gelu_block(5, 24, stride=1, groups=4)
        self.s1 = _conv_gn_gelu_block(24, 32, stride=2, groups=4)
        self.backbone = ConvNeXtV2AttoBackbone()

        self.dec3 = _conv_gn_gelu_block(320 + 160, 96, stride=1, groups=8)
        self.scse3 = SCSEBlock(96)
        self.dec2 = _conv_gn_gelu_block(96 + 80, 64, stride=1, groups=8)
        self.scse2 = SCSEBlock(64)
        self.dec1 = _conv_gn_gelu_block(64 + 40, 48, stride=1, groups=8)
        self.scse1 = SCSEBlock(48)
        self.dec0_half = _conv_gn_gelu_block(48 + 32, 32, stride=1, groups=4)
        self.scse0_half = SCSEBlock(32)
        self.dec0_full = _conv_gn_gelu_block(32 + 24 + 2, 24, stride=1, groups=4)
        self.scse0_full = SCSEBlock(24)

        self.mask_head = nn.Conv2d(24, 1, 1)
        self.margin_head = nn.Conv2d(24, 2, 1)

    @staticmethod
    def decode_margin_curves_px(margin_logits: torch.Tensor) -> torch.Tensor:
        h = margin_logits.shape[-2]
        probs_y = torch.softmax(margin_logits.float(), dim=-2)
        ys = torch.arange(h, device=margin_logits.device, dtype=torch.float32).view(1, 1, h, 1)
        return (probs_y * ys).sum(dim=-2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s0 = self.s0(_append_normalized_coord_channels(x))
        s1 = self.s1(s0)
        c1, c2, c3, c4 = self.backbone(x)

        d3 = self.scse3(self.dec3(torch.cat((F.interpolate(c4, size=c3.shape[-2:], mode="bilinear", align_corners=False), c3), dim=1)))
        d2 = self.scse2(self.dec2(torch.cat((F.interpolate(d3, size=c2.shape[-2:], mode="bilinear", align_corners=False), c2), dim=1)))
        d1 = self.scse1(self.dec1(torch.cat((F.interpolate(d2, size=c1.shape[-2:], mode="bilinear", align_corners=False), c1), dim=1)))
        d0_half = self.scse0_half(
            self.dec0_half(torch.cat((F.interpolate(d1, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1), dim=1))
        )
        d0_in = _append_normalized_coord_channels(
            torch.cat((F.interpolate(d0_half, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0), dim=1)
        )
        d0_full = self.scse0_full(self.dec0_full(d0_in))
        return self.mask_head(d0_full), self.margin_head(d0_full)


@dataclass
class EyelidSegmentationResult:
    eye_side: str
    margin_point: Tuple[float, float]
    lower_margin_point: Tuple[float, float]
    pfh_px: float
    upper_eyelid_contour: List[List[float]]
    lower_eyelid_contour: List[List[float]]
    palpebral_contour: List[List[float]]
    binary_mask: np.ndarray
    confidence_score: float = 0.95
    warning_flags: List[str] = field(default_factory=list)
    is_valid: bool = True


def smooth_eyelid_curve(points: List[List[float]]) -> List[List[float]]:
    if len(points) < 3:
        return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in points]
    sorted_pts = sorted(points, key=lambda p: float(p[0]))
    merged_pts: List[List[float]] = []
    for p in sorted_pts:
        px, py = float(p[0]), float(p[1])
        if not merged_pts:
            merged_pts.append([px, py])
        elif abs(px - merged_pts[-1][0]) < 1.5:
            merged_pts[-1][0] = (merged_pts[-1][0] + px) / 2.0
            merged_pts[-1][1] = (merged_pts[-1][1] + py) / 2.0
        else:
            merged_pts.append([px, py])
    if len(merged_pts) < 4:
        return [[round(p[0], 2), round(p[1], 2)] for p in merged_pts]
    xs = np.array([p[0] for p in merged_pts], dtype=np.float64)
    ys = np.array([p[1] for p in merged_pts], dtype=np.float64)
    window_length = min(len(ys) if len(ys) % 2 != 0 else len(ys) - 1, 7)
    if window_length >= 5:
        ys_smooth = savgol_filter(ys, window_length=window_length, polyorder=2)
        ys_smooth[0] = ys[0]
        ys_smooth[-1] = ys[-1]
        ys = ys_smooth
    return [[round(float(x), 2), round(float(y), 2)] for x, y in zip(xs, ys)]


def load_eyelid_curve_model(weights_path: Path, device: str = "cpu") -> EyelidCurveUNet:
    ck = torch.load(weights_path, map_location="cpu", weights_only=True)
    model = EyelidCurveUNet()
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.float().to(device).eval()


def infer_eyelid_curve(
    model: EyelidCurveUNet,
    image_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    x_ref: float,
    y_ref: Optional[float] = None,
    eye_side: str = "OD",
    device: str = "cpu",
    dense_points: int = 41,
) -> Optional[EyelidSegmentationResult]:
    x0, y0, x1, y1 = bbox
    crop = image_bgr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch < 10 or cw < 10:
        return None

    is_flip = eye_side.upper() == "OS"
    chw, tf = prepare_letterbox_rgb_tensor(crop, size=256, flip_horizontal=is_flip)
    tensor = torch.from_numpy(chw[None]).to(device)

    with torch.inference_mode():
        mask_logits, margin_logits = model(tensor)
        curves_net = EyelidCurveUNet.decode_margin_curves_px(margin_logits)[0].cpu().numpy()
        prob = mask_logits.sigmoid()[0, 0].cpu().numpy()

    sub_prob = prob[tf.pad_top : tf.pad_top + tf.scaled_h, tf.pad_left : tf.pad_left + tf.scaled_w]
    mask_letterbox = (sub_prob >= 0.5).astype(np.uint8)
    mask_crop = cv2.resize(mask_letterbox, (cw, ch), interpolation=cv2.INTER_NEAREST)
    if is_flip:
        mask_crop = cv2.flip(mask_crop, 1)
    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contours, _ = cv2.findContours(mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    x_ref_local_f = float(x_ref - x0)
    y_ref_local_f = float(y_ref - y0) if y_ref is not None else (ch / 2.0)
    scored = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 10.0:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        dist_y = abs((by + bh / 2.0) - y_ref_local_f)
        dist_x = abs((bx + bw / 2.0) - x_ref_local_f)
        scored.append((area / (1.0 + 0.005 * (dist_y ** 2) + 0.002 * (dist_x ** 2)), c))
    if not scored:
        return None
    _, chosen = max(scored, key=lambda s: s[0])

    single_mask = np.zeros_like(mask_crop)
    cv2.drawContours(single_mask, [chosen], -1, 255, -1)

    prob_resized = cv2.resize(sub_prob, (cw, ch), interpolation=cv2.INTER_LINEAR)
    if is_flip:
        prob_resized = cv2.flip(prob_resized, 1)
    inside = prob_resized[single_mask > 0]
    conf = round(float(np.clip(float(np.mean(inside)) if inside.size else 0.85, 0.75, 0.99)), 2)

    approx = cv2.approxPolyDP(chosen, 0.005 * cv2.arcLength(chosen, True), True).reshape(-1, 2)
    src_poly = [[round(float(p[0] + x0), 2), round(float(p[1] + y0), 2)] for p in approx]

    active_cols = np.where(single_mask.sum(axis=0) > 0)[0]
    if len(active_cols) < 2:
        return None
    env_xs, env_up, env_low = [], [], []
    for col in active_cols:
        ys = np.where(single_mask[:, int(col)] > 0)[0]
        if ys.size:
            env_xs.append(float(x0 + int(col)))
            env_up.append(float(y0 + int(ys[0])))
            env_low.append(float(y0 + int(ys[-1])))

    env_xs_a = np.asarray(env_xs, dtype=np.float64)
    env_up_a = np.asarray(env_up, dtype=np.float64)
    env_low_a = np.asarray(env_low, dtype=np.float64)
    cl_x, cr_x = float(env_xs_a[0]), float(env_xs_a[-1])
    span = max(1.0, cr_x - cl_x)
    sample_xs = np.linspace(cl_x, cr_x, dense_points)
    m_up = np.interp(sample_xs, env_xs_a, env_up_a)
    m_low = np.interp(sample_xs, env_xs_a, env_low_a)

    x_net_cols = np.arange(tf.pad_left, tf.pad_left + tf.scaled_w, dtype=np.float32)
    local_xs = (x_net_cols - float(tf.pad_left)) / max(tf.scale_x, 1e-6)
    if is_flip:
        local_xs = float(tf.orig_w - 1) - local_xs
    global_xs = float(x0) + local_xs
    py_up_raw = float(y0) + (curves_net[0, tf.pad_left : tf.pad_left + tf.scaled_w] - float(tf.pad_top)) / max(tf.scale_y, 1e-6)
    py_low_raw = float(y0) + (curves_net[1, tf.pad_left : tf.pad_left + tf.scaled_w] - float(tf.pad_top)) / max(tf.scale_y, 1e-6)
    order = np.argsort(global_xs)
    gx_s, pyu_s, pyl_s = global_xs[order], py_up_raw[order], py_low_raw[order]

    blended_up, blended_low = [], []
    for idx_pt, xq_f in enumerate(sample_xs):
        xq = float(xq_f)
        if idx_pt == 0:
            blended_up.append([cl_x, float(env_up_a[0])]); blended_low.append([cl_x, float(env_low_a[0])]); continue
        if idx_pt == dense_points - 1:
            blended_up.append([cr_x, float(env_up_a[-1])]); blended_low.append([cr_x, float(env_low_a[-1])]); continue
        mu, ml = float(m_up[idx_pt]), float(m_low[idx_pt])
        if cl_x + 0.05 * span <= xq <= cr_x - 0.05 * span:
            su, sl = float(np.interp(xq, gx_s, pyu_s)), float(np.interp(xq, gx_s, pyl_s))
            tol = max(3.5, 0.15 * max(4.0, ml - mu))
            y_u, y_l = float(np.clip(su, mu - tol, mu + tol)), float(np.clip(sl, ml - tol, ml + tol))
            if y_u > y_l - 1.0:
                mid = 0.5 * (y_u + y_l); y_u, y_l = mid - 0.5, mid + 0.5
        else:
            y_u, y_l = mu, ml
        blended_up.append([xq, y_u]); blended_low.append([xq, y_l])

    smooth_up = smooth_eyelid_curve(blended_up)
    smooth_low = smooth_eyelid_curve(blended_low)

    up_xs = [p[0] for p in smooth_up]
    y_margin = float(np.interp(x_ref, up_xs, [p[1] for p in smooth_up]))
    y_lower = float(np.interp(x_ref, [p[0] for p in smooth_low], [p[1] for p in smooth_low]))
    if y_margin > y_lower:
        y_margin, y_lower = y_lower, y_margin
    pfh_px = max(0.0, y_lower - y_margin)
    flags = ["SEVERE_DROOP_MARGIN_BELOW_REFLEX"] if (y_ref is not None and y_margin > y_ref) else []

    return EyelidSegmentationResult(
        eye_side=eye_side.upper(),
        margin_point=(round(float(x_ref), 2), round(y_margin, 2)),
        lower_margin_point=(round(float(x_ref), 2), round(y_lower, 2)),
        pfh_px=round(pfh_px, 2),
        upper_eyelid_contour=smooth_up,
        lower_eyelid_contour=smooth_low,
        palpebral_contour=src_poly,
        binary_mask=(single_mask > 0).astype(np.uint8),
        confidence_score=conf,
        warning_flags=flags,
    )
