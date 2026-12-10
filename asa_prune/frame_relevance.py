from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


FrameType = Union[Image.Image, np.ndarray]


@dataclass
class FrameAffinityResult:
    frame_features: torch.Tensor
    frame_similarities: torch.Tensor


class MobileCLIP2Extractor:
    def __init__(self, model_path: str, device: str) -> None:
        self.device = device
        self.dtype = torch.float32

        import open_clip
        from mobileclip.modules.common.mobileone import reparameterize_model

        model_kwargs = {"image_mean": (0, 0, 0), "image_std": (1, 1, 1)}
        model, _, _ = open_clip.create_model_and_transforms(
            "MobileCLIP2-S0",
            pretrained=model_path,
            **model_kwargs,
        )
        self.model = reparameterize_model(model).to(device).eval()
        self.tokenizer = open_clip.get_tokenizer("MobileCLIP2-S0")
        self.image_size = int(os.environ.get("MOBILECLIP2_IMAGE_SIZE", "256"))

    def _batch_preprocess(self, frames: Sequence[FrameType]) -> torch.Tensor:
        arrays = []
        for frame in frames:
            if isinstance(frame, np.ndarray):
                array = frame
            else:
                if frame.mode != "RGB":
                    frame = frame.convert("RGB")
                array = np.asarray(frame)

            if array.dtype != np.uint8:
                array = array.astype(np.uint8, copy=False)
            arrays.append(array)

        batch = np.stack(arrays, axis=0)
        pixel_values = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype).div_(255.0)

        _, _, height, width = pixel_values.shape
        scale = float(self.image_size) / float(min(height, width))
        resized_height = max(int(round(height * scale)), self.image_size)
        resized_width = max(int(round(width * scale)), self.image_size)

        pixel_values = F.interpolate(
            pixel_values,
            size=(resized_height, resized_width),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )

        top = max((resized_height - self.image_size) // 2, 0)
        left = max((resized_width - self.image_size) // 2, 0)
        pixel_values = pixel_values[:, :, top : top + self.image_size, left : left + self.image_size]

        return pixel_values

    @torch.no_grad()
    def compute_query_affinities(
        self,
        frames: Sequence[FrameType],
        query: str,
        batch_size: int,
    ) -> FrameAffinityResult:
        trunk = self.model.visual.trunk
        text_feat = self.model.encode_text(self.tokenizer([query]).to(self.device))
        text_norm = F.normalize(text_feat, p=2, dim=-1)

        frame_feature_batches = []
        frame_sims_batches = []
        for start in range(0, len(frames), batch_size):
            batch_frames = frames[start : start + batch_size]
            pixel_values = self._batch_preprocess(batch_frames)
            feature_map = trunk.forward_features(pixel_values)
            if feature_map.dim() != 4:
                raise RuntimeError(f"Expected 4D feature map, got {tuple(feature_map.shape)}.")

            pooled_full = feature_map.mean(dim=(-2, -1))
            head = trunk.head
            if hasattr(head, "drop"):
                pooled_full = head.drop(pooled_full)
            frame_features = head.fc(pooled_full)
            frame_feature_batches.append(frame_features)
            frame_sims = torch.matmul(F.normalize(frame_features, p=2, dim=-1), text_norm.T).squeeze(-1)
            frame_sims_batches.append(frame_sims)

        return FrameAffinityResult(
            frame_features=torch.cat(frame_feature_batches, dim=0),
            frame_similarities=torch.cat(frame_sims_batches, dim=0),
        )
