from abc import ABC
import math
import os
import re
import torch
import torch.nn as nn

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX

from llava.mm_utils import get_anyres_image_grid_shape
from llava.utils import rank0_print
import random
from . import qtba
from .merge_stats import record_llm_input_tokens, record_visual_tokens

TEMPORAL_MODE = "asa_prune"


class ASAPruneMixin(ABC):

    def _resolve_qtba_token_budget(self, retain_ratio):
        default_base_budget = float(os.environ.get("ASA_PRUNE_TARGET_TOKEN_BUDGET", "12544"))
        llava_video_base_budget = float(os.environ.get("ASA_PRUNE_LLAVA_VIDEO_TARGET_TOKEN_BUDGET", "10816"))

        model_name_candidates = []
        for obj in (
            self,
            getattr(self, "config", None),
            self.get_model() if hasattr(self, "get_model") else None,
            getattr(self.get_model(), "config", None) if hasattr(self, "get_model") else None,
        ):
            if obj is None:
                continue
            for attr in ("_name_or_path", "name_or_path", "model_name", "pretrained_model_name_or_path"):
                value = getattr(obj, attr, None)
                if value:
                    model_name_candidates.append(str(value).lower())

        is_llava_video_model = any(
            token in candidate
            for candidate in model_name_candidates
            for token in ("llava-video", "llava_video", "video-7b-qwen2")
        )
        is_llava_onevision_model = any(
            token in candidate
            for candidate in model_name_candidates
            for token in ("llava-onevision", "llava_onevision", "onevision-qwen2", "onevision")
        )

        if is_llava_video_model:
            return llava_video_base_budget * retain_ratio
        if is_llava_onevision_model:
            return default_base_budget * retain_ratio

        raise RuntimeError(
            "Unsupported model for ASA-Prune token budget resolution. "
            f"Expected a LLaVA-Video or LLaVA-OneVision model, got candidates: {model_name_candidates}"
        )

    def encode_images(self, images):
        image_features, _, _, _ = self.encode_images_multi(images)
        return image_features
    
    def encode_images_multi(self, images):
        image_features, attn_weights, metric, images_dtype = self.get_model().get_vision_tower()(images)
        image_features = self.get_model().mm_projector(image_features)
        return image_features, attn_weights, metric, images_dtype
    
    def merge_temporal_tokens(self, image_feat, attn_weights, feature_sim, tau):
        batch_size, seq_len, embed_dim = image_feat.shape
        device = image_feat.device
        similar_cpu = (feature_sim > tau).detach().cpu()
        consumed_cpu = torch.zeros((batch_size, seq_len), dtype=torch.bool)
        static_feat_by_frame = [[] for _ in range(batch_size)]
        static_attn_by_frame = [[] for _ in range(batch_size)]
        static_pos_by_frame = [[] for _ in range(batch_size)]
        static_mass_by_frame = [[] for _ in range(batch_size)]

        # Detect temporal runs on CPU and merge their features on the original device.
        for patch_idx in range(seq_len):
            frame_idx = 0
            while frame_idx < batch_size:
                if frame_idx >= batch_size - 1 or not bool(similar_cpu[frame_idx, patch_idx]):
                    frame_idx += 1
                    continue
                start = frame_idx
                while frame_idx < batch_size - 1 and bool(similar_cpu[frame_idx, patch_idx]):
                    frame_idx += 1
                end = frame_idx
                if end > start:
                    static_feat_by_frame[start].append(image_feat[start : end + 1, patch_idx].mean(dim=0))
                    static_attn_by_frame[start].append(attn_weights[start : end + 1, patch_idx].mean())
                    static_pos_by_frame[start].append(patch_idx)
                    static_mass_by_frame[start].append(end - start + 1)
                    consumed_cpu[start : end + 1, patch_idx] = True
                frame_idx += 1

        packed_feat, packed_attn, packed_pos, packed_mass = [], [], [], []
        for frame_idx in range(batch_size):
            if static_feat_by_frame[frame_idx]:
                static_feat = torch.stack(static_feat_by_frame[frame_idx])
                static_attn = torch.stack(static_attn_by_frame[frame_idx]).to(image_feat.dtype)
                static_pos = torch.tensor(static_pos_by_frame[frame_idx], dtype=torch.long, device=device)
                static_mass = torch.tensor(static_mass_by_frame[frame_idx], dtype=image_feat.dtype, device=device)
            else:
                static_feat = torch.empty((0, embed_dim), dtype=image_feat.dtype, device=device)
                static_attn = torch.empty((0,), dtype=image_feat.dtype, device=device)
                static_pos = torch.empty((0,), dtype=torch.long, device=device)
                static_mass = torch.empty((0,), dtype=image_feat.dtype, device=device)

            dynamic_pos = torch.nonzero(~consumed_cpu[frame_idx], as_tuple=False).flatten().to(device=device)
            dynamic_feat = image_feat[frame_idx, dynamic_pos]
            dynamic_attn = attn_weights[frame_idx, dynamic_pos]
            dynamic_mass = torch.ones((dynamic_pos.numel(),), dtype=image_feat.dtype, device=device)
            packed_feat.append(torch.cat([static_feat, dynamic_feat], dim=0))
            packed_attn.append(torch.cat([static_attn, dynamic_attn], dim=0))
            packed_pos.append(torch.cat([static_pos, dynamic_pos], dim=0))
            packed_mass.append(torch.cat([static_mass, dynamic_mass], dim=0))
        return packed_feat, packed_attn, packed_pos, packed_mass

    def _resolve_frame_affinities(self, batch_size, device, dtype, batch_index, score_batches):
        scores = score_batches[batch_index] if score_batches is not None and batch_index < len(score_batches) else None

        if scores is None:
            return torch.ones((batch_size,), dtype=dtype, device=device)

        score_tensor = torch.as_tensor(scores, dtype=dtype, device=device).flatten()
        if score_tensor.numel() < batch_size:
            padded = torch.ones((batch_size,), dtype=dtype, device=device)
            padded[: score_tensor.numel()] = score_tensor
            return padded
        return score_tensor[:batch_size]


    def apply_qtba(
        self,
        feat_list,
        attn_list,
        pos_list,
        mass_list,
        frame_relevance_scores,
        feature_sim,
        target_token_budget,
        images_dtype,
        mm_newline_position,
        seq_len,
    ):
        newline_token = (
            self.model.image_newline[None].to(feat_list[0].device)
            if mm_newline_position in {"grid", "frame"}
            else None
        )
        spatial_grid_size = int(math.sqrt(seq_len))

        keep_score_list = []
        for frame_idx in range(len(feat_list)):
            keep_score = qtba.calibrate_token_weights(
                attn_list[frame_idx],
                pos_list[frame_idx],
                frame_idx,
                frame_relevance_scores,
                feature_sim,
            )
            keep_score_list.append(keep_score)

        frame_utilities = qtba.build_frame_utility_curves(keep_score_list, feat_list, frame_relevance_scores)
        frame_budgets = qtba.allocate_frame_budgets(frame_utilities, target_token_budget)

        frame_features = []
        for frame_idx in range(len(feat_list)):
            feat, pos = qtba.prune_frame_tokens(
                feat_list[frame_idx],
                pos_list[frame_idx],
                mass_list[frame_idx],
                frame_budgets[frame_idx],
                keep_score_list[frame_idx],
            )
            if feat.shape[0] == 0:
                continue

            pos, sorted_indices = torch.sort(pos)
            feat = feat[sorted_indices]
            if mm_newline_position == "grid":
                feat = self.add_newline_token(
                    feat.unsqueeze(0),
                    pos.unsqueeze(0),
                    spatial_grid_size,
                    newline_token,
                )
            elif mm_newline_position == "frame":
                feat = torch.cat((feat, newline_token), dim=0)
            frame_features.append(feat)

        if not frame_features:
            return torch.empty((0, feat_list[0].shape[-1]), dtype=images_dtype, device=feat_list[0].device)
        return torch.cat(frame_features, dim=0).to(images_dtype)


    def add_newline_token(self, feat, pos, grid_size, newline_token):
        row_pos = pos // grid_size
        expanded_feat_list = []
        for cur_feat, cur_row_pos in zip(feat, row_pos):
            expanded_feat = []
            for row in range(grid_size):
                find_row_feat = cur_feat[cur_row_pos == row]
                if len(find_row_feat) > 0:
                    expanded_feat.append(torch.cat((find_row_feat, newline_token), dim=0))
                else:
                    expanded_feat.append(find_row_feat)
            batch_feat = torch.cat(expanded_feat, dim=0)
            expanded_feat_list.append(batch_feat)
            
        image_feat = torch.cat(expanded_feat_list, dim=0)
        return image_feat


    def prepare_inputs_labels_for_multimodal(self, input_ids, position_ids, attention_mask, past_key_values, labels, images, modalities=["image"], image_sizes=None, frame_scores=None):
        from llava.model.llava_arch import unpad_image

        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        if isinstance(modalities, str):
            modalities = [modalities]

        if type(images) is list or images.ndim == 5:
            mm_patch_merge_type = getattr(self.config, "mm_patch_merge_type", "flat")
            image_aspect_ratio = getattr(self.config, "image_aspect_ratio", "square")
            mm_newline_position = getattr(self.config, "mm_newline_position", "one_token")
            
            if type(images) is list:
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]

            video_idx_in_batch = []
            for _ in range(len(modalities)):
                if modalities[_] == "video":
                    video_idx_in_batch.append(_)

            images_list = []
            for image in images:
                if image.ndim == 4:
                    images_list.append(image)
                else:
                    images_list.append(image.unsqueeze(0))

            concat_images = torch.cat([image for image in images_list], dim=0)
            split_sizes = [image.shape[0] for image in images_list]
            encoded_image_features, attn_weights, _, images_dtype = self.encode_images_multi(concat_images)            
            retain_ratio = float(os.environ.get("RETAIN_RATIO", 0.1))
            target_token_budget = self._resolve_qtba_token_budget(retain_ratio) if video_idx_in_batch else None
            tau = float(os.environ.get("T", 0.8))

            encoded_image_features = torch.split(encoded_image_features, split_sizes)
            image_features = []
            for idx, (image_feat, image_attn) in enumerate(zip(encoded_image_features, attn_weights.split(split_sizes))):
                if idx in video_idx_in_batch:
                    pooled_image_feat = self.get_2dPool(image_feat)
                    pooled_attn = self.get_2dPool(image_attn.unsqueeze(-1)).squeeze(-1)
                    batch_size, seq_len, _ = pooled_image_feat.shape

                    pooled_image_feat_normed = torch.nn.functional.normalize(pooled_image_feat, p=2, dim=-1)
                    feature_sim = torch.nn.functional.cosine_similarity(
                        pooled_image_feat_normed[:-1], pooled_image_feat_normed[1:], dim=-1
                    )

                    unified_feat, unified_attn, unified_pos, unified_mass = self.merge_temporal_tokens(
                        pooled_image_feat,
                        pooled_attn,
                        feature_sim,
                        tau,
                    )

                    frame_relevance_scores = self._resolve_frame_affinities(
                        batch_size,
                        pooled_image_feat.device,
                        pooled_image_feat.dtype,
                        idx,
                        frame_scores,
                    )

                    image_features.append(
                        self.apply_qtba(
                            unified_feat,
                            unified_attn,
                            unified_pos,
                            unified_mass,
                            frame_relevance_scores,
                            feature_sim,
                            target_token_budget,
                            images_dtype,
                            mm_newline_position,
                            seq_len,
                        )
                    )

                else:
                    image_features.append(image_feat)

            if mm_patch_merge_type == "flat":
                image_features = [x if x.ndim == 2 else x.flatten(0, 1) for x in image_features]

            elif mm_patch_merge_type.startswith("spatial"):
                new_image_features = []
                for image_idx, image_feature in enumerate(image_features):
                    if image_idx in video_idx_in_batch:
                        if mm_newline_position == "one_token" and "unpad" in mm_patch_merge_type:
                            image_feature = torch.cat((
                                image_feature,
                                self.model.image_newline[None].to(image_feature.device),
                            ), dim=0)
                        elif mm_newline_position not in {"grid", "frame", "one_token", "no_token"}:
                            raise ValueError(f"Unexpected mm_newline_position: {mm_newline_position}")
                        new_image_features.append(image_feature)
                    elif image_feature.shape[0] > 1:
                        base_image_feature = image_feature[0]
                        image_feature = image_feature[1:]
                        height = width = self.get_vision_tower().num_patches_per_side
                        assert height * width == base_image_feature.shape[0]

                        if "anyres_max" in image_aspect_ratio:
                            matched_anyres_max_num_patches = re.match(r"anyres_max_(\d+)", image_aspect_ratio)
                            if matched_anyres_max_num_patches:
                                max_num_patches = int(matched_anyres_max_num_patches.group(1))

                        if image_aspect_ratio == "anyres" or "anyres_max" in image_aspect_ratio:
                            if hasattr(self.get_vision_tower(), "image_size"):
                                vision_tower_image_size = self.get_vision_tower().image_size
                            else:
                                raise ValueError("vision_tower_image_size is not found in the vision tower.")
                            try:
                                num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, vision_tower_image_size)
                            except Exception as e:
                                rank0_print(f"Error: {e}")
                                num_patch_width, num_patch_height = 2, 2
                            image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                        else:
                            image_feature = image_feature.view(2, 2, height, width, -1)

                        if "maxpool2x2" in mm_patch_merge_type:
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            image_feature = nn.functional.max_pool2d(image_feature, 2)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                        elif "unpad" in mm_patch_merge_type and "anyres_max" in image_aspect_ratio and matched_anyres_max_num_patches:
                            unit = image_feature.shape[2]
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            image_feature = unpad_image(image_feature, image_sizes[image_idx])
                            c, h, w = image_feature.shape
                            times = math.sqrt(h * w / (max_num_patches * unit**2))
                            if times > 1.1:
                                image_feature = image_feature[None]
                                image_feature = nn.functional.interpolate(image_feature, [int(h // times), int(w // times)], mode="bilinear")[0]
                            image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                        elif "unpad" in mm_patch_merge_type:
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            image_feature = unpad_image(image_feature, image_sizes[image_idx])
                            image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                        else:
                            image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                            image_feature = image_feature.flatten(0, 3)
                        if "nobase" in mm_patch_merge_type:
                            pass
                        else:
                            image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                        new_image_features.append(image_feature)
                    else:
                        image_feature = image_feature[0]
                        if "unpad" in mm_patch_merge_type:
                            image_feature = torch.cat((image_feature, self.model.image_newline[None]), dim=0)

                        new_image_features.append(image_feature)
                image_features = new_image_features
            else:
                raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
        else:
            image_features = self.encode_images(images)

        if getattr(self.config, "tune_mm_mlp_adapter", False) and getattr(self.config, "mm_use_im_start_end", False):
            raise NotImplementedError

        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        _input_ids = input_ids
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                continue

            image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i] + 1 : image_token_indices[i + 1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i] + 1 : image_token_indices[i + 1]])
            vision_token_count = len(image_features[cur_image_idx])
            record_visual_tokens(vision_token_count)
    
            split_sizes = [x.shape[0] for x in cur_labels_noim]
            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []

            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if i < num_images:
                    try:
                        cur_image_features = image_features[cur_image_idx]
                    except IndexError:
                        cur_image_features = image_features[cur_image_idx - 1]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)
            record_llm_input_tokens(cur_new_input_embeds.shape[0])

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)


        tokenizer_model_max_length = getattr(self.config, "tokenizer_model_max_length", None)

        new_input_embeds = [x[:tokenizer_model_max_length] for x, modality in zip(new_input_embeds, modalities)]
        new_labels = [x[:tokenizer_model_max_length] for x, modality in zip(new_labels, modalities)]

        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, "tokenizer_padding_side", "right") == "left":
                new_input_embeds_padded.append(torch.cat((torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device), cur_new_embed), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(torch.cat((cur_new_embed, torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None
        if getattr(self.config, "use_pos_skipping", False) and self.training:
            position_ids = torch.arange(new_input_embeds.size(1), device=new_input_embeds.device).unsqueeze(0).to(new_input_embeds.device)
            split_position = random.randint(0, new_input_embeds.size(1))
            left_add = random.randint(0, self.config.pos_skipping_range)
            right_add = random.randint(left_add, self.config.pos_skipping_range)
            position_ids[:, :split_position] += left_add
            position_ids[:, split_position:] += right_add
        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels
