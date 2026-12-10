import argparse
import os
from pathlib import Path

import torch
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token
from llava.model.builder import load_pretrained_model

from asa_prune.main import OnlineQAFS, asa_prune, qafs_score_kwargs
from tools.evaluate import ASSETS, DATASETS, inference_settings, retention_ratio


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Ask LLaVA-OneVision a question about a video using ASA-Prune.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", default=str(ASSETS / "llava-onevision-qwen2-7b-ov"))
    parser.add_argument("--question", default="Describe what happens in the video.")
    parser.add_argument("--retention-ratio", type=retention_ratio, default=0.10)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video file does not exist: {args.video}")
    if not args.question.strip():
        parser.error("Provide a nonempty question.")

    os.environ.update(inference_settings(args.retention_ratio, DATASETS["videomme"][2]))
    tokenizer, model, processor, _ = load_pretrained_model(
        args.model, None, "llava_qwen", device_map="cuda:0", attn_implementation="sdpa",
        overwrite_config={"mm_spatial_pool_mode": "bilinear", "mm_spatial_pool_stride": 2},
    )
    model = asa_prune(model).eval()
    doc = {"question": args.question}
    selector = OnlineQAFS(model.device, args.model, timestamps=False)
    frames = selector.select_video_frames(str(args.video), doc)
    if frames is None:
        parser.error(f"No decodable frames in {args.video}")
    pixels = processor.preprocess(frames, return_tensors="pt")["pixel_values"].to(model.device, dtype=torch.float16)

    conversation = conv_templates["qwen_1_5"].copy()
    conversation.append_message(conversation.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{args.question}")
    conversation.append_message(conversation.roles[1], None)
    input_ids = tokenizer_image_token(conversation.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
    input_ids = input_ids.unsqueeze(0).to(model.device)
    answer = model.generate(
        input_ids, attention_mask=torch.ones_like(input_ids), images=[pixels], modalities=["video"],
        image_sizes=[(frames.shape[2], frames.shape[1])], **qafs_score_kwargs([doc]),
        do_sample=False, max_new_tokens=128,
    )
    print(f"QAFS selected {len(frames)} of {len(doc['qafs_candidate_frame_indices'])} candidate frames.")
    print(tokenizer.decode(answer[0], skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
