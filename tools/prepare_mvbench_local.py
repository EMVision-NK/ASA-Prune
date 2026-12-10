#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


TASKS = [
    "action_sequence",
    "moving_count",
    "action_prediction",
    "episodic_reasoning",
    "action_antonym",
    "action_count",
    "scene_transition",
    "object_shuffle",
    "object_existence",
    "fine_grained_pose",
    "unexpected_action",
    "moving_direction",
    "state_change",
    "object_interaction",
    "character_order",
    "action_localization",
    "counterfactual_inference",
    "fine_grained_action",
    "moving_attribute",
    "egocentric_navigation",
]

VIDEO_LINKS = {
    "star/Charades_segment": "generated/star_Charades_segment",
    "sta/sta_video_segment": "video/sta/sta/sta_video",
    "clevrer/video_validation": "generated/clevrer_video_validation",
    "nturgbd_convert": "video/MVBench_videos_ntu",
    "perception/videos": "video/perception/perception/videos",
    "vlnqa": "video/vlnqa/vlnqa",
    "tvqa/video_fps3_hq_segment": "generated/tvqa_video_fps3_hq_segment",
    "Moments_in_Time_Raw/videos": "video/Moments_in_Time_Raw/Moments_in_Time_Raw/videos",
    "scene_qa/video": "video/scene_qa/scene_qa/video",
    "ssv2_video_mp4": "video/ssv2_video/ssv2_video",
    "FunQA_test/test": "video/FunQA_test/FunQA_test/test",
}


def ensure_symlink(link_path: Path, target_path: Path) -> None:
    if link_path.is_symlink():
        if link_path.resolve() == target_path.resolve():
            return
        link_path.unlink()
    elif link_path.exists():
        return
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(target_path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def ensure_link_entry(dst: Path, src: Path) -> None:
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src)


def build_merged_tree(output_dir: Path, source_dirs: list[Path]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for source_dir in source_dirs:
        if not source_dir.is_dir():
            continue
        for item in source_dir.iterdir():
            ensure_link_entry(output_dir / item.name, item)


def build_tvqa_videos(dataset_root: Path) -> None:
    json_path = dataset_root / "json" / "episodic_reasoning.json"
    frame_root = dataset_root / "video" / "tvqa" / "tvqa" / "frames_fps3_hq"
    output_root = dataset_root / "generated" / "tvqa_video_fps3_hq_segment"
    output_root.mkdir(parents=True, exist_ok=True)

    samples = json.loads(json_path.read_text(encoding="utf-8"))
    clip_fps = {}
    for sample in samples:
        clip_fps.setdefault(sample["video"], sample.get("fps", 3) or 3)

    for clip_name, fps in clip_fps.items():
        clip_dir = frame_root / clip_name
        if not clip_dir.is_dir():
            raise FileNotFoundError(f"Missing TVQA frame directory: {clip_dir}")

        output_path = output_root / f"{clip_name}.mp4"
        alias_path = output_root / clip_name

        if output_path.exists():
            if alias_path.is_symlink():
                if alias_path.resolve() != output_path.resolve():
                    alias_path.unlink()
                    alias_path.symlink_to(output_path.name)
            elif not alias_path.exists():
                alias_path.symlink_to(output_path.name)
            continue

        frame_paths = sorted(
            [path for path in clip_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        if not frame_paths:
            raise FileNotFoundError(f"No frames found in TVQA directory: {clip_dir}")

        first_frame = cv2.imread(str(frame_paths[0]))
        if first_frame is None:
            raise RuntimeError(f"Failed to read first TVQA frame: {frame_paths[0]}")
        height, width = first_frame.shape[:2]

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to create TVQA video writer: {output_path}")

        try:
            for frame_path in frame_paths:
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    raise RuntimeError(f"Failed to read TVQA frame: {frame_path}")
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                writer.write(frame)
        finally:
            writer.release()

        if alias_path.is_symlink():
            if alias_path.resolve() != output_path.resolve():
                alias_path.unlink()
                alias_path.symlink_to(output_path.name)
        elif not alias_path.exists():
            alias_path.symlink_to(output_path.name)


def prepare_video_layout(dataset_root: Path) -> None:
    build_tvqa_videos(dataset_root)
    build_merged_tree(
        dataset_root / "generated" / "star_Charades_segment",
        [
            dataset_root / "video" / "star" / "star" / "Charades_v1_480",
            dataset_root / "video" / "data0613" / "data0613" / "star" / "Charades_v1_480",
        ],
    )
    build_merged_tree(
        dataset_root / "generated" / "clevrer_video_validation",
        [
            dataset_root / "video" / "clevrer" / "clevrer" / "video_validation",
            dataset_root / "video" / "data0613" / "data0613" / "clevrer" / "video_validation",
        ],
    )
    cache_root = dataset_root / "mvbench_video"
    cache_root.mkdir(parents=True, exist_ok=True)

    for relative_link, relative_target in VIDEO_LINKS.items():
        target_path = dataset_root / relative_target
        if not target_path.exists():
            raise FileNotFoundError(f"Missing MVBench video path: {target_path}")
        ensure_symlink(cache_root / relative_link, target_path)


def prepare_task_yamls(project_root: Path, dataset_root: Path) -> Path:
    task_root = project_root / "local_tasks" / "mvbench_local"
    task_root.mkdir(parents=True, exist_ok=True)

    task_source = project_root / "lmms_eval" / "tasks" / "mvbench"
    for name in ("utils.py", "_default_template_yaml"):
        dest = task_root / name
        if dest.is_file() and not dest.is_symlink():
            dest.unlink()
        ensure_symlink(dest, task_source / name)

    group_lines = ["group: mvbench_local", "task:"]
    for task_name in TASKS:
        group_lines.append(f"  - mvbench_local_{task_name}")
    write_text(task_root / "mvbench_local.yaml", "\n".join(group_lines) + "\n")

    for task_name in TASKS:
        json_path = dataset_root / "json" / f"{task_name}.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Missing MVBench json file: {json_path}")
        task_yaml = f"""include: _default_template_yaml
task: mvbench_local_{task_name}
dataset_name: {task_name}
dataset_kwargs:
  token: True
  cache_dir: mvbench_video
  data_files:
    train: {json_path}
test_split: train
lmms_eval_specific_kwargs:
  default:
    sub_task: {task_name}
    post_prompt: "Only give the best option.\\n"
"""
        write_text(task_root / f"mvbench_local_{task_name}.yaml", task_yaml)

    return task_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--project-root", required=True)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    project_root = Path(args.project_root).resolve()

    if not dataset_root.is_dir():
        raise NotADirectoryError(f"Dataset root not found: {dataset_root}")

    prepare_video_layout(dataset_root)
    task_root = prepare_task_yamls(project_root, dataset_root)
    print(f"Prepared MVBench local tasks at: {task_root}")
    print(f"Prepared MVBench local video cache at: {dataset_root / 'mvbench_video'}")


if __name__ == "__main__":
    main()
