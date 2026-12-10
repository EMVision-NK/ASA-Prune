import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[1]
ASSETS = PROJECT.parent

# Local directory, lmms-eval task, and QAFS coverage threshold (supplement, Table 8).
DATASETS = {
    "videomme": ("Video-MME", "videomme_local", 0.50),
    "egoschema": ("egoschema", "egoschema", 0.50),
    "longvideobench": ("LongVideoBench", "longvideobench_val_v", 0.55),
    "mlvu": ("MLVU", "mlvu_local", 0.55),
    "mvbench": ("MVBench", "mvbench_local", 0.50),
}
MODELS = {
    "llava_onevision": ("llava-onevision-qwen2-7b-ov", "model_name=llava_qwen,attn_implementation=sdpa"),
    "llava_vid": ("LLaVA-Video-7B-Qwen2", "mm_spatial_pool_mode=average,attn_implementation=sdpa"),
}


def retention_ratio(value):
    ratio = float(value)
    if not 0 < ratio <= 1:
        raise argparse.ArgumentTypeError("retention ratio must be greater than 0 and at most 1")
    return ratio


def inference_settings(ratio, threshold):
    return dict(
        MAX_FRAMES_NUM="64", T="0.80", RETAIN_RATIO=str(ratio), ASA_PRUNE_TEMPORAL_MODE="asa_prune",
        ASA_PRUNE_USE_QAFS_ONLINE="1", ASA_PRUNE_QAFS_MODEL_PATH=str(ASSETS / "MobileCLIP2-S0/mobileclip2_s0.pt"),
        ASA_PRUNE_QAFS_CANDIDATE_FRAMES="64", ASA_PRUNE_QAFS_MIN_FRAMES="24", ASA_PRUNE_QAFS_MAX_FRAMES="40",
        ASA_PRUNE_QAFS_KEEP_RATIO=str(threshold),
    )


def prepare_dataset(name, root):
    if not root.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {root}")
    if name in ("egoschema", "longvideobench"):
        videos = root / "videos"
        if not videos.is_dir():
            raise FileNotFoundError(f"Missing videos: {videos}")
        link = root / name / "videos"
        link.parent.mkdir(exist_ok=True)
        if not link.is_dir():
            link.symlink_to(videos, target_is_directory=True)
    if name == "mvbench":
        tasks = PROJECT / "local_tasks"
        if not (tasks / "mvbench_local/mvbench_local.yaml").is_file() or not (root / "mvbench_video").is_dir():
            subprocess.run([sys.executable, PROJECT / "tools/prepare_mvbench_local.py",
                            "--dataset-root", root, "--project-root", PROJECT], check=True)
        return ["--include_path", str(tasks)]
    return []


def summarize_mlvu(result, output):
    scores = {task.removeprefix("mlvu_local_"): values["mlvu_perception_score,none"]
              for task, values in json.loads(result.read_text())["results"].items()
              if task.startswith("mlvu_local_")}
    if not scores:
        raise ValueError(f"No MLVU subtask scores in {result}")
    average = sum(scores.values()) / len(scores)
    summary = dict(metric="mlvu_macro_average_accuracy", value=average, subtask_count=len(scores),
                   subtask_scores=scores, source_results=str(result))
    (output / "mlvu_overall_accuracy.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"MLVU overall accuracy: {average:.2f}%")


def main(model, argv):
    parser = argparse.ArgumentParser(prog={"llava_onevision": "llava_onevision.sh", "llava_vid": "llava_video.sh"}[model])
    parser.add_argument("dataset", type=lambda s: s.lower().replace("-", ""), choices=DATASETS)
    parser.add_argument("retention_ratio", type=retention_ratio)
    args = parser.parse_args(argv)
    directory, task, threshold = DATASETS[args.dataset]
    root = ASSETS / directory
    if args.dataset == "videomme" and not root.is_dir():
        root = ASSETS / "videomme"
    if args.dataset == "egoschema" and not root.exists():
        root = ASSETS / "EgoSchema"
    checkpoint, model_args = MODELS[model]
    clip = ASSETS / "MobileCLIP2-S0/mobileclip2_s0.pt"
    for path in (ASSETS / checkpoint / "config.json", clip):
        if not path.is_file():
            parser.exit(1, f"Missing checkpoint file: {path}\n")

    extra = prepare_dataset(args.dataset, root)
    cache = ASSETS / ".hf_datasets_cache"
    cache.mkdir(exist_ok=True)
    output = PROJECT / "logs" / model / args.dataset / str(args.retention_ratio) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    env = {key: value for key, value in os.environ.items() if not key.startswith("ASA_PRUNE_")}
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (PROJECT, PROJECT / "LLaVA-NeXT", PROJECT / "ml-mobileclip-main"))),
        PYTHONNOUSERSITE="1", HF_HOME=str(root), HF_DATASETS_CACHE=str(cache),
        TRANSFORMERS_VERBOSITY="error", CUDA_VISIBLE_DEVICES="0", OUTPUT_PATH=str(output),
        ASA_PRUNE_QAFS_OUTPUT_DIR=str(output), **inference_settings(args.retention_ratio, threshold),
    )
    command = [sys.executable, "-u", "-m", "lmms_eval", "--model", model, "--model_args",
               f"pretrained={ASSETS / checkpoint},conv_template=qwen_1_5,max_frames_num=64,{model_args}",
               "--tasks", task, *extra, "--batch_size", "1", "--log_samples", "--output_path", str(output)]
    print(f"Results: {output}", flush=True)
    with subprocess.Popen(["tee", str(output / "eval.log")], stdin=subprocess.PIPE) as tee:
        subprocess.run(command, cwd=cache, env=env, stdout=tee.stdin, stderr=subprocess.STDOUT, check=True)
    if tee.returncode:
        raise SystemExit(tee.returncode)
    result = next(output.rglob("*_results.json"), None)
    if result is None:
        raise SystemExit(f"Evaluation did not produce results. See {output / 'eval.log'}")
    if args.dataset == "mlvu":
        summarize_mlvu(result, output)
    elif args.dataset == "egoschema":
        subprocess.run([sys.executable, PROJECT / "tools/egoschema.py", "--out-dir", output,
                        "--skip-if-count-mismatch"], cwd=PROJECT, env=env, check=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
