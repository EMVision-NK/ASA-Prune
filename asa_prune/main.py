import json
import os
from pathlib import Path
import threading
import numpy as np
import torch
from .llava_arch import TEMPORAL_MODE
from .merge_stats import record_input_frames
from .frame_relevance import MobileCLIP2Extractor
from .qafs import DEFAULT_MODEL_PATH, QAFS, QAFSConfig


def _parse_bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_frame_bounds() -> tuple[int, int, str]:
    min_frames = os.getenv("ASA_PRUNE_QAFS_MIN_FRAMES", "").strip()
    max_frames = os.getenv("ASA_PRUNE_QAFS_MAX_FRAMES", "").strip()
    if min_frames or max_frames:
        min_value = int(min_frames or "12")
        max_value = int(max_frames or "40")
        return min_value, max_value, "ASA_PRUNE_QAFS_MIN/MAX_FRAMES"

    max_frames_num = os.getenv("MAX_FRAMES_NUM", "").strip()
    if max_frames_num:
        max_value = int(max_frames_num)
        return min(12, max_value), max_value, "MAX_FRAMES_NUM"

    return 12, 40, "default"


def _sanitize_model_name(model_name: str) -> str:
    parts = model_name.split("/")
    last_two = "/".join(parts[-2:]) if len(parts) > 1 else parts[-1]
    return "".join("__" if ch in "\"<>:/|\\?*[]" else ch for ch in last_two)


_QAFS_WRITER_LOCK = threading.Lock()


def _resolve_qafs_trace_path(pretrained) -> Path | None:
    output_root = os.getenv("ASA_PRUNE_QAFS_OUTPUT_DIR", "").strip() or os.getenv("OUTPUT_PATH", "").strip()
    if not output_root:
        return None

    model_dir = _sanitize_model_name(str(pretrained))
    if not model_dir:
        return None

    trace_name = os.getenv("ASA_PRUNE_QAFS_TRACE_NAME", "qafs_selected_frames.jsonl").strip() or "qafs_selected_frames.jsonl"
    trace_path = Path(output_root) / model_dir / trace_name
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    return trace_path


def _append_qafs_trace(pretrained, payload: dict) -> None:
    trace_path = _resolve_qafs_trace_path(pretrained)
    if trace_path is None:
        return

    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with _QAFS_WRITER_LOCK:
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(line)


def validate_temporal_mode() -> None:
    mode = os.getenv("ASA_PRUNE_TEMPORAL_MODE", TEMPORAL_MODE).strip().lower()
    if mode != TEMPORAL_MODE:
        raise ValueError(f"Unsupported ASA_PRUNE_TEMPORAL_MODE {mode!r}. Expected {TEMPORAL_MODE!r}.")


def asa_prune(model):
    validate_temporal_mode()
    torch.backends.cuda.matmul.allow_tf32 = True
    return model


def qafs_score_kwargs(docs):
    return {
        "frame_scores": [doc.get("qafs_selected_relevance_scores") for doc in docs],
    }


class OnlineQAFS:
    @classmethod
    def from_env(cls, device, pretrained, *, timestamps):
        if _parse_bool_env("ASA_PRUNE_USE_QAFS_ONLINE"):
            return cls(device, pretrained, timestamps)
        return None

    def __init__(self, device, pretrained, timestamps):
        self.device = device
        self.pretrained = pretrained
        self.timestamps = timestamps
        self.qafs_model_path = os.getenv(
            "ASA_PRUNE_QAFS_MODEL_PATH",
            str(DEFAULT_MODEL_PATH),
        )
        self.qafs_candidate_frames = int(os.getenv("ASA_PRUNE_QAFS_CANDIDATE_FRAMES", "64"))
        self.qafs_batch_size = int(os.getenv("ASA_PRUNE_QAFS_BATCH_SIZE", "256"))
        self.qafs_keep_ratio = float(os.getenv("ASA_PRUNE_QAFS_KEEP_RATIO", "").strip() or "0.2")
        self.qafs_min_frames, self.qafs_max_frames, self.qafs_bounds_source = _resolve_frame_bounds()
        self._qafs_extractor = None
        self._qafs_selector = QAFS(
            QAFSConfig(
                adaptive_keep_ratio=self.qafs_keep_ratio,
                adaptive_min_frames=self.qafs_min_frames,
                adaptive_max_frames=self.qafs_max_frames,
            )
        )

    def _decode(self, video_source):
        duration = 0.0
        frame_times = []
        try:
            from decord import VideoReader, cpu

            options = {"num_threads": 1} if self.timestamps else {}
            reader = VideoReader(video_source, ctx=cpu(0), **options)
            total = len(reader)
            if total == 0:
                return None
            indices = np.linspace(0, total - 1, self.qafs_candidate_frames, dtype=int).tolist()
            frames = reader.get_batch(indices).asnumpy()
            if self.timestamps:
                fps = float(reader.get_avg_fps())
                fps = fps if fps > 0 else 1.0
                duration = total / fps
                frame_times = [i / fps for i in indices]
            backend = "decord"
        except Exception:
            from lmms_eval.models.model_utils.load_video import sample_video_pyav

            sampled = sample_video_pyav(video_source, self.qafs_candidate_frames)
            if sampled is None:
                return None
            frames, indices, total, fps = sampled
            if self.timestamps:
                duration = total / fps
                frame_times = [i / fps for i in indices]
            backend = "pyav"

        return frames, indices, frame_times, duration, backend

    def select_video_frames(self, video_path, doc):
        video_source = video_path if isinstance(video_path, str) else video_path[0]
        decoded = self._decode(video_source)
        if decoded is None:
            return None
        frames, indices, frame_times, duration, backend = decoded

        query = ""
        if doc is not None:
            question = str(doc.get("question", ""))
            options = [str(option) for option in doc.get("options", [])]
            query = " ".join([question, *options]).strip()
        query = query or os.getenv("ASA_PRUNE_QAFS_QUERY", "").strip()
        if query:
            if self._qafs_extractor is None:
                self._qafs_extractor = MobileCLIP2Extractor(self.qafs_model_path, self.device)
            features = self._qafs_extractor.compute_query_affinities(
                frames, query, batch_size=self.qafs_batch_size
            )
            scores = features.frame_similarities.detach().cpu().numpy()
            selected = self._qafs_selector.select_frames(
                scores,
                features=features.frame_features.detach().cpu().numpy(),
            )
            record_input_frames(len(selected))
            config = {
                "decode_backend": backend,
                "adaptive_keep_ratio": self.qafs_keep_ratio,
                "adaptive_min_frames": self.qafs_min_frames,
                "adaptive_max_frames": self.qafs_max_frames,
            }
            selection = {
                "candidate_frame_indices": indices,
                "candidate_relevance_scores": scores.tolist(),
                "selected_local_indices": selected,
                "selected_frame_indices": [indices[i] for i in selected],
                "selected_relevance_scores": [float(scores[i]) for i in selected],
                "selected_num_frames": len(selected),
            }
            if self.timestamps:
                selection.update(candidate_frame_times=frame_times, selected_frame_times=[frame_times[i] for i in selected])
            trace = dict(config, **selection, video_path=str(video_source), candidate_frames=len(frames))
            if self.timestamps:
                trace["video_time"] = duration
            if doc is not None:
                doc.update({"qafs_" + key: value for key, value in selection.items()})
                doc["qafs_online_config"] = dict(
                    config, input_num_frames=len(frames), max_frames_num=self.qafs_max_frames,
                    adaptive_bounds_source=self.qafs_bounds_source,
                )
                trace.update(question_id=str(doc.get("question_id", "")), videoID=str(doc.get("videoID", "")),
                             question=question, options=options)
            _append_qafs_trace(self.pretrained, trace)

        else:
            selected = list(range(min(len(frames), max(1, self.qafs_max_frames))))
        if self.timestamps:
            times = ",".join(f"{frame_times[i]:.2f}s" for i in selected)
            return frames[selected], times, duration
        return frames[selected]
