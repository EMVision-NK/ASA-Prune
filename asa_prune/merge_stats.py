from typing import Dict, List


_llm_input_token_records: List[int] = []
_visual_token_records: List[int] = []
_input_frame_records: List[int] = []


def reset_merge_stats() -> None:
    _llm_input_token_records.clear()
    _visual_token_records.clear()
    _input_frame_records.clear()


def record_llm_input_tokens(token_count: int) -> None:
    _llm_input_token_records.append(int(token_count))


def record_visual_tokens(token_count: int) -> None:
    _visual_token_records.append(int(token_count))


def record_input_frames(frame_count: int) -> None:
    _input_frame_records.append(int(frame_count))


def build_lmms_result_metrics() -> Dict[str, float]:
    metrics: Dict[str, float] = {}

    if _llm_input_token_records:
        metrics.update(
            {
                "asa_prune_avg_input_tokens_to_llm,none": sum(_llm_input_token_records) / len(_llm_input_token_records),
                "asa_prune_input_token_sample_count,none": int(len(_llm_input_token_records)),
            }
        )

    if _visual_token_records:
        metrics.update(
            {
                "asa_prune_avg_visual_tokens_to_llm,none": sum(_visual_token_records) / len(_visual_token_records),
                "asa_prune_visual_token_sample_count,none": int(len(_visual_token_records)),
            }
        )

    if _input_frame_records:
        metrics.update(
            {
                "asa_prune_qafs_avg_input_frames,none": sum(_input_frame_records) / len(_input_frame_records),
                "asa_prune_qafs_min_input_frames,none": int(min(_input_frame_records)),
                "asa_prune_qafs_max_input_frames,none": int(max(_input_frame_records)),
                "asa_prune_qafs_input_frame_sample_count,none": int(len(_input_frame_records)),
            }
        )

    return metrics
