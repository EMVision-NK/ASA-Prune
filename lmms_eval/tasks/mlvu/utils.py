import os
import re
import sys
from collections import defaultdict

from loguru import logger as eval_logger

TASK_TO_DIR = {
    "plotQA": "1_plotQA",
    "findNeedle": "2_needle",
    "ego": "3_ego",
    "count": "4_count",
    "order": "5_order",
    "anomaly_reco": "6_anomaly_reco",
    "topic_reasoning": "7_topic_reasoning",
}

TASK_TO_CODE = {
    "plotQA": "PQA",
    "findNeedle": "NQA",
    "ego": "ER",
    "count": "AC",
    "order": "AO",
    "anomaly_reco": "AR",
    "topic_reasoning": "TR",
}


def mlvu_doc_to_visual(doc):
    base_cache_dir = os.path.expanduser(os.getenv("HF_HOME", "./~/.cache/huggingface"))
    cache_dir = os.path.join(base_cache_dir, "mlvu")
    task_dir = TASK_TO_DIR[doc["question_type"]]
    video_path = os.path.join(cache_dir, task_dir, doc["video"])
    if not os.path.exists(video_path):
        sys.exit(f"video path:{video_path} does not exist, please check")
    return [video_path]


def mlvu_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    choices = doc["candidates"]
    option_lines = [f"{chr(65 + idx)}. {choice}" for idx, choice in enumerate(choices)]
    question = doc["question"].strip()
    return f"{question}\n" + "\n".join(option_lines) + "\nOnly give the best option.\nBest option: ("


def extract_characters_regex(s):
    s = s.strip()
    answer_prefixes = [
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option is",
        "The correct option is",
        "Best answer:",
        "Best option:",
    ]
    for answer_prefix in answer_prefixes:
        s = s.replace(answer_prefix, "")

    if len(s.split()) > 10 and not re.search("[ABCD]", s):
        return ""

    matches = re.search(r"[ABCD]", s)
    if matches is None:
        return ""
    return matches[0]


def answer_to_option(doc):
    answer = doc["answer"]
    candidates = doc["candidates"]
    for idx, candidate in enumerate(candidates):
        if candidate == answer:
            return chr(65 + idx)
    return ""


def mlvu_process_results(doc, results):
    pred = results[0]
    pred_ans = extract_characters_regex(pred)
    task_type = TASK_TO_CODE.get(doc["question_type"], doc["question_type"])
    return {
        "mlvu_perception_score": {
            "question_id": doc["question"],
            "task_type": task_type,
            "pred_answer": pred_ans,
            "answer": answer_to_option(doc),
        }
    }


def mlvu_aggregate_results(results):
    category2score = defaultdict(lambda: {"correct": 0, "answered": 0})
    for result in results:
        task_type = result["task_type"]
        category2score[task_type]["answered"] += 1
        category2score[task_type]["correct"] += result["pred_answer"] == result["answer"]

    total_correct = 0
    total_answered = 0
    for task_type in sorted(category2score):
        correct = category2score[task_type]["correct"]
        answered = category2score[task_type]["answered"]
        total_correct += correct
        total_answered += answered
        eval_logger.info(
            f"Evaluation on Task Categories: {task_type}: {100 * correct / answered if answered > 0 else 0 : .1f}%"
        )

    eval_logger.info(f"Overall Performance: {100 * total_correct / total_answered if total_answered > 0 else 0 : .1f}%")
    return 100 * total_correct / total_answered if total_answered > 0 else 0
