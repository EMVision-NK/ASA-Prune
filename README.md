# ASA-Prune: Adaptive Frame Sampling and Token Allocation via Query-Frame Affinity for Video LLMs

<p align="center">
  <a href="docs/reproduction.md"><img src="https://img.shields.io/badge/Reproduction-Resources-356A96" alt="Reproduction Resources"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-C18A32" alt="Apache 2.0 license"></a>
</p>

## 🔖 Table of Contents

1. [Highlights](#asa-highlights)
2. [Method](#asa-method)
3. [Installation](#asa-installation)
4. [Quickstart](#asa-quickstart)
5. [Evaluation](#asa-evaluation)
6. [Acknowledgement](#asa-acknowledgement)

<a name="asa-highlights"></a>

## ✨ Highlights

- **Training-free video compression.** ASA-Prune uses the question to select frames and allocate visual tokens for LLaVA-OneVision-7B and LLaVA-Video-7B.
- **10% token retention.** Across five benchmarks, LLaVA-OneVision-7B with ASA-Prune averages **60.8% accuracy** at **14.3% of the unpruned model’s inference FLOPs**. The unpruned model averages **60.5% accuracy**.

<p align="center">
  <a href="assets/accuracy-efficiency.png"><img src="assets/accuracy-efficiency.png" width="48%" alt="Figure 1. Relative average accuracy versus FLOPs ratio on LLaVA-OneVision across five retention ratios."></a>
  <a href="assets/benchmark-accuracy.png"><img src="assets/benchmark-accuracy.png" width="48%" alt="Figure 2. Accuracy on five benchmarks at 10% retention, with LLaVA-Video on the left and LLaVA-OneVision on the right."></a>
</p>

*Figure 1* compares accuracy and FLOPs across token budgets. *Figure 2* shows how each model performs on individual benchmarks at 10% retention.

<a name="asa-method"></a>

## 🌈 Method

<p align="center">
  <a href="assets/method-overview.png"><img src="assets/method-overview.png" width="95%" alt="Figure 3. ASA-Prune pipeline from query-guided frame selection to token allocation and language model input."></a>
</p>

*Figure 3. ASA-Prune uses query–frame affinity to select frames with QAFS and allocate visual tokens with QTBA.*

<a name="asa-installation"></a>

## 📦 Installation

### 1. Set up the environment

The reference setup uses x86-64 Linux, Conda and an NVIDIA GPU with a CUDA 12.8-compatible driver.

```bash
git clone https://github.com/EMVision-NK/ASA-Prune.git
cd ASA-Prune

conda create -n asa-prune python=3.10 pip -y
conda activate asa-prune
python -m pip install --upgrade pip
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c constraints.txt -e .
```

### 2. Download the shared weights

Both LLaVA models use MobileCLIP2-S0 for frame selection and SigLIP as the vision encoder. Run the download commands from `ASA-Prune/` to place the weights alongside the repository. [MobileCLIP2-S0 weights](https://huggingface.co/apple/MobileCLIP2-S0) · [SigLIP weights](https://huggingface.co/google/siglip-so400m-patch14-384)

```bash
hf download apple/MobileCLIP2-S0 mobileclip2_s0.pt --local-dir ../MobileCLIP2-S0
hf download google/siglip-so400m-patch14-384 --local-dir ../siglip-so400m-patch14-384
```

### 3. Choose a LLaVA checkpoint

**LLaVA-OneVision-7B** is used by the quickstart and the OneVision evaluation script. [Download OneVision weights](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov)

```bash
hf download lmms-lab/llava-onevision-qwen2-7b-ov --local-dir ../llava-onevision-qwen2-7b-ov
```

**LLaVA-Video-7B** is used by the LLaVA-Video evaluation script. [Download LLaVA-Video weights](https://huggingface.co/lmms-lab/LLaVA-Video-7B-Qwen2)

```bash
hf download lmms-lab/LLaVA-Video-7B-Qwen2 --local-dir ../LLaVA-Video-7B-Qwen2
```

<a name="asa-quickstart"></a>

## 🚀 Quickstart

Ask LLaVA-OneVision a question about a local video.

```bash
python example.py --video /path/to/video.mp4 \
  --question "What does the person do after opening the door?" --retention-ratio 0.10
```

<a name="asa-evaluation"></a>

## 📊 Evaluation

Prepare the benchmark files, then run the script for your model from the repository root. Both scripts default to Video-MME at 10% token retention. [Dataset downloads](docs/reproduction.md#datasets)

```bash
# LLaVA-OneVision
bash eval/llava_onevision.sh

# LLaVA-Video
bash eval/llava_video.sh
```

The evaluator supports [Video-MME](https://github.com/MME-Benchmarks/Video-MME), [EgoSchema](https://github.com/egoschema/EgoSchema), [LongVideoBench](https://github.com/longvideobench/LongVideoBench), [MLVU](https://github.com/JUNJIE99/MLVU) and [MVBench](https://github.com/OpenGVLab/Ask-Anything/blob/main/video_chat2/MVBENCH.md).

<a name="asa-acknowledgement"></a>

## 👏 Acknowledgement

We build on [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) for model inference, [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) for evaluation and [MobileCLIP](https://github.com/apple-aiml-research/ml-mobileclip) for frame scoring. Our token-merging implementation draws on [HoliTom](https://github.com/cokeshao/HoliTom), and the MVBench preparation tool is adapted from [FlashVID](https://github.com/Fanziyang-v/FlashVID).

ASA-Prune is released under the [Apache 2.0 license](LICENSE). Bundled components retain their respective notices. [LLaVA-NeXT](LLaVA-NeXT/LICENSE) · [lmms-eval](lmms_eval/LICENSE) · [MobileCLIP](ml-mobileclip-main/LICENSE) · [MVBench tool](tools/LICENSE.FlashVID)
