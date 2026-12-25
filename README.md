<div align="center">
<h2 align="center">
   🎬 <b>StreamingReTAKE: Causal Evidence Budgeting for Streaming Video Understanding</b>
</h2>
<br />
<div align="center">
    <a href="https://arxiv.org/pdf/2612.39466v2"><img src="https://img.shields.io/badge/arXiv-2612.39466-b31b1b.svg" alt="arXiv"></a>
    <img src="https://img.shields.io/badge/Python-3.11+-green" alt="Python 3.11+">
    <img src="https://img.shields.io/badge/PyTorch-2.5+-orange" alt="PyTorch 2.5+">
</div>
</div>

## :new: Updates

- [12/2026] :fire: Code for **StreamingReTAKE** (Qwen3-VL-8B) released, including the streaming inference framework, 2-FPS benchmark evaluation (OVO-Bench and StreamingBench), wall-clock-paced real-time efficiency profiling, and motivation analysis scripts. arXiv version released.

## :rocket: StreamingReTAKE

StreamingReTAKE is a training-free, strictly bounded-memory streaming video understanding framework designed for continuous causal video streams before any question arrives. Rather than compressing frames uniformly or evicting KV caches greedily at arrival, StreamingReTAKE coordinates causal visual-token admission, delayed joint KV retention, and non-destructive question-conditioned retrieval across the full token lifecycle.

## :wrench: Requirements

- Python $\ge 3.11$
- CUDA 12.x with `ffmpeg` / `ffprobe` available in `PATH`
- NVIDIA GPU with $\ge 24$ GB VRAM (4 $\times$ A100 / H100 / A800 recommended; most experiments were conducted on NVIDIA H100 GPUs)

All Python dependencies are listed in `requirements.txt`. Install with:

```bash
pip install -r requirements.txt
pip install -e .
```

## :file_folder: Data Preparation

Annotation JSON and CSV files are included under `data/`. Download the benchmark videos and arrange them as follows:

```text
data/
├── OVO-Bench/
│   ├── data/
│   │   └── ovo_bench_new.json
│   └── chunked_videos/
└── StreamingBench/
    ├── streamingbench_realtime.json
    ├── StreamingBench/
    │   ├── Real_Time_Visual_Understanding.csv
    │   ├── Contextual_Understanding.csv
    │   └── Sequential_Question_Answering.csv
    └── videos/
        └── Real-Time Visual Understanding/
```

## :video_game: Running

### Benchmark Evaluation (Qwen3-VL-8B, 2 FPS)

```bash
# OVO-Bench (Real-Time)
MODEL=Qwen/Qwen3-VL-8B-Instruct \
OVO_ROOT=data/OVO-Bench \
GPU_IDS=0,1,2,3 \
bash scripts/eval/run_ovo_realtime.sh

# OVO-Bench (Backward Tracing)
MODEL=Qwen/Qwen3-VL-8B-Instruct \
OVO_ROOT=data/OVO-Bench \
GPU_IDS=0,1,2,3 \
bash scripts/eval/run_ovo_backward.sh

# StreamingBench (Real-Time Visual Understanding)
MODEL=Qwen/Qwen3-VL-8B-Instruct \
STREAMINGBENCH_ROOT=data/StreamingBench \
GPU_IDS=0,1,2,3 \
bash scripts/eval/run_streamingbench.sh
```

### Real-Time Efficiency Profiling (2 FPS)

```bash
MODEL=<path/to/checkpoint> \
STREAMINGBENCH_ROOT=data/StreamingBench \
GPU_IDS=0,1,2,3 \
bash scripts/efficiency/run_paced_2fps.sh
```

Additional audit and plotting utilities are provided under `scripts/efficiency/`:
- `analyze_paced_2fps.py` — deadline hit rate, frame latency, and backlog summary
- `analyze_stage_profile.py` — per-stage timing and TTFT breakdown
- `plot_paced_2fps.py` — latency and backlog trajectory plots
- `monitor_nvidia_smi.py` — GPU utilization and VRAM telemetry logger

### Motivation Analysis

```bash
# 32-video Write / Retain / Read lifecycle analysis
MODEL=<path/to/checkpoint> \
STREAMINGBENCH_ROOT=data/StreamingBench \
VIDEOMME_ROOT=<path/to/Video-MME> \
bash scripts/motivation/run_preliminary_32videos.sh

# 240-video visual-change concentration analysis
MODEL=<path/to/checkpoint> \
BENCHMARK_ROOT=data \
bash scripts/motivation/run_change_concentration_240.sh
```

Aggregation and figure scripts are located under `scripts/motivation/`:
- `analyze_progressive_information.py`
- `analyze_behavioral_read.py`
- `analyze_behavioral_read_budget.py`
- `compose_preliminary_final_figure.py`

## :bar_chart: Outputs

Results and logs are written under `outputs/`:

```text
outputs/
├── ovo_realtime_2fps/
│   ├── logs/
│   ├── shard_00of08.json ... shard_07of08.json
│   └── score.txt
├── ovo_backward_2fps/
│   ├── logs/
│   ├── shard_00of08.json ... shard_07of08.json
│   └── score.txt
├── streamingbench_2fps/
│   ├── logs/
│   ├── shard_00of08.json ... shard_07of08.json
│   ├── score.json
│   └── score.txt
├── efficiency_paced_2fps/
│   ├── logs/
│   ├── paced_shard_00of04.json ... paced_shard_03of04.json
│   └── paced_shard_00of04_paced_trace.json ...
└── motivation/
    ├── unlabeled_video_manifest.json
    ├── progressive_<model_label>.json
    ├── behavioral_read_<model_label>.json
    └── change_concentration_240/
```

## :memo: Prompt Templates

Generic question-conditioned Read probing prompts for the motivation analysis are stored under `assets/`:

```text
assets/
└── motivation_query_prompts.json
```

Benchmark multiple-choice prompt formatting is defined in `src/streamingretake/ovo.py` (OVO-Bench) and `src/streamingretake/streamingbench.py` / `src/streamingretake/answer_prompt.py` (StreamingBench).
