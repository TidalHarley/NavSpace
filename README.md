# [ICRA 2026] NavSpace: How Navigation Agents Follow Spatial Intelligence Instructions

![NavSpace overview](frontpage.png)

## Paper & Project Website

- **ArXiv (paper):** [NavSpace — How Navigation Agents Follow Spatial Intelligence Instructions](https://arxiv.org/abs/2510.08173)
- **Project website:** [https://navspace.github.io/](https://navspace.github.io/)
- **SNav-7b model weights:** [https://huggingface.co/TidalYang/SNav-7B]


## 🏔️ Climb the Mountain of Spatial Intelligence in Navigation

![Climb the NavSpace Summit](mountain.png)


## 📰 News

**[2027-01-01]** GPT-6.3-Astra (`high`) achieves **48.06% / 50.48%** macro SR on all **1,228 NavSpace episodes** under the same two camera settings below, becoming the first model to cross the **50%** milestone.

| **224×224 · HFOV 120°** | **SR (%) ↑** | **NE (m) ↓** | **OS (%) ↑** | **768×448 · HFOV 150°** | **SR (%) ↑** | **NE (m) ↓** | **OS (%) ↑** |
|:---|---:|---:|---:|:---|---:|---:|---:|
| Environment State | 53.00 | 2.724 | 61.50 | Environment State | **57.50** | **2.414** | **66.00** |
| Space Structure | 33.50 | 2.866 | 51.50 | Space Structure | **37.50** | **2.763** | **55.00** |
| Precise Movement | **63.18** | **1.965** | **68.66** | Precise Movement | 59.20 | 2.250 | 64.68 |
| Viewpoint Shifting | 45.41 | 3.612 | 47.34 | Viewpoint Shifting | **48.79** | **3.213** | **50.72** |
| Vertical Perception | **43.27** | 4.218 | 50.00 | Vertical Perception | **43.27** | **4.022** | **51.92** |
| Spatial Relationship | 50.00 | 3.193 | 52.83 | Spatial Relationship | **56.60** | **3.007** | **58.96** |
| **Macro Average** | 48.06 | 3.096 | 55.30 | **Macro Average** | **50.48** | **2.945** | **57.88** |

**[2027-01-01]** GPT-6.2-Sol (`high`) achieves **42.84% / 45.66%** macro SR on all **1,228 NavSpace episodes** under the same two camera settings below.

| **224×224 · HFOV 120°** | **SR (%) ↑** | **NE (m) ↓** | **OS (%) ↑** | **768×448 · HFOV 150°** | **SR (%) ↑** | **NE (m) ↓** | **OS (%) ↑** |
|:---|---:|---:|---:|:---|---:|---:|---:|
| Environment State | 46.50 | 2.960 | 54.50 | Environment State | **50.00** | **2.874** | **58.00** |
| Space Structure | 32.00 | 3.138 | 47.50 | Space Structure | **33.50** | **2.984** | **50.00** |
| Precise Movement | **66.17** | **1.763** | **71.14** | Precise Movement | 63.68 | 1.913 | 68.66 |
| Viewpoint Shifting | 37.68 | 4.043 | 39.13 | Viewpoint Shifting | **43.96** | **3.658** | **45.89** |
| Vertical Perception | 33.17 | 4.999 | 39.42 | Vertical Perception | **38.46** | **4.496** | **45.19** |
| Spatial Relationship | 41.51 | 3.913 | 43.40 | Spatial Relationship | **44.34** | **3.659** | **45.75** |
| **Macro Average** | 42.84 | 3.469 | 49.18 | **Macro Average** | **45.66** | **3.264** | **52.25** |

**[2026-10-22]** GPT-6.1-Sol (`high`) achieves **30.83% / 35.27%** macro SR on all **1,228 NavSpace episodes** under the two camera settings below.

| **224×224 · HFOV 120°** | **SR (%) ↑** | **NE (m) ↓** | **OS (%) ↑** | **768×448 · HFOV 150°** | **SR (%) ↑** | **NE (m) ↓** | **OS (%) ↑** |
|:---|---:|---:|---:|:---|---:|---:|---:|
| Environment State | 36.50 | 3.489 | 44.50 | Environment State | **44.00** | **3.050** | **51.00** |
| Space Structure | 20.00 | 3.816 | 36.50 | Space Structure | **21.50** | **3.436** | **39.00** |
| Precise Movement | **43.78** | **2.929** | **48.76** | Precise Movement | 42.79 | 2.991 | 47.76 |
| Viewpoint Shifting | 32.37 | 4.275 | 33.82 | Viewpoint Shifting | **38.16** | **4.118** | **40.10** |
| Vertical Perception | 24.04 | 5.651 | 28.37 | Vertical Perception | **30.29** | **4.994** | **35.10** |
| Spatial Relationship | 28.30 | 4.751 | 28.30 | Spatial Relationship | **34.91** | **4.415** | **35.38** |
| **Macro Average** | 30.83 | 4.152 | 36.71 | **Macro Average** | **35.27** | **3.834** | **41.39** |

**Shared settings:** `reasoning.effort=high`, `max_steps=500`, up to 64 history frames, and we use the the original prompt that opensourced in repo. <br>
**Budget audit:** No episode in either run reached the 500-action limit, and no output-token truncation was observed in the saved final-attempt API responses. <br>
**Findings:** It turns out that frontier MLLMs like GPT-6.1-sol have remarkable instruction-following abilities, so they perform well on Precise Movement category, but they still lack abilities in terms of Spatial Intelligence.


## Highlights

- NavSpace is the **first benchmark** for evaluating spatial intelligence in embodied navigation
- We manually collect 6 task categories and 1,228 trajectory-instruction pairs
- We comprehensively evaluate 22 navigation agents
- We propose a strong baseline model, **SNav**, validated on both NavSpace and real robot tests. **SNav** achieves **SoTA** in all validations.
- All codes, including the two-stage training recipes and SoTA model SNav are opensourced.

---

## ✨ What is NavSpace?

Instruction-following navigation is a key step toward embodied intelligence. Existing
benchmarks mainly focus on semantic understanding but overlook a systematic evaluation of
**spatial perception and reasoning**. NavSpace fills this gap with **six task categories**
and **1,228 trajectory-instruction pairs**, and evaluates multimodal large language models,
local navigation models, and the proposed SNav baseline on the same benchmark.

This repository contains:

- 📊 **Benchmark data** — all six NavSpace subtasks (`NavSpace-Datasets/`).
- 🧪 **Evaluation suite** — LLM API / SNav / StreamVLN routes with a unified result format.
- ✏️ **Annotation pipeline** — Flask + Habitat-Sim web UI for collecting new trajectories.
- 🎓 **SNav training** — paper training chain under [`snav_training/`](snav_training/)
  (Stage A VLN-mix → Stage B aug_mix+manual98), plus Habitat renderers and a baseline
  Stage-1 trainer. Data-augmentation scripts live in [`data_augmentation/`](data_augmentation/).
- 🧾 **Stage-B episode release** — [`snav_training/stage_b/stage_b_episodes.json`](snav_training/stage_b/)
  lists all 1,676 Stage-B episodes in R2R-CE format with baked-in geometry and the
  final trained instructions, so you can re-render the exact 80,210-row training
  set from your own MP3D copy. **Rendered frames are not shipped** (they are MP3D
  derivatives); scenes, VLN-CE / LLaVA assets and SNav weights are downloaded
  separately.

### Quantitively Results on NavSpace Benchmark

![Qualitative rollouts on the six NavSpace subtasks](visualizations.png)

### Qualitative visualizations

The figure below shows typical agent rollouts on the six NavSpace subtasks — each column
is a different spatial-intelligence skill (environment state, space structure, precise
movement, viewpoint shifting, vertical perception, spatial relationship).

![Qualitative rollouts on the six NavSpace subtasks](visualization.png)

### SNav fine-tuning pipeline

![SNav fine-tuning pipeline](snav-finetune.png)

SNav is fine-tuned from **LLaVA-Video-7B-Qwen2** (+ SigLIP) in two CorrectNav-style SFT stages:

1. **Stage A — VLN-mix** — collect/build under `snav_training/stage_a/`
   (`prepare_stage_a_data.sh`), then `launch_vln_mix_stage_a.sh`
   (nav-only YAML by default; full paper mix + LLaVA-OE optional).
2. **Stage B — paper final** (`launch_paper_sft_stage_b.sh`): `aug_mix` + `manual_98`
   (hist=8, future=6).

Launch commands and layout: [`snav_training/README.md`](snav_training/README.md).  
Augmentation pipelines that produce Stage-B images: [`data_augmentation/`](data_augmentation/).

> **Note on data.** Rendered frames are **not** shipped, because every Stage-B
> frame is an MP3D derivative and Matterport3D's Terms of Use are signed per
> user. What *is* shipped is enough to regenerate them.
>
> **Stage A** — download MP3D + R2R-CE + RxR-CE, then
> `bash snav_training/scripts/prepare_stage_a_data.sh`.
>
> **Stage B** — re-render the released episode list, then build the training JSON:
>
> ```bash
> python snav_training/scripts/render_stage_b.py \
>   --episodes snav_training/stage_b/stage_b_episodes.json \
>   --scenes-root /path/to/mp3d --out-root snav_data
> python snav_training/scripts/build_hist8_future6.py \
>   --aug-root snav_data/aug_mix --manual-root snav_data/manual_98 \
>   --out-dir train_data
> ```
>
> This reproduces the paper's 80,210 training rows; frames and action labels are
> byte-identical to ours for the `follower` and `replay` splits. Details and the
> one exception (`precise_movement`, a fresh seeded draw) are in
> [`snav_training/stage_b/README.md`](snav_training/stage_b/README.md). To build a
> *new* augmented set rather than reproduce ours, use
> [`data_augmentation/`](data_augmentation/). LLaVA-Video OE JSONs (paper full
> Stage A) remain optional external assets.

---

## 🗺️ Navigate the repo


| Module                                       | Folder                                         | Docs                                                                                                     |
| -------------------------------------------- | ---------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| 🧪 Evaluation (LLM + SNav + StreamVLN)       | [evaluation/](evaluation/)                      | [中文文档](docs/evaluation.md) · [English](docs/evaluation_en.md)                                           |
| ✏️ Annotation pipeline (Flask + Habitat-Sim) | [annotation_pipeline/](annotation_pipeline/) | [docs/annotation.md](docs/annotation.md) *(中英双语: CN&EN Bilingual)*                                      |
| 🎓 SNav training (paper + baseline)          | [snav_training/](snav_training/)              | [snav_training/README.md](snav_training/README.md) · [docs/training.md](docs/training.md) *(legacy baseline notes)* |
| 🧩 Data augmentation (Stage B images)        | [data_augmentation/](data_augmentation/)      | [data_augmentation/README.md](data_augmentation/README.md)                                               |
| 📦 Benchmark data                            | [NavSpace-Datasets/](NavSpace-Datasets/)       | built into [docs/evaluation.md](docs/evaluation.md)                                                      |
| 🧰 Utilities                                 | [tools/](tools/)                              | built into [docs/evaluation.md](docs/evaluation.md) §0, §6                                                |


Jump straight to a module:

- **[Evaluation Guide (中文)](docs/evaluation.md)** — deploy Habitat-Sim / HM3D, run LLM / SNav / StreamVLN, merge shard results.
- **[Evaluation Guide (English)](docs/evaluation_en.md)** — complete English translation of the above.
- **[Annotation Pipeline Guide](docs/annotation.md)** — deploy the web UI, the 200-step familiarization gate, output JSON format.
- **[SNav Training (paper chain)](snav_training/README.md)** — Stage A / Stage B launchers, hist8 JSON builder, render entrypoints.

---

## 📂 Repository layout

```text
NavSpace/
├── frontpage.png               # README hero figure
├── visualization.png           # qualitative rollouts figure
├── snav-finetune.png           # SNav pipeline figure
├── NavSpace-Datasets/          # benchmark data for the 6 subtasks
├── evaluation/                 # unified evaluation suite (LLM / SNav / StreamVLN)
├── annotation_pipeline/        # Flask + Habitat-Sim web UI for annotation
├── snav_training/              # paper SFT (snav_llava) + render + baseline Stage-1
│   └── stage_b/                # Stage-B episode release (R2R-CE JSON, re-renderable)
├── data_augmentation/          # Stage-B aug pipelines (build a new set)
├── tools/                      # smoke_test / merge_results / llm_client / ...
├── docs/
│   ├── evaluation.md           # 中文评测指南
│   ├── evaluation_en.md        # English evaluation guide
│   ├── annotation.md           # Bilingual Annotation pipeline guide
│   └── training.md             # older Stage-1 baseline notes (see snav_training/README.md)
├── gpt_eval.py                 # legacy wrapper -> evaluation/run_llm_eval
├── run_annotation_server.sh    # cd to repo root + start Flask annotation UI
├── el.sh                       # 8-way shard launcher
├── requirements-base.txt         # base deps
├── requirements-llm.txt          # LLM route deps
├── requirements-local-model.txt  # local-model route deps
└── requirements-annotation.txt   # annotation web UI deps (Flask + SocketIO)
```

---

## 📊 Benchmark at a glance

The NavSpace dataset contains VLN-style trajectories for six subtasks (1,228 episodes total):


| Environment State | Space Structure | Precise Movement | Viewpoint Shifting | Vertical Perception | Spatial Relationship | **Total** |
| ----------------- | --------------- | ---------------- | ------------------ | ------------------- | -------------------- | --------- |
| 200               | 200             | 201              | 207                | 208                 | 212                  | **1,228** |


Each subfolder under `NavSpace-Datasets/` ships three JSON flavours:

1. `*_vln.json` — **standard VLN format** (coordinates / instruction / goal / path). This is what the evaluation scripts in this repository consume.
2. `*_action.json` — ground-truth action sequences aligned with `*_vln.json`.
3. `*_with_tokens.json` — pre-tokenized format for lightweight navigation models.

### Action space


| Action                  | Effect                    |
| ----------------------- | ------------------------- |
| `forward`               | move 0.25 m straight      |
| `left` / `right`        | rotate 30° left / right   |
| `look-up` / `look-down` | tilt camera up / down 30° |
| `backward`              | move 0.25 m backward      |
| `stop`                  | end of trajectory         |


---

## 🚀 Quick start

```bash
# 1. Clone / download and enter the repo
cd NavSpace

# 2. (Optional) offline sanity check — no Habitat-Sim / HM3D / API key needed
python tools/smoke_test.py

# 3. Validate the shipped benchmark data
python NavSpace-Datasets/validate_dataset_integrity.py

# 4. After installing habitat-sim + downloading HM3D, run one LLM evaluation
export OPENAI_API_KEY=sk-xxxxx
python evaluation/run_llm_eval.py \
  --profile gemini-pro \
  --task environment_state \
  --hm3d-base-path /path/to/hm3d_v0.2
```

For SNav local-model eval (after you have a checkpoint + SigLIP + HM3D):

```bash
python evaluation/eval_snav.py \
  --model-path /path/to/SNav-7B \
  --vision-tower-path /path/to/siglip-so400m-patch14-384 \
  --hm3d-base-path /path/to/hm3d_v0.2 \
  --task environment_state
```

For everything else — provider selection, API keys, StreamVLN setup, parallel sharding,
result merging and offline verification — open the **[Evaluation Guide](docs/evaluation.md)**.  
For training: **[snav_training/README.md](snav_training/README.md)**.

---

## 📦 Dependencies

Dependency files are split by usage so you only install what you need:

- `requirements-base.txt` — common runtime dependencies.
- `requirements-llm.txt` — LLM API clients (OpenAI-compatible + Zhipu).
- `requirements-local-model.txt` — local-model route (torch / transformers / decord / ...).
- `requirements-annotation.txt` — Flask + Flask-SocketIO web UI for the annotation pipeline.
- `snav_training/requirements_paper.txt` — **reference freeze** from an internal training host
  (includes private pins). Prefer installing `deepspeed`, `accelerate`, `transformers`, and
  optionally `flash-attn` into a CUDA-matched env; see [`snav_training/README.md`](snav_training/README.md).

`habitat-sim` / `habitat-lab` and the HM3D / MP3D / R2R-CE / RxR-CE assets still have to be
installed separately per your platform and CUDA version — see
[§1 of the Evaluation Guide](docs/evaluation.md#1-部署指南三类评测通用) and the training README.

---

## 🗺️ Roadmap

- [x] Public benchmark data for all six subtasks.
- [x] Unified evaluation suite (LLM / SNav / StreamVLN).
- [x] Annotation pipeline with a 200-step familiarization gate.
- [x] Offline verification (`tools/smoke_test.py`, `--dry-run`).
- [x] SNav paper training entrypoints (`snav_training/`: Stage A/B launchers + `snav_llava`).
- [x] Stage A VLN-mix **nav data builders** (`snav_training/stage_a/` + `prepare_stage_a_data.sh`).
- [x] Data-augmentation scripts (`data_augmentation/`).
- [x] Stage-B episode release + one-command re-render (`snav_training/stage_b/`,
      `render_stage_b.py`) — reproduces the paper's 80,210 training rows.
- [ ] LLaVA-Video OE JSON packaging for the optional full Stage-A mix (external asset).
- [x] Pretrained SNav checkpoints ([Hugging Face](https://huggingface.co/TidalYang/SNav-7B)).

---

## 📎 Citation

```bibtex
@misc{yang2026navspacenavigationagentsfollow,
      title={NavSpace: How Navigation Agents Follow Spatial Intelligence Instructions}, 
      author={Haolin Yang and Yuxing Long and Zhuoyuan Yu and Zihan Yang and Minghan Wang and Jiapeng Xu and Yihan Wang and Ziyan Yu and Wenzhe Cai and Lei Kang and Hao Dong},
      year={2026},
      eprint={2510.08173},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2510.08173}, 
}
```

Paper: [https://arxiv.org/abs/2510.08173](https://arxiv.org/abs/2510.08173)  ·  Project website: [https://navspace.github.io/](https://navspace.github.io/)

---

## Star, cite & issues

If NavSpace is useful for your work, a **GitHub star** helps others discover the repo and keeps us motivated. If you use this benchmark or code in a paper or report, please **cite** the BibTeX entry above. Bug reports, feature ideas, and discussion are welcome—please open an **Issue** on GitHub so we can track and improve the project together.

---
