# AIAA 2205 image captioning

当前完整模型使用 V18 的双视角推理流程。[V18 模型下载、验证与推理](../experiments/v18/README.md) · [V17 历史运行说明](../experiments/v17/README.md)

## V6

以下命令从仓库根目录执行。本次使用 PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128 和 transformers 4.57.6。课程 ZIP 解压为 `AIAA2205Project/`。组装只需首次下载 [DINOv2-Base](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415)；脚本固定上游版本，并核验与仓库内解码器配对的编码器张量哈希。使用已有的官方权重和配置文件时，也可将 `--encoder` 指向本地目录。

```powershell
python code/dino_captioner.py assemble --encoder facebook/dinov2-base --checkpoint results/v6/decoder.pt --run runs/v6-shared
python code/dino_captioner.py validation --checkpoint runs/v6-shared/model/final_model.pt --run runs/v6-shared --image-batch 12
python code/score_validation.py --data AIAA2205Project --predictions runs/v6-shared/validation_predictions.csv --baseline validation-12.csv --keywords
python code/dino_captioner.py test --checkpoint runs/v6-shared/model/final_model.pt --run runs/v6-shared --image-batch 12
```

完整提交模型是组装后的 `model/final_model.pt`。解码器和编码器合并后，推理可以离线执行。仓库的 `results/v6/validation_predictions.csv` 与本机组装后复跑结果逐字节一致。测试推理对应的结果为 `results/v6/test_predictions.csv`。

从头训练时使用独立输出目录。本次对照沿用第四版的随机批次顺序、解码器 dropout 0.22、标签平滑 0.04 以及余弦学习率计划。冻结编码器先按 FP16 精度取整，再提取特征，使推理与训练阶段使用相同的权重。

```powershell
python code/dino_captioner.py train --encoder facebook/dinov2-base --image-size 336 --grid-size 8 --image-batch 12 --half-encoder-checkpoint --v4-shuffle --epochs 16 --run runs/v6-retrain
```

## Keyword experiment

从项目根目录在终端手动开始第五版训练。现有虚拟环境已包含依赖。首次运行会下载第四版使用的固定版本 DINOv2-Small。也可以用 `--encoder` 指向已有的本地编码器目录。

```sh
.venv/bin/python code/dino_captioner.py train --keywords --epochs 12 --run runs/dino-keywords
```

脚本自动选择 CUDA、Apple MPS 或 CPU。终端显示描述损失与内容词损失，第 4、8、12 轮保存完整检查点和验证预测。可以按 Ctrl+C 结束运行，已写出的检查点可直接推理。

用同一第五版检查点关闭加分，生成一份验证对照。默认加分的第 12 轮预测已在训练时写入 `runs/dino-keywords/validation-12.csv`。

```sh
.venv/bin/python code/dino_captioner.py validation --data AIAA2205Project \
  --checkpoint runs/dino-keywords/epoch-12.pt --keyword-bonus 0 --run runs/dino-keywords-off
```

用第四版原始验证 CSV 做配对比较。若下载目录名称不同，将 `--baseline` 改为实际路径。

```sh
.venv/bin/python code/score_validation.py --data AIAA2205Project --keywords \
  --predictions runs/dino-keywords/validation-12.csv \
  --baseline /Users/jiaxuan/Downloads/AIAA_Final_Project-main/results/v4/validation_predictions.csv \
  --json runs/dino-keywords/scores.json

.venv/bin/python code/score_validation.py --data AIAA2205Project --keywords \
  --predictions runs/dino-keywords/validation-12.csv \
  --baseline runs/dino-keywords-off/validation_predictions.csv \
  --json runs/dino-keywords/keyword-ablation.json
```

MiniLM 用于计算验证分数及选择检查点。内容词指标汇总每张图的精确匹配集合，检查加分是否在提高召回的同时保住精确率。测试集用于模型选定后的最终推理。

若要单独验证辅助训练的贡献，可在同一机器运行 `.venv/bin/python code/dino_captioner.py train --epochs 12 --run runs/dino-v4-control`，用同一轮次比较该对照和关闭加分的第五版。两次本地训练使用相同的图像处理、词表、批次顺序和学习率计划。

## Earlier models

Run these commands from the repository root. Use a Python version with wheels for PyTorch and TorchVision.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
export TORCH_HOME="$PWD/runs/torch-cache"
python code/dashboard.py --data AIAA2205Project --epochs 10
```

Open [the local dashboard](http://127.0.0.1:8765) and select **开始训练** when ready. The default dashboard uses `runs/restoration`. It trains a small image restoration CNN for two epochs, extracts frozen ResNet-18 spatial features, then trains the caption decoder for ten epochs. The first run downloads the ImageNet ResNet-18 weights unless they are already cached. The default batch size is 32, and the runtime automatically selects CUDA, Apple MPS, or CPU.

**停止训练** requests a graceful stop. During restoration or decoder training, the current batch can finish and the program saves a resumable checkpoint before exiting. The first weight download and each encoder batch can delay the stop. The dashboard continues from `resume.pt` when available. On resume in the caption stage, encoder features are extracted again. Keep the terminal open while training. Before starting a new run, use `--batch-size 16` if batch size 32 exceeds available memory. Resume an existing run with its original batch size.

The progress bar measures the current phase. The restoration pass appears under **加载编码器**, with its epoch and loss in the run log. The token counter counts decoder targets other than padding, including end-of-sentence tokens. CUDA utilization is sampled from NVIDIA device 0 when `nvidia-smi` is available. Otherwise the GPU panel shows PyTorch allocated memory on CUDA or MPS. The CPU path has no GPU reading.

## Restoration experiments

- `restoration` trains an RGB residual CNN using training patches with synthetic blur or noise. After freezing it, the captioner reads a 4 × 4 grid of ResNet-18 features, uses spatial attention in its GRU decoder, and decodes with beam width 3.
- `spatial` uses the same captioner, resizing, and decoding. It feeds resized images directly to ResNet-18. Run `python code/dashboard.py --architecture spatial --epochs 10` for the ablation in `runs/spatial`.
- `baseline` uses the original global ResNet-18 features and GRU. Run `python code/dashboard.py --architecture baseline` to work in `runs/baseline`.

Use `--run` for an independent experiment, `--restoration-epochs` to choose the restoration training length for a new run, and `--epochs` for the total number of caption epochs. The run writes `metrics.json` with token-averaged train and validation cross-entropy. Score generated validation captions with the course Notebook and compare `restoration` and `spatial` at matching epochs.

To inspect the image restoration of a validation sample after a caption checkpoint exists:

```sh
python code/train_and_predict.py preview --data AIAA2205Project \
  --run runs/restoration-preview --checkpoint runs/restoration/model/epoch-1.pt \
  --image-id validation_00001
```

This writes `input.png` and `restored.png` into `runs/restoration-preview`.

## Hierarchical experiment

From the project root, start the existing dashboard in hierarchical mode:

```sh
export TORCH_HOME="$PWD/runs/torch-cache"
.venv/bin/python code/dashboard.py --architecture hierarchical --epochs 4
```

Click **开始训练** when ready. This run writes to `runs/hierarchical`. The model fits S1 and S2 prototypes after restoration and feature extraction, then trains the caption decoder. S1 compares pooled channel means. S2 also uses pooled channel standard deviations and searches only under the selected S1. Both use a default cosine threshold of `0.85`.

The run writes `routing.json` before caption training. It includes S1/S2 assignment counts on training and validation, training group sizes, example image IDs, and frequent words from the training captions. An image can fall back to S1 or to the shared decoder. The saved caption checkpoint contains the frozen prototypes and the parameters for their vocabulary scores. Standard `validation`, `test`, and `preview` commands select the architecture from the checkpoint.

To compare thresholds, change one level and use a separate run directory. The original thresholds are loaded when a run resumes.

```sh
.venv/bin/python code/dashboard.py --architecture hierarchical --epochs 4 \
  --s1-threshold 0.75 --run runs/hierarchical-s1-075
```

Compare the generated captions with the restoration model at the same caption epoch using the course validation scorer. Keep the test split for final inference with the selected checkpoint.

## Command-line workflow

```sh
python code/train_and_predict.py train --data AIAA2205Project --run runs/baseline
```

This command trains the original baseline. To train the new model from the command line, pass `--architecture restoration --run runs/restoration`. An explicit resume uses `--resume`. At the end of each caption epoch, the full inference checkpoint is written to `model/epoch-N.pt` inside the run directory. After training, the last epoch produces `validation_predictions.csv`. Inference reads the architecture from the checkpoint. Use the separate validation scorer to compare checkpoints and select one based on the course metric:

```sh
python code/train_and_predict.py validation --data AIAA2205Project \
  --run runs/validation-epoch-1 --checkpoint runs/baseline/model/epoch-1.pt
```

After selecting the checkpoint on validation, copy it to the submission model directory as `final_model.pt` and generate test predictions with that exact checkpoint:

```sh
python code/train_and_predict.py test --data AIAA2205Project \
  --run path/to/Group_ID --checkpoint path/to/Group_ID/model/final_model.pt
```

Run test inference only after model selection. Use one process per run directory. Keep the course data, training logs and checkpoints in local directories. Use Git to share the scripts, instructions and measured experiment results.
