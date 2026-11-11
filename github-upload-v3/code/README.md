# AIAA 2205 image captioning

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
