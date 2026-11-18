# V15 · DINOv3-Base 图像编码器实验

已完成 V100S 32 GB 云端训练与 2,500 张验证图评估，MiniLM 为 0.68685，目标 0.72 尚未达到。

使用 timm 发布的 DINOv3-Base LVD-1689M 图像编码器。沿用课程内训练的 V14 描述 Transformer 和图文重排器。DINOv3 输入 384×384，patch 大小 16，得到 24×24 个 patch，与 V14 的 DINOv2 336×336、patch 14 对应相同的原始 patch 数。跳过四个额外的存储 token，把区域平均池化到 8×8。

用课程训练图上的 V14 视觉特征作目标，拟合 LayerNorm 和线性映射层，并加描述监督。之后微调映射层与描述解码器。对照包括 V14 原始输出、V14 继续微调相同轮数、DINOv3 只拟合映射后的输出以及完整 V15。MiniLM 仅用于验证评分。所有完整检查点写入时执行小于 200,000,000 字节检查。

[编码器权重与模型说明](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m) · [Meta DINOv3 官方实现](https://github.com/facebookresearch/dinov3)

## 云端运行

在项目根目录准备课程数据和完整 V14 权重。安装项目依赖及 timm：

```bash
python -m pip install -r code/requirements.txt
python -m pip install 'timm==1.0.31'
mkdir -p runs/v15-encoder
curl -fL --retry 2 -o runs/v15-encoder/model.safetensors.part 'https://hf-mirror.com/timm/vit_base_patch16_dinov3.lvd1689m/resolve/main/model.safetensors' &&
mv runs/v15-encoder/model.safetensors.part runs/v15-encoder/model.safetensors
```

```bash
nohup python -u code/run_v15_dinov3.py compare --device cuda \
  --checkpoint runs/v14-autodl-results/v14.pt \
  --encoder-weights runs/v15-encoder/model.safetensors \
  --run runs/v15-dinov3 --align-epochs 8 --epochs 6 > v15.log 2>&1 &
tail -f v15.log
```

完整 V15 检查点保存新编码器、映射层、解码器和重排器。编码器以 FP16 权重保存，并在提取训练特征前应用同样的精度舍入。推理仅需保存的完整模型：

```bash
python -u code/run_v15_dinov3.py test --device cuda \
  --checkpoint runs/v15-dinov3/v15.pt --run runs/v15-test
```

输出为 `runs/v15-test/test_predictions.csv`。课程 Test 只在最终版本确定后用于推理。

## 云端实测

使用 12,000 张训练图拟合映射 8 轮，之后解码器微调 6 轮。保持 V14 的候选合并与重排权重设置。

| 同跑配置 | MiniLM | 关键词 Micro F1 | 关键词命中数 |
|---|---:|---:|---:|
| V14 | 0.68577 | 0.55006 | 7,068 |
| V14 同样继续训练 6 轮 | 0.68487 | 0.54888 | 7,057 |
| DINOv3 只拟合映射 | 0.66644 | 0.52596 | 6,771 |
| DINOv3 映射后微调解码器 | 0.68685 | 0.55110 | 7,091 |

V15 对 V14 的 MiniLM 差值为 +0.00109，配对 95% 区间为 [−0.00521, 0.00747]，对继续训练对照的差值为 +0.00198，区间 [−0.00434, 0.00814]。暂时保留两组模型供后续对照。原始编码器权重文件 SHA-256 保存在评分记录中。

完整检查点为 187,625,919 字节，包含全部推理权重。真实预训练权重已通过服务器小样本训练和全量运行检查，Mac 上的权重与逐图结果通过 SHA-256 校验。实测文件位于本地 `runs/v15-autodl-results/`。
