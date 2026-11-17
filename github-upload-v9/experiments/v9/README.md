# V9 · 固定视觉特征的解码器对照

V9 保留冻结的 DINOv2-Base 图像编码器。每张图使用 65 个视觉 token，特征宽度为 768。共享 V6 模型作为 Base，另用相同的视觉特征、词表、训练轮数和批次顺序训练 GRU 对照组与小型 Transformer。两组解码器均使用 12,000 张训练图，训练 16 轮。图像短语探针单独评估，未参与解码。

## AutoDL 验证结果

| 模型 | 2,500 张 MiniLM | 关键词 Micro F1 | 1,000 张确认子集 MiniLM |
| --- | ---: | ---: | ---: |
| Base | 0.67455 | 0.53203 | 0.66963 |
| GRU 对照组 | 0.67129 | 0.53453 | 0.67254 |
| Transformer | **0.67743** | **0.54028** | **0.67786** |

Transformer 相比同批 Base 的 MiniLM 提升为 0.00288，配对 bootstrap 95% 置信区间为 [−0.00371, 0.00936]。关键词 F1 提高 0.83 个百分点，召回率从 51.00% 提高到 52.40%，命中关键词由 6,782 增至 6,968。更早版本约 0.65 的分数属于历史记录，比较本次改动时应以同批 Base 的 0.67455 为准。

确认子集来自上述 2,500 张验证图。其 MiniLM 提升为 0.00823，95% 置信区间为 [−0.00228, 0.01898]。Transformer 有最高点估计，MiniLM 提升仍待独立确认。课程数据提供正式 Test 图像，但本地没有对应参考描述，正式分数待课程评测。关键词精确匹配也不足以判断句子是否准确描述物体间关系。

[验证分数摘要](results/validation-summary.json) 依据 AutoDL 日志中贴出的结果整理。

## 复现和正式测试推理

在仓库根目录执行以下命令。准备课程目录 `AIAA2205Project`、共享 V6 的解码器导出 `v9-base-decoder.pt`，以及包含 `config.json` 和 `model.safetensors` 的本地 DINOv2-Base 目录。命令中的编码器路径对应本次 AutoDL 实例的存放位置。

```bash
python -m pip install -r experiments/v9/code/requirements.txt
python -u experiments/v9/code/run_v9_grounding.py both --device cuda \
  --data AIAA2205Project --checkpoint v9-base-decoder.pt \
  --encoder /root/autodl-tmp/dinov2-base \
  --run runs/v9-base --feature-dir runs/v9-base-features \
  --epochs 16 --resume-decoders
```

权重对应 [DINOv2-Base 固定版本](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415)。运行目录保存完整模型、验证分数与逐图预测。已有完整 `transformer.pt` 时，可以直接用它推理课程 Test：

```bash
python -u experiments/v9/code/run_v9_grounding.py test --device cuda \
  --data AIAA2205Project --checkpoint runs/v9-base/transformer.pt \
  --run runs/v9-base
```

输出为 `runs/v9-base/test_predictions.csv`，用于提交课程评测。

提交 GitHub 的内容为本目录内的 README、源码、依赖和验证摘要。课程数据、模型权重和缓存留在运行环境；共享给队友的完整检查点可通过项目团队的文件渠道单独交付。
