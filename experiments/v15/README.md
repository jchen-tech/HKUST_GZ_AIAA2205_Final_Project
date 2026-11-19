# V15 · 共享视觉编码器的双解码器集成

V15 在本机完整的 2,500 张验证图上得到 **0.690666**，同批 V6 GRU 为 **0.675009**，本轮新训练的 Transformer 为 **0.676779**。两个解码器共用冻结的 DINOv2-Base 图像编码器和课程训练词表，每生成一个词时，各占 50% 地平均下一词概率，再进行宽度为 3 的束搜索。完整模型约 **192.50 MB**，包含全部编码器与两个解码器权重，低于课程的 200,000,000 字节限制。

## 实测结果与解释

- **全验证集，对比 V6：** MiniLM 增加 0.015657，逐图配对 bootstrap 95% 区间为 [0.010581, 0.020776]；内容词 Micro F1 从 0.532517 提高到 0.556554。
- **全验证集，对比新 Transformer：** MiniLM 增加 0.013887，95% 区间为 [0.008826, 0.018924]。Transformer 单独替换 GRU 的收益较小，两者共同生成的收益更明显。
- **1,000 张确认子集：** V15 为 0.689243，V6 为 0.670619；差值 0.018624，95% 区间为 [0.010145, 0.026821]。对比新 Transformer，差值为 0.012798，区间为 [0.004725, 0.020525]。
- **与队友 V14 的关系：** V14 包内报告为 0.685742，V15 点估计高约 0.004924。V15 初次评分时尚无 V14 权重，因此当时没有配对比较；用户随后提供了权重，复验及后续比较见 [V16 记录](../v16/protocol.md)。

本轮在评分前固定了训练 16 轮、随机种子 2026 和 50:50 集成，不搜索集成权重或训练轮数。先在既有的 1,500 张选择子集上比较 V6、Transformer 和集成，保存所选预测的 SHA-256，再使用另外 1,000 张进行确认。**这一划分在历史版本中已反复使用，不是新的独立留出集**；它不能消除累计验证过拟合。上述区间只描述固定模型下的图像抽样差异，不包含不同训练随机种子的波动，正式测试成绩仍由课程评测给出。

V14 的 oracle 候选分数 0.817799 使用参考答案逐图挑选最佳句子，只是候选池诊断上限，不能作为实际可部署模型的成绩。

证据：[预先固定的实验方案](protocol.md)、[选择结果](../../results/v15/selection.json)、[确认结果](../../results/v15/confirmation.json)、[对比 V6](../../results/v15/scores.json)、[对比 Transformer](../../results/v15/transformer_comparison.json)、[逐图分数](../../results/v15/validation_pairs.csv)。

## 训练范围与模型结构

- 图像编码器沿用 V6：冻结 DINOv2-Base，输入 336×336，输出 1 个全图 token 和 8×8 个区域 token，各为 768 维。半精度保存编码器权重，推理加载方式与本轮验证保持一致。
- GRU 使用原 V6 权重。新 Transformer 从头训练，为 2 层、隐藏宽度 256、4 个注意力头；使用全部 12,000 张课程训练图及描述，训练 16 轮，批大小 64，标签平滑 0.04，AdamW 学习率从 0.001 余弦衰减到 0.00022。
- 两个解码器使用同一个词表和相同的生成前缀。集成平均的是各自 softmax 后的**概率**，不是原始 logits，也不是生成完两句后再按参考答案选句。
- 课程 MiniLM **仅用于验证评分与选模**，不参与训练、特征提取或正式推理。没有使用预训练文本解码器、外部图文标注或测试答案。

实现见 [ensemble_decoder.py](code/ensemble_decoder.py) 和 [run_v15_ensemble.py](code/run_v15_ensemble.py)。脚本复用仓库内的 `experiments/v14/code/`，请保留这两个版本的源码目录。

## 直接重建模型并生成测试预测

在仓库根目录执行。需要课程数据目录 `AIAA2205Project/`、[共享解码器导出](../../results/v15/decoder.pt)，以及本地 DINOv2-Base 的 `config.json` 和 `model.safetensors`。本次本地编码器目录为 `runs/v5-base-source/`；换机器时替换该路径。固定上游版本为 [`f9e44c814b77203eaa57a6bdbbd535f21ede1415`](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415)，组装时会校验编码器 SHA-256。

本次使用 Python 环境内的 PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128 和 Transformers 4.57.6。请先安装适合本机 GPU 的 PyTorch；其余依赖见 [V14 requirements](../v14/code/requirements.txt)。复现此版建议固定 `transformers==4.57.6`，避免跨大版本的 DINO 参数名差异。

```bash
python experiments/v15/code/run_v15_ensemble.py assemble --device cpu --checkpoint results/v15/decoder.pt --encoder runs/v5-base-source --output model/final_model.pt
python experiments/v15/code/run_v15_ensemble.py test --device cuda --checkpoint model/final_model.pt --run runs/v15-test
```

输出为 `runs/v15-test/test_predictions.csv`，包含 `image_id,description` 两列。脚本要求正式 Test 的全部 2,625 个唯一 ID，拒绝空描述；只有已锁定验证选择的模型才能进入测试模式。没有 CUDA 时可改为 `--device cpu`，运行会更慢。

仓库保存了本轮 [验证预测](../../results/v15/validation_predictions.csv)。收到 V14 权重后的最终选择与正式测试文件见 [V16](../v16/README.md)。V15 导出需要与固定编码器组装后才是完整模型，不能将导出文件直接当作课程要求的完整 `model/final_model.pt` 提交。

## 从 V6 重新训练与确认

下面使用新的运行目录，保留本轮结果。特征缓存属于本机文件，包含输入 ID 和编码器摘要检查。重新训练结果可能因设备、依赖版本及浮点计算产生差异，应重新验证。

```bash
python experiments/v15/code/run_v15_ensemble.py train --device cuda --checkpoint results/v6/decoder.pt --encoder runs/v5-base-source --run runs/v15-retrain --feature-dir runs/v15-features --epochs 16 --batch 64
python experiments/v15/code/run_v15_ensemble.py validation --device cuda --checkpoint runs/v15-retrain/model/final_model.pt --run runs/v15-retrain --feature-dir runs/v15-features
python code/validate_candidates.py select --baseline runs/v15-retrain/validation_base.csv --candidate runs/v15-retrain/validation_transformer.csv runs/v15-retrain/validation_ensemble.csv --out runs/v15-retrain-eval
python code/validate_candidates.py confirm --baseline runs/v15-retrain/validation_base.csv --comparison runs/v15-retrain/validation_transformer.csv --out runs/v15-retrain-eval
```

`validation` 会同时写出三个系统的预测、耗时和含文件哈希的 manifest。选择脚本要求新的输出目录，防止覆盖已经锁定的选择。确认结果若不能支持替换旧模型，应保留旧模型，并如实记录本次候选结果。

确认采用所选候选后，锁定与导出命令如下；`finalize` 会核对模型、选择记录与预测文件的哈希是否对应。

```bash
python experiments/v15/code/run_v15_ensemble.py finalize --device cpu --checkpoint runs/v15-retrain/model/final_model.pt --run runs/v15-retrain --selection runs/v15-retrain-eval/selection.json --output runs/v15-retrain/model/selected_model.pt
python experiments/v15/code/run_v15_ensemble.py export --device cpu --checkpoint runs/v15-retrain/model/selected_model.pt --output runs/v15-retrain/decoder.pt
```

重新评分完整验证预测可使用根目录的 [score_validation.py](../../code/score_validation.py)。集成实现的 CPU 正确性检查见 [check_ensemble.py](code/check_ensemble.py)，覆盖混合概率与两个单模型端点等行为；推理入口也会检查权重为 0 或 1 时与对应单模型的生成结果一致。
