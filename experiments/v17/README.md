# V17 · 在 DINOv3 V16-257 上改进描述生成

本轮基于队友在 `main` 提交 `1b3d47a` 上传的 **V16-257**。它用冻结的 DINOv3-Base 读取 384×384 图像，保留全图 token 和 16×16 个区域，再用两层视觉 Transformer、三层文本 Transformer 和图文重排器生成描述。[原始 token 数对照](../v16-token-ablation/README.md)报告该模型的 2,500 张验证图 MiniLM 平均余弦相似度为 **0.707295**。本轮使用的原始 `v16.pt` 为 **195,656,376 字节**，SHA-256 为 `6335310a91612612f8bd90f03ff66a62e7af6ff8f18865d046da15064d5a6e36`。

## 实测结果

在 RTX 5060 Laptop 上复验，同机 V16 为 **0.707007**，与队友报告相差 0.000288。固定束宽 3 和 12 启用缓存后，全部 2,500 条最终描述相同。扩大候选池至宽度 24 后为 **0.706389**。加入图像内容词证据的 V17 得到 **0.710727**，关键词 Micro F1 从 **0.571273** 提高到 **0.576772**。

V17 在全验证集上的 MiniLM 提升为 **0.003720**，逐图配对 bootstrap 95% 区间 **[0.001570, 0.005873]**。在已锁定模型后的 1,000 张确认图上，V16 为 0.709099，V17 为 0.711806，差值 **+0.002707**，区间 **[0.000074, 0.005407]**。下界接近零，且这些图曾参与历史选模。[逐项评分](../../results/v17/scores.json) · [逐图配对结果](../../results/v17/validation_pairs.csv)

在相同机器、相同 batch（8 张）上，基准的候选生成及重排用时 **176.0 秒**，相同束宽的缓存版 **29.7 秒**，最终 V17 **57.5 秒**。图像特征已提前提取，以上为单次全验证集耗时，V17 含两种宽池候选共用计算及输出的少量开销。完整模型为 **197,289,748 字节**。本机使用 PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、timm 1.0.31、Transformers 4.57.6。[计时记录](../../results/v17/validation_manifest.json)

## 做了哪些改变

- **缓存解码。** 同一批图像只运行一次视觉 Transformer；宽度 3、12 或 24 的搜索共用每层交叉注意力的图像键和值。文本自注意力每一步只计算新词，并随父束索引重排已生成前缀的缓存。可用相同束宽的原生 V16 作数值和计时对照，实际文本差异单独统计。
- **扩大候选池。** 原 V16 合并束宽 3 和 12 的结果。新候选再加入宽度 24，去重后保留 V16 的图文匹配权重 0.15、候选一致性权重 0.30。
- **引入图像支持的内容词。** 将全图向量与区域平均向量拼接，使用 12,000 条课程训练描述拟合多输出岭回归。词表仅保留在至少 12 张训练图的描述中出现的内容词。生成时估计每张图对这些词的额外支持，候选句内重复词只计一次。候选间标准化后的加分限制在 ±0.30。该实验冻结原 V16 的图像编码器、描述解码器和重排器。

先在固定的 1,500 张选择集上比较原 V16 和两项质量改动，保存各预测文件 SHA-256，再对剩余 1,000 张逐图配对评分。预先约定只有确认子集相对 V16 的平均差值大于零时才采用入选候选，同时报告配对 bootstrap 95% 区间。区间跨零意味着这批数据不能稳定区分两者。历史 V16 已用完整验证集选择检查点，故本次结果仍受反复使用同一验证集的影响。课程 MiniLM 只用于验证评分，最终 Test 只按锁定后的配置生成描述。[实验方案](protocol.md)

## 从共享权重运行

从升级文件重新组装后，在全部 2,500 张验证图上的预测 CSV 与选模输出逐字节相同。这个独立运行的候选生成和重排耗时为 **75.1 秒**，可与上文首次对照的 57.5 秒一起判断运行时间的波动。[重建验证记录](../../results/v17/verify_manifest.json)

完整模型通过 Git LFS 保存在 `model/final_model.pt`。克隆此分支后运行 `git lfs pull` 即可直接执行下方 `verify` 和 `test` 命令。也可以使用团队已有的 V16 权重和仓库中的小型升级文件重新组装。

在仓库根目录准备课程数据 `AIAA2205Project/` 和上面给出摘要的团队原始 `v16.pt`。下面命令以 `runs/v16-257/v16.pt` 为例。`results/v17/upgrade.pt` 保存所选配置与必要的新增权重；组装时会校验原始模型摘要并输出包含全部推理权重的 `model/final_model.pt`。

```bash
python -m pip install -r AIAA2205-v16-Code/code/requirements-v16.txt
python experiments/v17/run.py assemble --device cpu --checkpoint runs/v16-257/v16.pt --results results/v17 --output model/final_model.pt
python experiments/v17/run.py verify --device cuda --checkpoint model/final_model.pt --run runs/v17-verify
python experiments/v17/run.py test --device cuda --checkpoint model/final_model.pt --run runs/v17-test
```

依赖文件固定 `timm==1.0.31`。建议先安装与本机显卡匹配的 PyTorch 与 torchvision。`verify` 将重新生成的验证 CSV 与所选预测的摘要对照，`test` 输出 `runs/v17-test/test_predictions.csv`。为复验逐字节结果，请使用与记录一致的运行环境、`--image-batch` 和 `--decode-batch`；浮点实现和批大小可能改变接近并列的候选顺序。

## 复现实验与选模

```bash
python experiments/v17/run.py validation --device cuda --checkpoint runs/v16-257/v16.pt --run runs/v17-repeat --feature-dir runs/v17-repeat-features
python experiments/v17/evaluate.py --device cuda --pred-dir runs/v17-repeat --out runs/v17-repeat-results
python experiments/v17/run.py finalize --device cpu --checkpoint runs/v16-257/v16.pt --run runs/v17-repeat --results runs/v17-repeat-results --output runs/v17-repeat/model/final_model.pt
```

`validation` 输出四套逐图验证预测和解码耗时。`evaluate.py` 报告内容词 F1、MiniLM 余弦均值、按图配对的区间及缓存前后的文本差异。计时包含候选生成和重排，图像特征提取单独进行。训练缓存只保存全图与平均区域摘要，验证、测试的完整区域特征使用磁盘映射文件。[评分代码](evaluate.py)

`vendor/` 中仅保留三份需要单独指定的模块。`run_v15_dinov3.py` 和 `run_v16_relational.py` 来自 `AIAA2205-v16-257-Code.zip`，提供 16×16 网格面积加权池化和对应模型加载。`train_and_predict.py` 可在 Windows 和 POSIX 导入。其余 V16 模块直接复用仓库的 `AIAA2205-v16-Code/code/`。请保留该目录与 `experiments/v17/` 的相对位置。
