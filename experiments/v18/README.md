# V18 · 镜像视角与解码成本对照

V18 沿用 V17 的冻结 DINOv3 编码器、257 个视觉 token、描述解码器、图文重排器和内容词预测头。以发布的 V17 权重重新生成全部 2,500 条验证预测，先核对 CSV 与 V17 记录的 SHA-256，再比较下列改动。[V17 成果](../v17/README.md) · [V18 预先固定的实验方案](protocol.md)

最终采用 **grounded**。2,500 张图的课程 MiniLM 平均相似度从 0.71073 升至 **0.71197**，其中 762 条描述发生变化，内容词 micro F1 从 0.57677 升至 0.57710。选择集的平均相似度从 0.71001 升至 0.71140，确认集从 0.71181 升至 0.71284。确认集配对增益的 95% bootstrap 区间为 −0.00323 至 +0.00527，尚不能判断对新图是否有稳定收益。[分数及区间](../../results/v18/scores.json) · [逐图配对分数](../../results/v18/validation_pairs.csv)

同机 CUDA、已缓存图像特征时，2,500 张验证图的候选生成和重排结果如下。每种配置计时一次，首次运行双视角方案还要对镜像图提取特征。[原始计时与预测摘要](../../results/v18/validation_manifest.json)

- **V17** 得分 0.71073，用时 82.0 秒。
- **lean** 得分 0.71073，用时 31.5 秒。这次验证的 2,500 条描述与 V17 逐字节相同。
- **view** 得分 0.71171，用时 93.0 秒。
- **grounded** 得分 0.71197，用时 94.2 秒。
- **fused** 得分 0.71043，用时 82.6 秒。

在改写的 762 条描述中，402 条相似度上升，360 条下降。以 `validation_00020` 为例，V18 给骑马场景补上了参考描述里的 “brown horse”，相似度从 0.764 升至 0.841，但两版都把女孩的绿衬衫写成了紫色。另一个例子是 `validation_00026`，V18 把参考描述里的 “white tank top” 泛化成 “white shirt”，并加上参考描述未提到的长椅，相似度从 0.919 降至 0.729。[V17 逐图描述](../../results/v18/validation_v17.csv) · [V18 逐图描述](../../results/v18/validation_grounded.csv)

## 四个候选

- **lean** 只运行束宽 24，沿用 V17 的重排、候选间内容词一致性和图像内容词分数，测量省略束宽 3 与 12 的影响。
- **view** 保留 V17 的候选句。在原图和水平镜像图上以相同前缀计算整句的长度归一化对数概率，把两者差值的一半加回 V17 原分数。含 `left` 或 `right` 的句子沿用原分数。
- **grounded** 沿用 `view` 的整句评分，同时平均两种视角的图像内容词分数。含方向词的候选继续使用原图证据。
- **fused** 将镜像图的 16×16 区域网格沿列反向排列，使其与原图对齐，再平均两组全图和区域特征。用融合后的 257 个 token 执行标准 V17 生成与重排。

镜像在 DINOv3 输入的像素上完成，沿用 V16-257 的 384×384 双三次缩放、归一化、去除存储 token 及 24×24 到 16×16 面积加权池化。在 CPU 的非对称合成图检查中，翻转包装器与读取实际镜像 PNG 的提取流程输出逐位相同。候选句评分与独立的逐前缀重算对照，最大绝对误差为 `8.15e-9`。[镜像特征](multiview.py) · [候选句评分](view_score.py)

在历史 1,500 张选择集上比较 V17 和四个候选，锁定分数最高者及文件摘要。仅当该候选在其余 1,000 张上与 V17 的配对平均差值大于零时才部署，否则保留 V17。此前多轮实验已使用整套验证数据，因此即使区间为正，也可能存在累计选模偏差。官方测试的 2,625 张图只用于锁定后的推理。[评分程序](evaluate.py)

## 获取模型与生成测试文件

在仓库根目录运行。准备 `AIAA2205Project/` 课程数据和 [V17 使用的依赖](../../AIAA2205-v16-Code/code/requirements-v16.txt)。V18 完整模型放在 `model/final_model.pt`，由 Git LFS 管理。以下命令分别核对已选配置的全部验证预测，并生成 `runs/v18-test/test_predictions.csv`。

```bash
git lfs pull
python experiments/v18/run.py verify --checkpoint model/final_model.pt --device cuda --run runs/v18-verify
python experiments/v18/run.py test --checkpoint model/final_model.pt --device cuda --run runs/v18-test
```

原图特征与镜像视角分别缓存在 `runs/v17-features/`、`runs/v18-features/`。首次运行需要从图像提取特征；比较运行时间时应区分图像特征提取和候选生成、重排。

另一次从空缓存开始复跑全部 2,500 张验证图，原图和镜像特征提取分别用时 32.1 秒和 30.6 秒，候选生成与重排用时 78.5 秒，最终 CSV 与锁定文件逐字节相同。[空缓存复跑记录](../../results/v18/cold_verify_manifest.json)

完整模型为 197,287,201 字节，SHA-256 为 `48768921d3f66f579fddead5c48fb4eb25f0c4ea82da162e281b91ad1e9aa86a`。从 V17 独立组装生成的文件摘要与发布模型相同。[验证集复跑记录](../../results/v18/verify_manifest.json) · [测试集推理记录](../../results/v18/test_manifest.json) · [测试预测 CSV](../../results/v18/test_predictions.csv)

## 使用 V17 原权重重建

从 [V17 提交 `1a532bd`](https://github.com/jchen-tech/AIAA_Final_Project/tree/1a532bd) 获取 LFS 实体文件 `model/final_model.pt`，或使用已保留的同一份原始权重。其 SHA-256 为 `2ba9c1ec3c2d77e7512e06edf66a2c965d187e78177223aae48d090095723e58`。将文件另存为 `runs/v17-original/model/final_model.pt`，再执行下面的命令，用本轮锁定的 `upgrade.json` 组装完整模型。

```bash
python experiments/v18/package.py --assemble --source runs/v17-original/model/final_model.pt --results results/v18 --output runs/v18-rebuilt/model/final_model.pt
python experiments/v18/run.py verify --checkpoint runs/v18-rebuilt/model/final_model.pt --device cuda --run runs/v18-rebuilt/verify
```

如需复跑五项对照，使用同一份 V17 原权重。评分命令需要课程验证标签和课程随附的 MiniLM 文件。

```bash
python experiments/v18/run.py validation --checkpoint runs/v17-original/model/final_model.pt --run runs/v18
python experiments/v18/evaluate.py --pred-dir runs/v18 --out runs/v18-evaluation
```
