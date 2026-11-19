# V16 · 第十四版复验与共享编码器集成

用户提供了原始 `v14.pt` 后，本轮在同一台机器、同一评分程序下复验第十四版，并比较两个固定候选。完整结果、选择记录和逐图对照见 [results/v16](../../results/v16)，预先声明的方案见 [protocol.md](protocol.md)。

## 本机实测与选定结果

最终选中 **V16 重排集成**：在全部 2,500 张验证图上的 MiniLM 平均余弦相似度为 **0.69724047**。各方案使用相同图像和课程评分程序：

- V14 本机复验：**0.68558180**。
- V15 等权集成：**0.69066578**。
- V16 普通等权集成：**0.69111007**。
- V16 重排集成：**0.69724047**，关键词 Micro F1 为 **0.56261**；V14 复验的关键词 Micro F1 为 **0.54973**。

V14 原 AutoDL 汇总为 0.68574202，本机复验低约 0.00016022。两次运行有微小差异，尚未逐项归因；原始记录保留，以下增益统一相对于本机复验结果计算。V16 在全验证集上比 V14 高 **0.01165868**，配对 bootstrap 95% 区间为 **[0.00693119, 0.01633076]**。普通集成与重排集成的对照表明，组合两种解码器后，原有重排步骤仍能进一步提高本次点估计。[全量配对结果](../../results/v16/scores.json) · [普通集成对照](../../results/v16/plain_ensemble.json)

固定的 1,500 张选择集选中了重排集成，随后检查其余 1,000 张图。确认子集上，V16 为 **0.69299924**，比 V14 高 **0.00995555**，95% 区间为 **[0.00260841, 0.01753857]**；比 V15 高 **0.00375641**，区间为 **[−0.00396809, 0.01144933]**。后一项跨零，不能据此认定 V16 对 V15 有稳定提升。虽然全量 V16–V15 差值为 +0.00657471、区间为正，全量统计包含参与选模的 1,500 张图。这些历史划分已被重复使用，均不构成新的独立验证。[选择记录](../../results/v16/selection.json) · [确认结果](../../results/v16/confirmation.json) · [V15 对照](../../results/v16/v15_comparison.json)

本机从共享文件重建的 `runs/v16-rebuilt/model/final_model.pt` 为 **197,021,709 字节**，低于课程要求的 200,000,000 字节；共享的 [decoder.pt](../../results/v16/decoder.pt) 为 **23,785,542 字节**。共享文件包含两个解码器、视觉适配器和重排器，重建时补回经过摘要校验的公共冻结编码器。

已用导出后重建的模型重新生成全部 2,500 条验证预测，与选模时的 CSV **逐字节一致**。两路视觉输入的 18 项 CPU 解码检查和实际权重端点检查通过；摘要及文件大小见 [复现核验](../../results/v16/reproduction.json)。

已生成并检查 [正式 Test 预测](../../results/v16/test_predictions.csv)：2,625 个 ID 与课程 Test 图像完全匹配、没有重复 ID 或空描述。另提供 [验证预测](../../results/v16/validation_predictions.csv) 和 [本机 V14 复验预测](../../results/v16/validation_v14.csv)。Test 没有本地参考答案，未计算或宣称正式测试分数。

## 改动与约束

- V6 GRU 与 V14 使用完全相同的冻结 DINOv2-Base 权重和词表。运行前先规范化 Transformers 4.x/5.x 的注意力参数名，再校验张量摘要，避免误将不同编码器当成共享编码器。
- 两个解码器各占 50% 的下一词概率。GRU 接收原始 65 个视觉 token；V14 Transformer 接收视觉适配器输出的 65 个 token。适配后特征保留 FP32，与 V14 的验证和测试路径一致。
- 普通集成使用宽度 3 的束搜索。重排集成合并宽度 3 和 12 的候选，再使用 V14 原有的图文权重 0.15、候选一致性权重 0.60；没有重新搜索权重或拟合重排器。
- 本轮 V16 没有新增梯度训练。课程 MiniLM 只负责评分。模型生成不访问参考描述或测试答案。
- Windows 上修复 `fcntl` 导入问题；大特征缓存改成带来源校验的磁盘映射，减少内存占用。代码不会清理其他程序或修改系统内存设置。

V15 已使用过这批验证图，V6–V14 也反复使用过相同的 1,500/1,000 划分。因此确认子集不是新的独立留出集。配对 bootstrap 区间只衡量这批图像的抽样变化，不包含多轮选模偏差或训练种子波动。正式测试分数由课程方计算。

## 重建完整模型

运行目录为仓库根目录。保留 `experiments/v14`、`experiments/v15` 和 `experiments/v16` 的代码目录；V16 复用其中的解码器和工具。依赖见 [requirements](../v14/code/requirements.txt)。本次验证使用 PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、Transformers 4.57.6。

```bash
python experiments/v16/code/run_v16_shared.py assemble --device cpu --checkpoint results/v16/decoder.pt --encoder runs/v5-base-source --output model/final_model.pt
python experiments/v16/code/run_v16_shared.py test --device cuda --checkpoint model/final_model.pt --run runs/v16-test --image-batch 6 --decode-batch 8
```

`runs/v5-base-source` 是包含 `config.json` 和 `model.safetensors` 的本地 DINOv2-Base 目录。没有本地副本时，可省略 `--encoder`，脚本会下载固定版本 `f9e44c814b77203eaa57a6bdbbd535f21ede1415` 并校验权重摘要。组装后的完整 `model/final_model.pt` 才是课程模型文件；`decoder.pt` 是省略公共冻结编码器的共享文件。

测试输出在 `runs/v16-test/test_predictions.csv`。脚本要求全部 2,625 个唯一图像 ID 和非空描述。Test 模式只接受保存了选定配置的检查点。完整检查点写入时强制小于 200,000,000 字节。

复验已锁定模型的验证输出：

```bash
python experiments/v16/code/run_v16_shared.py validation --selected-only --device cuda --checkpoint model/final_model.pt --run runs/v16-recheck --image-batch 6 --decode-batch 8
```

## 复现本轮对照

最初比较使用用户的 V14 完整检查点和 V6 完整检查点。下面的运行、缓存和评分目录应是新的目录，以保留历史记录：

```bash
python experiments/v16/code/run_v16_shared.py validation --device cuda --checkpoint /path/to/v14.pt --gru /path/to/v6/final_model.pt --run runs/v16-repeat --feature-dir runs/v16-repeat-features --image-batch 6 --decode-batch 8
python code/validate_candidates.py select --baseline runs/v16-repeat/validation_v14.csv --candidate runs/v15/validation_ensemble.csv runs/v16-repeat/validation_ensemble.csv runs/v16-repeat/validation_reranked.csv --out runs/v16-repeat-eval
python code/validate_candidates.py confirm --baseline runs/v16-repeat/validation_v14.csv --comparison runs/v15/validation_ensemble.csv --out runs/v16-repeat-eval
```

只有选中本次 V16 候选时才使用下面的锁定与导出命令；若选中 V15，沿用 [V15 的模型和流程](../v15/README.md)。选择会在确认前写入预测文件摘要，锁定时再次核对模型与预测的对应关系。

```bash
python experiments/v16/code/run_v16_shared.py finalize --device cpu --checkpoint runs/v16-repeat/candidate.pt --run runs/v16-repeat --selection runs/v16-repeat-eval/selection.json --output runs/v16-repeat/selected.pt
python experiments/v16/code/run_v16_shared.py export --device cpu --checkpoint runs/v16-repeat/selected.pt --output runs/v16-repeat/decoder.pt
```

原始 V14 权重 SHA-256：`b505d48d62fe23b4412be80044e39fce303768026e19db360a79c41c0f290dd7`。原 ZIP 与汇总分数保留，Windows 和参数命名兼容修复记录见 [V14 审查](../v14/AUDIT.md)。
