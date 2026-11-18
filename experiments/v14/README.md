# AIAA 2205 · V14 图文候选重排

V14 沿用 V13 普通微调的视觉编码器和 Transformer 解码器。每张图合并宽度为 3 和 12 的束搜索候选，平均保留 12.03 条不同描述。小型重排器综合解码分、图文匹配分和候选之间的内容词一致性来选句。重排器训练使用 12,000 张课程训练图及描述，训练 6 轮。负例包括视觉上相近的其他图的描述、错配描述和局部替换后的描述。

## 验证结果

| 系统 | MiniLM（2,500 张） | 关键词 Micro F1 | MiniLM（1,000 张确认子集） |
| --- | ---: | ---: | ---: |
| V13 原解码 | 0.68097 | 0.54234 | 0.67981 |
| 扩大候选，仅用解码分选句 | 0.68252 | 0.54367 | 0.68116 |
| V14 图文重排 | **0.68574** | **0.55012** | **0.68344** |

1,500 张验证图用于选择权重，另 1,000 张用于检查所选配置。图文匹配权重为 0.15，候选一致性权重为 0.60。全量 MiniLM 差值为 +0.00477，配对 bootstrap 95% 区间为 [0.00209, 0.00737]。确认子集差值为 +0.00362，区间为 [−0.00073, 0.00804]。本轮没有生成正式测试成绩。

[完整验证摘要](results/scores.json)也记录了逐图查看参考答案后选句得到的诊断上限 0.81780。该数值用于分析候选池，部署只使用生成模型与重排器。

## 代码记录

- [run_v14_selection.py](code/run_v14_selection.py) 实现候选合并、图文重排、选权重、验证与正式测试推理。
- [caption_reranker.py](code/caption_reranker.py) 支持 V13 的 768 维特征和 65 个视觉 token，兼容原有的模型调用。
- [run_v13_language.py](code/run_v13_language.py) 与随附模块提供 V13 解码器和视觉特征流水线。

## 在仓库根目录运行

准备课程目录 `AIAA2205Project/` 和 V13 普通微调的完整检查点 `sft.pt`。本次在 AutoDL 上用 Python 3.12、PyTorch 2.8.0（CUDA 12.8）、torchvision 0.23.0 和 Transformers 5.22.2 运行。请使用与你的 GPU 环境匹配的 PyTorch。

```bash
python -m pip install -r experiments/v14/code/requirements.txt
python -u experiments/v14/code/run_v14_selection.py compare --device cuda \
  --data AIAA2205Project --checkpoint /path/to/v13/sft.pt \
  --run runs/v14-selection --epochs 6 --width 12
```

验证结果和完整模型写入 `runs/v14-selection/`。团队已经备份这次训练的 `v14.pt`（188,959,646 字节），可单独分享。锁定正式提交版本后，运行下方命令生成 2,625 张课程测试图的描述：

```bash
python -u experiments/v14/code/run_v14_selection.py test --device cuda \
  --data AIAA2205Project --checkpoint /path/to/v14.pt --run runs/v14-test
```

输出为 `runs/v14-test/test_predictions.csv`。GitHub 包包含源码、依赖说明和汇总分数，课程数据、逐图输出和模型权重在团队的本地备份中。
