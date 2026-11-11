# AIAA_Final_Project
Jiaxuan Chen and Wenlue Chai project for the hkust-gz AIAA2205
## 第一轮分工

| 负责人 | Agent | 分支 | 交付物 |
|---|---|---|---|
| 我 | Codex | `baseline/train` | 数据加载、基线训练、模型保存、验证集预测导出 |
| 队友 | WorkBuddy 或其选用的 Agent | `eval/validation` | 复现课程 Notebook 的验证评分、检查预测 CSV 格式 |

## 对接约定

- 训练脚本导出 `validation_predictions.csv`，包含 `image_id` 和 `description` 两列。`image_id` 使用不带 `.jpg` 的文件名。
- 评分脚本按 `image_id` 对齐验证标签，使用课程提供的冻结 MiniLM 计算平均余弦相似度。
- 两边各自开 PR。合并后跑一次完整验证，用结果决定下一轮实验。
