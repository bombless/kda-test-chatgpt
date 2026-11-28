# TODO / Handoff Notes

> 目标：在 Tiny Shakespeare 标点二分类任务上，进一步验证 KDA-style 对角状态迭代相对 Diagonal RNN baseline 的效果。本文档用于在新 ChatGPT 上下文中继续开发。

## 1. 当前项目状态

- 仓库：`bombless/kda-test-chatgpt`
- 分支：`main`
- 项目任务：给定当前 token 的上下文特征，预测下一个 token 是否为标点。
- 词表大小：512
- latent dimension：32
- KDA：单层 KDA-style recurrence，矩阵状态 + 对角门控 / Delta Rule 更新。
- Baseline：`src/rnn.js` 中的 `DiagonalRnnLayer`，矩阵形状的 recurrent state，每 token 更新全部 (d^2) 个 cell，目标是让状态更新的计算阶数与 KDA 接近。
- 训练流程：`src/train.js` 下载/处理数据、生成 KDA 与 RNN 特征、训练各自的 logistic readout、评估并写出结果。
- Dashboard：`src/server.js`，默认访问 http://localhost:4173
- 运行：`git pull && npm start`
- 如依赖尚未安装：先执行 `npm install`。
- 若数据下载需要代理：`npm start -- --proxy 7897`（也可传入完整代理 URL；项目支持 HTTP_PROXY / HTTPS_PROXY）。

## 2. 当前一次实验结果

用户提供的结果：

| Model | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| KDA | 33.09% | 60.83% | 42.86% | 64.48% |
| Diagonal RNN | 27.80% | 68.33% | 39.52% | 54.18% |

初步观察：
- KDA 的 Precision 高 5.29 个百分点。
- Diagonal RNN 的 Recall 高 7.50 个百分点。
- KDA 的 F1 高 3.34 个百分点。
- KDA 的 Accuracy 高 10.30 个百分点。
- 当前单次结果倾向于 KDA，但不足以支持确定性的架构优越性结论。

## 3. 重要实验限制（写报告时必须说明）

**目前 KDA 与 Diagonal RNN 的 recurrent encoder 都是固定随机初始化的特征提取器；训练的主要是后面的 logistic readout，并非端到端训练整个 encoder。**

因此当前结论应限定为：

> 在当前固定随机特征编码器、仅训练 logistic readout 的设置下，KDA 特征在该标点预测任务上取得了比当前 Diagonal RNN baseline 更好的 F1 和 Accuracy。

不要把结果表述成“完整训练的 KDA 架构已经证明优于 RNN”。

另外，两个模型状态更新均为 (O(d^2))，只表示渐进阶数接近；并不代表精确 FLOPs、参数量、内存访问或实际运行时间完全匹配。当前 baseline 是矩阵状态的 diagonal-gated Elman-style RNN，不是标准向量状态 RNN。论文/报告中要准确命名和描述。

## 4. 下一步优先任务：多随机种子实验

- [ ] 为实验增加可配置随机种子，例如 CLI 参数 `--seed 1`，并确保数据顺序、KDA 初始化、RNN 初始化及 readout 初始化的随机性都可追踪。
- [ ] 至少运行 5 个种子；条件允许时运行 10 个种子。
- [ ] 每个 seed 对 KDA 与 Diagonal RNN 使用完全相同的数据划分、训练/评估流程和配置。
- [ ] 每个 seed 分别记录 Precision、Recall、F1、Accuracy；保留原始逐 seed 结果，不能只保留平均值。
- [ ] 汇总各模型每个指标的 mean 和 standard deviation（建议同时注明是 population 还是 sample standard deviation；报告中通常使用 sample SD）。
- [ ] 计算每个 seed 的配对差值（KDA - RNN），汇报平均差值及其标准差；样本量足够时可补充配对 bootstrap 置信区间。
- [ ] Dashboard 展示 mean ± SD，并可查看每个 seed 的结果。
- [ ] 把完整配置（seed、数据集来源/版本、split、latent dim、阈值、训练超参数）写入 metrics JSON，保证可复现。

建议输出结构（可按现有项目风格调整）：

```json
{
  "experiment": {
    "seeds": [1, 2, 3, 4, 5],
    "latentDim": 32,
    "trainableEncoder": false
  },
  "runs": [
    {
      "seed": 1,
      "kda": { "precision": 0, "recall": 0, "f1": 0, "accuracy": 0 },
      "diagonalRnn": { "precision": 0, "recall": 0, "f1": 0, "accuracy": 0 }
    }
  ],
  "summary": {
    "kda": {},
    "diagonalRnn": {},
    "pairedDelta": {}
  }
}
```

上面只是建议 schema；实现时请与现有 `results/metrics.json` 兼容，避免破坏 dashboard。

## 5. 评估质量与数据检查

- [ ] 输出测试集正类比例（标点比例）和负类比例。
- [ ] 输出 confusion matrix：TP、FP、TN、FN。
- [ ] 增加 majority-class / trivial baseline，避免只看 Accuracy 造成误判。
- [ ] 检查 train/test 是否按时间顺序切分；确认特征计算没有读取未来 token 或跨 split 泄漏。
- [ ] 明确任务标签定义：当前 token 还是 next token 是否为标点；检查 token/字符边界及标点 tokenization 是否一致。
- [ ] 增加阈值扫描（例如 0.1 到 0.9），报告 PR/F1 随 threshold 变化；不要只比较默认 0.5 阈值。
- [ ] 如果类别不平衡，重点报告 PR-AUC / Average Precision；ROC-AUC 可作为补充。
- [ ] 保留现有 per-symbol 指标，确认每种标点的 one-vs-rest 指标定义和样本量。

## 6. Baseline 公平性与计算量核查

- [ ] 记录 KDA 与 RNN 的可训练参数量、固定参数量、状态维度和每 token 运算量估算。
- [ ] 若声称 compute-matched，给出可复核的 FLOPs 估算；否则表述为“相同渐进状态更新阶数 / 近似计算量级”。
- [ ] 记录实际训练时间、编码时间、峰值内存（如果容易测量）。
- [ ] 检查两个 encoder 的输入、输出维度、pooling/readout 和数据处理完全一致。
- [ ] 考虑增加标准 vector-state Elman RNN baseline；可另加参数量匹配和 FLOPs 匹配两种对照，但不要把它与当前 matrix-state Diagonal RNN 混为一谈。

## 7. 更强的后续实验（多 seed 结果稳定后再做）

- [ ] 增加端到端训练 encoder 的实验：分别训练 KDA 与 RNN encoder + classifier。
- [ ] 保持训练预算一致（optimizer、学习率搜索预算、epoch/early stopping、batch size）。
- [ ] 多次运行并报告 mean ± SD。
- [ ] 做 latent dimension ablation（例如 16 / 32 / 64），并对两种模型使用一致设置。
- [ ] 做数据量 ablation（例如 10% / 25% / 50% / 100%）。
- [ ] 研究门控、Delta Rule、状态矩阵等 KDA 组件的单独消融。

## 8. 代码质量与运行验证

- [ ] 在每次修改后运行语法检查：`node --check src/train.js`、`node --check src/rnn.js`、`node --check src/kda.js`、`node --check src/server.js`。
- [ ] 运行完整 `npm start`，确认数据下载、训练、metrics JSON 生成、dashboard 正常。
- [ ] 检查 `results/metrics.json` 与 dashboard 显示一致。
- [ ] 确认重复运行不会意外覆盖或混淆不同 seed 的结果。
- [ ] 更新 README，说明新的 CLI 参数、实验协议和结果文件结构。

## 9. 建议新上下文首先做的事

1. 读取仓库当前 `main` 分支的 `README.md`、`src/train.js`、`src/kda.js`、`src/rnn.js`、`src/server.js`。
2. 先实现可复现的多随机种子运行与汇总，不要一开始就改模型结构。
3. 加入测试集类别比例、confusion matrix 和 majority baseline。
4. 运行并检查至少 5 个 seeds，再基于结果决定是否开展端到端训练实验。

**注意：** 此 TODO 是实验路线图，不代表上述待办已完成。当前已知结果只有第 2 节中的一次运行结果。


## 10. Implementation update (2026-11-28)

Implemented on branch `feat/multiseed-experiments`:

- [x] Configurable seeds via `--seed N` / `--seeds 1,2,3...`; default is five seeds.
- [x] Same chronological split and matched run protocol for KDA and Diagonal RNN on every seed.
- [x] Test recurrent state is warmed with preceding training tokens; each prediction feature uses only current/past tokens.
- [x] Per-seed Precision, Recall, F1, Accuracy and confusion counts are retained in `results/metrics.json`.
- [x] Mean and sample SD (`n-1`) plus paired per-seed KDA-minus-RNN deltas are reported.
- [x] Test punctuation prevalence and majority-class baseline are included.
- [x] Threshold scan from 0.1 to 0.9 is stored for each model/seed.
- [x] Dashboard shows aggregate metrics, paired deltas, per-seed metrics, confusion counts and majority baseline.
- [x] README documents the CLI and experiment protocol.

Not completed / requires a real run:

- [ ] Run `npm install` and `npm start` locally; verify syntax, download, full five-seed runtime, JSON output and dashboard in Node.js 20+.
- [ ] Review results for all five seeds and confirm the expected schema with actual data.
- [ ] Bootstrap confidence intervals, PR-AUC / Average Precision, runtime and memory profiling remain future work.
- [ ] `results/model.json` is not regenerated by the multi-seed pipeline; it should not be treated as current multi-seed model state.

The code changes have been committed to the feature branch, but have not been executed in this environment. Do not report experiment metrics until the run above succeeds.
