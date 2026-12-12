# Chinese-LiPS 纯视觉基准

Chinese-LiPS 于 2025 年发布，共 36,208 段、约 100.84 小时。官方测试集为 3,908 段、21 位说话人。本实验读取 `processed_test.zip` 的 96×96、25 fps 口部视频和 `meta_test.csv` 的参考转写。推理代码只解码视频轨，模型使用预训练权重，本数据不参与训练或调参。录制内容来自发声讲话，实验测的是纯视觉推理。 [论文](https://arxiv.org/abs/2504.15066) · [数据发布页](https://huggingface.co/datasets/BAAI/Chinese-LiPS)

## 固定比较口径

- **主指标是微平均 CER**。将全部字符编辑距离相加，再除以全部参考字符数。参考和预测统一做 Unicode NFKC、大小写归一化，并去掉空格和标点。未知 token 计作一个字符错误。保留数字和拉丁字母。
- **说话人宏平均 CER 和配对区间**。先分别测每位说话人的 CER，再等权平均。对两个模型在同一批片段上的 CER 差值，按说话人整组重采样 2,000 次。区间跨零时，样本支持的优劣仍不确定。
- **辅助指标**包括整段精确匹配率、非空输出率和按参考字符数分桶的 CER。连续段落的整段精确匹配比单指令严格，发布表中保留两者的任务语义。
- **延迟**记录纯模型推理时间和 RTF。计时排除视频解码和输入预处理。如果任务并发运行，计时仅供此次运行参考。设备上的延迟比较需在同一机器和负载条件下单独运行。

主比较集使用固定种子 `20251211`，按样本 ID 哈希在每位说话人中选 4 段，共 84 段。脚本也生成全量 3,908 段的清单。解码对照用同一哈希排序的每人第一段，共 21 段。模型按同一 CTC greedy 口径比较，joint CTC/attention 的成绩单独报告。

## 实测结果

84 段共 793.88 秒，归一化后有 3,310 个参考字符。四个模型均处理了全部片段。

| 视觉权重，CTC greedy | 微平均 CER | 说话人宏平均 CER | 非空输出率 |
| --- | ---: | ---: | ---: |
| CNVSRC 2025 | 70.88% | 70.67% | 100.00% |
| ViSpeR VSR | 72.99% | 71.79% | 98.81% |
| CNVSRC 2024 Multi | 92.08% | 92.07% | 100.00% |
| CNVSRC 2023 Multi | 92.93% | 92.98% | 95.24% |

ViSpeR 相对 CNVSRC 2025 的 CER 差为 +2.11 个百分点，按说话人配对重采样的 95% 区间为 [−1.47, +5.78] 个百分点。CNVSRC 2024 和 2023 相对 CNVSRC 2025 的差分别为 +21.21 和 +22.05 个百分点，对应区间为 [+17.04, +25.08] 和 [+18.01, +26.36]。四套权重的整段精确匹配均为 0/84。84 段中仅两段参考长度不超过 10 字，短指令表现需要用专门的指令集衡量。

21 段的 CNVSRC 2025 解码对照中，CTC greedy 的 CER 为 70.65%，8 路 joint CTC/attention beam search 为 71.64%。后者减前者的差为 +0.99 个百分点，95% 区间为 [−3.82, +5.78]。这一轮没有观察到 beam 的 CER 改善。两条模型推理的 RTF 约为 0.30 和 0.99，进程并发且 CPU 线程数不同，不能用于独立的速度比较。

官方预处理测试包 `processed_test.zip` 和固定 84 段清单的 SHA-256 分别为 `77726bcec79f6cc9ad09a3c814edd35f268308e5f4a4762c18b5797cf644deba` 和 `27bbffe476ed3382eb806f72510a47165c168471024d4823718c8e81ca46643a`。

## 复现

数据、上游源码、权重、清单和逐条预测放在 `build/chinese-lips/`。上游权重和模型分别来自 [CNVSRC 2023](https://huggingface.co/DataoceanAI/CNVSRC2023Baseline)、[CNVSRC 2024](https://huggingface.co/chenchen2121/CNVSRC2024Baseline)、[CNVSRC 2025](https://huggingface.co/ReflectionL/CNVSRC2025Baseline) 和 [ViSpeR VSR](https://huggingface.co/tiiuae/visper/blob/main/visper_vsr_base.pth)。

```sh
run_dir=build/chinese-lips
python3 experiments/chinese_lips.py manifest \
  "$run_dir/meta_test.csv" "$run_dir/processed_test.zip" "$run_dir/manifest-84.csv" \
  --per-speaker 4

uv run --no-project --python 3.11 \
  --with torch==2.6.0 --with torchvision==0.21.0 --with torchaudio==2.6.0 \
  --with 'numpy<2' --with av --with sentencepiece --with omegaconf \
  --with editdistance --with scipy --with tqdm --with kaldiio --with hydra-core --with typeguard \
  python experiments/run_cnvsrc.py \
  --repo "$run_dir/upstream/CNVSRC2025-main/VSR" \
  --weights "$run_dir/weights/cnvsrc2025.pth" \
  --manifest "$run_dir/manifest-84.csv" --archive "$run_dir/processed_test.zip" \
  --output "$run_dir/2025-ctc.csv" --threads 3 --resume

python3 experiments/chinese_lips.py score "$run_dir/manifest-84.csv" \
  "$run_dir/2025-ctc.csv" "$run_dir/2024-ctc.csv" "$run_dir/2023-ctc.csv" \
  "$run_dir/visper-ctc.csv" --output "$run_dir/metrics-84.json"
```

CNVSRC 2023 使用自己的仓库、配置和词表。CNVSRC 2024 多说话人权重在本次运行中由 CNVSRC 2025 代码按兼容配置加载。ViSpeR 使用其源码与词表，启动时指定 `--family visper`。评分默认要求各模型提交完整的同一批片段，模型明确返回空字符串时会计入 CER 和非空输出率。

## 换成 Subvox 自录数据

用 Subvox 的 `export --mouth-model` 将自录会话导出为 96×96 口部视频，同时保留每个片段与 AirPods IMU 对齐的人工标注边界。运行模型时可省略 `--archive`，从清单所在目录读取视频片段。纯视觉和融合模型使用相同的边界、训练会话、调参会话与测试会话，留存逐片段预测。评分将 `--cluster-column` 改为 `session`。 [同步录制与导出](visual-baselines.md#录制和导出自有视频)

固定词表实验主报**指令 Top-1、宏平均 F1、接受率和接受后准确率**。拒识阈值只从调参会话确定，在相同接受率或相同误接受率下比较融合增益。若评估自动触发，另用含无指令时段的连续录制计算每分钟误触发数与指令漏检率。需要验证跨人泛化时，训练和测试按人划分，配对区间也按人重采样。
