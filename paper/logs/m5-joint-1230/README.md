# 两个 M5 开关能否一起用

本分支仅供复现 [#78](https://github.com/haoruilee/DeepInfer-Mac/pull/78) 和 [#80](https://github.com/haoruilee/DeepInfer-Mac/pull/80) 的组合效果。两份 PR 仍可独立采用。共同基线为 `13205ab`。

- [长对话生成与缓存复用](stream/README.md)使用当前两个提交 `c0814fc` 和 `53e5e78`。在 MLX 0.32.4 和 0.33.0 上，两种 KV 存储、两种长输入、四种开关组合的生成词元、logits 和有序 Top-512 编号均与各自原版一致。权重由项目测试工具随机生成。
- 下文是[首次联合回放](https://github.com/torresyoung0331-beep/DeepInfer-Mac/tree/040e34dc82f377bdaa879699ac41c70e4bb3fa0a/paper/logs/m5-joint-1230)的记录，使用 `c0814fc` 和较早的 `e88e8cf`。如要复现下方计时，请使用链接对应的 `040e34d` 版本。

## 首次联合回放

基础款 Apple M5，16 GiB，macOS 27.2.1，MLX 0.33.0，Python 3.14.5，NumPy 2.6.0。测量对象是公开的 Layer 2 捕获上每次两行的完整 `run_flash_indexer` 调用，含布局检查、同步、选择和求值。结果不代表全模型吞吐或系统内存。

| 对照 → 实验 | 正序耗时降幅中位数 | 逆序耗时降幅中位数 |
| --- | ---: | ---: |
| 两项关闭 → 只开 #78 | 4.70% | 3.93% |
| 两项关闭 → 只开 #80 | 17.07% | 16.20% |
| 两项关闭 → 两项同时开启 | 21.46% | 21.79% |
| 只开 #80 → 两项同时开启 | 5.62% | 6.43% |
| 只开 #78 → 两项同时开启 | 18.33% | 19.42% |

每行两轮各有 12/12 组更快。两项同时开启相对两项关闭，MLX 单次额外分配峰值降幅中位数为 94.00% 和 93.98%。每组用计时期间最大额外分配量比较，额外量取 MLX 峰值减调用前活跃分配量。缓存上限为 96 MiB。

## 如何复核

在仓库根目录执行。查看原始试次和复算统计只需 Python 标准库。

```bash
D=paper/logs/m5-joint-1230
python "$D/review.py"
```

在上述硬件及环境重新回放时，先取消 `DEEPINFER_*` 环境变量。默认两项关闭。脚本仅在本进程内切换 `DEEPINFER_M5_RADIX_SPLIT` 和 `DEEPINFER_M5_TWO_ROW`。

```bash
export PYTHONPATH=.:experiments:scripts
D=paper/logs/m5-joint-1230
C=$(mktemp -d)
python experiments/unpack_frontier_captures.py "$C"
python "$D/factorial.py" "$C"
python "$D/factorial.py" "$C" --rounds 48
python "$D/factorial.py" "$C" --rounds 48 --reverse
```

- [逐批核对](verify.jsonl)覆盖三份 256 行捕获和其中一份的 16 行子集。合计 392 批，每种设置的 401,408 个有序 ID 都与捕获一致。其余三种配置的 154,190,650 个 BF16 评分各自与两项关闭逐位一致。未计时的检查还跟踪了实际评分分支和选择器调用次数。
- [正序](forward.jsonl)和[逆序](reverse.jsonl)分别在独立进程中测量。每份取首、中、尾三个位置，每组预热 8 轮，正式测 48 轮。每轮四种配置各运行一次，四轮为一块，平衡次序和相邻组合。每次计时后均核对输出。每组用两配置各自的耗时中位数计算降幅，再取 12 组的中位数。组合值直接实测。
- 按 [#80 的测试次序](../../../docs/m5_two_row_zh.md)固定种子 0，四种设置各 128 项通过、4 项限 M4 跳过、1 项失败。基线和四种设置均在 `tests/test_flash_indexer.py:393` 的单行 compact refine 对照上失败，未改动该断言。

账号持有人授权 OpenAI Codex 实现和实测。这份结果作为两项改动的补充，不另行申请奖励。
