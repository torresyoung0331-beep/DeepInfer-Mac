# 基础款 M5 在长对话里复用缓存，两个开关会改变输出吗？

对照 [原版 13205ab](https://github.com/haoruilee/DeepInfer-Mac/commit/13205ab504733acaede645abb7767fc522b23395) 和 [#78](https://github.com/haoruilee/DeepInfer-Mac/pull/78) 的 `c0814fc`、[#80](https://github.com/haoruilee/DeepInfer-Mac/pull/80) 的 `53e5e78` 合并后的代码。使用项目自己的随机权重小模型，把权重写到临时目录，再由 `LLM.stream` 从磁盘加载并实际生成。基础款 Apple M5，16 GiB，macOS 27.2.1。

**每种组合均与相应原版一致。** 在两版 MLX、两种 KV 存储、两段长上下文组成的 8 组条件下，每种组合共比较 528 个生成词元、5,046,272 个 FP32 logits 和 499,712 个有序 Top-512 编号。先直接逐元素比较，其中 FP32 按位比较。公开记录保留每组的校验值。每组只与同版本、同存储方式、同输入的原版比较，跨版本的原版本身可能产生不同结果。

| 模式 | DEEPINFER_M5_RADIX_SPLIT | DEEPINFER_M5_TWO_ROW | 实际调用拆分选择器 | 实际调用双行评分 | 通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 8/8 |
| 1 | 1 | 0 | 616 | 0 | 8/8 |
| 2 | 0 | 1 | 0 | 48 | 8/8 |
| 3 | 1 | 1 | 616 | 48 | 8/8 |

## 如何触发双行计算

首轮输入 262,161 或 524,305 个随机词元。每轮贪心生成 6 个词元，再接着输入 2、2、1、8、2、3、16、2、2、2 个新词元。每次都把上轮回答追加到提示中。`LLM` 没有把最后生成的词元写入缓存，又把这轮提示的最后一个词元留到单独调用。因此多输入两个词元时，`_feed_body` 刚好处理两行。脚本检查实际缓存复用长度、索引调用的行数、可见范围、排序，以及加速路径被调用的次数。

4 层小模型的第 2 层（从 0 计）提供压缩 KV 和索引键。32 头 × 128 维，压缩比 2，Top-512，8,192 词表。使用 8 位专家权重。每个非末尾预填充分块后显式求值缓存，分块长 512，保留 16 个词元，窗口为 8。第二种存储使用 `LLM(packed_kv=True)`。禁用投机解码。这里只比较输出一致性，未加载完整模型，也不从这组试验推算生成速度。

## 怎样复核

只检查 [40 条结果记录](report.jsonl) 可直接运行 `python verify.py`，需要 Python 3.11 或更新版本，无需 GPU。要重新生成数据，在本分支的仓库根目录按照 [贡献指南](../../../../CONTRIBUTING.md#tests) 准备测试依赖、参考实现和 tokenizer。此次使用的参考仓库版本为 `08c8657f02291e11b6f6b63e0e16014f8e748518`。在无其他 `DEEPINFER_*` 环境变量的 shell 里执行以下命令。

```bash
set -eu
D="$PWD/paper/logs/m5-joint-1230/stream"
export DSV41_REF="$PWD/ref/inference"
export DSV41_TOKENIZER="$PWD/ref/tok/tokenizer.json"
R=$(mktemp -d)
mkdir "$R/base"
git archive 13205ab504733acaede645abb7767fc522b23395 deepinfer_mac tests/test_parity.py tests/ref_kernels.py tests/tiny_ckpt.py | tar -x -C "$R/base"
run_pair() {
  PYTHONPATH="$R/base/tests:$R/base" python "$D/stream_parity.py" baseline "$R/check" "$@"
  PYTHONPATH="$PWD/tests:$PWD" python "$D/stream_parity.py" merged "$R/check" "$@"
}
run_pair
run_pair --packed
```

使用仓库锁定环境 MLX 0.32.4 和独立环境 0.33.0 各跑一轮。原版数组留在临时目录 `$R/check`，脚本不会覆盖同名基准。随机模型采用项目的测试权重生成器，PyTorch 仅用于初始化和转换。测量和脚本由账号持有人授权 OpenAI Codex 完成，作为同一项 #12 的补充验证。
