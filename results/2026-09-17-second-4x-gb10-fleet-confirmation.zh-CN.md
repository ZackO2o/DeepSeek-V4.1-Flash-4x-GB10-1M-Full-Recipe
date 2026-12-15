# 第二支 4×GB10 车队验证了本配方:补丁在 `e47aa780b` 上重新推导、gmu 0.83 下池子 1,992,707、993,435 needle **带 graphs** PASS(2026-09-17)

> 由 **@koldfrontier** 在 [issue #1](https://github.com/ZackO2o/DeepSeek-V4.1-Flash-4x-GB10-1M-Full-Recipe/issues/1)(2026-09-17)报告。
> 以下全部是**对方车队的实测,按 issue 原文照录** —— 我们没有复跑。收录理由:(a) 这是一次针对固定 commit 的整文件补丁独立审计,正是 `patches/README.md` 所要求的记录;(b) KV 池曲线上的第二支车队数据点;(c) 993,435 prompt tokens 的 needle PASS **graphs 开启** —— 按 @ZackO2o 在同一 thread 里的话,"据我所知,这是任何人针对该模型发表过的最高的 1M 邻域验证数据点。"

## 车队与启动配置

| | |
|---|---|
| 节点 | **4 × GB10(GX10)** —— 第二支车队,与主 README 的车队相互独立 |
| 栈 | tonyd2wild `boot-10` 补丁组、vLLM `dsv41-feat @ e47aa780b`、`sparkring` 无交换 NCCL |
| 启动差异 | `--long-prefill-token-threshold 2048`,沿用其自身 serving profile |
| 配置 | `gmu 0.83`、`--max-model-len 1048576`、`--max-num-batched-tokens 8192`、DSpark k=5、`FULL_AND_PIECEWISE`(精确 capture 尺寸)、视觉 + 工具开、关闭思考、Engram 行节点本地 |

其自身的可比性声明,原文引用:沿用的 `--long-prefill-token-threshold 2048` "使我们的 TTFT 在设计上更慢,与你的不可比 —— pass/fail、池子与 step time 可比"。下面所有 TTFT 都要带上这个前提。

## 补丁审计(即 `patches/README.md` 所要求的记录)

`patches/README.md` 规定:整文件补丁属于某个具体 tree,换 pin 必须重新推导。@koldfrontier 正是这样做的:`gpu_worker_cachefix.py`(1,543 行)与 **`e47aa780b`** 上的 `vllm/v1/worker/gpu_worker.py`(1,517 行)diff 后**恰好就是那四个 hunk、别无其他** ——

1. `DSV41_SKIP_GRAPH_MEMORY_PROFILE` 门控,
2. `warmup_kernels` 移到 capture 之前(无条件,不受 env 门控),
3. 与之对应的、对 capture 后 V2 warmup 的移除,
4. `DSV41_CLEAR_STATE_AFTER_CAPTURE` 代码块。

其结论:"在这个 pin 上的人可以直接原样挂载。"

## 启动门

| 门 | 其读数 |
|---|---|
| 每 rank 模型加载 | **81.58 GiB** |
| Graph capture | 单次 capture pass,**1.78 GiB** |
| 清理日志 | `DSV41 startup cache cleanup complete: 54 KV tensors; graph buffers retained` —— 四个 rank 全部出现 |
| KV 池(1M,gmu 0.83) | **1,992,707 tokens = 1M 窗口的 1.90 倍**(主 README 自身在 0.83–0.84 的区间为 1,484,371 … 1,870,320) |
| KV 池(300K / 0.80 的 boot) | **1.11–1.35 M**,而主 README 同配置 boot 为 648,717 |

其对偏移的解读:"整条曲线在这支车架上更高 —— 正如你所说,是 init 时的主机状态。" 第二支车队,方向一致、稳定偏移,而非噪声 —— 进一步支持主 README 的结论:池子不是该 flag 的纯函数。

## Needle:精确匹配、深度 0.5、graphs 开启

| prompt tokens | TTFT(s) | prefill tok/s | 结果 |
|---|---:|---:|---|
| 298,172 | 222.6 | 1,340 | PASS |
| 596,196 | 522.4 | 1,141 | PASS |
| 993,435 | 1,032.7 | 962 | PASS |

其 600K-with-graphs 行(1,141 tok/s)与主 README 的 600K graphs 实测(1,125.9)吻合。主 README 的 993,435 行是 **eager**(799.1 tok/s);这里是**带 graphs** 通过 —— 主表未发表过该深度的 graphs 配置。TTFT 带上文 threshold 前提。

## 1M 下 decode 不变

| 测量 | 其读数 |
|---|---|
| `idletest.py`,counting | **62.4–63.6 ms/step**(5.85 tok/step,93.0 tok/s) |
| `idletest.py`,code | **67–70 ms** |
| bench C1 每流 | **55.2**(coding 76.4,math 69.8,counting 上限 87.6) |
| bench C6 聚合 | **143.8** |
| 同车队两次 300K boot:C1 | 55.2 / 57.2 |
| 同车队两次 300K boot:C6 聚合 | 146.9 / 151.9 |

其结论:"六流聚合在 run-to-run 波动带内,所以在这支车架上 1M 不花 decode 的成本,只花池子余量(1.9× vs 300K 时的 3.7–4.5×)。"

## 完整 1M 请求后 head 节点的 `MemAvailable`

**10.3 GiB**(刚 boot 时 12.0 GiB;300K 配置下 14.5 GiB)。@ZackO2o 在 issue thread 中记录:"与我们的读数足够接近,我现在把这个数字当作 1M profile 的属性,而不是某支车队的属性" —— 注意与两节点车道([`2026-09-17-two-node-exl3-lane.zh-CN.md`](2026-09-17-two-node-exl3-lane.zh-CN.md))的对照:那里同一量读作 ~0。watchdog 阈值是车队特定的,但一支四节点车队落在 10.3 GiB,本身就是一个有用的标定点。

## 本 note 不主张什么

* 我们没有在自己的硬件上复核任何数字 —— 数字属于 @koldfrontier,从 issue #1 逐字转录。
* 不主张其 TTFT 与主 README 可比 —— 启动沿用了 `--long-prefill-token-threshold 2048`,这是报告者本人的声明。
* 不主张池子数字作为"值"可移植:两支车队稳定偏移,支持的是"init 时主机状态决定池子",而不是一个可移植的池子目标。
