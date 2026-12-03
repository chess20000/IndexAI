# 固定 30 连评测

`rendered.json` 和 `headless-1.json` 至 `headless-3.json` 保存 Gen6353 的原生逐关结果。`roster.json` 记录名单、快照文件名和 SHA-256。私有存档由评测者自行提供。完全相同的起点需要匹配名单中的快照哈希；自制开局应作为另一套测试报告。可以用 `python fedora_fixed_benchmark.py prepare private/roster /path/to/your/opening-states` 从自己的 30 个开局生成清单。

```bash
python fedora_fixed_benchmark.py run --arena --continuous --inference pulse-greedy \
  --native-opener-start-skip --native-transition-start-skip --wall-limit 600 \
  --exe "$HEADLESS" --iso "$ISO" --checkpoint weights/gen6353-inference.pt \
  --roster private/roster/roster.json --report private/fixed30.json
```

换边擂台使用 `fedora_arena_promotion_duel.py`，固定阵容与种子、交换两份冻结权重，线上采样协议为 `--inference sample --temperature 1.0`。
