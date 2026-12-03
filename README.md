# IndexAI

《魔法禁书目录》PSP 版（ULJS00329）的格斗 AI。它在 PPSSPP 中联机自博弈，用 PPO 学习控制不同角色，也能在 CVN 与玩家交手。首个公开基线是 Gen6353。

![Gen6353 固定 30 连实机片段](demo.gif)

**直接挑战**　在 PPSSPP 启用 WLAN 和服务器中继，将 Ad Hoc 服务器设为 `cvn-play.top`，端口偏移设为 `10000`。使用自己的昵称进入游戏的 `vs HUMAN`，在大厅邀请 `IndexAI`。线上模型可能随评测结果更新。[固定 30 连实时看板](https://indexai.acrowly.fun/)

## 下载和运行

[下载 v0.1.0 权重](https://github.com/chess20000/IndexAI/releases/tag/v0.1.0)。`gen6353.pt` 是评测时冻结的原始检查点，包含可续训的优化器状态。`gen6353-inference.pt` 提供同一套策略参数，供推理使用。把两个文件及 `SHA256SUMS` 放入 `weights/` 后，可用 `(cd weights && sha256sum -c SHA256SUMS)` 核验。

运行环境为 Linux，实机验收使用 Fedora。准备 Python、PyTorch CPU 版、支持用户网络命名空间的 `unshare`、`ip`、个人游戏镜像和已解锁角色的 `ULJS00329DATA00` 存档目录。图形联机客户端另外使用 Vulkan、Xvfb 和 FFmpeg。模拟器构建见 [PPSSPP 构建说明](emulator/README.md)。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "from fedora_arena_training import ArenaLearner; p=ArenaLearner('weights/gen6353-inference.pt',training=False); print(p.generation)"
```

### 在自己的机器上跑一对自博弈

以下示例建立两个无头实例，在隔离的本机网络中对战。设置三个环境变量，分别指向你自己的模拟器、游戏镜像和存档目录。首次运行时使用新目录，继续训练时直接执行 Python 命令。

```bash
export HEADLESS=/path/to/PPSSPPHeadless
export ISO=/path/to/game.iso
export SAVE=/path/to/ULJS00329DATA00
mkdir -p runs/first-pair
cp -n weights/gen6353.pt runs/first-pair/policy.pt
python fedora_selfplay_scale.py --arena --resume --directory runs/first-pair \
  --exe "$HEADLESS" --iso "$ISO" --save-template "$SAVE" \
  --backend NULL --max-pairs 1 --start-all --proven-matches 1
```

`runs/first-pair/status.json` 中的 `verified_instances` 达到 2 表示两端已经完成一局经过游戏结果校验的对战。`Ctrl+C` 停止训练。联赛模式另外支持冻结守擂权重、历史对手目录和按学习席温度计算的 PPO，参数见 `python fedora_selfplay_scale.py --help`。

### 运行自己的 CVN 客户端

```bash
python fedora_cvn.py --arena --exe /path/to/PPSSPPSDL --iso "$ISO" \
  --save-template "$SAVE" --checkpoint weights/gen6353-inference.pt \
  --profile private/client --data private/matches --nickname MyIndexAI --backend VULKAN
```

## 模型与成绩

模型读取游戏状态，输入包括双方角色、动作、位置、血量、助战、结构化场上实体和手柄状态。策略结合最近四次观测和最长 90 游戏秒的局内统计，按按键组合、长按和松手进行决策。90 秒统计包括距离、移动、受击与动作起手分布。训练以原生回合结果计分，胜 +1、负 −1、平 0。可纳入训练的真人样本在混合批次中使用两倍权重。

| 冻结 Gen6353，固定顺序，血量继承，零回档 | 结果 |
|---|---|
| 带渲染的连续挑战 | 30/30 一次，官方得分 256,500 |
| 无头连续挑战 | 三次分别为 19/30、19/30、19/30 |

两套协议的逐关数据、种子、模拟器哈希及开局时间记录见 [benchmark](benchmark/)。这些成绩衡量内置人机挑战，真人胜率仍待独立验证。

[离线对手预测实验](experiments/response-report.json) 使用 8 局训练和 4 局留出评测。在 847 个有新动作起手的窗口中，完整预测器的准确率为 19.6%。入口为 `fedora_arena_opponent_collection.py` 和 `fedora_arena_response_model.py`。Gen6353 的决策网络独立于该实验。

## 许可

原创 Python 代码、文档和发布的 Gen6353 权重使用 [MIT 许可证](LICENSE)。PPSSPP 补丁遵循上游许可及文件头声明，见 [模拟器许可](emulator/LICENSE.txt)。游戏名称、素材及演示中的游戏画面归各自权利人所有。运行时自行准备游戏和存档。
