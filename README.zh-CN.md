# T-Rex 夹线与插入实验 · 动作序列评测

[English](README.md) · [下载 5 个仿真数据包](https://github.com/1774275631Crowley/action-chunk-audit/releases/tag/v0.1.0) · [源码目录](reference/) · [原目录对照表](reference/paths.json)

模型一次预测 16 帧动作，控制器执行前 4 帧就重新规划。评测时，如果只报 16 帧的平均误差，就很难看出机械臂实际收到的指令有没有改善。这个仓库保留了柔性线缆抓取与插入实验的部分数据、后训练源码和可独立运行的离线评测工具。

![同一次策略请求的全局与手腕视角](data/preview.png)

## 快速复现

使用 Python 3.10 或更高版本。下面的命令只需要 NumPy 和仓库内的小文件，无需 GPU、权重、Isaac Sim 或额外下载压缩包。

```bash
git clone https://github.com/1774275631Crowley/action-chunk-audit.git
cd action-chunk-audit
python -m pip install "numpy>=1.24"
python audit.py
python audit.py --phase grasp --b gripper_weight3_after
python audit.py --rollout data/noise0_raw.npz --rollout data/noise0_blend.npz
python -m unittest -v
```

### 先看实际执行的部分

早期对照实验有 8 条验证轨迹，共 206 个窗口。下表按六个机械臂关节统计目标角度的均方根误差，单位为毫弧度。

| 预测版本 | 前 4 帧 | 完整 16 帧 |
|---|---:|---:|
| 微调前 | 36.55 | 76.37 |
| 各通道等权 | 27.54 | 66.28 |
| 夹爪权重 ×3 | 31.70 | 67.23 |

工具只计算有效帧。夹爪一列单独计算开合指令的平均绝对误差，保留原始单位。夹爪在空中闭合也可能得到很小的指令误差。任务成绩还要看双侧接触、持续抬升、移向孔口、插入深度和松爪后是否留在孔内。

使用自己的预测时，按 [数据字段说明](README.md#data) 对齐专家目标、有效帧掩码和两份预测，运行 `python audit.py --windows my.npz --a model_a --b model_b --prefix 4`。95% 区间按整条轨迹配对重采样 2,000 次，报告 B 减 A 的差。验证轨迹数量少，区间只作探索性参考。

### 再看重新规划时的跳变

在相邻两帧已下发的指令之间，取六个关节中最大的角度变化。`noise0_raw` 跨规划边界的中位数为 16.03 毫弧度，段内为 7.90。`noise0_blend` 对应为 7.85 和 6.25。每个文件应只放一条连续轨迹，避免重置造成假跳变。单次指令变平稳还无法证明抓取成功率上升。

### 核对专家纠正是否被采到

`python audit.py --coverage offsets.json --prefix 4` 接收二维 JSON 数组，每行代表一次专家接管，数字是训练采样点相对接管首帧的偏移。以示例 `[[-1,3],[],[4],[0,0]]` 为例，只有第 0、3 行覆盖了接管后的前四帧。这个检查只统计采样覆盖，专家是否完成后续插入要另查。

## 数据与源码范围

- [离线评测窗口](data/sim_windows.npz) 共 410 个，其中训练 204 个、验证 206 个，覆盖 19 个阶段。每份预测取第一个采样结果。
- [仿真数据下载](https://github.com/1774275631Crowley/action-chunk-audit/releases/tag/v0.1.0) 共约 707 MB。4 份模型运行记录各含 563 对 384×384 全局与腕部图像，另有观测、预测及实际下发的指令。末次预测没有下一次观测可以回查，未补造执行记录。[读取示例](README.md#2-four-learned-policy-rollouts)演示如何对齐两路图像和动作。
- [插入轨迹索引](data/insertion_index.json) 对应 `insertion-traces.zip` 的 13 次脚本控制尝试，历史脚本判定其中 2 次成功。这里保留了失败记录。三组数据来自不同实验，不能逐行拼接，也不能把脚本成功计入模型成绩。
- 将 5 个 ZIP 放在同一个目录后，可用 `python verify.py 下载目录` 核对文件摘要、图像形状、指令和轨迹帧数。
- [75 份历史源码](reference/) 涵盖 [7 维动作与 LoRA](reference/native7/)、[广训练与批处理](reference/broad/)、[专家接管与纠正](reference/corrections/)和 [Isaac 仿真与评分](reference/isaac/)。目录按用途重组，历史脚本仍依赖对应版本的目录、计划配置、外部模型和仿真资产。完整训练集、权重和原机器环境未随仓库分发。已验证的直接运行入口为离线评测和数据校验。
