# 2T2R 毫米波雷达睡眠监测 — 练手项目

面向床头夜灯睡眠感知的 2T2R 毫波雷达生命体征检测算法训练项目。包含**完整数据仿真 → 信号处理 → 检测算法 → 抗干扰 → 评估**全链路,无需真实硬件即可上手。

## 适用环境
- MATLAB R2018b 及以上(代码同时兼容 Octave 6+,少量差异已处理)
- 无需额外工具箱,仅用 Signal Processing 基础函数(fft / butter / spectrogram / xcorr)

## 快速开始

```matlab
setup_path();                 % 1. 配置路径(每次启动执行一次)
generate_all_data();          % 2. 生成所有场景仿真数据(可选,实验会按需生成)
exp1_basic_detection          % 3. 按顺序运行实验
```

## 目录结构

```
mmwave_sleep_radar/
├── config/
│   └── radar_params.m          # 集中参数(射频/ADC/算法/场景)
├── src/
│   ├── data_generation/
│   │   ├── scenarios.m        # 8 个预定义场景
│   │   ├── generate_radar_data.m  # 2T2R FMCW 数据仿真(核心)
│   │   └── generate_all_data.m    # 批量生成
│   ├── signal_processing/
│   │   ├── range_profile.m        # Range-FFT
│   │   ├── range_doppler_map.m    # Range-Doppler 二维 FFT
│   │   ├── extract_phase.m        # 相位提取+解包裹(生命体征核心)
│   │   ├── vital_bandpass.m       # Butterworth 带通
│   │   └── spectrogram_vital.m    # 短时傅里叶
│   ├── detection/
│   │   ├── detect_presence.m      # 人体存在
│   │   ├── detect_breathing.m     # 呼吸频率(FFT+自相关融合)
│   │   ├── detect_motion.m        # 体动(位移+多普勒融合)
│   │   └── detect_heart_rate.m    # 心率(带谐波消除)
│   ├── anti_interference/
│   │   ├── suppress_curtain.m     # 窗帘抑制(生命体征一致性选 bin)
│   │   ├── filter_blanket.m       # 被子扰动(梳状/维纳滤波)
│   │   └── separate_multi_target.m# 多目标(2T2R 角度+MVDR 波束)
│   ├── utils/
│   │   └── evaluate_detection.m   # 评估指标(IoU/MAE/精确率)
│   └── run_pipeline.m             # 完整流水线集成
├── experiments/
│   ├── exp1_basic_detection.m     # 距离谱/存在检测/相位
│   ├── exp2_breathing_rate.m      # 呼吸估计+呼吸暂停
│   ├── exp3_motion_events.m       # 体动检测+IoU
│   ├── exp4_interference.m        # 窗帘+被子抗干扰对比
│   └── exp5_full_pipeline.m       # 端到端+多目标分离
├── data/{raw,labels}/             # 生成数据(自动创建)
├── output/figures/                # 图表输出(自动创建)
├── setup_path.m
└── README.md
```

## 数据立方体约定

`dc[Nsamples, Nchirp, Nframe, nVirtual]`

| 维度 | 含义 | 处理 |
|---|---|---|
| 1 快时间 | ADC 采样 (256) | Range-FFT → 距离 |
| 2 慢时间 | 帧内 chirp (64) | Doppler-FFT → 速度 |
| 3 帧 | 时间序列 (200~400) | 相位提取 → 生命体征 |
| 4 虚拟通道 | 2T2R=4 (TDM 已分离) | Angle-FFT → 角度 |

默认参数:60GHz / 4GHz 带宽 / 距离分辨率 3.75cm / 帧率 20Hz / SNR 25dB。

## 8 个练习场景

| 场景 | 内容 | 训练目标 |
|---|---|---|
| `basic_sleep` | 单人静卧 | 基线检测 |
| `apnea` | 中途呼吸暂停 | 异常事件识别 |
| `body_motion` | 翻身体动 | 时序事件检测 |
| `curtain_interf` | 窗帘摆动 | 距离域干扰抑制 |
| `blanket_interf` | 被子扰动 | 频域干扰抑制 |
| `multi_target` | 双人 | 2T2R 角度分离 |
| `no_target` | 空床 | 漏检率控制 |
| `full_challenge` | 综合挑战 | 端到端鲁棒性 |

## 核心物理原理

FMCW 拍频信号 `s_IF(n,k,f,v) = Σ A_m·exp(j·(φ_fast + φ_slow + φ_ang))`

- **距离**:快时间频率 `f_IF = 2·slope·R/c` → Range-FFT
- **生命体征**:慢时间相位 `4π·R(t)/λ` 对 mm 级位移极度敏感
  - 60GHz λ=5mm,5mm 呼吸 = 4π rad 相位调制 → 易检测
  - 0.5mm 心搏 = 0.4π rad → SNR 低,需谐波消除
- **角度**:4 虚拟天线相位差 → MVDR 超分辨多目标

## 推荐练手路线

1. 跑通 `exp1`~`exp5`,对照图表理解每个模块输入输出
2. **调参训练**:改 `radar_params.m` 中 `respBand`、`motionThresh`、`presenceThresh`,观察评估指标变化
3. **算法改进**(按难度递增):
   - 用小波/VMD 替换带通,提升呼吸/心率分离
   - 在 `suppress_curtain` 中加入多普勒特征(窗帘有非零多普勒)
   - 用 Kalman 平滑 `detect_motion` 输出,降低误检
   - 多目标:扩展为跟踪 + 数据关联(多帧)
   - 真实数据接入:替换 `generate_radar_data` 为读取 DCA1000/雷达原始数据
4. **参数寻优**:对 `full_challenge` 写脚本扫描阈值,画 P-R 曲线找工作点

## 评估指标

| 任务 | 指标 | 函数 |
|---|---|---|
| 人体存在 | 准确率 | `evaluate_detection.presence_acc` |
| 距离 | 误差 | `range_err_m` |
| 呼吸频率 | MAE / 相对误差 | `resp_err_bpm` / `resp_err_pct` |
| 体动 | IoU / 精确率 / 召回率 | `motion_iou` 等 |
| 多目标 | 目标数 | `n_targets_pred` |

## 与岗位要求的对应

| 岗位职责 | 对应模块 |
|---|---|
| 2T2R 数据采集与处理 | `generate_radar_data`、`range_profile`、`range_doppler_map` |
| MATLAB 雷达数据分析验证 | 全部 `.m` + `evaluate_detection` |
| 优化存在/呼吸/体动算法 | `detection/` 三个模块 |
| 窗帘/被子/多目标干扰分析 | `anti_interference/` 三个模块 |
| 生命体征参数调优与抗干扰 | `radar_params.algo` + 抗干扰模块对比实验 |

## 已知局限与扩展方向

- 4 天线角度分辨有限(~10° MVDR),近距离多目标需扩天线
- 未建模 TDM 时序与速度模糊,真实数据需补 MIMO 解交织
- 心率检测为基线实现,实际需自适应噪声对消
- 未含睡眠分期的时间序列建模(HMM/深度学习),`run_pipeline` 仅给粗分期
