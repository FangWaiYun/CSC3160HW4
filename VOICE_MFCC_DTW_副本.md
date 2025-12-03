# 语音 MFCC 特征提取与 DTW 距离模块技术文档

## 概述

- 本项目实现两个独立的 Python 模块：
  - `mfcc_features.py`：从语音 WAV 文件提取 MFCC 特征，支持 Δ/ΔΔ 特征拼接与可视化。
  - `dtw_distance.py`：对两段特征序列执行动态时间规整（DTW）对齐并计算归一化距离。
- 设计目标：接口清晰、算法标准、处理边界情况、示例可运行且易于集成到后续识别或检索任务中。

## 依赖与环境

- 语言：Python 3
- 依赖：
  - 必需：`numpy`
  - MFCC：`numpy`、`scipy`、`librosa`、`soundfile`、（可选）`matplotlib`
- 安装示例：
  - `pip install numpy scipy librosa soundfile matplotlib`

## 文件结构与主要函数

- `mfcc_features.py`
  - `load_wav`：读取并（必要时）重采样单声道音频 `mfcc_features.py:10`
  - `compute_mfcc`：完整 MFCC 提取流程 `mfcc_features.py:59`
  - `append_deltas`：拼接 Δ/ΔΔ 特征 `mfcc_features.py:173`
  - 命令行示例入口 `_main` `mfcc_features.py:217`
- `dtw_distance.py`
  - `dtw_distance`：DTW 距离与路径回溯 `dtw_distance.py:7`
  - `dtw_alignment`：按路径重采样并对齐到同长度 `dtw_distance.py:94`
  - 演示入口 `_demo` `dtw_distance.py:123`

## MFCC 模块设计

- 预加重：`y[t] = x[t] - p * x[t-1]`（默认系数 `p=0.97`）
- 分帧与窗：
  - 帧长 `frame_length_ms=25ms`，帧移 `frame_shift_ms=10ms`
  - Hamming 窗提升频谱估计稳定性
- 频谱：
  - 每帧 `rfft` 得到单边幅度，功率谱按 `|FFT|^2 / n_fft` 归一化
  - `n_fft` 取不小于帧长的 2 次幂，兼顾效率与频率分辨率
- Mel 滤波器组：
  - 线性频率到 Mel 频率映射，构造三角滤波器（`n_mels=40`）
  - 滤波器边界以 Nyquist（`sr/2`）为上限，边界退化时做最小宽度校正
- 特征：
  - 对滤波器能量取对数（加 `1e-10` 防零），做 DCT-II（`norm="ortho"`）
  - 取前 `n_mfcc=13` 个作为 MFCC
- Δ/ΔΔ：
  - 使用回归近似（对称窗口，`N=2`）计算一阶、二阶差分并在维度上拼接

## DTW 模块设计

- 局部距离：默认欧氏距离，可传入自定义距离函数
- 动态规划：
  - 累积矩阵 `cost[i,j] = local[i,j] + min(cost[i-1,j], cost[i,j-1], cost[i-1,j-1])`
  - 起点 `cost[0,0]`，首行/首列按路径连续累加初始化
- 回溯路径：
  - 从 `(T1-1, T2-1)` 反向选择三种前驱中代价最小者
  - 路径反转得到从起点到终点的完整序列
- 归一化距离：`cost[T1-1, T2-1] / len(path)`
- 对齐重采样：沿 `path` 索引取样，输出等长序列，便于可视化与对比

## 边界与异常处理

- `load_wav`：空音频抛出异常；双通道自动转单声道；采样率不匹配时重采样至 `target_sr`
- `compute_mfcc`：
  - 空波形返回形状 `[0, n_mfcc]`
  - 信号短于一帧时返回空矩阵而不是报错
  - 输入必须为 1D 波形
- `append_deltas`：`order<=0` 时直接返回原 MFCC；内部做端点复制填充
- `dtw_distance`：空序列抛异常；维度不匹配抛异常；时间复杂度与空间复杂度均为 `O(T1*T2)`，示例中避免过长序列

## 使用示例

- 提取 MFCC：
  - `python mfcc_features.py <wav_path> --target_sr 16000 --append_deltas 2 --plot --out_png mfcc.png`
  - 输出：特征形状，若 `--plot` 指定则保存图像到 `mfcc.png`
- DTW 演示：
  - `python dtw_distance.py --length1 100 --length2 120 --freq 5 --shift 0.05`
  - 输出：归一化距离、路径长度、前若干路径点；可用 `dtw_alignment` 得到等长对齐序列

## 复杂度与性能

- MFCC：主要成本在 FFT 与滤波器组投影。对每帧一次 `rfft`，总体约为 `O(num_frames * n_fft log n_fft)`，滤波器组矩阵乘为 `O(num_frames * n_mels * num_bins)`，一般在语音实时范围内可接受。
- DTW：时间与空间均为 `O(T1 * T2)`，当序列较长时开销显著；如需进一步加速可考虑 Sakoe-Chiba 带或多级下采样，但本实现遵循题目要求不使用近似与外部库。

## 验证说明

- DTW 随机/合成序列演示：在正弦拉伸+平移的示例下得到合理的路径与距离（示例入口 `dtw_distance.py:123`）。
- MFCC 随机 1 秒 16 kHz 波形：形状为 `(98, 13)`；拼接 Δ/ΔΔ 后 `(98, 39)`，与 25ms/10ms 分帧的帧数匹配（详见 `compute_mfcc` 流程 `mfcc_features.py:59`）。

## 小规模训练会话结果

- 运行命令：
  - `python train_tidyvoicex.py --subset_speakers 2 --subset_files 3 --target_sr 16000 --use_deltas 2 --val_ratio 0.33 --workdir .tidy_subset2`
- 输出指标：
  - `Speakers: 2`
  - `Utterances: 6`
  - `Feature dim: 39`
  - `Train size: 4`
  - `Val size: 2`
  - `Val accuracy: 1.0000`
  - `Intra-class dist: 5.0408`
  - `Inter-class dist: 16.0636`

### 指标含义与解读

- `Val accuracy`：验证集中最近质心分类的准确率。小样本下达到 100% 说明该子集的分离度较好，但不代表在更复杂场景下同样表现。
- `Intra-class dist`：类内平均距离（训练样本到各自类质心的平均欧氏距离再对类别取均值），越小表示同类样本一致性越高。
- `Inter-class dist`：类别质心两两之间的平均欧氏距离，越大表示类别间分离度越好。

### 实现细节补充

- 嵌入定义：对每段的 MFCC（默认 13 维）拼接 Δ/ΔΔ（共 39 维），对时间维做均值作为段级向量（`train_tidyvoicex.py:50`）。
- 分类器：每类质心为训练样本的均值，预测时选最近质心（`train_tidyvoicex.py:92`, `train_tidyvoicex.py:100`）。
- 评估：`session_metrics` 负责计算三项指标（`train_tidyvoicex.py:109`）。

## DNN 基线（小样本）对比

- 运行命令：
  - `python train_dnn_speaker.py --subset_speakers 2 --subset_files 3 --target_sr 16000 --use_deltas 2 --val_ratio 0.33 --workdir .tidy_dnn_subset --hidden_dim 32 --epochs 300 --lr 0.05 --reg 1e-4`
- 输出指标：
  - `DNN Val accuracy: 0.5000`
  - `Baseline (MFCC mean) intra/inter train: 5.0408 / 16.0636`
  - `Baseline (MFCC mean) intra/inter val: 0.0000 / 12.3744`
  - `DNN hidden embedding intra/inter train: 0.0045 / 0.0085`
  - `DNN hidden embedding intra/inter val: 0.0000 / 0.0081`

### 解读

- 在极小样本（每人3条，共6条）下，最近质心基线在验证上达到 1.0 的准确率，而简单 MLP（tanh 单隐藏层、numpy实现）只有 0.5，说明在当前规模和设置下，DNN并未取得优势。
- DNN隐层嵌入的类内/类间距离非常小，体现“过拟合/收缩”倾向，这是小样本训练的常见现象；增大数据规模、加入正则化或采用更强的说话人嵌入（x-vector/ECAPA）通常会改善。
- 本对比更像“工程基线验证”：倒谱+质心在小样本和同条件录音下往往表现稳定，DNN需要更大数据与更复杂的训练策略。

## 如何区分两段音频是否为不同说话人

- 简单方法（无监督对比）：
  - 计算两段音频的嵌入（MFCC+Δ/ΔΔ时间均值），求两向量的欧氏距离；
  - 若该距离显著大于你在同一人的多段音频中观察到的类内距离（`Intra-class dist`），则可认为更可能为不同人；
  - 阈值需按你的数据校准，建议先收集每人若干条语音，统计类内与类间的距离分布再设定判决阈值。
- 有监督方法（已知两人）：
  - 以你和朋友各若干条语音作为训练，计算两类质心；
  - 对新音频，提嵌入后用最近质心分类，若落入不同类即可区分；
  - 同样建议以验证集评估 `Val accuracy` 与距离指标，确认分离度。

### 注意事项

- 短语音、强噪声、回声或设备/编码差异会影响特征稳定性，建议每段至少 2–3 秒有效语音并尽量同一采集条件。
- 当前是“倒谱+质心”的轻量基线，鲁棒性不及现代嵌入（如 x-vector/ECAPA）；如需更高精度，建议加入 CMVN、说话人归一化或更强分类器，并增大每人训练样本数。

## 集成与扩展建议

- 端到端流程：`load_wav -> compute_mfcc -> append_deltas -> dtw_distance`
- 可扩展项：支持能量/倒谱均值归一化（CMVN）、VAD 裁剪、带约束的 DTW（如 Itakura/Sakoe-Chiba），以及批量处理管线。
- 可视化：在 MFCC 可视化基础上叠加 DTW 路径至代价矩阵，可用于教学与调试。

## 注意事项

- 安装 `librosa` 与 `soundfile` 后方可读取与重采样音频；在服务器或最小镜像环境中需确保系统库（如 `libsndfile`）可用。
- DTW 的归一化方案可根据任务调整（例如除以 `T1+T2` 或路径中对角步权重不同）；本实现采用题目推荐的 `path` 长度归一化策略。
- MFCC 的 `n_fft` 取整至 2 的幂以提升效率，若需与某些工具集严格比对，可将 `n_fft` 固定为帧长或指定值。
