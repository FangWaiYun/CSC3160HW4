# 声纹识别对比实验：DTW vs DNN

## 实验设置
- 数据：`TidyVoiceX_Train.tar.gz`，每个说话人抽取 1 条作为注册（enrollment），其余若干条作为测试。
- 特征：`MFCC + Δ/ΔΔ` 帧级，采样率 16kHz。
- 算法与协议：
  - DTW分类：测试段与每个说话人的注册段做 DTW 距离，取最小距离对应的说话人作为预测，统计 Top-1 准确率。
  - DNN分类：用测试段的段级嵌入（MFCC均值拼 Δ/ΔΔ）训练单隐藏层 MLP（tanh），在注册段上评估分类准确率。
- 运行脚本：`experiment_compare_dtw_dnn.py`，参数：`--max_speakers`、`--max_tests_per_spk` 控制抽样规模。

## 结果（抽样 30 说话人，每人 5 条测试）
- 命令：
  - `python experiment_compare_dtw_dnn.py --train_tar TidyVoiceX_ASV/TidyVoiceX_Train.tar.gz --workdir .compare_full --target_sr 16000 --use_deltas 2 --hidden_dim 32 --epochs 100 --lr 0.05 --reg 1e-4 --seed 0 --max_speakers 30 --max_tests_per_spk 5`
- 输出：
  - `Speakers sampled: 30`
  - `Enrollment files: 30`
  - `Test files: 150`
  - `DTW classification: acc=0.5533 correct=83 total=150`
  - `DNN classification (train on tests, eval on enroll): acc=0.1000 correct=3 total=30`

## 结论与分析
- 在该抽样规模与协议下，DTW 基于帧级对齐的最近注册分类性能显著优于简单 DNN（MLP）基线。
- DNN 表现较弱的原因：
  - 训练数据过少（每人仅数条），且使用段级均值作为输入，信息损失较大；
  - 模型过于简单，缺乏时序建模与更强的嵌入学习能力；
- 拓展建议：
  - 增大训练样本；加入 CMVN、VAD、分段采样；
  - 采用时序模型（TDNN/x-vector/ECAPA）与更合理的训练/评估划分；
  - 在整库上跑 DTW 的复杂度较高（O(T1*T2) × 说话人数 × 测试条数），建议抽样或做带约束的路径（Sakoe-Chiba 带）以进一步加速。

