# 三音频DNN同人判别说明

## 技术实现
- 特征：`MFCC + Δ/ΔΔ` 帧级特征，段级向量为时间均值。
- DNN：单隐藏层 MLP（tanh），在 TidyVoiceX 训练子集上以交叉熵训练说话人分类；隐层激活作为段级嵌入。
- 阈值：在验证集隐层嵌入上计算类内/类间平均欧氏距离，取阈值 `τ = (μ_intra + μ_inter)/2`。预测时对三段两两欧氏距离与 `τ` 比较，得到同人/异人判定。
- 脚本：`verify_three_dnn.py`，读取三个 `wav` 路径，自动抽取训练子集、训练DNN、校准阈值、输出距离与判定。
- 依赖：`numpy`、本仓库的 `mfcc_features.py` 与训练脚本函数。

## 结果表现
- 运行命令：
  - `python verify_three_dnn.py WAV1 WAV2 WAV3 --subset_speakers 3 --subset_files 4 --target_sr 16000 --use_deltas 2 --val_ratio 0.25 --workdir .verify_three_work --hidden_dim 32 --epochs 200 --lr 0.05 --reg 1e-4`
- 本次示例（两段来自 `id011210`，一段来自 `id013227`）：
  - 阈值：`τ = 0.049576`
  - 两两距离：
    - `d12 = 0.108203`
    - `d13 = 0.124401`
    - `d23 = 0.099355`
  - 判定：
    - `(1,2) = False`
    - `(1,3) = False`
    - `(2,3) = False`
- 说明：在该小样本与当前训练设置下，三者均判为“不同说话人”。若你希望提高对“同人”判别的稳定性，建议扩大训练子集、加入 CMVN/VAD 与更强嵌入（如 x-vector/ECAPA），并基于你的数据重新校准阈值。

