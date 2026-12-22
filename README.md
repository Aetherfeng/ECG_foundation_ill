# ECG_foundation_ill · CD V1 冻结版

本次只复核缓存，未重训。原始 CD 分类规则、划分、模型及阈值保持不变。标签扩展另存，不能回写 V1。后续修改另建版本。没有开源患者记录、特征、权重或原始数据。

## CD 基线

|训练 → 测试|AUROC（95% CI）|AP|灵敏度|特异度|
|---|---|---|---|---|
|PTB-XL → PTB-XL|0.928（0.913–0.943）|0.851|83.1%|87.6%|
|PTB-XL → Ningbo|0.886（0.861–0.908）|0.621|79.5%|83.6%|
|Ningbo → Ningbo|0.972（0.963–0.979）|0.848|90.6%|92.5%|
|Ningbo → PTB-XL|0.862（0.840–0.884）|0.744|60.5%|93.2%|

[完整指标](outputs/results.csv)中 full 指 PTB-XL。源库验证集选轮次及 Youden 阈值。1000 次百分位 bootstrap，德国按患者聚类、宁波按记录。区间不含重训变异。单种子 42。阈值为 logit。逆向灵敏度下降不能单独归因于模型。

## 三项复核

1. 宁波取 [JS10647–JS45551](https://deep-psp.tech/torch-ecg-docs-dev/_modules/torch_ecg/databases/physionet_databases/cinc2021.html)，与[挑战赛](https://physionet.org/content/challenge-2021/1.0.3/) 34905 人次及 30 项计分频数一致。原始波形重复 3 条。32610 条入组记录中，完整数字波形及各导联减首点后均无重复，两库间也没有完整数字波形相同的记录。未检查所有近重复、重采样或不同时间复查。头文件没有可独立追踪的患者 ID，不能证明患者完全独立。PTB-XL 用 patient_id 核对官方折。
2. 本地权重 SHA-256 与[官方十二导联文件](https://huggingface.co/PKUDigitalHealth/ECGFounder/blob/main/12_lead_ECGFounder.pth)相同。[原研究](https://arxiv.org/html/2410.04133v1)报告 HEEDB 开发，PTB-XL 用于外测。未找到宁波用于预训练的证据。无法取得预训练患者清单和波形核对，不能承诺完全无重叠，也不能称 PTB-XL 从未用于模型研究。
3. 冻结 CD 取一度房室阻滞、完全右束支阻滞、不完全右束支阻滞、完全左束支阻滞、左前分支阻滞、非特异性室内传导异常。按码出现计阳性。其他指定传导异常单独出现记未知，PTB-XL 无诊断码也记未知。历史标签按阳性/阴性/未知计，PTB-XL 为 4702/16490/607，宁波为 3130/31039/736。德国 4594 条阳性最高置信度为 100，4187 条阴性未标为人工验证。宁波 31039 条阴性均是未记录目标码的弱阴性，未证实排除疾病。类型不明的束支阻滞未当作完全阻滞。无独立金标准，不能估算漏标率。

## Cross-dataset Label Mapping Matrix

下列为原始记录上的候选阳性数，德国 21799 条、宁波 34905 条。Georgia 尚未纳入。精确代码见 [subtypes.csv](subtypes.csv)，分组计数见 [label_counts.csv](label_counts.csv)，共现见 [cooccurrence.csv](cooccurrence.csv)，置信度与分期见 [checks.csv](checks.csv)。

|任务|PTB-XL|Ningbo|Georgia|主分析建议|
|---|---|---|---|---|
|CD|4702|3130|待核实|保留 V1，预测有记录的 CD|
|HYP|2254|732|待核实|拆分，优先审核 LVH|
|MI|5288|165|待核实|暂缓|
|STTC|1196|6770|待核实|只考虑 ST 压低等单项|
|AF|1514|0|待核实|暂缓|
|NORM|9514|无对应码|待核实|仅德国描述|

- HYP 只统计 LVH/RVH 并集，不含心房及间隔肥厚。LVH 为 2132/632，RVH 为 126/106，双侧共现 4/6。无统一轻重分级，不推断解剖性肥厚。固定测试集中 LVH 214/59。
- MI 统计梗死码并集，不含单独损伤、异常 Q 波或缺血。德国 AMI 是前壁，不能译为急性。德国 3197 条候选阳性第一分期未知。不把部位或分期强行转为急性/陈旧。宁波急性 49、前壁 57、未特指 83、陈旧 0，可重叠。固定宁波测试集仅 14 条候选阳性。
- STTC 为 ST 压低、抬高、T 波异常及倒置四项并集，与德国官方 STTC 5235 条口径不同。ST 压低 1009/1266，固定测试集 101/107。只适合先核验标注与阴性。不能把宽类混用。
- AF 与 CD 可以共存，德国 432 条。宁波房扑 7615 条不能替代房颤，其中 1302 条与 CD 共现。零房颤码不代表无人患病。
- 宁波窦律 6299 条中 1757 条还有其他编码。德国 NORM 与其他诊断共现 445 条，其中与 CD 共现 407 条。不能把正常码或窦律直接当作所有疾病的阴性。
- CD 与 HYP/MI/STTC 的共现分别为德国 518/1685/282、宁波 107/28/900。先核验 LVH 和 ST 压低，不直接启动三任务。

### 三态标签和复用限制

新表 1 为目标码出现，0 为较高可信度阴性代理，-1 为未知。无独立裁定的金标准阴性。德国疾病任务仅以人工验证、NORM=100 且只含 NORM 或另有 SR 的 5238 条作阴性代理。NORM 反向用没有正常码且有人工验证的满置信度诊断作阴性代理。宁波无相当的可靠阴性证据，非阳性全部暂记未知。NORM 无对应码，计数表零阳性表示无法识别。严格阴性代理会产生谱偏倚，不能直接用于替换 V1 或训练宁波普通二分类器。

两库未合并。宁波 split=excluded 含未知 CD 及质控排除，德国 split 含 CD 未知。新标签表覆盖全库，但冻结特征仅覆盖 CD 入组的 21192/32610 条记录。跨任务复用须按记录 ID 连接并检查覆盖率，不能用行号拼接。扩展到原入组之外需要另行提取并另存版本。

## 复核方法

- 本地原始快照在项目根目录 work/CD_V1_LOCK。用 python verify.py <快照目录> 检查哈希、缓存顺序、两个分类头的预测指标和区间。清单中 input 为外部原始包哈希，核验脚本跳过这两个外置文件。公开脚本只调整本地路径和文件编码，原始哈希对应本地快照。环境见 config.json。
- 按需在新工作副本将快照 work 中的 CSV 放入 work，运行 python labels.py 生成汇总与私有逐条标签。duplicate.py 另需 work/ptb.zip 和 work/ecg-arrhythmia-1.0.0.zip。原始来源为 [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)、[ECG-arrhythmia](https://physionet.org/content/ecg-arrhythmia/1.0.0/)、[计分与非计分编码](https://github.com/physionetchallenges/evaluation-2021)。
- 仅重建时，在独立副本准备 model/founder.pth 和 model/founder 下的 [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) 源码。运行 outputs 下 audit.py、nb.py、qc.py、train.py --full、ningbo_train.py、eval.py。两训练脚本标准输出分别保存为 outputs/full.log 和 outputs/ningbo.log，评估依赖完成标记。不要覆盖冻结目录。
