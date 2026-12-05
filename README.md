# 引文图节点分类

在 Cora 引文图上比较 GCN、APPNP 和带边重建辅助任务的 GCNII，考察传播深度和图结构监督对半监督节点分类的影响。

## 实现

- 在相同图、训练标签与验证切分下控制训练和模型选择流程。
- 用真实引文边构造辅助重建损失，对照多个配对种子、固定保留集和参数量。
- 将训练、配置冻结和评分拆为独立入口，另保留验证集错例统计及结果绘图入口。

## 查看方式

| 入口 | 内容 |
| --- | --- |
| [GCN 与 APPNP 基线](code/research_v1/train.py) | 数据读取、基线架构、验证选择及评分 |
| [图模型与训练框架](code/research_next/run.py) | 后续模型实验与阶段控制 |
| [边重建试验](code/research_next/edge_deep.py) | 辅助损失、边样本准备和候选实验 |
| [配对种子确认](code/research_next/edge_deep_confirm.py) | 冻结配置并进行多种子训练与评分 |
| [三模型分析](code/analyze_three_models.py) | 从已有评估产物复算统计并绘图 |

训练实验使用 Python 3.12、PyTorch、PyTorch Geometric、NumPy、SciPy 和 NetworkX；分析入口另需 Matplotlib。训练入口通过 PyG 读取 Planetoid Cora。后续实验从项目根目录读取 `inputs/Cora/raw/` 下的输入文件，以及 `results/next_masks.json` 中的节点划分。配对确认和历史分析需要从原实验另行取得数据、划分、冻结清单、预测或权重，且保留相应哈希关系。此包适合审阅源码与训练协议。
