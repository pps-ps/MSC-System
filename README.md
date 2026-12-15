# MSC-System

**Automated lower-limb alignment measurement on full-length radiographs using a multi-scale cascaded framework.**

基于多尺度级联深度学习框架的下肢全长 X 光片力线自动测量系统。本项目采用“粗定位 + 精细关键点回归 + 几何力线解算”的端到端两阶段方案，自动完成下肢解剖关键点检测与核心临床力学参数计算。

---

## 核心特性

- **两阶段多尺度级联架构（Top-Down）**
  - **Stage 1（ROI 粗定位）**：基于 YOLO 自动检测全长下肢 X 光片中的髋（Hip）、膝（Knee）、踝（Ankle）区域，并自动划分左、右下肢。
  - **Stage 2（高精度关键点定位）**：基于 HRNet-W32（`1024 × 1024` 填充输入）对下肢 10 个核心解剖关键点进行精细坐标预测。
- **严格数值精度保障**
  - 推理阶段采用批量 ROI 推理与 **FP32 单精度浮点计算**（不使用 FP16 量化），避免低精度截断误差影响角度与长度测算精度。
- **完整的临床下肢力线与形态指标计算**
  - **HKA**（髋-膝-踝角，含内翻 / 外翻极性判断）
  - **FTA**（股胫角，Femorotibial Angle）
  - **mLDFA**（机械股骨远端外侧角）
  - **mMPTA**（机械胫骨近端内侧角）
  - **mLDTA**（机械胫骨远端外侧角）
  - **LPFA**（股骨近端外侧角）
  - **JLCA**（关节线汇聚角）
  - **AMA**（股骨解剖轴与机械轴夹角）
  - **MAD**（机械轴偏移距）
  - **Leg Length**（下肢长度测量）

## 目录结构

```text
MSC-System/
├── src/
│   ├── __init__.py       # 模块初始化
│   ├── dataset.py        # 数据集加载与预处理
│   ├── loss.py           # 关键点训练损失函数
│   └── model.py          # HRNet-W32 关键点网络定义
├── train_yolo.py         # 第一阶段：YOLO 关节区域检测训练脚本
├── train_hrnet.py        # 第二阶段：HRNet-W32 关键点定位训练脚本
├── predict_all.py        # 端到端两阶段推理与下肢力线几何参数计算
├── xray_data.yaml        # YOLO 数据集配置文件
└── requirements.txt      # 项目运行依赖
