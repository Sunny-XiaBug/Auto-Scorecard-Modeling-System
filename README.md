# Auto Scorecard Modeling System

一个可运行、可截图、可讲清楚的自动建模系统：既能做评分卡建模，也能展示稳定性监控和数据质量校验。

## 页面概览

![image-20260314153502293](/Users/sunnyxia/Library/Application Support/typora-user-images/image-20260314153502293.png)

![image-20260314153142682](/Users/sunnyxia/Library/Application Support/typora-user-images/image-20260314153142682.png)

## 项目背景

在银行与消费金融风控的很多场景中，很多项目只停留在离线建模阶段，例如：

- 用 notebook 清洗数据
- 跑一版 Logistic Regression
- 展示 AUC / KS
- 结束

但真实业务里，评分卡模型并不是“训完就结束”。一个更完整的风险模型项目，通常至少还需要回答这些问题：

- 输入数据是否可靠
- 模型上线后分布是否漂移
- 特征是否稳定
- 分数是否仍然可解释
- 单个客户样本如何落到实际评分上

这个项目就是围绕这些“面试时经常被追问，但很多人没有做”的部分来设计的。

## 为什么用评分卡

评分卡在银行风控场景中仍然有很强的生命力，原因并不只是“传统”，而是它具备几类非常重要的特征：

- **可解释性强**：变量分箱、WOE、分值映射都能清楚说明风险方向
- **适合策略联动**：容易和授信规则、审批 cut-off、人工审核流程结合
- **监管和审计友好**：相比黑盒模型，更容易向业务、风控、审计、管理层解释
- **便于监控**：PSI、坏账率漂移、变量稳定性这类指标天然适配评分卡体系

因此，对于想投递银行风控、信用风险、评分卡建模、风险策略、模型监控岗位的人来说，评分卡仍然是一个非常适合展示方法论和工程意识的项目主题。

## 项目亮点

- **不是只有建模**：除了 scorecard 建模，还包含稳定性监控与数据质量校验
- **结构轻但闭环完整**：只有少量核心文件，没有数据库、没有前后端分离
- **传统评分卡主线清晰**：`scorecardpy` + `Logistic Regression` + 标准评分卡表
- **引入增强分箱**：`optbinning` 用于数值变量更严格的最优分箱选项
- **引入生命周期意识**：`Evidently` 做漂移分析，`Great Expectations` 做数据质量校验
- **适合展示**：`Streamlit` 单页可演示，`outputs/` 自动产出可截图结果
- **无真实数据也能跑**：内置模拟信贷违约样本，确保从零即可运行

## 技术栈

- Python
- Streamlit
- scorecardpy
- optbinning
- Evidently
- Great Expectations
- pandas / numpy / scikit-learn
- plotly

## 方法流程图

```mermaid
flowchart TD
    A["Credit-style sample data / real input data"] --> B["Field typing and profiling"]
    B --> C["Missing value handling and IQR outlier clipping"]
    C --> D["Feature screening<br/>missing rate / single-value rate / IV / correlation"]
    D --> E["scorecardpy binning and WOE transformation"]
    E --> F["optbinning enhanced numeric binning (optional)"]
    F --> G["Logistic Regression scorecard model"]
    G --> H["AUC / KS / PR / Lift / confusion matrix"]
    H --> I["Standard scorecard table and scored samples"]
    I --> J["PSI monitoring and Evidently drift analysis"]
    J --> K["Great Expectations data quality validation"]
    K --> L["Single-customer scoring demo and exported outputs"]
```

## 页面展示结构

当前 Streamlit 页面是一个单页展示项目，包含以下区域：

- **顶部 Executive Snapshot**
  打开页面即可看到项目定位、样本概览和方法主线；如果 `outputs/` 中已存在结果，页面会自动读取默认演示快照
- **Project Brief**
  项目简介、项目定位、为什么这是一个比 notebook 更完整的风险项目
- **Data Overview**
  数据概览、标签分布、缺失情况、字段类型、样本预览
- **Modeling Results**
  模型指标、评分分布、PR 曲线、Lift、混淆矩阵、特征筛选结果
- **Scorecard Table**
  标准评分卡分值表，展示可解释评分逻辑
- **Monitoring**
  变量级 PSI、总体稳定性判断、Evidently 漂移分析
- **Data Quality**
  Great Expectations 数据质量规则、校验通过率、失败项
- **Single Customer**
  单客户评分演示，展示总分、违约概率、风险等级和变量贡献
- **Outputs**
  所有导出文件清单，便于作品集展示和截图

此外，页面侧边栏已经支持：

- 直接浏览内置示例演示
- 一键重跑内置示例流程
- 下载 `example_credit_data.csv`
- 上传自己的 CSV，并选择目标列、正样本标签、忽略 ID 字段后直接接入现有流程
- 上传后自动推荐目标列，并展示字段说明卡片、ID 字段提示和数据体检摘要

## 项目结构

```text
.
├── app.py
├── example_credit_data.csv         # 可直接下载/上传的示例信贷样本
├── pipeline.py
├── utils.py
├── requirements.txt
├── README.md
└── outputs/                     # 运行后自动生成并保存演示结果
```

## 文件职责

- `app.py`
  Streamlit 展示层，只负责页面交互、演示布局和结果展示
- `pipeline.py`
  核心流程层，负责预处理、筛选、建模、监控、数据质量校验与结果落盘
- `utils.py`
  通用辅助层，负责模拟数据、统计摘要、图表构建、PSI、质量校验、漂移分析等工具函数

## 如何运行

### 1. 创建虚拟环境

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 启动 Streamlit 页面

```bash
python3 -m streamlit run app.py
```

如果 `outputs/` 中已经存在默认演示结果，页面会直接加载一套可展示快照；如果想刷新结果，点击侧边栏中的 `Run full training pipeline` 即可重新生成。

如果你手头没有任何数据，也可以直接这样体验：

- 打开页面后直接浏览默认演示快照
- 点击侧边栏 `Browse built-in demo` 回到内置示例视图
- 点击 `One-click demo run` 用内置示例 CSV 重新跑一遍完整流程
- 点击 `Download example CSV` 下载仓库内置的 `example_credit_data.csv`

如果你想带自己的数据试一遍，侧边栏也支持上传 CSV：

- 选择 `Upload your own CSV`
- 选择目标列
- 选择哪个标签代表坏样本 / 正样本
- 选择要忽略的 ID 或流水号字段
- 点击 `Use uploaded CSV`
- 然后点击 `Run full training pipeline`

### 4. 直接运行完整流水线

```bash
python3 pipeline.py
```

## 默认演示结果

当前仓库中的 `outputs/` 已包含一组适合截图展示的默认演示结果。最近一次本地跑通的核心指标如下：

- `test_auc = 0.8212`
- `test_ks = 0.5348`
- `average_precision = 0.4494`
- `score_psi = 0.0127`
- `max_feature_psi = 0.0127`
- `stability_status = Stable`
- `train_quality_pass_rate = 1.0000`
- `test_quality_pass_rate = 1.0000`

这组结果不是为了追求极限指标，而是为了提供一套稳定、完整、适合演示的默认样例。

也就是说，项目既支持“从零运行生成结果”，也支持“首次打开页面即展示默认演示快照”，更适合 GitHub 与面试快速展示。

## 输出文件说明

所有结果统一写入 `outputs/`。下面按用途说明：

### 1. 数据与预处理

- `input_dataset.csv`
  当前一次运行真正进入流水线的数据快照，支持示例数据、生成数据或用户上传数据
- `input_source.json`
  输入来源说明，包括数据来源、目标列映射、忽略字段、行列数等信息
- `sample_credit_data.csv`
  自动生成的模拟信贷样本
- `feature_type_report.csv`
  字段类型识别结果
- `feature_profile.csv`
  特征概况，包括缺失率、单值率、唯一值数等
- `preprocessing_summary.csv`
  缺失值处理和异常值截尾摘要
- `preprocessing_rules.json`
  预处理规则明细
- `train_preprocessed.csv`
  训练集预处理结果
- `test_preprocessed.csv`
  测试集预处理结果

### 2. 变量筛选与建模

- `iv_report.csv`
  IV 计算结果
- `correlation_pairs.csv`
  高相关变量对与保留/删除记录
- `feature_selection_report.csv`
  完整变量筛选审计表
- `selected_features.csv`
  最终入模变量
- `optbinning_summary.csv`
  严格分箱摘要
- `optbinning_top_bins.csv`
  严格分箱明细
- `optbinning_breaks.json`
  数值变量分箱断点
- `scorecard_points.csv`
  标准评分卡表
- `model_coefficients.csv`
  模型系数表
- `model_metrics.json`
  核心模型指标
- `run_config.json`
  本次运行配置

### 3. 评分结果与评估

- `train_scored.csv`
  训练集评分结果
- `test_scored.csv`
  测试集评分结果
- `score_psi.csv`
  总体分数 PSI
- `confusion_matrix.csv`
  混淆矩阵结果
- `pr_curve.csv`
  PR 曲线数据
- `lift_table.csv`
  Lift 分桶结果
- `score_band_summary.csv`
  分数段风险摘要

### 4. 稳定性监控

- `feature_psi_summary.csv`
  变量级 PSI 摘要
- `feature_psi_detail.csv`
  变量级 PSI 明细
- `stability_summary.json`
  总体稳定性判断
- `evidently_drift_report.json`
  Evidently 漂移原始结果
- `evidently_drift_report.html`
  Evidently 漂移 HTML 报告
- `evidently_drift_summary.csv`
  特征级漂移摘要

### 5. 数据质量校验

- `data_quality_rules.json`
  Great Expectations 校验规则
- `data_quality_overview.csv`
  训练集 / 测试集校验通过率摘要
- `data_quality_summary.csv`
  全部校验结果
- `data_quality_failed_checks.csv`
  失败项摘要

### 6. 单客户演示与可视化

- `single_customer_score.csv`
  单客户评分结果
- `single_customer_contributions.csv`
  单客户变量贡献
- `score_distribution.html`
  评分分布图
- `coefficient_importance.html`
  系数图
- `confusion_matrix.html`
  混淆矩阵图
- `pr_curve.html`
  PR 曲线图
- `lift_curve.html`
  Lift 图
- `feature_psi_monitoring.html`
  变量 PSI 图
- `evidently_drift_summary.html`
  漂移摘要图
- `data_quality_overview.html`
  数据质量概览图
