# Project 2 · Classifier visualization

Use Matplotlib to show what fitted classifiers predict on the Iris dataset. The supplied `main.py` prepares the data, fits the models and calls the plotting functions. Complete the four required functions in `tasks.py`, then add an explained extension of your choice.

The four task links below open the original pages from the lecture. Iris is included with scikit-learn.

| Section | Lecture pages |
| --- | --- |
| Task #1 · Compare classifiers | 43–49 |
| Task #2 · Draw a 3D boundary | 50–52 |
| Task #3 · Draw 3D probabilities | 53; page 54 shows an optional overlay |
| Task #4 · Explain an extension | 55–57; page 54 gives another extension example |
| Checks and submission | 58 |

## Run the starter

Open a terminal in `project2-visualization-student`, then run:

```bash
python -m pip install -r requirements.txt
python main.py
```

The untouched starter loads Iris through scikit-learn and runs the supplied model pipeline. It reports six unfinished plotting calls and produces no completed assignment figures. Task #1 calls each of its two plotting functions for two classifiers, so four required functions produce six calls. The current implementation completes Tasks #1–4. The six core figures have zero unfinished plotting calls; Task #4 adds a saved-state replay, snapshots and an accuracy curve. The final report remains to be completed.

After implementing the required functions, run:

```bash
python main.py --completed
```

This flag fails if a required plotting call still raises `NotImplementedError`. Inspect the generated figures yourself. Check the axes, colors and explanations against the figures after running it. This check covers the six core plotting calls; it does not verify the Task #4 extension or the report.

To reproduce all implemented tasks, including the Task #4 extension, run:

```bash
python main.py --completed --extension
```

To regenerate only the extension, run `python extension.py`. Both commands accept `--out DIRECTORY` to select the output directory. GIF export uses Pillow, which is already listed in `requirements.txt`; no external video encoder is needed. The extension verifies every saved state's training/validation accuracy against the supplied CSV before exporting its figures.

## Task #1 完成记录

运行 `python main.py --completed` 即可重新生成以下四张图和 Task #2、#3 的两张三维图。当前基础任务已全部实现，程序正常退出并显示 `Unfinished plotting calls: 0`。Task #4 扩展使用额外的 `--extension` 参数运行，最终报告仍待完成。

| 分类器 | 分类区域与真实样本 | 三类概率图 | 验证集准确率 |
| --- | --- | --- | --- |
| 逻辑回归 | [logistic_regions.png](outputs/logistic_regions.png) | [logistic_probabilities.png](outputs/logistic_probabilities.png) | 41/45 = 91.11% |
| 随机森林 | [forest_regions.png](outputs/forest_regions.png) | [forest_probabilities.png](outputs/forest_probabilities.png) | 43/45 = 95.56% |

### 实现与读图

- `tasks.py` 的 `plot_regions()` 使用 `contourf` 绘制预测类别背景，再用 `scatter` 叠加真实样本。蓝色圆点、橙色方块和青绿色三角分别表示 setosa、versicolor 和 virginica；背景使用对应的浅色。点的类别与背景类别不同时，表示模型在该样本位置预测错误。
- `plot_probabilities()` 为每个品种绘制一个概率面板，统一使用 viridis 色图和 0–1 色标；深紫色表示低概率，黄色表示高概率。概率列按 `model.classes_` 匹配品种名称。
- 所有二维图的横轴均为花瓣长度，纵轴均为花瓣宽度，单位为厘米；统一范围为长度 0.6–7.3 cm、宽度 -0.1–2.8 cm，以便直接比较。
- `main.py` 为图片添加模型名称和验证准确率。分类区域图展示全部 150 个样本；标题中的准确率仅基于 45 个验证样本，并非对全部图中样本的统计。

### 比较与误分类分析

两种模型沿用相同的分层划分（105 个训练样本、45 个验证样本，`random_state=42`），标准化器只在训练集拟合。网格坐标在预测前使用同一个标准化器转换，绘图仍保留原始厘米坐标。

逻辑回归的分类分界较平直，概率变化较平滑；随机森林的分区呈沿坐标轴切分的阶梯形，概率图呈块状。在这一次固定划分上，随机森林比逻辑回归多预测正确 2 个验证样本，不能仅据此断定它在所有划分上都更优。

验证集中的错误均发生在 versicolor 和 virginica 之间。例如，花瓣长 5.0 cm、宽 1.7 cm 的 versicolor 被两个模型预测为 virginica；花瓣长 4.5 cm、宽 1.7 cm 的 virginica 被两个模型预测为 versicolor。真实类别在这两个特征上存在重叠，分类边界附近容易出现错误。逻辑回归还将花瓣测量为 (5.1, 1.5) cm 和 (5.6, 1.4) cm 的两个 virginica 验证样本预测为 versicolor。

## Task #1

Compare **at least two classifiers** for three species using two features. The starter supplies logistic regression and random forest. Keep the same training/validation split, feature coordinates and plotting limits when comparing them.

The inputs are petal length `x₃` and petal width `x₄`, in centimeters. `X[:, 0]` contains petal length and `X[:, 1]` contains petal width. The supplied stratified split uses 105 training rows and 45 validation rows. The scaler is fitted to the training rows and reused for validation and probe coordinates.

Complete these functions in `tasks.py`.

- `plot_regions(ax, xx, yy, region, X, y)` draws the predicted class regions and the observed flowers.
- `plot_probabilities(axes, xx, yy, probabilities, class_names)` draws one probability panel per species, with a common 0–1 scale and meaningful colorbars.

With the supplied pair of classifiers, the outputs are `outputs/logistic_regions.png`, `outputs/logistic_probabilities.png`, `outputs/forest_regions.png` and `outputs/forest_probabilities.png`. Compare both the visible prediction patterns and the validation results. Match probability columns to species using the model's class order.

[Lecture · slides 43–49](task-sources/Task-1.pdf) · [Open tasks.py](tasks.py)

## Task #2

Draw a 3D view of the binary classifier's decision boundary. Complete `plot_boundary_3d(ax, model, X, y)` with the observed flowers and the plane where `P(virginica) = 0.5`.

The feature order is sepal width `x₂`, petal length `x₃`, then petal width `x₄`, all in centimeters. The supplied binary model uses versicolor and virginica and is fitted to all 100 non-setosa flowers in raw units. Explain its geometry with these same three feature axes. Describe these outputs as views of the fitted model’s geometry.

The output is `outputs/boundary_3d.png`.

[Lecture · slides 50–52](task-sources/Task-2.pdf) · [Open tasks.py](tasks.py)

### Task #2 完成记录

`plot_boundary_3d()` 已实现，执行 `python main.py` 会生成 [boundary_3d.png](outputs/boundary_3d.png)。图中的橙色方块表示 50 个 versicolor 样本，青绿色三角表示 50 个 virginica 样本；半透明灰色平面表示 `P(virginica) = 0.5`，即模型对两类给出相同概率的位置。

三个坐标轴依次为萼片宽度 `x₂`、花瓣长度 `x₃`、花瓣宽度 `x₄`，单位均为厘米。该模型直接使用原始厘米数值拟合；本任务绘制的是使用全部 100 个二分类样本拟合后的模型几何形状，不提供独立验证准确率。

模型的类别顺序为 `[1, 2]`，对应 `[versicolor, virginica]`。令线性得分为 `s = w₂x₂ + w₃x₃ + w₄x₄ + b`，则 `P(virginica) = 1 / (1 + exp(-s))`；所以等概率平面满足 `s = 0`。当前环境拟合得到的方程约为：

```text
-0.606888 x₂ + 2.794962 x₃ + 2.437415 x₄ - 15.980358 = 0
```

实现中从 `model.coef_` 和 `model.intercept_` 读取完整精度参数，选取萼片宽度和花瓣长度网格，再求解 `x₄ = -(w₂x₂ + w₃x₃ + b) / w₄`，用 `plot_surface` 绘制。平面只显示在样本范围加少量边距的三维盒内，避免远处的平面部分压缩样本分布。

数值核验覆盖图中 1,947 个有效平面网格顶点：它们的模型预测概率均为 0.5，最大绝对误差为 0（当前浮点计算结果）；同时确认图中两类各有 50 个样本。固定萼片宽度和花瓣长度，在选定平面点的花瓣宽度上下各移动 0.1 cm，`P(virginica)` 分别约为 0.4394 和 0.5606，说明该平面确实分隔了两类预测占优的区域。靠近平面的样本对应两类概率接近，分类信心较低。

## Task #3

Show how the same binary classifier's probability changes throughout the three-feature space. Complete `plot_probability_3d(ax, model, X, y)`.

A colored 3D probe grid is one valid approach. Color each probe by a named species probability, label all three feature axes and use a fixed 0–1 probability scale. Probability slices may accompany the required 3D view. The binary model's `classes_` is `[1, 2]`, corresponding to versicolor and virginica, so read its probability columns in that order.

The output is `outputs/probability_3d.png`. Page 54 demonstrates an optional overlay combining the decision plane and probability probes.

[Lecture · slide 53](task-sources/Task-3.pdf) · [Open tasks.py](tasks.py) · [Read the supplied model and data pipeline](main.py)

### Task #3 完成记录

`plot_probability_3d()` 已实现，执行 `python main.py --completed` 会生成 [probability_3d.png](outputs/probability_3d.png)，并同时生成其余五张基础图。

- 三个坐标轴与 Task #2 完全一致：萼片宽度 `x₂`、花瓣长度 `x₃`、花瓣宽度 `x₄`，单位均为厘米，使用相同的显示范围和观察角度。
- 在三轴上分别选取 11、15、11 个坐标，构成 1,815 个合成探测点。它们是人为选取的模型输入，不是新增采集的花朵，也不是验证集。
- 每个小实心点按 `P(virginica)` 着色，色标固定为 0–1：紫色接近 0，黄色接近 1，中间颜色表示中间概率。代码通过 `model.classes_` 查找类别 2 的概率列；当前二分类顺序为 `[1, 2]`，所以使用的是第 2 列（下标 1）。关闭深度着色，避免距离改变概率点的颜色含义。
- 叠加的橙色空心方块、青绿色空心三角分别表示各 50 个真实 versicolor、virginica 样本。形状与轮廓颜色表示真实类别，与小实心点的概率色标采用不同编码。

Task #2 显示的是概率恰好为 0.5 的分界平面；Task #3 展示了平面两侧概率的连续变化。接近 0.5 时模型对两类的预测更接近，接近 0 或 1 时模型更倾向其中一类。固定其他特征时，当前模型中花瓣长度或花瓣宽度增大会提高 `P(virginica)`，与 Task #2 的正系数一致。这些现象描述同一个已拟合模型；本任务使用全部 100 个二分类样本拟合，不据此给出独立验证性能结论。

核验结果：所有 1,815 个探测点的着色数值与 `predict_proba` 输出一致（最大绝对误差为 0）；概率范围约为 0.0001805–0.9999122，色标范围仍固定为 0–1；真实样本数量为 50 + 50。`python main.py --completed` 正常退出，六张基础图均保存成功，未完成基础绘图调用数为 0。

## Task #4

Add an explained extension that helps the reader answer a question about the classifier. Examples include combining the 3D boundary and probability view, or replaying saved classifier states as an animation.

`draw_frame(ax, state, grid, shape, X, y)` is an optional hook for a saved-state extension. Choose the functions and output filenames appropriate to your own extension. Include its output and explain what you implemented and what it makes visible.

Include your extension output alongside the six core figures and identify your contribution in the report.

For a saved-state replay, use the [saved weights and biases](data/learning_states.npz) and [accuracy history](data/learning_history.csv). Each of the 301 rows in the history records one epoch. At epoch `e`, `weights[e]` has shape `(2, 3)` and `biases[e]` has shape `(3,)`. The states take standardized petal measurements in the order `[petal length, petal width]`. Use the scaler fitted on the supplied training split.

[Lecture · slides 54–57](task-sources/Task-4.pdf) · [Open tasks.py](tasks.py)

### Task #4 完成记录：保存状态的训练过程回放

**要回答的问题：训练过程中分类区域如何移动？训练更久时，验证效果是否总会更好？**

本扩展使用附件中的 `learning_states.npz` 和 `learning_history.csv`，回放第 0–300 轮的三类线性分类器状态。它与 Task #1 的逻辑回归、随机森林分别分析，不能将这些保存状态直接视为那两个模型的训练记录。

| 输出 | 内容与用途 |
| --- | --- |
| [learning_replay.gif](outputs/learning_replay.gif) | 左侧显示分类区域随参数变化，右侧同步显示截至当前轮次的训练、验证准确率 |
| [learning_snapshots.png](outputs/learning_snapshots.png) | 第 0、15、125、300 轮的边界对比，适合直接放入报告 |
| [learning_accuracy.png](outputs/learning_accuracy.png) | 全部 301 个状态的准确率曲线，并标注首次验证最高点及最终状态 |
| [learning_replay_metrics.json](outputs/learning_replay_metrics.json) | 状态数量、动画轮次、检查点正确数和准确率、原始记录一致性检查结果 |

**实现贡献。** `tasks.py` 的 `draw_frame()` 用保存的 `(W, b)` 计算标准化网格上的线性得分 `Z @ W + b`，取最高得分类别并绘制区域。`extension.py` 负责恢复与 Task #1 相同的 105/45 分层划分和训练集标准化器，验证数据、生成静态图与 GIF，并在动画中同步更新曲线和当前轮次游标。`main.py` 增加 `--extension` 运行入口。

所有状态使用同一批花朵、同一网格、相同坐标范围及类别配色。原始厘米坐标用于绘图，标准化坐标用于计算模型得分。花朵位置保持固定，背景区域的变化来自保存权重和偏置的变化。回放时不重新拟合分类器，也不更新参数。动画每 5 轮采样一帧，含首尾共 61 帧、每秒 6 帧；静态准确率曲线与数值核验使用全部 301 个状态。

| 保存轮次 | 训练集正确数 / 准确率 | 验证集正确数 / 准确率 |
| --- | --- | --- |
| 0 | 28/105 = 26.67% | 12/45 = 26.67% |
| 15 | 74/105 = 70.48% | 31/45 = 68.89% |
| 125（首次验证最高） | 103/105 = 98.10% | 43/45 = 95.56% |
| 300（最终状态） | 102/105 = 97.14% | 41/45 = 91.11% |

**观察。** 初期区域与真实样本明显不匹配，随后逐渐形成较合理的三类分区。第 125 轮首次达到验证最高准确率 95.56%，后期虽保持较高训练准确率，最终验证准确率却下降至 91.11%。边界的后期细微变化仍可能改变重叠区域样本的预测，说明训练轮次增加并不保证验证准确率持续提高。这里描述的是这一次固定验证划分上的曲线，不据此断言第 125 轮在其他数据上也最优。

**验证。** 从每组保存参数重新计算全部 301 轮的训练和验证准确率，均与 CSV 记录一致，最大绝对误差为 0；基本绘图任务仍通过 `--completed` 检查。复现命令为 `python main.py --completed --extension`。报告中应明确标注本节绘图、回放及联动曲线为所实现的扩展贡献。

## Report and submission

Submit your implementation, the figures for Tasks #1–3, the output for Task #4 and a report connecting your explanations to those figures.

A strong report explains the axes, units and colors, states the evaluation setup, compares the classifiers, discusses an overlap or error, explains the 3D views and identifies the student's contribution. A synthetic probe is a chosen model input. The 3D model uses all 100 binary samples for fitting, while the 2D comparison evaluates the held-out 45 flowers.

Assessment remains **code 30 + report 70**, with the agreed interview factor.
