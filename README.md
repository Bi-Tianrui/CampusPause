# 课间 CampusPause

[English](README.en.md) · [下载 ZIP](https://github.com/chenyl-cloud/CampusPause/archive/refs/heads/main.zip) · [使用指南](docs/USAGE.md) · [模型与复现](docs/METHODS.md) · [系统验证](docs/VALIDATION.md) · [自动检查](https://github.com/chenyl-cloud/CampusPause/actions/workflows/check.yml)

**下课到组会之间还有 100 分钟，来得及去一趟泳池吗？** 课间把路程、换洗、活动和预留时间分开算。组会提前、天气变化，或你说现在感觉不错，它会重新安排，并解释哪里变了。

![课间的示例页。17 点出发，游泳、往返和换洗共 90 分钟，18 点 30 分返回，另有散步备选。](docs/images/planner.png)

## 启动

安装 Python 3.9 或更新版本，下载并解压 ZIP，在有 `run.py` 的目录执行下面的命令。**日常使用只需 Python 标准库**。模型权重、示例和前端都在仓库内。默认启动不请求外部服务。

```sh
# macOS / Linux
python3 run.py

# Windows
py -3 run.py
```

也可以在 macOS 打开 `start.command`，或在 Windows 双击 `start.bat`。浏览器会打开 [本机页面](http://127.0.0.1:8765/)。端口被占用时加 `--port 8766`。加 `--offline` 可以锁定离线模式。按 Ctrl+C 停止服务。

## 先试这三步

1. 保留默认的「体验示例」。17:00 下课，18:40 前返回。往返 20 分钟、换洗 30 分钟、至少游 40 分钟，原计划还剩 10 分钟。
2. 点「组会提前 20 分钟」。新的空档只有 80 分钟。助手说明游泳还差 10 分钟，改推校园小圈，预计 17:20 返回。
3. 输入「现在精神很好，想走大圈」。预计返回变为 17:30。打开「为什么这样排」和「运行记录」，能看到截止时间、候选、个人意愿和模型分别起了什么作用。

[查看调整后的安排](docs/images/revision.png) · [手机宽度预览](docs/images/mobile.png) · [精力日记](docs/images/diary.png) · [完整模型对照页](docs/images/comparison.png)

## 多记五项值得吗？

「模型对照」可以固定同一段虚构历史，在关闭预测、七日平滑、一题、三题和六题之间对比。把昨天的睡眠质量、专注程度和情绪精力都改成 5 分。六题版给出的全天低精力概率会从 49.2% 降至 37.9%，一题版仍为 48.3%。把「现在的情况」改为「现在精神好」，再看建议。这是输入变化的示例，不能证明改善睡眠会产生这么大的效果。

| 开发集上的方法 | 按人五折 Brier ↓ | 按日期前推 Brier ↓ | 个人内 AUC ↑，五折 / 前推 |
| --- | ---: | ---: | ---: |
| 常数基率 | 0.21525 | 0.21775 | 0.500 / 0.508 |
| 七日平滑 | 0.18096 | 0.18330 | 0.583 / 0.546 |
| **一题版** · 身体精力 | **0.17503** | 0.17451 | 0.565 / 0.536 |
| 三题对照 · 加睡眠质量、身体活动时长 | 0.17527 | 0.17495 | 0.562 / 0.544 |
| **六题版** · 再加专注、情绪精力、社交时长 | 0.17511 | **0.17415** | 0.568 / 0.554 |

两个可选的预测模型都使用近期个人记录。按人五折和按日期前推的结果没有显示六题版在总体概率误差上稳定胜出。**日常记录推荐一题，想观察更多维度时可选六题。** 两种模型判断同一个人哪天更累的能力都有限。常数基率在每个前推窗口用此前数据重新计算，所以跨窗口合并的个人内 AUC 略高于 0.5。40% 只影响长短两条可行散步路线的顺序，明确偏好和当下体感优先。

数据来自 [Human Rhythms](https://github.com/HAI-lab-UVA/Human-Rhythms-Dataset/tree/3fe83300ca9726a1ff6755d235347bc63a976022)。主比较采用 132 人的 13,857 对相邻日记，33 人留出组的答卷未用于开发、选型或评价。预测目标是晚间回顾全天时身体精力自评为 1 或 2 分的概率。数据没有即时体能或活动效果标签。请勿用这些结果判断运动安全或作医疗决策。

[106 种方法的对照表](results/refine/横向对照.csv) · [配对差异与区间](results/refine/comparisons.csv) · [阈值取舍](results/refine/thresholds.csv) · [模型清单](models/energy/manifest.json)

## 工程结构与验证

| 入口 | 内容 |
| --- | --- |
| [campuspause](campuspause) · [web](web) | 对话、日记、本地推断、逐时天气、时间约束、反馈与浏览器页面 |
| [energy](energy) · [models](models) | 数据处理、分组与前推验证、PyTorch 训练、校准、导出权重 |
| [checks](checks) · [tests](tests) | 离线应用检查和训练模块测试 |
| [scripts](scripts) · [examples](examples) | 可复跑的虚构任务、真实服务调用留存样例和失败复测 |
| [results](results) | 汇总统计、消融、校准、阈值与清洗敏感性分析 |

```sh
python3 -m unittest discover -s checks -v
python3 -m scripts.assess
python3 -m scripts.review_examples
```

在固定的 16 个虚构任务上，离线模式通过 16 个。DeepSeek 首轮通过 15 个，误把「想游泳」当成只接受室内活动。修复后该题单独复测 3 次均通过。完整联网任务集没有重跑。[验证说明](docs/VALIDATION.md)区分了模型原始提议、程序实际执行和最终任务结果。

「我的空间」默认关闭预测、外部天气、在线对话和日记持久化。可分别启用。启用对话后，服务商会收到发给它的当轮消息和必要的结构化摘要。请先阅读[数据流与清除方式](docs/USAGE.md)和[来源说明](NOTICE.md)。
