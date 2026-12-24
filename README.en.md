# CampusPause · 课间

[简体中文](README.md) · [Download ZIP](https://github.com/chenyl-cloud/CampusPause/archive/refs/heads/main.zip) · [Methods](docs/METHODS.md) · [Validation](docs/VALIDATION.md)

CampusPause is a Chinese-language planner for the gap between classes. Give it a time window, an activity and the cost of getting there and back. It checks feasibility, keeps an alternative and recalculates when your meeting moves or you change your mind.

![A 100-minute gap fits a 40-minute swim, 20 minutes of travel and 30 minutes for changing, with 10 minutes left.](docs/images/planner.png)

## Run locally

Unzip the project and open a terminal in the folder containing `run.py`. The application uses Python 3.9+ and its standard library. The weights, web interface and synthetic examples ship together.

```sh
python3 run.py --offline
# Windows
py -3 run.py --offline
```

Open [the local app](http://127.0.0.1:8765/) if a browser does not launch. Use `--port 8766` to change the port. Ctrl+C stops the service. Use a recent browser with JavaScript and first-party cookies enabled.

In the default scenario, select **组会提前 20 分钟** to move the meeting forward. The original swim no longer fits. Enter **现在精神很好，想走大圈** to choose the longer walk. Use **运行记录** to inspect the inputs, tool results and exclusions. **模型对照** holds history fixed and lets you change one diary variable at a time.

## Evidence and scope

Two residual neural networks estimate the probability of a low end-of-day physical-energy self-rating using prior diaries. The one-item and six-item versions achieved participant-weighted Brier scores of 0.17503 and 0.17511 in grouped development cross-validation. Within-person discrimination is limited. A 0.40 threshold can change the order of two feasible walks. Explicit preferences and current self-reports take priority. These estimates cannot establish exercise safety or the benefit of an activity.

The comparison covers 13,857 adjacent-day pairs from 132 participants in [Human Rhythms](https://github.com/HAI-lab-UVA/Human-Rhythms-Dataset/tree/3fe83300ca9726a1ff6755d235347bc63a976022). Responses from 33 held-out participants remain unused. This repository contains aggregate results, model parameters and synthetic test cases. [Compare all 106 methods](results/refine/横向对照.csv).

```sh
python3 -m unittest discover -s checks -v
python3 -m scripts.assess
python3 -m scripts.review_examples
```

The offline controller passed all 16 scripted tasks. The first hosted run passed 15. The failed scenario passed three targeted reruns after a fix. The full hosted suite has not been rerun. [See the recorded runs](examples).

## Optional services

Without `--offline`, **我的空间** lets you opt into city-level Open-Meteo forecasts, local unencrypted SQLite storage and energy prediction separately. Optional DeepSeek dialogue requires your own `DEEPSEEK_API_KEY` and an explicit switch in settings. It may incur fees and sends the current message and selected context, possibly including the forecast probability, to the provider. Keep credentials and personal records out of shared files. [Usage and data handling](docs/USAGE.md) · [Sources](NOTICE.md).
