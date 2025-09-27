# Key Concept 1 — Datasets & Annotations

Large, labeled datasets are the foundation of robust event-spotting systems. The de-facto dataset for broadcast soccer event spotting is **SoccerNet-v2**.

## What SoccerNet-v2 provides (practical summary)
- **Scale:** 500 full broadcast games (untrimmed), with multiple leagues and seasons. :contentReference[oaicite:6]{index=6}  
- **Labels:** ~300k temporal annotations across ~17 action classes (goals, corners, shots, cards, substitutions, replays, etc.). :contentReference[oaicite:7]{index=7}  
- **Tasks defined:** action spotting (single timestamp per event), camera shot segmentation, and replay grounding; standard devkits and baseline code are provided. :contentReference[oaicite:8]{index=8}

> “The dataset consists of 500 complete soccer games including: ... Pre-computed features such as ResNET-152.” :contentReference[oaicite:9]{index=9}

## Annotation format and evaluation (what you need to know)
- Actions are annotated as **timestamps (anchors)** rather than start/end intervals. For evaluation, a detection counts if it falls within a temporal tolerance window δ (±1s, ±3s, ±5s are commonly reported). :contentReference[oaicite:10]{index=10}  
- Benchmarks report **average-mAP** (mean Average Precision) across tolerance windows; compare your model using the same δ the baseline reports. :contentReference[oaicite:11]{index=11}

## How to obtain and inspect the data (commands from the official devkit)
- The SoccerNet devkit provides a pip package and tools to extract features and run baselines:
```bash
# install the helper package to download metadata & annotations
pip install SoccerNet