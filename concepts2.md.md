# Key Concept 2 — Algorithms, Temporal Pooling, and Multimodal Fusion

This page synthesizes typical architectures used for soccer action spotting and shows concrete commands / code that reproduce common baseline behavior.

## High-level detection pipeline (summary)
1. **Feature extraction:** visual features per frame/clip (ResNet/I3D at 1–2 fps for broadcast video) and audio embeddings (spectrogram, VGGish). :contentReference[oaicite:17]{index=17}  
2. **Temporal pooling / aggregation:** NetVLAD / NetRVLAD / transformer pooling to aggregate context across a 20–60s window. :contentReference[oaicite:18]{index=18}  
3. **Classifier / spotting head:** produces class scores and candidate timestamps; post-process with NMS / temporal thresholding. :contentReference[oaicite:19]{index=19}  
4. **Fusion:** combine audio + video early (embedding fusion) or late (score fusion). Vanderplaetse et al. show consistent gains from fusion. :contentReference[oaicite:20]{index=20}

> “we observed an average absolute improvement of the mean Average Precision (mAP) metric of 7.43% for the action classification task.” :contentReference[oaicite:21]{index=21}

## Concrete algorithm (pseudocode) — *Action Spotting (multimodal)*
```text
# PSEUDOCODE: multimodal_action_spotting(video, audio)
# Inputs: broadcast video, audio track
# Output: list of (timestamp, class, score)

1. frames = sample_frames(video, fps=1)                     # 1 fps typical for long video
2. visual_feats = extract_visual_features(frames)           # e.g., ResNet-152 features (precomputed)
3. audio_feats = extract_audio_features(audio, stride=1s)   # spectrogram -> CNN/VGGish

4. for window_center in sliding_windows(frames, window=20s, stride=1s):
     v_pool = NetVLAD_pool(visual_feats[window_center ±10s])   # NetVLAD/NetRVLAD
     a_pool = temporal_pool(audio_feats[window_center ±10s])
     fused = fuse_embeddings(v_pool, a_pool)                  # early or late fusion
     scores = classifier_head(fused)                          # softmax over 17 classes
     for each class with score>threshold[class]:
         emit candidate(window_center, class, score)

5. candidates = temporal_nms(candidates, overlap=δ)           # filter duplicates
6. return candidates