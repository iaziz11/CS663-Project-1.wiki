# Multimodal Event Detection

While CV is powerful, combining **video and audio** often leads to better performance. Vanderplaetse et al. showed that integrating crowd noise and commentary with visual features significantly improves accuracy [2](Bibliography).

> “Audio and video provide complementary cues: goals and fouls are often marked by spikes in crowd cheering, which can disambiguate visually subtle actions.” [2](Bibliography)

### Example Algorithm
Here’s a simplified pseudocode outline of their late-fusion model:

```python
# Pseudocode for audio-visual fusion in soccer event detection

video_features = CNN(video_frames)          # extract spatio-temporal features
audio_features = AudioNet(audio_signal)     # extract spectrogram features

# Normalize and combine
fused = concat(normalize(video_features), normalize(audio_features))

# Classify event type
event_logits = Dense(fused)
event_prediction = softmax(event_logits)