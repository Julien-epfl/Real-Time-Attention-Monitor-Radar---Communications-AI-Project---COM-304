# Real-Time Attention Monitor Radar - Communications&AI  Project - COM-304

---

## Project Description
Radar-based system that classifies student attention levels using mmWave FMCW radar.
  
## How to use

- To launch the real time attention monitor, provided that data has been collected and processed, run : /scripts/realtime_web.py

- To capture new data, run : scripts/collect_data.py - mmWaveStudio should be opened and connected to the radar. Once capture data have been collected, you should run /scripts/preprocess.py and then /src/knn_test.py for the data to be usable in realtime classification.

## Signal Processing

Each 25-frame batch of raw ADC data (shape: $25 \times 3 \times 4 \times 128$) passes through:
- Range FFT: Converts fast-time samples into a complex range profile.
- MTI Filter: A recursive IIR high-pass filter that suppresses static clutter. The smoothing coefficient $\alpha$ is dynamic based on expected gesture speeds (e.g., $\alpha=0.2$ for sitting still, $\alpha=0.8$ for hand raising).
- Doppler FFT: Applied along the slow-time axis to produce zero-centred Range-Doppler maps.
- Phase Extraction: Extracts and unwraps the slow-time phase of the peak-energy range bin to capture micro-motions (like breathing).
- STFT Spectrogram: Computes a short-time Fourier transform (window=32, 50% overlap, FFT=64) on the phase signal for visualization.2. 

## Feature Extraction
The system collapses the MTI-filtered range output into a 384-dimensional feature vector $f = [\mu; \sigma; v] \in \mathbb{R}^{384}$:
- Mean Power ($\mu \in \mathbb{R}^{128}$): Spatial location and reflected energy.
- Standard Deviation ($\sigma \in \mathbb{R}^{128}$): Fluctuations/amount of motion over the 500 ms window.
- Velocity ($v \in \mathbb{R}^{128}$): Mean absolute frame-to-frame power difference, indicating the pace of motion.

All feature vectors are L2-normalised ($f = f / ||f||_2$).

## Classifications & Results 

KNN classifies each feature vectors into 6 gestures grouped into 3 core attention states:
  - **Attentive**: Sitting still, Writing.
  - **Distracted**: Head nodding, Phone use.
  - **Active**: Hand raising, Standing up.

With 420 samples recorded, split into 60% training, 20% validation, 20% testing, the system show an accuracy of 95.6%.

<img src="figures/ml/confusion_knn_test.png" alt="Confusion Matrix" width="600">

## Project Structure
```
radar-project/
  src/
    capture/       → data capture scripts
    processing/    → signal processing (Range FFT, phase extraction)
    ml/            → machine learning models (Week 4-6)
    server/        → web server hosting realtime process
    visualization/ → vizualization & plotting utilities
  data/            → captured radar data per experiment
  tmp/             → raw live data captured by the radar 
  figures/         → plots and outputs
  scripts/         → python and Lua scripts for radar configuration and user interaction
  utils/           → radar utility functions
```

---

## Team Members & Contributions

- **Mohamed Habib Ben Amor**: Feature design and KNN training, real-time architecture, web dashboard development, final report documentation.

- **Rania Haffar**: Signal-processing pipeline execution, visualization and evaluation tooling design, final report documentation.

- **Mohamed Akram El Guet**: Hardware configuration, data capture framework, signal-processing chain setup, project proposal, and progress reporting.

- **Julien Gretillat**: Hardware setup, data capture collection, feature engineering, KNN training implementation, real-time architecture, final report documentation.