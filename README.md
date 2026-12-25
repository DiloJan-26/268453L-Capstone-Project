## 📊 **Resource-Efficient Adaptation of Automatic Speech Recognition under Realistic Noise Conditions**

## 01. Project Definition and rationale

**Primary question:** Can updating a limited subset of a pretrained speech recognition network increase robustness under controlled acoustic interference while using less adaptation capacity and measurable compute than more extensive tuning?

**RQ1 — robustness:** Does multi-condition noisy-speech adaptation reduce held-out WER and CER relative to the unchanged checkpoint, and at which noise levels/categories?  
**RQ2 — adaptation capacity:** Does updating more layers produce sufficiently better robustness to justify extra parameters, memory, and time?  
**RQ3 — generalization:** Do gains survive when evaluated on noise recordings not used for training, without unacceptable clean-speech regression?  
**RQ4 — resource evidence:** What are the measured peak GPU memory, wall-clock training duration, GPU-hours, trainable parameter fractions, and throughput for each training configuration?

## Project Demonstration Videos

- **Milestone 2 — Technical Checkpoint Demonstration:** [Watch on YouTube](https://youtu.be/5PLTWyTzF_I)
- **Milestone 3 — Final Project Demonstration:** [Watch on YouTube](https://youtu.be/WERR8y9HBLU)

---
===============================================================

## 02. Literature Review

| ID | Year | Authors | Paper | Model(s) | Method or evidence | Relevance | Primary URL |
|---|---|---|---|---|---|---|---|
| R1 | 2020 | Baevski et al. | wav2vec 2.0 | Wav2Vec2 | Self-supervised speech pretraining and CTC ASR | Foundation; not noisy-efficiency baseline | [View Paper](https://arxiv.org/abs/2006.11477) |
| R2 | 2021 | Hsu et al. | Robust wav2vec 2.0 | Wav2Vec2 | Domain-shift robust pretraining | Motivates unseen-domain testing | [View Paper](https://www.isca-archive.org/interspeech_2021/hsu21_interspeech.pdf) |
| R3 | 2022 | Chen et al. | WavLM | WavLM | Denoising-enhanced speech pretraining | Context for noise robustness | [View Paper](https://doi.org/10.1109/JSTSP.2022.3188113) |
| R4 | 2024 | ELP-Adapters authors | ELP-Adapters | WavLM and others | Adapter PEFT; 90% fewer trainable parameters in reported tests | Resource metrics precedent; different backbone/tasks | [View Paper](https://doi.org/10.1109/TASLP.2024.3434445) |
| R5 | 2024 | Prasad et al. | Speech and Language Recognition with Low-rank Adaptation | XLS-R and Whisper | Low-rank adaptations and model-size/resource trade-offs | Alternative PEFT context | [View Paper](https://www.isca-archive.org/interspeech_2024/prasad24_interspeech.html) |
| R6 | 2024 | Kim et al. | Convolution-Augmented Parameter-Efficient Fine-Tuning for Speech Recognition | HuBERT | Convolution-augmented PEFT | Speech-specific PEFT context | [View Paper](https://www.isca-archive.org/interspeech_2024/kim24s_interspeech.html) |
| R7 | 2025 | Attia et al. | CPT-Boosted Wav2vec2.0 | Wav2Vec2 | Continued pretraining for noisy classroom domain | Noise robustness example, not same method | [View Paper](https://ieeexplore.ieee.org/document/10890830/) |
| R8 | 2025 | Ng et al. | Thinking Fast and Slow: Deep Filter-Tuning | WavLM+ | PEFT in noisy environments, 0.38% weights modified | Closest theme: noise robustness and efficiency | [View Paper](https://www.isca-archive.org/interspeech_2025/ng25_interspeech.html) |
| R9 | 2026 | Andrade et al. | Less can be More | Wav2Vec2 XLSR | Selective freezing for low-resource Creole ASR | Layer freezing comparison precedent | [View Paper](https://aclanthology.org/2026.rail-1.7/) |
| R10 | 2026 | Yadla | A survey of PEFT for audio foundation models | Multiple | Survey of PEFT and benchmarking gaps | Methodology context | [View Paper](https://doi.org/10.1007/s10772-025-10245-6) |

====================================================================

## 03. Datasets and Model

| ID | Type | Reference / Resource | Description | Primary Link | Additional Link |
|---|---|---|---|---|---|
| D1 | Dataset | Panayotov, V., et al. (2015). *LibriSpeech: An ASR Corpus Based on Public Domain Audio Books*. ICASSP. | Original LibriSpeech corpus for automatic speech recognition (ASR). | [Research Paper](https://doi.org/10.1109/ICASSP.2015.7178964) | [Original Corpus – OpenSLR](https://www.openslr.org/12/) |
| D2 | Dataset | Snyder, D., Chen, G., & Povey, D. (2015). *MUSAN: A Music, Speech, and Noise Corpus*. | Music, speech, and noise dataset for audio augmentation and robustness evaluation. | [Research Paper](https://arxiv.org/abs/1510.08484) | [Original Corpus – OpenSLR](https://www.openslr.org/17/) |
| M1 | Model Checkpoint | `facebook/wav2vec2-base-960h` | Pretrained Wav2Vec 2.0 ASR checkpoint. | [Hugging Face Model Card](https://huggingface.co/facebook/wav2vec2-base-960h) | [Model Configuration](https://huggingface.co/facebook/wav2vec2-base-960h/blob/main/config.json) |
| E1 | Evaluation Metric | Hugging Face `evaluate` – Word Error Rate (WER) | Evaluation metric for measuring ASR transcription errors. | [WER Metric Documentation](https://github.com/huggingface/evaluate/blob/main/metrics/wer/README.md) | — |
| B1 | Optional Benchmark (only for referencing) | CHiME-4: Real and Simulated Noisy Speech | Potential external noisy-speech benchmark. Not directly comparable with LibriSpeech–MUSAN without checking task alignment and licensing. | [CHiME-4 Dataset](https://www.chimechallenge.org/challenges/chime4/data) | — |

------------------------------------------
### Abbreviations and Technical Terms

| Abbreviation | Full Form | Description |
|---|---|---|
| **ASR** | Automatic Speech Recognition | Converting spoken audio into text. |
| **CTC** | Connectionist Temporal Classification | Training objective for speech recognition without explicit character-level alignment. |
| **WER** | Word Error Rate | Measures transcription errors at the word level. |
| **CER** | Character Error Rate | Measures transcription errors at the character level. |
| **SNR** | Signal-to-Noise Ratio | Measures speech signal strength relative to background interference. |
| **dB** | Decibel | Unit used to express SNR levels. |
| **PEFT** | Parameter-Efficient Fine-Tuning | Adapting a pretrained model by updating a limited subset of parameters. |
| **RTF** | Real-Time Factor | Ratio of inference processing time to audio duration. |
| **SHA-256** | Secure Hash Algorithm 256-bit | Cryptographic hash used for artifact integrity verification. |
| **pp** | Percentage Points | Absolute difference between two percentage values. |
--------------------------------------

============================================================================

## 04. Kaggle Datasets & Notebook Works

### 04.1. Prepared ASR Dataset

**Kaggle Dataset:** [asr-capstone-assets-v1](https://www.kaggle.com/datasets/dilojanravindrarasa/asr-capstone-assets-v1)

- **LibriSpeech:** 6,775 speech recordings totaling approximately 22.07 hours, including 20 hours of training speech and separate development/test subsets.
- **MUSAN:** 60 interference recordings across noise, competing speech, and music, partitioned into 36 training, 12 development, and 12 test sources.
- **Pretrained Model:** `facebook/wav2vec2-base-960h` with processor and tokenizer.
- **Reproducibility:** Versioned source references, CSV manifests, SHA-256 checksums, and validation metadata.
- **Reuse:** Persisted as a Kaggle Dataset for direct access across notebooks without repeated downloads.
- **Final evaluation:** A separate benchmark of 600 additional LibriSpeech recordings (300 test-clean and 300 test-other, 63 speakers) and 24 previously unused MUSAN sources was prepared in [Notebook 16](https://www.kaggle.com/code/dilojanravindrarasa/16-asr-fresh-evaluation-preparation).


### Experimental Model Configurations (M0, M1, M2)

The initial three configurations use the pretrained `facebook/wav2vec2-base-960h` ASR model, which contains 12 Transformer encoder layers. The initial experiment compares different levels of selective fine-tuning under controlled noisy-speech conditions.

~~~text
M0 — Baseline (Frozen Model)
     Original pretrained Wav2Vec2 checkpoint.
     No fine-tuning or parameter updates.
     Trainable Parameters: 0 (0%)

M1 — Limited Selective Fine-Tuning
     Fine-tune the last 2 encoder layers + CTC head.
     Freeze all remaining model parameters.
     Trainable Parameters: 14.20M (15.04%)

M2 — Extended Selective Fine-Tuning
     Fine-tune the last 4 encoder layers + CTC head.
     Freeze all remaining model parameters.
     Trainable Parameters: 28.38M (30.06%)
~~~

**Why these configurations?**

- **M0:** Establishes the performance of the unchanged pretrained model.
- **M1:** Tests whether adapting a smaller portion of the model improves noisy-speech recognition.
- **M2:** Tests whether doubling the number of trainable encoder layers provides additional robustness gains.

**Experimental rationale:** M1 and M2 use identical training data, noise augmentation, optimization settings, and training schedules. Varying the trainable encoder depth enables a controlled comparison of ASR robustness against adaptation capacity and measured computational cost.

-----------------------------------------------------------

### Extended Experimental Model Configurations (M-head, M3, M2-Clean)

| Model | Adaptation configuration | Trainable parameters | Trainable fraction | Selected epoch |
|---|---|---:|---:|---:|
| M-head | CTC projection head only | 24,608 | 0.026% | 1 |
| M3 | All active model parameters | 94,395,552 | 99.999% | 3 |
| M2-Clean | Last four encoder layers + CTC head; clean-only training | 28,376,096 | 30.061% | 2 |
| M2-Clean-E3 | Epoch-three checkpoint of the same M2-Clean run | 28,376,096 | 30.061% | 3 (matched control) |

- **M-head:** Establishes a very low adaptation-capacity reference.
- **M3:** Establishes the unrestricted full active-parameter fine-tuning reference.
- **M2-Clean:** Isolates the contribution of controlled noise augmentation while preserving the M2 parameter mask and training schedule.

All configurations share the same 94,396,320-parameter inference architecture. M3 excludes the inactive masked-spectrum embedding (768 parameters; internal SpecAugment disabled). The final comparison contains **six model configurations, five separately initialized adaptation runs and seven evaluated checkpoints**. M2-Clean-E3 is not a separate training run.

-----------------------------------------------------------

### 04.2. ASR Environment & Model Smoke Test

**Kaggle Notebook:** [01 — ASR Environment & Smoke Test](https://www.kaggle.com/code/dilojanravindrarasa/01-asr-environment-smoke-test)

- Verified the Python, PyTorch, Transformers, and ASR evaluation environment.
- Loaded the pretrained Wav2Vec2 model and speech processor.
- Tested audio preprocessing, transcription inference, and basic WER calculation.
- Checked model compatibility and execution requirements.

### 04.3. Dataset & Audio Processing Pilot

**Kaggle Notebook:** [02 — Dataset & Audio Pilot](https://www.kaggle.com/code/dilojanravindrarasa/02-asr-dataset-inventory)

- Explored LibriSpeech speech samples and MUSAN noise categories.
- Validated audio decoding, mono-channel format, and 16 kHz sampling.
- Tested dataset loading, recording metadata, and file integrity checks.
- Prepared the initial workflow for controlled noise augmentation.

### 04.4. Selective Fine-Tuning Smoke Test

**Kaggle Notebook:** [03 — Fine-Tuning Smoke Test](https://www.kaggle.com/code/dilojanravindrarasa/03-asr-clean-training-pilot)

- Tested Wav2Vec2 selective fine-tuning with the CTC objective.
- Verified trainable parameter selection, optimizer updates, and loss computation.
- Completed a six-step training pilot and monitored GPU memory usage.
- Identified and addressed a training-mode compatibility issue before full experimentation.

### 04.5. ASR Data Preparation

**Kaggle Notebook:** [04 — ASR Data Preparation](https://www.kaggle.com/code/dilojanravindrarasa/04-asr-data-preparation)

- Acquired and organized LibriSpeech, MUSAN, and pretrained Wav2Vec2 resources.
- Prepared 5,675 training recordings, 500 development recordings, and 600 test recordings.
- Created speaker-aware speech partitions and source-disjoint noise partitions.
- Generated dataset manifests, source metadata, and SHA-256 integrity checks.
- Packaged and validated the resources for persistent Kaggle reuse.

### 04.6. Controlled SNR Noise Augmentation

**Kaggle Notebook:** [05 — ASR Noise Augmentation](https://www.kaggle.com/code/dilojanravindrarasa/05-asr-noise-augmentation)

- Implemented reusable, deterministic audio augmentation using MUSAN.
- Supported 20, 10, 5, and 0 dB signal-to-noise ratio (SNR) conditions.
- Validated noise cropping/repetition, SNR accuracy, and clipping prevention.
- Passed 8 synthetic unit tests and 24 real-audio validation cases.
- Saved the augmentation module, validation results, configuration, and audio examples.

### 04.7. EDA & Fixed Development Evaluation

**Kaggle Notebook:** [06 — ASR EDA and Fixed Evaluation](https://www.kaggle.com/code/dilojanravindrarasa/06-asr-eda-fixed-evaluation)

- Analyzed speech durations, transcript lengths, speaker diversity, and noise distributions.
- Generated clean-versus-noisy waveform and spectrogram comparisons.
- Created 3,250 fixed development evaluation cases across 13 acoustic conditions.
- Verified speech/speaker isolation and noise-source separation across dataset partitions.
- Validated 36 deterministic mixture reconstructions with accurate target SNR.
- Saved EDA figures, fixed evaluation recipes, integrity reports, and artifact checksums.


### 04.8. Baseline ASR Evaluation & Training Setup

**Kaggle Notebook:** [07 — ASR Baseline and Training Validation](https://www.kaggle.com/code/dilojanravindrarasa/07-asr-baseline-and-training-validation)

- Evaluated the frozen pretrained Wav2Vec2 baseline (M0) on 3,250 fixed development cases across 13 acoustic conditions.
- Established baseline performance: 2.709% clean WER and 36.658% noisy macro-WER.
- Configured M1 and M2 selective fine-tuning with the CTC objective, AdamW optimizer, and controlled training settings.
- Validated trainable parameters, gradient updates, frozen-layer integrity, and checkpoint recovery.
- Profiled GPU memory and training performance for both fine-tuning configurations.
- Saved baseline predictions, evaluation metrics, GPU profiling results, and training setup reports.

### 04.9. M1 — Selective Fine-Tuning

**Kaggle Notebook:** [08 — ASR M1 Fine-Tuning](https://www.kaggle.com/code/dilojanravindrarasa/08-asr-m1-fine-tuning)

- Fine-tuned the last 2 Wav2Vec2 encoder layers and CTC head, updating 14.20 million parameters (15.04%).
- Completed 3 training epochs (17,025 optimizer steps) using deterministic clean/noisy augmentation.
- Evaluated each epoch using the fixed development benchmark and predefined clean-WER regression constraint.
- Selected Epoch 2 with 4.095% clean WER and 34.998% noisy macro-WER.
- Achieved a 1.661 percentage-point noisy-WER improvement over the M0 development baseline.
- Saved the selected model, training checkpoints, validation results, and reproducibility metadata.

### 04.10. M2 — Selective Fine-Tuning

**Kaggle Notebook:** [09 — ASR M2 Fine-Tuning](https://www.kaggle.com/code/dilojanravindrarasa/09-asr-m2-fine-tuning)

- Fine-tuned the last 4 Wav2Vec2 encoder layers and CTC head, updating 28.38 million parameters (30.06%).
- Completed 3 training epochs (17,025 optimizer steps) using the same training schedule and augmentation configuration as M1.
- Verified identical data ordering, augmentation seeds, and experimental settings for controlled model comparison.
- Selected Epoch 3 with 3.507% clean WER and 33.134% noisy macro-WER.
- Achieved a 1.864 percentage-point noisy-WER improvement over the selected M1 development model.
- Saved the selected model, training checkpoints, comparative evaluation results, and integrity reports.

### 04.11. Independent Test Evaluation & Comparative Analysis

**Kaggle Notebook:** [10 — ASR Independent Test Evaluation](https://www.kaggle.com/code/dilojanravindrarasa/10-asr-independent-test-evaluation)

- Conducted the initial independent evaluation of M0, M1 and M2 using 600 held-out LibriSpeech recordings and separate MUSAN sources.
- Generated 7,800 deterministic test cases per model across 13 acoustic conditions, totaling 23,400 model-case evaluations.
- Applied identical frozen-model inference, CTC decoding, and text normalization for fair comparison.
- Measured noisy macro-WER of 35.888% (M0), 34.832% (M1), and 33.322% (M2).
- Demonstrated a 2.566 percentage-point (7.15% relative) noisy-WER reduction for M2 versus M0, with a 0.781 percentage-point clean-WER increase.
- Analyzed performance across noise categories, SNR levels, and test subsets, alongside trainable parameters, training time, and inference efficiency.
- Performed paired speaker-level bootstrap analysis with 2,000 replicates and verified experiment reproducibility using SHA-256 checksums.
- Saved individual model predictions, evaluation metrics, statistical comparisons and resource summaries. These initial results are retained separately from the fresh final evaluation in Notebook 17.

### 04.12. Experimental Audit and Extended Protocol

**Kaggle Notebook:** [11 — ASR Experimental Audit](https://www.kaggle.com/code/dilojanravindrarasa/11-asr-experimental-audit)

- Verified provenance, checkpoint hashes, speech and interference manifests, historical predictions and training schedule integrity.
- Defined the extended six-configuration comparison, resource constraints, ablation controls and fresh evaluation protocol before final testing.

### 04.13. Standardized GPU Resource Profiling

**Kaggle Notebook:** [12 — ASR Resource Profiling](https://www.kaggle.com/code/dilojanravindrarasa/12-asr-resource-profiling)

- Profiled M-head, M1, M2 and M3 on matched workloads, with warm-up, repeated timings, frozen-parameter validation and longest-recording stress tests.
- Established full-tuning feasibility and measured matched GPU memory, step time and optimizer-state storage.

### 04.14. M3 — Full Active-Parameter Fine-Tuning

**Kaggle Notebook:** [13 — ASR M3 Fine-Tuning](https://www.kaggle.com/code/dilojanravindrarasa/13-asr-m3-fine-tuning)

- Fine-tuned all active parameters (94,395,552) using the shared three-epoch schedule and original pretrained initialization.
- Selected epoch 3: 3.066% development clean WER and 19.848% development noisy macro-WER; exported the selected model and measured resource requirements.

### 04.15. M-head — CTC Projection Head Fine-Tuning

**Kaggle Notebook:** [14 — ASR Head Fine-Tuning](https://www.kaggle.com/code/dilojanravindrarasa/14-asr-head-fine-tuning)

- Adapted only 24,608 CTC projection-head parameters (0.026%), holding the backbone frozen.
- Selected epoch 1: 2.961% development clean WER and 36.328% development noisy macro-WER; completed the same full three-epoch schedule.

### 04.16. M2-Clean — Noise Augmentation Ablation

**Kaggle Notebook:** [15 — ASR Clean-Only Ablation](https://www.kaggle.com/code/dilojanravindrarasa/15-asr-clean-only-ablation)

- Retained the M2 mask, shared training order, initialization and optimization settings while disabling additive interference.
- Exported both the development-selected epoch 2 and the epoch-3 matched control to distinguish adaptation from the contribution of acoustic augmentation.

### 04.17. Fresh Independent Benchmark Preparation

**Kaggle Notebook:** [16 — ASR Fresh Evaluation Preparation](https://www.kaggle.com/code/dilojanravindrarasa/16-asr-fresh-evaluation-preparation)

- Verified and froze all seven checkpoints before selecting additional speech and interference recordings.
- Prepared 600 fresh speech recordings from 63 speakers and 24 unused MUSAN sources; verified disjointness, 7,800 deterministic recipes and file checksums.

### 04.18. Fresh Independent Evaluation

**Kaggle Notebook:** [17 — ASR Fresh Independent Evaluation](https://www.kaggle.com/code/dilojanravindrarasa/17-asr-fresh-independent-evaluation)

- Applied identical clean/noisy recipes, greedy CTC decoding and scoring to all seven frozen checkpoints: 54,600 matched evaluations.
- Validated complete, unique predictions and measured WER, CER, inference RTF, processing time and augmentation ablation outcomes.

### 04.19. Paired Statistical Analysis

**Kaggle Notebook:** [18 — ASR Statistical Analysis](https://www.kaggle.com/code/dilojanravindrarasa/18-asr-statistical-analysis)

- Reproduced original metrics and computed 2,000 paired, stratified speaker-cluster bootstrap replicates with 95% percentile confidence intervals.
- Saved ten paired comparisons, model/condition/speech-split summaries and deterministic bootstrap evidence.

### 04.20. Resource-Constrained Model Selection

**Kaggle Notebook:** [19 — ASR Resource-Constrained Selection](https://www.kaggle.com/code/dilojanravindrarasa/19-asr-resource-constrained-selection)

- Applied the predefined development-only selection policy across seven resource-budget scenarios and performed Pareto analysis.
- Selected M2 under combined constraints and M3 under unrestricted constraints; joined independent test results only for reporting and verified selection decisions remained unchanged.

### 04.21. Research Visualizations and Error Analysis

**Kaggle Notebook:** [20 — ASR Research Visualizations](https://www.kaggle.com/code/dilojanravindrarasa/20-asr-research-visualizations)

- Verified all 54,600 word-edit alignments; analyzed substitutions, deletions, insertions, paired case outcomes and illustrative transcripts.
- Exported nine research figures (PNG and PDF), 19 result tables, a figure manifest and an integrity inventory covering 38 supporting artifacts.

**Notebook Outputs:** Each completed saved Kaggle notebook version includes its generated artifacts, accessible through the notebook's **Output** section. The complete final research evidence is available in [Notebook 20](https://www.kaggle.com/code/dilojanravindrarasa/20-asr-research-visualizations).


### 04.22. Interactive ASR Model Demonstration

**Kaggle Notebook:** [21 — ASR Model Demonstration](https://www.kaggle.com/code/dilojanravindrarasa/21-asr-model-demonstration)

- Provides interactive comparison of M0 (pretrained baseline), M2 (selective fine-tuning), and M3 (full active-parameter fine-tuning) using held-out speech recordings.
- Supports configurable speech samples, interference categories, and signal-to-noise ratios (SNR), with clean and noisy audio playback.
- Generates model transcriptions, WER/CER comparisons, multi-condition evaluations, and summaries of recognition performance and adaptation resources.

> **Note:** This supplementary notebook demonstrates the trained models in action using frozen checkpoints. No additional training or modification of the independent benchmark results is performed. Individual demonstration cases are illustrative rather than substitutes for aggregate evaluation.

============================================================================

## 05. Experimental Pipeline

The end-to-end experimental pipeline compares an unchanged pretrained baseline, four noisy-speech adaptation configurations and a clean-only ablation. Development-based checkpoint and budget selection are separated from independent test evaluation.

```mermaid
flowchart TB
    subgraph DATA["01 — Data Preparation and EDA"]
        LS["LibriSpeech: speech and transcripts"]
        MUS["MUSAN: noise, speech and music"]
        PRE["Validate mono 16 kHz audio, manifests and checksums"]
        EDA["Exploratory Data Analysis"]
        SPLIT["Speaker / source-disjoint partitions"]
        TR["Train: 5,675 utterances + 36 noise sources"]
        DEV["Development: 250 dev-clean utterances + 12 noise sources"]
        TEST["Initial test: 600 utterances + 12 noise sources"]
        LS --> PRE
        MUS --> PRE
        PRE --> EDA
        PRE --> SPLIT
        SPLIT --> TR
        SPLIT --> DEV
        SPLIT --> TEST
    end

    subgraph TRAIN["02 — Controlled Model Adaptation"]
        BASE["Pretrained Wav2Vec2-base-960h"]
        MIX["Deterministic clean / noisy recipes"]
        CLEAN["Matched clean-only training"]
        M0["M0: frozen baseline"]
        CAND["M-head / M1 / M2 / M3"]
        AB["M2-Clean"]
        PROF["Standardized GPU profiling and full-run resource logs"]
        TR --> MIX
        TR --> CLEAN
        BASE --> M0
        BASE --> CAND
        BASE --> AB
        MIX --> CAND
        CLEAN --> AB
        CAND --> PROF
    end

    subgraph VALIDATION["03 — Development Evaluation and Checkpoint Selection"]
        DEVREC["Fixed development recipes: 3,250 cases"]
        METRICS["Clean WER and noisy macro-WER"]
        SELECT["Minimize noisy macro-WER; clean WER ≤ 4.709%"]
        SAVE["Freeze seven checkpoints, including M2-Clean-E3"]
        RULE["Predefined adaptation-resource constraints"]
        BUDGET["Development-based resource-constrained model selection"]
        DEV --> DEVREC
        DEVREC --> METRICS
        M0 --> METRICS
        CAND --> METRICS
        AB --> METRICS
        METRICS --> SELECT
        SELECT --> SAVE
        M0 --> SAVE
        AB -->|Epoch-three control| SAVE
        SELECT --> BUDGET
        PROF --> BUDGET
        RULE --> BUDGET
    end

    subgraph EVALUATION["04 — Independent Evaluation and Final Analysis"]
        HIST["Initial benchmark: M0, M1, M2"]
        FRESH["Fresh benchmark: 600 utterances, 63 speakers, 24 new MUSAN sources"]
        INFER["Frozen inference: 7 checkpoints × 7,800 cases"]
        ANALYSIS["WER / CER, SNR, paired bootstrap and ablation"]
        RESULTS["Accuracy–resource trade-offs and final recommendations"]
        TEST --> HIST
        M0 --> HIST
        SELECT -->|Original M1 and M2 checkpoints| HIST
        SAVE --> FRESH
        SAVE --> INFER
        FRESH --> INFER
        INFER --> ANALYSIS
        ANALYSIS --> RESULTS
        HIST --> RESULTS
        BUDGET --> RESULTS
    end

    classDef data fill:#E8F1FF,stroke:#4075B8,color:#17365D
    classDef model fill:#E7F4E8,stroke:#388B50,color:#1D5630
    classDef evaluation fill:#FFF1DD,stroke:#D28A2A,color:#794500
    classDef output fill:#F0E8FF,stroke:#8657B5,color:#492878

    class LS,MUS,PRE,EDA,SPLIT,TR,DEV,TEST,MIX,CLEAN,FRESH data
    class BASE,M0,CAND,AB,SAVE model
    class PROF,DEVREC,METRICS,SELECT,RULE,BUDGET,HIST,INFER,ANALYSIS evaluation
    class RESULTS output
```

### Experimental Controls

- **Controlled adaptation:** All adaptation runs start from the original pretrained checkpoint. M-head, M1, M2 and M3 share the same speech order, augmentation recipes, optimizer and training schedule. M2-Clean uses the same M2 mask and speech order without additive interference.
- **Checkpoint selection:** Select the eligible epoch with the lowest noisy macro-WER on fixed development data. The clean development WER must not exceed M0's 2.709% by more than 2 percentage points (4.709% limit). The epoch-three clean-only checkpoint is also retained for epoch-matched comparison.
- **Fixed evaluation:** One clean and twelve noisy conditions (three interference categories × 0, 5, 10 and 20 dB SNR), shared across models. Noisy macro-WER is the arithmetic mean of the twelve noisy condition-level WERs, each computed from pooled word counts.
- **Independent testing:** The initial three-model benchmark is reported separately. The final benchmark uses additional speech speakers and interference sources; model checkpoints and the selection protocol are frozen before final testing. The resource selection calculation uses development results and measured adaptation resources for M-head, M1, M2 and M3, not test scores.
- **Statistical analysis:** 2,000 paired, stratified speaker-cluster bootstrap replicates produce 95% pointwise confidence intervals. WER and CER use consistent transcript normalization and greedy CTC decoding.
- **Reproducibility:** Fixed seeds, deterministic recipes, verified model and data hashes, and resumable full-state checkpoints.

### Shared Training Configuration

| Setting | Value |
|---|---|
| Backbone | `facebook/wav2vec2-base-960h` |
| Training data | 5,675 unique speech utterances (20.003 hours) |
| Epochs / optimizer steps | 3 / 17,025 |
| Batch size / precision | 1 utterance / FP32 |
| Optimizer | AdamW |
| Learning rate / weight decay | 2e-5 / 0.01 |
| Warm-up / gradient clipping | 851 steps / 1.0 |
| Loss | CTC |
| Training seed | 42 |
| Internal LayerDrop and SpecAugment | Disabled |

Each noisy-adaptation epoch contains approximately 25% clean audio and an approximately equal share of environmental noise, competing speech and music. The three training epochs process approximately 60.010 audio-hours, not 60 hours of distinct source speech.

============================================================================

## 06. Experimental Results and Findings

### 06.1. Development Checkpoint Results

| Checkpoint | Selected epoch | Clean WER (%) | Noisy macro-WER (%) |
|---|---:|---:|---:|
| M0 | — | 2.709 | 36.658 |
| M-head | 1 | 2.961 | 36.328 |
| M1 | 2 | 4.095 | 34.998 |
| M2 | 3 | 3.507 | 33.134 |
| M3 | 3 | 3.066 | 19.848 |
| M2-Clean | 2 | 3.171 | 37.201 |
| M2-Clean-E3 | 3 | 3.213 | 37.301 |

### 06.2. Initial Independent Benchmark

| Model | Clean WER (%) | Noisy macro-WER (%) |
|---|---:|---:|
| M0 | 5.235 | 35.888 |
| M1 | 6.814 | 34.832 |
| M2 | 6.016 | 33.322 |

This first benchmark provided evidence for the original M0/M1/M2 comparison. It comprises 23,400 matched model-case evaluations and is not pooled with the final benchmark, which contains new speech speakers and interference sources.

### 06.3. Final Independent Benchmark

The primary evaluation includes 600 fresh utterances × 13 acoustic conditions × seven checkpoints, totaling 54,600 model-case evaluations.

| Checkpoint | Clean WER (%) | Noisy macro-WER (%) | Clean CER (%) | Noisy macro-CER (%) |
|---|---:|---:|---:|---:|
| M0 | 6.055 | 30.459 | 1.920 | 17.265 |
| M-head | 6.576 | 29.860 | 2.011 | 17.674 |
| M1 | 7.899 | 29.154 | 2.166 | 15.509 |
| **M2** | 6.675 | 27.153 | 2.045 | 14.532 |
| M3 | 7.055 | 19.829 | 2.349 | 10.040 |
| M2-Clean | 6.510 | 31.013 | 2.020 | 17.776 |
| M2-Clean-E3 | 6.493 | 31.171 | 2.006 | 17.917 |

- **M2 vs M0:** 3.306 pp absolute and 10.855% relative noisy-WER reduction; noisy macro-CER improves by 2.733 pp. Clean WER increases by 0.620 pp.
- **M3 vs M0:** 10.630 pp noisy-WER reduction; M3 has the lowest aggregate noisy WER and CER among the evaluated checkpoints.
- **Interference-specific performance:** M2 reduces average competing-speech WER from 57.622% to 46.942%. Its average environmental-noise and music WERs are slightly worse than M0. Aggregate improvement does not imply uniform robustness.
- **Generalization:** M2 improves noisy macro-WER on both fresh test-clean (24.645% → 21.628%) and fresh test-other (37.720% → 34.053%) partitions.

### 06.4. Measured Adaptation Resources

| Configuration | Trainable fraction (%) | Peak allocated (GiB) | Peak reserved (GiB) | Training-step hours | Optimizer steps/s |
|---|---:|---:|---:|---:|---:|
| M-head | 0.026 | 1.293 | 4.617 | 1.478 | 3.200 |
| M1 | 15.043 | 1.423 | 4.811 | 1.608 | 2.941 |
| M2 | 30.061 | 1.559 | 4.951 | 1.618 | 2.924 |
| M3 | 99.999 | 2.172 | 5.826 | 2.311 | 2.046 |
| M2-Clean | 30.061 | 1.563 | 4.951 | 1.638 | 2.888 |

M0 performs no adaptation; M2-Clean-E3 shares the M2-Clean run and incurs no additional training-run measurement. Single-GPU training-step hours equal measured training-step GPU-hours.

**M2 relative to full active-parameter fine-tuning (M3):**

| Measurement | M3 | M2 | Relative reduction |
|---|---:|---:|---:|
| Trainable parameters | 94,395,552 | 28,376,096 | 69.939% |
| Peak allocated GPU memory | 2.172 GiB | 1.559 GiB | 28.249% |
| Peak reserved GPU memory | 5.826 GiB | 4.951 GiB | 15.018% |
| Training-step wall time | 2.311 h | 1.618 h | 30.006% |

In standardized matched profiling, M2 also reduced peak allocated GPU memory by 28.621% and median optimizer-step duration by 21.405% relative to M3. Full-run training-step time excludes development evaluation and checkpoint-writing overhead. The inference architecture is unchanged, so these adaptation savings do not establish a smaller deployable model or lower inference latency.

### 06.5. Resource-Constrained Model Selection

| Budget scenario | Trainable limit | Allocated GPU limit | Training-step limit | Recommended model | Final noisy WER (%) |
|---|---:|---:|---:|---|---:|
| Very low adaptation capacity | 5% | — | — | **M-head** | 29.860 |
| Limited adaptation capacity | 20% | — | — | **M1** | 29.154 |
| Moderate adaptation capacity | 35% | — | — | **M2** | 27.153 |
| Unrestricted adaptation capacity | 100% | — | — | **M3** | 19.829 |
| Constrained GPU allocation | — | 2 GiB | — | **M2** | 27.153 |
| Limited training-step duration | — | — | 2 h | **M2** | 27.153 |
| Combined resource constraints | 35% | 2 GiB | 2 h | **M2** | 27.153 |

A dash denotes no explicit limit for that resource. The combined scenario recommends **M2**: 30.061% trainable parameters, 1.559 GiB peak allocated GPU memory and 1.618 training-step hours, with 3.507% development clean WER within the 4.709% limit. M3 exceeds the combined resource budgets but is preferred when those adaptation-resource limits are removed.

### 06.6. Statistical Comparisons and Noise Augmentation Ablation

Positive noisy gains below indicate lower noisy macro-WER for the candidate; negative clean changes indicate lower clean WER. All differences are percentage points.

| Comparison | Noisy WER gain (pp) | 95% CI | Clean WER change (pp) |
|---|---:|---|---:|
| M-head vs M0 | 0.599 | [0.412, 0.795] | 0.521 |
| M1 vs M0 | 1.305 | [0.957, 1.668] | 1.844 |
| M2 vs M0 | 3.306 | [2.951, 3.683] | 0.620 |
| M3 vs M0 | 10.630 | [9.673, 11.638] | 1.001 |
| M2 vs M1 | 2.001 | [1.761, 2.250] | -1.224 |
| M3 vs M2 | 7.324 | [6.502, 8.167] | 0.380 |
| M2 vs M2-Clean | 3.861 | [3.527, 4.222] | 0.165 |
| M2 vs M2-Clean-E3 | 4.018 | [3.679, 4.392] | 0.182 |

The M2 vs M0 noisy gain interval excludes zero; its clean WER regression is also supported (95% CI: 0.320–0.942 pp). These paired intervals assess speaker-sampling uncertainty conditional on fixed checkpoints and mixture recipes, rather than variation across independent training seeds.

**Noise augmentation ablation:** The epoch-three M2-Clean-E3 checkpoint has 31.171% noisy macro-WER versus 27.153% for M2. The epoch-matched difference is **4.018 pp** (95% CI: 3.679–4.392), supporting multi-condition adaptation relative to clean-only training under identical model capacity and nominal update count. The clean-only epoch-three model performs worse than M0 under noise. This separates the contribution of acoustic augmentation from simply applying further fine-tuning.

### 06.7. Final Research Evidence

M2 reduces noisy word insertions per 100 reference words from 7.091 to 2.567, while deletions increase from 2.682 to 4.281. This illustrates why the aggregate improvement must be interpreted alongside condition-specific and utterance-level errors.

The [final research visualization notebook](https://www.kaggle.com/code/dilojanravindrarasa/20-asr-research-visualizations) contains the nine figures (PNG and PDF), 19 CSV tables, representative transcriptions and artifact inventory:

- Overall recognition accuracy and confidence intervals.
- WER across SNR levels, interference categories and speech partitions.
- Resource–accuracy trade-offs and relative resource savings.
- Paired statistical comparisons, clean-only ablation and word-error composition.

All 54,600 word alignments and 38 supporting artifacts were verified. Access the saved output files directly through the notebook's **Output** section.

============================================================================

## 07. Reproducibility

### 07.1. Execution Environment

| Component | Recorded environment |
|---|---|
| Execution platform | Kaggle Notebooks |
| GPU | One NVIDIA Tesla T4 (14.56 GiB reported) |
| Python | 3.13.18 (recorded CPU audit environment) |
| PyTorch | 2.11.0+cu130 (recorded GPU environment) |
| Transformers | 5.20.2 (recorded GPU environment) |
| Audio and data packages | NumPy, pandas, SoundFile, Hugging Face Datasets, matplotlib, RapidFuzz (where used) |
| Training / bootstrap seed | 42 |
| Fresh benchmark selection seed | 2026 |

Exact versions of all ancillary packages and CPU/RAM specifications were not recorded consistently. A complete historical environment lockfile and independent full-system rerun are not claimed.

### 07.2. Reproduction Procedure

1. Open the prepared [Kaggle dataset](https://www.kaggle.com/datasets/dilojanravindrarasa/asr-capstone-assets-v1) and the numbered notebook links in Section 04.
2. Attach the dataset and saved predecessor notebook outputs as Kaggle inputs. Each notebook's input-verification cells identify its required files and integrity checks.
3. Use one Tesla T4 GPU for training, inference and GPU profiling. Use CPU for data audits, recipe preparation, statistical analysis, resource selection and visualizations as appropriate.
4. Enable Internet access for external source retrieval where required. Configure `HF_TOKEN` through Kaggle Secrets for authenticated Hugging Face source acquisition; never store the token in the repository.
5. Execute the notebooks in dependency order: 01–04 data preparation; 05–06 augmentation and development recipes; 07–10 initial comparison; 11–12 audit and profiling; 13–15 extended adaptation; 16–17 fresh benchmark and inference; 18–20 statistics, selection and research evidence.
6. Save complete notebook versions and their outputs. For training resumption, verify the checkpoint identity, configuration, schedule and progress before continuing.

To reproduce final reporting without training, attach the verified saved evaluation and resource artifacts and rerun Notebooks 18–20. To inspect results without rerunning any experiment, open the saved outputs of Notebooks 17–20.

### 07.3. Reproducibility Evidence

| Evidence | Location |
|---|---|
| Dataset version, source provenance, manifests and hashes | [Persistent dataset](https://www.kaggle.com/datasets/dilojanravindrarasa/asr-capstone-assets-v1) · [Notebook 04](https://www.kaggle.com/code/dilojanravindrarasa/04-asr-data-preparation) |
| Deterministic augmentation and fixed development recipes | [Notebook 05](https://www.kaggle.com/code/dilojanravindrarasa/05-asr-noise-augmentation) · [Notebook 06](https://www.kaggle.com/code/dilojanravindrarasa/06-asr-eda-fixed-evaluation) |
| Extended protocol, checkpoint integrity and standardized resource profiling | [Notebook 11](https://www.kaggle.com/code/dilojanravindrarasa/11-asr-experimental-audit) · [Notebook 12](https://www.kaggle.com/code/dilojanravindrarasa/12-asr-resource-profiling) |
| Frozen model registry, fresh manifests and evaluation recipes | [Notebook 16](https://www.kaggle.com/code/dilojanravindrarasa/16-asr-fresh-evaluation-preparation) |
| Verified per-case predictions and inference measurements | [Notebook 17](https://www.kaggle.com/code/dilojanravindrarasa/17-asr-fresh-independent-evaluation) |
| Bootstrap results and paired uncertainty estimates | [Notebook 18](https://www.kaggle.com/code/dilojanravindrarasa/18-asr-statistical-analysis) |
| Budget recommendations and model-selection evidence | [Notebook 19](https://www.kaggle.com/code/dilojanravindrarasa/19-asr-resource-constrained-selection) |
| Final tables, figures, error analysis and SHA-256 inventory | [Notebook 20](https://www.kaggle.com/code/dilojanravindrarasa/20-asr-research-visualizations) |

============================================================================

## 08. Limitations and Conclusion

### Limitations

- Final evaluation uses controlled additive mixtures of read English speech and realistic interference sources rather than uncontrolled field recordings. The new speaker/source partitions are independent of project adaptation and development data, but upstream pretraining-data independence is not established.
- Training uses a bounded 20-hour speech subset, three epochs and a single training seed. The confidence intervals measure conditional speaker-sampling uncertainty, not training-seed variability.
- Aggregate noisy robustness improves, but some interference conditions regress and the unchanged M0 retains the best clean WER on the fresh benchmark.
- Resource measurements are hardware- and workload-specific; parameter-efficient adaptation does not imply inference compression, lower total energy consumption or a smaller deployed model.

### Conclusion

The project demonstrates a measured trade-off between recognition robustness and adaptation resources. Under the predefined combined limits of 35% trainable parameters, 2 GiB allocated GPU memory and 2 training-step hours, **M2 is the recommended configuration**. It improves noisy macro-WER from 30.459% to 27.153% relative to M0, while reducing trainable parameters by 69.939%, allocated GPU memory by 28.249% and measured training-step time by 30.006% relative to M3.

M3 achieves the best unrestricted noisy WER (19.829%), while the epoch-matched clean-only ablation demonstrates a 4.018 pp noisy-WER benefit from controlled noise augmentation. Together, these findings support an evidence-based approach to resource-constrained ASR adaptation rather than a claim that one model is universally superior.

Future work includes repeated training across seeds, external real-world noise benchmarks, and matched comparisons with other parameter-efficient methods.

**Implementation and final results:** [Kaggle notebook directory and results](#04-kaggle-datasets--notebook-works) · [Final experimental evidence](https://www.kaggle.com/code/dilojanravindrarasa/20-asr-research-visualizations)
