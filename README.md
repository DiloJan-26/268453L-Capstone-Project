## 📊 **Resource-Efficient Adaptation of Automatic Speech Recognition under Realistic Noise Conditions**

## 01. Project Definition and rationale

**Primary question:** Can updating a limited subset of a pretrained speech recognition network increase robustness under controlled acoustic interference while using less adaptation capacity and measurable compute than more extensive tuning?

**RQ1 — robustness:** Does multi-condition noisy-speech adaptation reduce held-out WER and CER relative to the unchanged checkpoint, and at which noise levels/categories?  
**RQ2 — adaptation capacity:** Does updating more layers produce sufficiently better robustness to justify extra parameters, memory, and time?  
**RQ3 — generalization:** Do gains survive when evaluated on noise recordings not used for training, without unacceptable clean-speech regression?  
**RQ4 — resource evidence:** What are the measured peak GPU memory, wall-clock training duration, GPU-hours, trainable parameter fractions, and throughput for each training configuration?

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


### Experimental Model Configurations (M0, M1, M2)

All three configurations use the pretrained `facebook/wav2vec2-base-960h` ASR model, which contains 12 Transformer encoder layers. The experiment compares different levels of selective fine-tuning under controlled noisy-speech conditions.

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

- Evaluated M0, M1, and M2 on 600 held-out LibriSpeech recordings using independent test speakers and MUSAN noise sources.
- Generated 7,800 deterministic test cases per model across 13 acoustic conditions, totaling 23,400 model-case evaluations.
- Applied identical frozen-model inference, CTC decoding, and text normalization for fair comparison.
- Measured noisy macro-WER of 35.888% (M0), 34.832% (M1), and 33.322% (M2).
- Demonstrated a 2.566 percentage-point (7.15% relative) noisy-WER reduction for M2 versus M0, with a 0.781 percentage-point clean-WER increase.
- Analyzed performance across noise categories, SNR levels, and test subsets, alongside trainable parameters, training time, and inference efficiency.
- Performed paired speaker-level bootstrap analysis with 2,000 replicates and verified experiment reproducibility using SHA-256 checksums.
- Saved individual model predictions, evaluation metrics, statistical comparisons, resource summaries, and final result reports.


**Notebook Outputs:** Saved Kaggle notebook versions include generated artifacts, which can be accessed from each notebook's **Output** section.

============================================================================

## 05. Experimental Pipeline

The project follows a reproducible experimental pipeline to investigate resource-efficient adaptation of Wav2Vec2 for automatic speech recognition under noisy conditions. It compares a pretrained baseline with two selective fine-tuning configurations using controlled training and evaluation protocols.

```mermaid
flowchart TB

    subgraph DATA["01 — Data Preparation and EDA"]
        direction TB

        LS["LibriSpeech<br/>Speech Audio and Transcripts"]
        MUS["MUSAN<br/>Noise, Competing Speech and Music"]

        PRE["Speech Preprocessing<br/>16 kHz Mono Audio Validation<br/>Transcript Normalization"]
        EDA["Exploratory Data Analysis<br/>Audio Duration, Dataset Distributions<br/>and Noise Characteristics"]

        SPLIT["Speaker-Disjoint<br/>Speech Data Partitioning"]
        NSPLIT["Source-Disjoint<br/>Noise Data Partitioning"]

        TR["Training<br/>5,675 Utterances / 20 Hours"]
        DEV["Development Selection<br/>250 Dev-Clean Utterances"]
        TEST["Held-Out Test<br/>300 Test-Clean + 300 Test-Other"]

        NT["Training Noise<br/>36 Sources"]
        ND["Development Noise<br/>12 Sources"]
        NX["Test Noise<br/>12 Sources"]

        LS --> PRE
        PRE --> EDA
        PRE --> SPLIT
        MUS --> NSPLIT

        SPLIT --> TR
        SPLIT --> DEV
        SPLIT --> TEST

        NSPLIT --> NT
        NSPLIT --> ND
        NSPLIT --> NX
    end

    subgraph TRAIN["02 — Baseline and Selective Fine-Tuning"]
        direction TB

        BASE["Pretrained Wav2Vec2 Base 960h"]

        AUG["Deterministic Training Augmentation<br/>Clean and Noisy Speech<br/>Noise / Speech / Music<br/>20, 10, 5, 0 dB SNR"]

        M0["M0 — Pretrained Baseline<br/>No Fine-Tuning"]

        M1["M1 — Selective Fine-Tuning<br/>Last 2 Encoder Layers + CTC Head<br/>14.20M Trainable Parameters"]

        M2["M2 — Selective Fine-Tuning<br/>Last 4 Encoder Layers + CTC Head<br/>28.38M Trainable Parameters"]

        TR --> AUG
        NT --> AUG

        BASE --> M0
        BASE --> M1
        BASE --> M2

        AUG --> M1
        AUG --> M2
    end

    subgraph VALIDATION["03 — Development Evaluation and Checkpoint Selection"]
        direction TB

        DEVREC["Fixed Development Recipes<br/>250 Utterances × 13 Conditions<br/>3,250 Evaluation Cases"]

        DEVEVAL["Development Evaluation<br/>WER / CER Across Clean<br/>and 12 Noisy Conditions"]

        SELECT["Constrained Checkpoint Selection<br/>Minimize Noisy Macro-WER<br/>Clean-WER Regression ≤ 2 pp"]

        BEST1["Selected M1<br/>Epoch 2"]
        BEST2["Selected M2<br/>Epoch 3"]

        DEV --> DEVREC
        ND --> DEVREC

        DEVREC --> DEVEVAL
        M0 --> DEVEVAL
        M1 --> DEVEVAL
        M2 --> DEVEVAL

        DEVEVAL --> SELECT
        SELECT --> BEST1
        SELECT --> BEST2
    end

    subgraph EVALUATION["04 — Independent Test Evaluation"]
        direction TB

        TESTREC["Fixed Test Recipes<br/>600 Utterances × 13 Conditions<br/>7,800 Cases per Model"]

        INFER["Frozen ASR Inference<br/>M0 / Selected M1 / Selected M2<br/>Identical Audio and Decoding"]

        METRICS["Performance Evaluation<br/>Clean WER / CER<br/>Noisy Macro-WER / CER<br/>Noise Category and SNR"]

        ANALYSIS["Comparative Analysis<br/>Paired Bootstrap Uncertainty<br/>Trainable Parameters<br/>Training Cost and Inference RTF"]

        RESULTS["Experimental Findings<br/>23,400 Model-Case Evaluations<br/>Accuracy and Efficiency Trade-offs"]

        TEST --> TESTREC
        NX --> TESTREC

        TESTREC --> INFER
        M0 --> INFER
        BEST1 --> INFER
        BEST2 --> INFER

        INFER --> METRICS
        METRICS --> ANALYSIS
        ANALYSIS --> RESULTS
    end

    classDef data fill:#E8F1FF,stroke:#4075B8,color:#17365D
    classDef model fill:#E7F4E8,stroke:#388B50,color:#1D5630
    classDef evaluation fill:#FFF1DD,stroke:#D28A2A,color:#794500
    classDef output fill:#F0E8FF,stroke:#8657B5,color:#492878

    class LS,MUS,PRE,EDA,SPLIT,NSPLIT,TR,DEV,TEST,NT,ND,NX,AUG data
    class BASE,M0,M1,M2,BEST1,BEST2 model
    class DEVREC,DEVEVAL,SELECT,TESTREC,INFER,METRICS,ANALYSIS evaluation
    class RESULTS output
```

### Experimental Controls

- **Controlled adaptation:** M1 and M2 use identical pretrained initialization, training data, augmentation, optimization settings and training schedules. Only the number of trainable encoder layers differs.
- **Checkpoint selection:** Models are selected using development-set noisy macro-WER, subject to the predefined clean-WER regression constraint.
- **Independent testing:** Test speech and noise sources are isolated from training and development. The test set is not used for fine-tuning, hyperparameter tuning or checkpoint selection.
- **Reproducibility:** Fixed random seeds, deterministic augmentation recipes, model checkpoints and SHA-256 checksums support experiment verification.
