# ⚡ ER ZERO LATENCY
**Event-Driven Multimodal AI for Anticipatory Clinical Triage**

[![Mistral AI Hackathon](https://img.shields.io/badge/Mistral_AI-Hackathon_Submission-blue.svg)](#) [![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](#) [![Clinical AI](https://img.shields.io/badge/Domain-Clinical_AI-red.svg)](#)

## ⚕️ The Clinical Problem & Our Solution
In overcrowded Emergency Rooms, critical patient deterioration often goes unnoticed during the triage wait time. The bottleneck is not data collection, but the latency in processing actionable clinical events.

**ER ZERO LATENCY** transforms passive hospital CCTV into an active, zero-latency clinical co-pilot. By utilizing a highly optimized, event-driven computer vision pipeline, the system detects specific biomechanical distress markers (e.g., Levine's sign) and immediately triggers **Mistral AI** to correlate these physical cues with Patient Health Records (EHR). 

The goal is not to diagnose, but to dynamically re-prioritize the triage queue, alerting medical staff *before* traditional vitals are taken.

---

## 🧠 Mistral AI Integration: The Clinical Brain
This system relies entirely on Mistral AI to bridge the gap between raw pixel data and clinical meaning. We do not use Mistral as a simple text generator; it acts as our deterministic reasoning engine.

* **Structured Diagnostic Reasoning:** When the Vision Engine detects a critical physical marker, the payload (Marker type, patient EHR summary, time-series data) is sent to the Mistral API.
* **JSON Mode & Prompt Engineering:** We utilize Mistral's structured output capabilities with a strict zero-shot clinical prompt. Mistral evaluates the multimodal context and returns a structured JSON payload containing:
  * `triage_level` (1-5 based on Emergency Severity Index).
  * `clinical_correlation` (e.g., matching Levine's sign with a history of Hypertension).
  * `recommended_immediate_action` (e.g., "Prepare ECG").
* **Low-Latency Inference:** By sending highly compressed text payloads to Mistral instead of raw video frames, we achieve sub-second clinical reasoning.

---

## ⚙️ System Architecture (4-Engine Orchestration)

The system is built on an Asynchronous Multi-threading architecture to guarantee deterministic, non-blocking performance.

```text
[ CCTV / Camera Feed ] (30 FPS)
         │
         ▼
[ Event-Driven Trigger (Eco-Mode) ] ──(Idle: 85% GPU Saved)──┐
         │                                                   │
   (Motion/Posture Detected)                           (Trigger Active)
         │                                                   ▼
         ├──────────► [ VisionEngine ] (MediaPipe / Pose Tracking)
         │                  │
         ├──────────► [ FaceEngine ] (DeepFace / Async Identity Resolution)
         │                  │
         ▼                  ▼
[ Context Aggregator ] (Posture + Patient EHR Database)
         │
         ▼
[ MISTRAL CORE ] (Clinical Reasoning & Triage Output via API)
         │
         ▼
[ Alerting System ] ──► UI Dashboard (HUD) + VoiceEngine (ElevenLabs)
```

---

## 📊 Performance Benchmarks (Estimated)
To ensure viability in a real-world hospital environment, the system was optimized for hardware efficiency and speed:

| Metric | Target / Benchmark | Note |
| :--- | :--- | :--- |
| **Vision Inference** | `30 FPS` | Downscaled 640x360 processing pipeline. |
| **Eco-Mode Efficiency** | `~85% GPU savings` | Heavy compute is bypassed until motion threshold is met. |
| **Event-to-Trigger Latency** | `< 150 ms` | From physical gesture completion to system flag. |
| **Mistral API Reasoning** | `~800 - 1200 ms` | Payload processing and JSON response generation. |
| **Total Triage Latency** | `< 2.0 seconds` | From visual detection to actionable UI/Voice alert. |

---

## 🛡️ Clinical Disclaimer & AI Ethics (Crucial)
As a system designed with medical insight, strict ethical boundaries are enforced:

1. **Not a Diagnostic Tool:** ER ZERO LATENCY is strictly an **Anticipatory Triage Assistant**. Detecting Levine's sign flags a *potential* Acute Coronary Syndrome (ACS) risk to accelerate human intervention; it does not replace an ECG, Troponin test, or a physician's final judgment.
2. **Zero-Retention Privacy Policy:** The system processes video feeds in-memory (RAM). Frames are immediately overwritten. No video data or facial recognition embeddings are stored on disk after the patient's identity is resolved, ensuring full compliance with patient privacy standards (e.g., HIPAA concepts).

---

## 🎨 UI/UX Design
The interface is designed for high-stress clinical environments. Moving away from cluttered traditional EHRs, the UI uses a high-contrast, dark-mode layout with targeted color coding (e.g., Red for immediate critical alerts, Cyan for standby tracking) to reduce cognitive load on nursing staff.

---

## 🚀 Installation & Setup

**Prerequisites:**
* Python 3.9+
* API Keys for Mistral AI and ElevenLabs.

**1. Clone the Repository:**
```bash
git clone [https://github.com/WD-FAWZI/ER-Zero-Latency.git](https://github.com/WD-FAWZI/ER-Zero-Latency.git)
cd ER-Zero-Latency
```

**2. Install Dependencies:**
```bash
pip install -r requirements.txt
```

**3. Environment Configuration:**
Create a `.env` file in the root directory and add your keys:
```env
MISTRAL_API_KEY=your_mistral_key_here
ELEVENLABS_API_KEY=your_elevenlabs_key_here
```

**4. Run the Orchestrator:**
```bash
python main.py
```
*(To view the interactive architecture UI, open `presentation/index.html` in your browser).*

---

### Project Identity
**Architect & Medical Lead:** Dr. Mohamed Fawzi, MBBS | AI Solutions Architect
*Translating clinical workflows into deterministic AI architectures.*
