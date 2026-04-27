<p align="center">
  <img src="https://img.shields.io/badge/Google-Solution_Challenge_2026-4285F4?style=for-the-badge&logo=google&logoColor=white" alt="Google Solution Challenge 2026"/>
  <img src="https://img.shields.io/badge/GNN-PyTorch_Geometric-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch Geometric"/>
  <img src="https://img.shields.io/badge/LLM-Gemini_1.5-8E75B2?style=for-the-badge&logo=google&logoColor=white" alt="Gemini"/>
  <img src="https://img.shields.io/badge/Frontend-Flutter-02569B?style=for-the-badge&logo=flutter&logoColor=white" alt="Flutter"/>
</p>

# Project Nexus — AI-Driven Supply Chain Resilience Engine

> **Predict. Explain. Heal.**
> A closed-loop system that uses Graph Neural Networks to forecast disruption ripple effects, Gemini to explain them in plain English, and Reinforcement Learning to autonomously reroute shipments — before delays cascade.

---

## 🌐 Overview

Global supply chains lose an estimated **$4 trillion annually** to disruptions. Today's monitoring tools only report *what already happened*. Project Nexus flips this paradigm by answering three questions simultaneously:

1. **What will happen?** — A GATv2 Graph Neural Network models the supply chain as a living graph and predicts how a delay at one node will propagate across the entire network.
2. **Why should I care?** — Google Gemini translates the GNN's risk scores into 2–3 sentence, human-readable alerts for logistics managers.
3. **What should I do?** — A Reinforcement Learning agent (PPO) evaluates alternative routes and recommends the optimal reroute, balancing delay, fuel cost, and emissions.

This **predict → explain → act** loop runs continuously, making Nexus a *self-healing network* rather than a passive dashboard.

---

## 🏗️ Architecture

```mermaid
graph TD
    subgraph "Layer 1 — Data Ingestion"
        A1[IoT / GPS Feeds] --> PS[Google Cloud Pub/Sub]
        A2[Weather API] --> PS
        A3[Traffic API] --> PS
        PS --> DF[Cloud Dataflow / Apache Beam]
    end

    subgraph "Layer 2 — Digital Twin"
        DF --> BQ[BigQuery — Feature Store]
        DF --> RD[Redis — Real-Time Cache]
        BQ <--> DT[Digital Twin Graph Manager]
        RD <--> DT
    end

    subgraph "Layer 3 — AI Engine"
        DT --> GNN["GNN Predictor (GATv2 — Vertex AI)"]
        GNN --> RL["RL Optimizer (PPO — Ray RLlib)"]
        GNN --> EX["Explainability Layer (Gemini API)"]
    end

    subgraph "Layer 4 — Application"
        GNN --> API[FastAPI Orchestrator]
        RL --> API
        EX --> API
        API --> WEB["Logistics Dashboard (Flutter Web)"]
        API --> MOB["Driver App (Flutter Mobile)"]
    end

    style GNN fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px
    style EX fill:#FFF3E0,stroke:#E65100,stroke-width:2px
    style RL fill:#E3F2FD,stroke:#1565C0,stroke-width:2px
```

---

## 🛠️ Technologies

| Layer | Technology | Purpose |
|---|---|---|
| **Cloud Infrastructure** | GCP (Cloud Run, Pub/Sub, BigQuery, Dataflow) | Serverless event streaming and data warehousing |
| **ML Training** | Vertex AI, PyTorch Geometric | GNN model training and deployment |
| **LLM Explainability** | Google Gemini 1.5 API | Plain-English disruption alerts |
| **RL Optimization** | Ray RLlib (PPO), Gymnasium | Autonomous rerouting policy |
| **Real-Time State** | Redis (Memorystore) | Sub-30ms digital twin graph queries |
| **Backend API** | FastAPI, Uvicorn | Orchestrator REST endpoints |
| **Frontend** | Flutter (Web + Mobile) | Logistics dashboard and driver app |
| **Auth / Messaging** | Firebase Auth, FCM | User authentication and push notifications |

---

## 📁 Project Structure

```
Project Nexus/
├── backend/
│   ├── api/
│   │   ├── orchestrator.py          # FastAPI server — GNN + Gemini + RL
│   │   └── test_orchestrator.py     # API test script
│   ├── data_pipeline/
│   │   └── mock_data_generator.py   # Synthetic event generator (10K+ events)
│   ├── digital_twin/
│   │   └── graph_manager.py         # Redis-backed graph CRUD
│   └── ml_models/
│       ├── gnn_model.py             # RipplePredictor (GATv2Conv, 3 layers)
│       ├── train_gnn.py             # Multi-task training loop
│       ├── data_prep.py             # Event → PyG graph snapshot pipeline
│       ├── rl_env.py                # Gymnasium MultiAgent environment
│       └── train_rl.py              # Ray RLlib PPO training script
├── nexus_frontend/                  # Flutter dashboard
│   └── lib/
│       ├── main.dart                # Material 3 themed app entry
│       ├── screens/                 # List, Detail, Settings screens
│       ├── providers/               # Riverpod state management
│       ├── services/                # API integration
│       └── models/                  # Data models
├── checkpoints/
│   └── best_model.pt               # Trained GNN weights
├── docs/                            # Design documents
└── requirements.txt
```

---

## 🚀 Setup Instructions

### Prerequisites

- Python 3.10+ with pip
- Flutter SDK 3.0+ (for the dashboard)
- Docker (for Redis, optional)
- Google Cloud SDK (optional, for Vertex AI / Gemini)

### 1. Clone & Install Python Dependencies

```bash
git clone https://github.com/<your-org>/project-nexus.git
cd project-nexus

python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install torch torch-geometric fastapi uvicorn redis faker tqdm scikit-learn joblib google-cloud-aiplatform gymnasium numpy
```

### 2. Start Redis (Optional — needed for live Digital Twin)

```bash
docker run -d --name nexus-redis -p 6379:6379 redis/redis-stack-server
```

> The orchestrator runs fine without Redis — it falls back to mock graph data for demo purposes.

### 3. Generate Synthetic Training Data

```bash
python backend/data_pipeline/mock_data_generator.py \
  --num_events 10000 \
  --output_file mock_events_large.jsonl \
  --simulation_days 7
```

### 4. Run the Data Preparation Pipeline

```bash
python backend/ml_models/run_data_prep.py
```

This produces `train.pt`, `val.pt`, and `test.pt` in `backend/ml_models/data/`.

### 5. Train the GNN Model (Optional)

A pre-trained checkpoint is included at `checkpoints/best_model.pt`. To retrain:

```bash
python backend/ml_models/train_gnn.py \
  --data_dir backend/ml_models/data \
  --epochs 100 \
  --batch_size 16 \
  --lr 0.001 \
  --patience 15
```

### 6. Start the Orchestrator API

```bash
python backend/api/orchestrator.py
```

The server launches on `http://localhost:8080`. Verify with:

```bash
curl http://localhost:8080/health
# → {"status":"ok"}
```

### 7. Run the Flutter Dashboard

```bash
cd nexus_frontend
flutter pub get
flutter run -d chrome
```

---

## 🎬 Demo Walkthrough

Once both the API server and Flutter app are running:

1. **View the Control Tower** — The shipment list screen shows 5 active shipments with color-coded risk chips (green/yellow/red).

2. **Identify a High-Risk Shipment** — Tap on **SHP-1001** (Port of Los Angeles → Retail Hub Chicago). It shows a **0.85 risk score** and a **+45 min expected delay**.

3. **Read the AI Explanation** — The Gemini-generated alert explains *why* the shipment is at risk in plain English.

4. **Apply the Reroute** — Tap "Apply Recommended Reroute", review the suggested alternative corridor in the confirmation dialog, and confirm. The UI updates in real-time.

5. **Pull to Refresh** — Drag down on the shipment list to re-fetch live risk scores from the GNN.

---

## 📊 Results & Metrics

| Metric | Value |
|---|---|
| GNN Training Loss (100 epochs) | 50.3 → 21.1 (58% reduction) |
| Positive Class Rate | 3.8% (realistic class imbalance) |
| Training Snapshots | 175 graph snapshots across 7 simulated days |
| Node Features | 10-dim (type, utilization, delay accumulators) |
| Edge Features | 4-dim (distance, traffic, weather, active flag) |
| RL Environment | 20 concurrent agents, 174-step episodes |
| API Latency (`/predict`) | < 500ms per request |
| Concurrent Requests | 5 parallel → all 200 OK |

---

## 📹 Demo Video

[▶️ Watch the Demo on YouTube](#) *(link to be added after recording)*

---

## 📄 License

This project was built for the **Google Solution Challenge 2026**. All rights reserved by the authors.

---

<p align="center">
  Built with ❤️ using Google Cloud, PyTorch Geometric, and Flutter
</p>
