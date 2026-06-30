# FraudGraph-AI 🕸️🚨

An enterprise-grade Graph Neural Network (GNN) system designed to detect organized financial fraud rings and money laundering networks in real-time.

![Graph Neural Network Visualization](https://via.placeholder.com/800x400?text=FraudGraph-AI+Visualization)

## 📌 Business Problem
Traditional tabular machine learning models (like Random Forests or XGBoost) look at individual transactions in isolation. They fail to detect **organized crime** where money moves through complex, multi-layered "fraud rings" (cycles) designed to obscure the source of funds.

**FraudGraph-AI** solves this by modeling financial transactions as a Graph. Using **PyTorch Geometric (GraphSAGE)**, the AI learns not just from an account's balance or age, but from the *behavior of its neighbors* up to N-degrees away.

## 🚀 Key Features
- **Graph Convolutional Networks (GraphSAGE):** Deep learning model trained on graph topology to detect anomalous subgraph structures.
- **Real-Time Force-Directed Visualization:** An interactive 2D/3D React dashboard that visualizes accounts as nodes and transactions as edges. Fraudulent accounts glow red dynamically.
- **FastAPI Backend:** High-performance REST API serving model predictions and network topology.
- **Synthetic Financial Graph Generator:** Custom built Erdos-Renyi network generator that injects realistic high-value fraud rings.

## 🛠️ Technology Stack
- **AI & ML:** PyTorch, PyTorch Geometric, Scikit-learn, Pandas, NetworkX
- **Backend:** FastAPI, Uvicorn, Python 3.11
- **Frontend:** React, Vite, react-force-graph
- **Data:** Synthetic embedded fraud rings generator

## 🏁 Quick Start

### 1. Backend Setup (PyTorch & FastAPI)
```bash
cd backend
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python data_generator.py # Generates nodes.csv and edges.csv
python train.py # Trains the GraphSAGE model
uvicorn main:app --port 8000
```

### 2. Frontend Setup (React Dashboard)
```bash
cd frontend
npm install
npm run dev
```

Visit `http://localhost:5173` (or `3000`) to view the interactive network!

## 🧠 Model Architecture
The system uses a 2-layer `SAGEConv` architecture. Message passing allows the model to aggregate features from connected nodes. If Account A is connected to Account B (which has suspicious activity), Account A's risk score inherently increases. This is impossible to achieve efficiently with traditional tabular ML.

---
*Developed as a portfolio project demonstrating advanced Graph Deep Learning capabilities.*
