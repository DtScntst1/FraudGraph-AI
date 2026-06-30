from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import torch
from model import FraudGraphSAGE
import os

app = FastAPI(title="FraudGraph-AI API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict to frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def load_inference_data():
    nodes_df = pd.read_csv('data/nodes.csv')
    edges_df = pd.read_csv('data/edges.csv')
    
    x = torch.tensor(nodes_df[['account_age_days', 'balance']].values, dtype=torch.float)
    x = (x - x.mean(dim=0)) / (x.std(dim=0) + 1e-8)
    edge_index = torch.tensor([edges_df['source'].values, edges_df['target'].values], dtype=torch.long)
    
    return nodes_df, edges_df, x, edge_index

@app.get("/api/graph")
def get_graph():
    if not os.path.exists('fraud_gnn.pth') or not os.path.exists('data/nodes.csv'):
        return {"error": "Graph or model not found. Please generate data and train the model first."}

    model = FraudGraphSAGE(in_channels=2, hidden_channels=16, out_channels=2)
    model.load_state_dict(torch.load('fraud_gnn.pth', map_location=torch.device('cpu')))
    model.eval()
        
    nodes_df, edges_df, x, edge_index = load_inference_data()
    
    with torch.no_grad():
        out = model(x, edge_index)
        preds = out.argmax(dim=1).numpy()
        probs = torch.nn.functional.softmax(out, dim=1).numpy()
        
    nodes_json = []
    for i, row in nodes_df.iterrows():
        nodes_json.append({
            "id": int(row['node_id']),
            "account_age_days": float(row['account_age_days']),
            "balance": float(row['balance']),
            "true_fraud": int(row['is_fraud']),
            "predicted_fraud": int(preds[i]),
            "fraud_probability": float(probs[i][1])
        })
        
    links_json = []
    for i, row in edges_df.iterrows():
        links_json.append({
            "source": int(row['source']),
            "target": int(row['target']),
            "amount": float(row['amount']),
            "is_flagged": int(row['is_flagged'])
        })
        
    return {"nodes": nodes_json, "links": links_json}

@app.get("/")
def health_check():
    return {"status": "FraudGraph-AI Backend is running", "docs": "/docs"}
