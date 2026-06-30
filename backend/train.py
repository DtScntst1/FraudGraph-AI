import torch
import pandas as pd
from torch_geometric.data import Data
from model import FraudGraphSAGE
import torch.nn.functional as F

def load_data():
    print("Loading data from CSV...")
    nodes_df = pd.read_csv('data/nodes.csv')
    edges_df = pd.read_csv('data/edges.csv')
    
    # Extract Node Features: account_age_days, balance
    x = torch.tensor(nodes_df[['account_age_days', 'balance']].values, dtype=torch.float)
    
    # Normalize features (Standardization)
    x = (x - x.mean(dim=0)) / (x.std(dim=0) + 1e-8)
    
    # Labels (0: Normal, 1: Fraud)
    y = torch.tensor(nodes_df['is_fraud'].values, dtype=torch.long)
    
    # Edges (Source -> Target)
    edge_index = torch.tensor([edges_df['source'].values, edges_df['target'].values], dtype=torch.long)
    
    # Create PyTorch Geometric Data object
    data = Data(x=x, edge_index=edge_index, y=y)
    
    # Create random train/test splits (80% train, 20% test)
    num_nodes = data.num_nodes
    indices = torch.randperm(num_nodes)
    train_size = int(num_nodes * 0.8)
    
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    
    train_mask[indices[:train_size]] = True
    test_mask[indices[train_size:]] = True
    
    data.train_mask = train_mask
    data.test_mask = test_mask
    
    return data

def train():
    data = load_data()
    print("Initializing FraudGraphSAGE Model...")
    # in_channels=2 (age, balance), hidden=16, out=2 (binary classes)
    model = FraudGraphSAGE(in_channels=2, hidden_channels=16, out_channels=2)
    
    # Adam Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    # Class weights if highly imbalanced, but we'll use standard CrossEntropy first
    criterion = torch.nn.CrossEntropyLoss()
    
    print("Starting Training...")
    model.train()
    for epoch in range(1, 201):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        
        # Calculate loss ONLY on training nodes
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        # Evaluate every 20 epochs
        if epoch % 20 == 0:
            model.eval()
            pred = model(data.x, data.edge_index).argmax(dim=1)
            correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
            acc = int(correct) / int(data.test_mask.sum())
            print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Test Accuracy: {acc:.4f}')
            model.train()
            
    # Save the trained model for FastAPI to use
    torch.save(model.state_dict(), 'fraud_gnn.pth')
    print("Model training complete. Weights saved to 'fraud_gnn.pth'.")

if __name__ == "__main__":
    train()
