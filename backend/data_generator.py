import networkx as nx
import pandas as pd
import random
import os

def generate_fraud_graph(num_nodes=1000, num_edges=3000, num_fraud_rings=5, ring_size=10):
    """
    Generates a synthetic financial transaction graph with embedded fraud rings.
    Normal accounts have random transactions. Fraud accounts have cyclic, high-value transfers.
    """
    print("Generating synthetic graph structure...")
    # Directed graph because money flows from source to target
    G = nx.erdos_renyi_graph(n=num_nodes, p=num_edges/(num_nodes*(num_nodes-1)/2), directed=True)
    
    # Add node attributes
    for i in G.nodes():
        G.nodes[i]['is_fraud'] = 0
        G.nodes[i]['account_age_days'] = random.randint(1, 3650)
        G.nodes[i]['balance'] = round(random.uniform(10, 50000), 2)
        
    # Inject fraud rings (cycles/cliques)
    print(f"Injecting {num_fraud_rings} fraud rings of size {ring_size}...")
    fraud_nodes = set()
    node_list = list(G.nodes())
    for _ in range(num_fraud_rings):
        ring = random.sample(node_list, ring_size)
        for i in range(ring_size):
            u = ring[i]
            v = ring[(i + 1) % ring_size]
            # Fraudulent transactions are typically high value
            amount = round(random.uniform(50000, 150000), 2)
            G.add_edge(u, v, amount=amount, is_flagged=1)
            G.nodes[u]['is_fraud'] = 1
            fraud_nodes.add(u)
            
    # Add normal edge attributes
    for u, v in G.edges():
        if 'amount' not in G[u][v]:
            G[u][v]['amount'] = round(random.uniform(10, 1000), 2)
            G[u][v]['is_flagged'] = 0
            
    # Convert to DataFrames for easy PyTorch Geometric ingestion
    print("Exporting graph to CSV format...")
    nodes_data = []
    for n, data in G.nodes(data=True):
        nodes_data.append({
            'node_id': n,
            'account_age_days': data['account_age_days'],
            'balance': data['balance'],
            'is_fraud': data['is_fraud']
        })
    nodes_df = pd.DataFrame(nodes_data)
    
    edges_data = []
    for u, v, data in G.edges(data=True):
        edges_data.append({
            'source': u,
            'target': v,
            'amount': data['amount'],
            'is_flagged': data['is_flagged']
        })
    edges_df = pd.DataFrame(edges_data)
    
    # Save to data directory
    os.makedirs('data', exist_ok=True)
    nodes_df.to_csv('data/nodes.csv', index=False)
    edges_df.to_csv('data/edges.csv', index=False)
    
    print(f"Graph generated successfully!")
    print(f"Total Nodes: {len(nodes_df)} ({len(fraud_nodes)} fraudulent)")
    print(f"Total Edges: {len(edges_df)}")
    return nodes_df, edges_df

if __name__ == "__main__":
    generate_fraud_graph()
