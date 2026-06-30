import torch
from torch.nn import Linear
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class FraudGraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(FraudGraphSAGE, self).__init__()
        # GraphSAGE layers aggregate features from neighbors
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        # Linear layer for classification
        self.out = Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        # 1st Layer
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        
        # 2nd Layer
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        # Output prediction (2 classes: Normal or Fraud)
        x = self.out(x)
        return x
