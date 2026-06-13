import pytest
import torch
from torch_geometric.data import Data, Batch
from train_kaggle import DrugGNN

def create_synthetic_batch():
    # Create 2 small synthetic graphs
    # Graph 1: 3 nodes (atom_dim=50), 4 directed edges (bond_dim=12)
    x1 = torch.randn((3, 50))
    edge_index1 = torch.tensor([[0, 1, 1, 2],
                                 [1, 0, 2, 1]], dtype=torch.long)
    edge_attr1 = torch.randn((4, 12))
    
    # Graph 2: 2 nodes, 2 directed edges
    x2 = torch.randn((2, 50))
    edge_index2 = torch.tensor([[0, 1],
                                 [1, 0]], dtype=torch.long)
    edge_attr2 = torch.randn((2, 12))
    
    data1 = Data(x=x1, edge_index=edge_index1, edge_attr=edge_attr1)
    data2 = Data(x=x2, edge_index=edge_index2, edge_attr=edge_attr2)
    
    # Construct a batched object
    batch = Batch.from_data_list([data1, data2])
    return batch

@pytest.mark.parametrize("model_type", ["gcn", "gine", "dmpnn"])
def test_gnn_backbones(model_type):
    """
    Test that GCN, GINE, and D-MPNN backbones compile and execute a successful
    forward pass, returning the expected output dimensions.
    """
    batch = create_synthetic_batch()
    
    # Initialize the GNN model
    model = DrugGNN(
        model_type=model_type,
        atom_dim=50,
        bond_dim=12,
        hidden_dim=64,  # Use smaller hidden dimension for fast tests
        n_layers=2,
        n_tasks=11,
        dropout=0.1,
        mlp_hidden=64
    )
    
    model.eval()
    with torch.no_grad():
        preds = model(batch)
        
    # We batched 2 graphs, so output should be [2, 11]
    assert preds.shape == (2, 11), f"Expected shape (2, 11) for {model_type}, got {preds.shape}"
    assert not torch.isnan(preds).any(), f"NaNs detected in predictions for {model_type}"
    print(f"Forward pass for {model_type} successful!")
