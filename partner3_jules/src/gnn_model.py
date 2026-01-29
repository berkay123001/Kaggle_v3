import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch_geometric.nn import GATv2Conv, GlobalAttention
except ImportError:
    # Fallback for environment without torch_geometric
    class GATv2Conv(nn.Module):
        def __init__(self, *args, **kwargs): super().__init__()
    class GlobalAttention(nn.Module):
        def __init__(self, *args, **kwargs): super().__init__()

class GeneGAT(nn.Module):
    """
    Graph Attention Network for Gene Perturbation Prediction.

    Treats genes as nodes in a graph. The model learns to propagate
    the effect of a perturbation from the source gene to all other genes
    through the network (PPI + Co-expression).
    """
    def __init__(
        self,
        num_genes: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2
    ):
        super(GeneGAT, self).__init__()

        self.num_genes = num_genes
        self.embedding_dim = embedding_dim

        # 1. Node Embeddings (Learnable representation for each gene)
        # Instead of static features, we learn what each gene 'is'
        self.gene_embedding = nn.Embedding(num_genes, embedding_dim)

        # 2. Perturbation Encoder
        # When gene i is perturbed, we add this vector to its embedding
        self.perturbation_embedding = nn.Embedding(num_genes, embedding_dim)

        # 3. GAT Layers
        # Propagate information across the graph
        self.conv1 = GATv2Conv(embedding_dim, hidden_dim, heads=num_heads, dropout=dropout, concat=True)
        # Output of conv1 is hidden_dim * num_heads

        self.conv2 = GATv2Conv(hidden_dim * num_heads, hidden_dim, heads=num_heads, dropout=dropout, concat=True)

        # 4. Output Layer
        # Project back to scalar (delta expression)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * num_heads, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, edge_index, perturbation_idx):
        """
        Args:
            edge_index (Tensor): shape (2, num_edges) - Graph connectivity
            perturbation_idx (Tensor): shape (batch_size,) - Indices of perturbed genes

        Returns:
            Tensor: shape (batch_size, num_genes) - Predicted delta expression
        """
        batch_size = perturbation_idx.size(0)

        # Initial node features: (num_genes, embedding_dim)
        x = self.gene_embedding.weight

        # Expand for batch: (batch_size, num_genes, embedding_dim)
        x_batch = x.unsqueeze(0).expand(batch_size, -1, -1).clone()

        # Inject perturbation info
        # We add the perturbation embedding to the specific node that is perturbed
        pert_embeds = self.perturbation_embedding(perturbation_idx) # (batch, embedding_dim)

        # Efficient scatter add or indexing
        # For simplicity in this template: loop (can be optimized)
        for i in range(batch_size):
            p_idx = perturbation_idx[i]
            x_batch[i, p_idx, :] += pert_embeds[i]

        # Flatten for PyG batching is tricky without Data object
        # So we'll process single graph for simplicity in this template,
        # or assume simple message passing.

        # NOTE: Standard GNNs usually work on (N, F).
        # For batching, we usually stack graphs diagonally.
        # Here we assume a shared static graph structure.

        # Let's iterate for this conceptual implementation
        outputs = []
        for i in range(batch_size):
            x_i = x_batch[i] # (num_genes, embedding_dim)

            # Layer 1
            x_i = self.conv1(x_i, edge_index)
            x_i = F.elu(x_i)

            # Layer 2
            x_i = self.conv2(x_i, edge_index)
            x_i = F.elu(x_i)

            # Output
            out = self.regressor(x_i) # (num_genes, 1)
            outputs.append(out.squeeze(-1))

        return torch.stack(outputs) # (batch_size, num_genes)

def create_model(num_genes=5127):
    return GeneGAT(num_genes=num_genes)
