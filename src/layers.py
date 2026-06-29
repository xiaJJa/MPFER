import torch
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_add,scatter_max,scatter_softmax
import torch.nn as nn
from torch_geometric.nn.inits import reset
from torch_geometric.nn.dense import DenseGCNConv
class AttentionModule(torch.nn.Module):
    """
    SimGNN (https://arxiv.org/abs/1808.05689) Attention Module to make a pass on graph.
    """

    def __init__(self, args):
        """
        :param args: Arguments object.
        """
        super(AttentionModule, self).__init__()
        self.args = args
        self.hidden_dim = self.args.hidden_dim * (self.args.k + 1)
        if args.use_pe:
            self.hidden_dim = self.hidden_dim * 2
        self.setup_weights()
        self.init_parameters()

    def setup_weights(self):
        """
        Defining weights.
        """
        self.weight_matrix = torch.nn.Parameter(
            torch.Tensor(self.hidden_dim, self.hidden_dim)
        )

    def init_parameters(self):
        """
        Initializing weights.
        """
        torch.nn.init.xavier_uniform_(self.weight_matrix)

    def forward(self, x, batch, size=None):
        """
        Making a forward propagation pass to create a graph level representation.
        :param x: Result of the GNN.
        :param size: Dimension size for scatter_
        :param batch: Batch vector, which assigns each node to a specific example
        :return representation: A graph level representation matrix.
        """
        size = batch[-1].item() + 1 if size is None else size
        mean = scatter_mean(x, batch, dim=0, dim_size=size)
        transformed_global = torch.tanh(torch.mm(mean, self.weight_matrix))

        coefs = torch.sigmoid((x * transformed_global[batch]).sum(dim=1))
        weighted = coefs.unsqueeze(-1) * x

        return scatter_add(weighted, batch, dim=0, dim_size=size)

    def get_coefs(self, x):
        mean = x.mean(dim=0)
        transformed_global = torch.tanh(torch.matmul(mean, self.weight_matrix))

        return torch.sigmoid(torch.matmul(x, transformed_global))

class RETensorNetworkModule(torch.nn.Module):

    def __init__(self, args):
        """
        :param args: Arguments object.
        """
        super(RETensorNetworkModule, self).__init__()
        self.args = args
        self.setup_weights()
        self.init_parameters()

    def setup_weights(self):
        """
        Defining weights.
        """
        self.weight_matrix = torch.nn.Parameter(
            torch.Tensor(
                self.args.hidden_dim, self.args.hidden_dim, self.args.tensor_neurons
            )
        )

        self.weight_matrix_block = torch.nn.Parameter(
            torch.Tensor(self.args.tensor_neurons, 2 * self.args.hidden_dim)
        )

        # Bias term b
        self.bias = torch.nn.Parameter(torch.Tensor(self.args.tensor_neurons, 1))

    def init_parameters(self):
        """
        Initializing weights.
        """
        torch.nn.init.xavier_uniform_(self.weight_matrix)
        torch.nn.init.xavier_uniform_(self.weight_matrix_block)
        torch.nn.init.xavier_uniform_(self.bias)

    def cosine_similarity(self, h_i, h_j):
        """
        Calculate cosine similarity: DIST(h_i, h_j) = (h_i · h_j) / (||h_i|| ||h_j||)
        :param h_i: First embedding vector (batch_size, hidden_dim)
        :param h_j: Second embedding vector (batch_size, hidden_dim)
        :return: Cosine similarity (batch_size, 1)
        """
        epsilon = 1e-8
        # Calculate dot product along feature dimension
        dot_product = torch.sum(h_i * h_j, dim=1, keepdim=True)  # (batch_size, 1)
        # Calculate norms
        norm_i = torch.norm(h_i, p=2, dim=1, keepdim=True)  # (batch_size, 1)
        norm_j = torch.norm(h_j, p=2, dim=1, keepdim=True)  # (batch_size, 1)
        # Calculate cosine similarity
        cosine_sim = dot_product / (norm_i * norm_j + epsilon)  # (batch_size, 1)
        return cosine_sim

    def forward(self, embedding_1, embedding_2):
        """
        Making a forward propagation pass to create a similarity vector.
        :param embedding_1: Result of the 1st embedding after attention (h_i).
        :param embedding_2: Result of the 2nd embedding after attention (h_j).
        :return scores: A similarity score vector.
        """
        batch_size = len(embedding_1)

        # Calculate difference vector: (h_j - h_i)
        diff = embedding_2 - embedding_1
        scoring = torch.matmul(
            diff, self.weight_matrix.view(self.args.hidden_dim, -1)
        )
        scoring = scoring.view(batch_size, self.args.hidden_dim, -1).permute([0, 2, 1])
        scoring = torch.matmul(
            scoring, diff.view(batch_size, self.args.hidden_dim, 1)
        ).view(batch_size, -1)

        combined_representation = torch.cat((embedding_2, embedding_1), 1)
        block_scoring = torch.t(
            torch.mm(self.weight_matrix_block, torch.t(combined_representation))
        )

        # Combine Part 1 and Part 2: scoring + block_scoring
        combined = scoring + block_scoring

        # Calculate cosine similarity: DIST(h_i, h_j)
        cosine_sim = self.cosine_similarity(embedding_1, embedding_2)

        # Multiply by cosine similarity: (scoring + block_scoring) × DIST + bias
        cosine_sim_expanded = cosine_sim.expand_as(combined)
        scores_before_activation = combined * cosine_sim_expanded + self.bias.view(-1)

        # Apply ReLU activation: f_3(·)
        scores = F.relu(scores_before_activation)

        return scores


class DiffPool(torch.nn.Module):
    def __init__(self, feature_size, output_num, bias=True):
        super(DiffPool, self).__init__()
        self.bias = bias
        self.feature_size = feature_size
        self.output_num = output_num
        self.embed = DenseGCNConv(self.feature_size, self.feature_size, bias=self.bias)
        self.pool = DenseGCNConv(self.feature_size, self.output_num, bias=self.bias)
        

    def forward(self, feat, adj, mask):
        z = self.embed(feat, adj, mask)
        #z = F.relu(z)
        z = z + feat
        # if self.final_layer:
        #     s = torch.ones(feat.size(0), feat.size(1), self.output_num, device=feat.device)
        # else:
        #     s = F.softmax(self.pool(feat, adj, mask), dim=2)
        s = F.softmax(self.pool(feat, adj, mask), dim=2)
        x_new = torch.matmul(s.transpose(1, 2), z)
        a_new = torch.matmul(torch.matmul(s.transpose(1, 2), adj), s)
        return x_new, a_new

