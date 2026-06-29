import torch
import torch.nn.functional as F

from layers import AttentionModule,RETensorNetworkModule,DiffPool

from torch_geometric.nn import GCNConv, GINConv, ResGatedGraphConv, pool, norm,SAGPooling

from torch_geometric.nn.inits import reset
from torch_geometric.utils import to_dense_batch, to_dense_adj
from utils import cosine_attention, multi_perspective_match_func


class MPFER(torch.nn.Module):
    """
    MPFER
    """

    def __init__(self, args, number_of_labels):
        """
        :param args: Arguments object.
        :param number_of_labels: Number of node labels.
        """
        super(MPFER, self).__init__()
        self.args = args
        self.number_labels = number_of_labels
        self.setup_layers()
        self.reset_parameters()
        self.scale_init()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metric = args.metric

    def setup_layers(self):
        """
        Creating the layers.
        """
        self.pre = torch.nn.Linear(self.number_labels, self.args.hidden_dim)
        self.use_pe = self.args.use_pe
        if self.use_pe:
            hidden_dim = self.args.hidden_dim * 2
        else:
            hidden_dim = self.args.hidden_dim
        if self.args.gnn_operator == "gcn":
            self.convolution = lambda: GCNConv(hidden_dim, hidden_dim)
        elif self.args.gnn_operator == "rggc":
            self.convolution = lambda: ResGatedGraphConv(hidden_dim, hidden_dim, act=torch.nn.Sigmoid())
        elif self.args.gnn_operator == "gin":
            nn = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim),
            )
            self.convolution = lambda: GINConv(nn, train_eps=True)
        else:
            raise NotImplementedError("Unknown GNN-Operator.")


        self.attention = AttentionModule(self.args)
       
        self.conv_layers = torch.nn.ModuleList()
        for _ in range(self.args.k):
            self.conv_layers.append(self.convolution())
        self.tensor_network =RETensorNetworkModule(self.args)
        self.scoring_layer = torch.nn.Sequential(
            torch.nn.Linear(self.args.tensor_neurons, self.args.tensor_neurons),
            torch.nn.ReLU(),
            torch.nn.Linear(self.args.tensor_neurons, 1)
        )
        
        target_nodes_d = max(1, int(self.args.n_max_nodes * self.args.ratio_d))
        target_nodes_k = max(1, int(self.args.n_max_nodes * self.args.ratio_k))
        # DiffPool
        self.final_diffpool = DiffPool(hidden_dim, target_nodes_d)
        # SAGPooling
        self.final_sagpool = SAGPooling(hidden_dim, target_nodes_k)
        
        self.mp_weights_final = torch.nn.Parameter(torch.rand(self.args.mp_heads, hidden_dim))

        #FFN
        self.use_ffn=self.args.use_ffn
        self.bn_main_s = torch.nn.ModuleList([torch.nn.BatchNorm1d(hidden_dim) for _ in range(self.args.k)])
        self.ff_linear1_s = torch.nn.ModuleList([torch.nn.Linear(hidden_dim, hidden_dim * 2) for _ in range(self.args.k)])
        self.ff_linear2_s = torch.nn.ModuleList([torch.nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(self.args.k)])
        self.ff_dropout1_s = torch.nn.ModuleList([torch.nn.Dropout(self.args.dropout) for _ in range(self.args.k)])
        self.ff_dropout2_s = torch.nn.ModuleList([torch.nn.Dropout(self.args.dropout) for _ in range(self.args.k)])
        self.norm1_s = torch.nn.ModuleList([torch.nn.BatchNorm1d(hidden_dim) for _ in range(self.args.k)])
        self.norm2_s = torch.nn.ModuleList([torch.nn.BatchNorm1d(hidden_dim) for _ in range(self.args.k)])


        # Positional encoding.
        self.use_pe = self.args.use_pe
        if self.use_pe:
            input_size = self.args.pe_dim
            output_size = self.args.hidden_dim

            hidden_size = input_size * 2
            layers = []

            while hidden_size < output_size:
                layers.append(torch.nn.Linear(input_size, hidden_size))
                layers.append(torch.nn.ReLU())
                input_size = hidden_size
                hidden_size *= 2

            layers.append(torch.nn.Linear(input_size, output_size))
            self.embedding_pos_enc = torch.nn.Sequential(*layers)

        hidden_dim = self.args.hidden_dim * (self.args.k + 1)
        if self.use_pe:
            hidden_dim = hidden_dim * 2
        hidden_dim = hidden_dim + 2 * self.args.mp_heads
        self.post = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // self.args.reduction),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // self.args.reduction, self.args.hidden_dim)
        )

        self.alpha = torch.nn.Parameter(torch.Tensor(1))
        self.graphnorm = norm.GraphSizeNorm()


    def reset_parameters(self):
        reset(self.pre)
        reset(self.post)
        reset(self.scoring_layer)
        if self.use_pe:
            reset(self.embedding_pos_enc)

    def scale_init(self):
        torch.nn.init.constant_(self.alpha, 0)  
        self.delta = torch.nn.Parameter(torch.Tensor(1))
        torch.nn.init.constant_(self.delta, 1)
        
            
    def _ff_block(self, x, linear1, linear2, dropout1, dropout2):
        
        x = dropout1(F.relu(linear1(x)))
        x = dropout2(linear2(x))
        return x

    
    def convolutional_pass(self, edge_index, features):
      
      """
      Making convolutional pass.
      :param edge_index: Edge indices.
      :param features: Feature matrix.
      :return features: Abstract feature matrix.
      """
      x = features * (1 + self.delta)
      for i in range(self.args.k):
        features_prev = features
        
        features = self.conv_layers[i](features, edge_index)
        features = self.bn_main_s[i](features)
        features = F.relu(features)
        features = F.dropout(features, p=self.args.dropout, training=self.training)
        
        features = features + features_prev
        
        if self.use_ffn:
            features = features + self._ff_block(
                features, 
                self.ff_linear1_s[i], 
                self.ff_linear2_s[i],
                self.ff_dropout1_s[i], 
                self.ff_dropout2_s[i]
            )

        x = torch.cat((x, features), dim=1)
      return x,features
    
 
    def dual_path_pooling(self, final_node_emb, edge_index, batch):

        
        X_dense, mask_d = to_dense_batch(final_node_emb, batch, max_num_nodes=self.args.n_max_nodes)
        A_dense = to_dense_adj(edge_index, batch, max_num_nodes=self.args.n_max_nodes)
    
        # DiffPool
        Xd, Ad = self.final_diffpool(X_dense, A_dense, mask_d)  # (B, K_d, H)
        # SAGPooling
        x_s, ei_s, _, b_s, _, _ = self.final_sagpool(final_node_emb, edge_index, None, batch)
        Kk = max(1, int(self.args.n_max_nodes * self.args.ratio_k))
        Xk, mask_k = to_dense_batch(x_s, b_s, max_num_nodes=Kk)  # (B, K_k, H)
    
        att = cosine_attention(Xd, Xk)  # (B, K_d, K_k)
    
        weighted_d = Xd.unsqueeze(2) * att.unsqueeze(3)  # (B, K_d, K_k, H)
        att_sum_d = weighted_d.sum(dim=2)  # (B, K_d, H)
    
        weighted_k = Xk.unsqueeze(1) * att.unsqueeze(3)  # (B, K_d, K_k, H)
        att_sum_k = weighted_k.sum(dim=1)  # (B, K_k, H)
    
        s_d = multi_perspective_match_func(att_sum_d, att_sum_k, self.mp_weights_final)  # (B, K_d, P)
        s_k = multi_perspective_match_func(att_sum_k, att_sum_d, self.mp_weights_final)  # (B, K_k, P)
    
       
        g_d_P = s_d.sum(dim=1)  # (B, P)
        g_k_P = s_k.sum(dim=1)  # (B, P)

        mp_score = torch.cat([g_d_P, g_k_P], dim=1)  # (B, 2*P)
    
        return mp_score
      

    def forward(self, data):
        """
        Forward pass with graphs.
        :param data: Data dictionary.
        :return score: Similarity score.
        """
        edge_index_1 = data["g1"].edge_index.to(self.device)
        edge_index_2 = data["g2"].edge_index.to(self.device)
        features_1 = data["g1"].x.to(self.device)
        features_2 = data["g2"].x.to(self.device)
        batch_1 = (
            data["g1"].batch.to(self.device)
            if hasattr(data["g1"], "batch")
            else torch.tensor((), dtype=torch.long).new_zeros(data["g1"].num_nodes).to(self.device)
        )
        batch_2 = (
            data["g2"].batch.to(self.device)
            if hasattr(data["g2"], "batch")
            else torch.tensor((), dtype=torch.long).new_zeros(data["g2"].num_nodes).to(self.device)
        )

        features_1 = self.pre(features_1)
        features_2 = self.pre(features_2)

        features_1 = self.graphnorm(features_1, batch_1)
        features_2 = self.graphnorm(features_2, batch_2)

        if self.use_pe:
            pos_features_1 = self.embedding_pos_enc(data["g1"].pos_enc.to(self.device).float())
            pos_features_2 = self.embedding_pos_enc(data["g2"].pos_enc.to(self.device).float())
            features_1 = torch.cat((features_1, pos_features_1), dim=1)
            features_2 = torch.cat((features_2, pos_features_2), dim=1)

        abstract_features_1, final_node_emb_1 = self.convolutional_pass(edge_index_1, features_1)
        abstract_features_2, final_node_emb_2 = self.convolutional_pass(edge_index_2, features_2)

        pooled_attention_1 = self.attention(abstract_features_1, batch_1)
        pooled_attention_2 = self.attention(abstract_features_2, batch_2)
        pooled_sum_1 = pool.global_add_pool(abstract_features_1, batch_1)
        pooled_sum_2 = pool.global_add_pool(abstract_features_2, batch_2)
        if self.args.pool == 'att':
           pooled_features_1 = pooled_attention_1
           pooled_features_2 = pooled_attention_2
        elif self.args.pool == 'sum':
            pooled_features_1 = pooled_sum_1
            pooled_features_2 = pooled_sum_2
        else:
            raise NotImplementedError("Unknown pooling method.")

       
        mp_score_1 = self.dual_path_pooling(final_node_emb_1, edge_index_1, batch_1)
        
        mp_score_2 = self.dual_path_pooling(final_node_emb_2, edge_index_2, batch_2)

        # ========== 拼接原有图级特征和多视角匹配分数 ==========
        combined_features_1 = torch.cat([pooled_features_1, mp_score_1], dim=1)
        combined_features_2 = torch.cat([pooled_features_2, mp_score_2], dim=1)

        gx = self.post(combined_features_1)
        hx = self.post(combined_features_2)

        scores = self.tensor_network(gx, hx)

        score = self.scoring_layer(scores).view(-1)

        l2_score = torch.norm(gx - hx, dim=-1)

        if self.args.sim_dist == 'sim':
            score = torch.sigmoid(score)
            l2_score = torch.sigmoid(-l2_score).view(-1)

        if self.args.sim_dist == 'sim':
            score = self.alpha * score + (1 - self.alpha) * l2_score
          
        else:
            if self.metric == 'ged':
                score = -self.alpha * score + (1 - self.alpha) * l2_score
            else:
                score = self.alpha * score - (1 - self.alpha) * l2_score
                
        return score
       