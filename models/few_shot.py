import torch
import torch.nn as nn
import torch.nn.functional as F

class FewShotFeatureExtractor(nn.Module):
    """
    Standard 4-layer CNN feature extractor for few-shot learning.
    Inputs: [Batch, 1, 88, 88] (GEI images are grayscale)
    Outputs: Feature maps of size [Batch, 64, 5, 5] (or flat vector of 1600)
    """
    def __init__(self, out_flat=False):
        super(FewShotFeatureExtractor, self).__init__()
        self.out_flat = out_flat
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2) # 88x88 -> 44x44
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2) # 44x44 -> 22x22
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2) # 22x22 -> 11x11
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2) # 11x11 -> 5x5
        )

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        if self.out_flat:
            out = out.view(out.size(0), -1)
        return out


class PrototypicalNetwork(nn.Module):
    """
    Prototypical Networks (Snell et al., NIPS 2017)
    Classifies query samples by calculating Euclidean distances to support prototypes.
    """
    def __init__(self):
        super(PrototypicalNetwork, self).__init__()
        self.encoder = FewShotFeatureExtractor(out_flat=True)

    def forward(self, support_x, query_x, n_way, k_shot):
        """
        support_x: [n_way * k_shot, 1, 88, 88]
        query_x: [n_query, 1, 88, 88]
        Returns: logits of size [n_query, n_way] representing class scores.
        """
        # Extract embeddings
        support_emb = self.encoder(support_x) # [n_way * k_shot, D]
        query_emb = self.encoder(query_x)     # [n_query, D]
        
        # Calculate prototypes
        # Reshape to group by class: [n_way, k_shot, D]
        support_emb = support_emb.view(n_way, k_shot, -1)
        prototypes = support_emb.mean(dim=1) # [n_way, D]
        
        # Calculate Euclidean distances: d(q, p) = ||q - p||^2
        # Use broadcasting to get [n_query, n_way]
        # (q - p)^2 = q^2 - 2qp + p^2
        query_sq = torch.sum(query_emb ** 2, dim=1, keepdim=True) # [n_query, 1]
        proto_sq = torch.sum(prototypes ** 2, dim=1, keepdim=True).t() # [1, n_way]
        prod = torch.matmul(query_emb, prototypes.t()) # [n_query, n_way]
        
        distances = query_sq - 2 * prod + proto_sq # [n_query, n_way]
        
        # Return negative distances as logits (nearer prototype = higher logit)
        return -distances


class MatchingNetwork(nn.Module):
    """
    Matching Networks (Vinyals et al., NIPS 2016)
    Classifies queries using an attention mechanism over support set embeddings.
    """
    def __init__(self):
        super(MatchingNetwork, self).__init__()
        self.encoder = FewShotFeatureExtractor(out_flat=True)

    def forward(self, support_x, query_x, support_y_onehot, n_way, k_shot):
        """
        support_x: [n_way * k_shot, 1, 88, 88]
        query_x: [n_query, 1, 88, 88]
        support_y_onehot: [n_way * k_shot, n_way] (one-hot labels of support set)
        Returns: class probabilities [n_query, n_way]
        """
        # Extract embeddings
        support_emb = self.encoder(support_x) # [N_s, D] where N_s = n_way * k_shot
        query_emb = self.encoder(query_x)     # [N_q, D]
        
        # Normalize embeddings to unit vectors for cosine similarity
        support_emb_norm = F.normalize(support_emb, p=2, dim=1)
        query_emb_norm = F.normalize(query_emb, p=2, dim=1)
        
        # Compute Cosine Similarity between each query and all support samples
        # shape: [N_q, N_s]
        similarity = torch.matmul(query_emb_norm, support_emb_norm.t())
        
        # Apply temperature scaling to control entropy of attention
        temperature = 0.1
        attention = F.softmax(similarity / temperature, dim=1) # [N_q, N_s]
        
        # Predict query labels as weighted combination of support labels
        # [N_q, N_s] x [N_s, n_way] -> [N_q, n_way]
        preds = torch.matmul(attention, support_y_onehot)
        return preds


class RelationNetwork(nn.Module):
    """
    Relation Networks (Sung et al., CVPR 2018)
    Uses a convolutional relation module to learn similarity metric dynamically.
    """
    def __init__(self):
        super(RelationNetwork, self).__init__()
        self.encoder = FewShotFeatureExtractor(out_flat=False) # Outputs [Batch, 64, 5, 5]
        
        # Relation module: takes concatenated features [Batch, 128, 5, 5] and outputs score
        self.relation_module = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2), # 5x5 -> 2x2
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU() # 2x2 -> 2x2
        )
        
        self.fc = nn.Sequential(
            nn.Linear(64 * 2 * 2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid() # Similarity score in [0, 1]
        )

    def forward(self, support_x, query_x, n_way, k_shot):
        """
        support_x: [n_way * k_shot, 1, 88, 88]
        query_x: [n_query, 1, 88, 88]
        Returns: relation scores [n_query, n_way]
        """
        # Extract features (not flattened)
        support_feat = self.encoder(support_x) # [N_s, 64, 5, 5]
        query_feat = self.encoder(query_x)     # [N_q, 64, 5, 5]
        
        N_s = support_feat.size(0)
        N_q = query_feat.size(0)
        
        # Compute prototypes in feature map space (average per class)
        # Reshape to [n_way, k_shot, 64, 5, 5] and take mean
        support_feat = support_feat.view(n_way, k_shot, 64, 5, 5)
        prototypes_feat = support_feat.mean(dim=1) # [n_way, 64, 5, 5]
        
        # We compare each query against each class prototype
        # Replicate queries and prototypes for concatenation
        # query: [N_q, 64, 5, 5] -> [N_q, n_way, 64, 5, 5]
        query_feat_ext = query_feat.unsqueeze(1).repeat(1, n_way, 1, 1, 1)
        # proto: [n_way, 64, 5, 5] -> [N_q, n_way, 64, 5, 5]
        proto_feat_ext = prototypes_feat.unsqueeze(0).repeat(N_q, 1, 1, 1, 1)
        
        # Concatenate along channel dimension: [N_q * n_way, 128, 5, 5]
        cat_feat = torch.cat((query_feat_ext, proto_feat_ext), dim=2)
        cat_feat = cat_feat.view(N_q * n_way, 128, 5, 5)
        
        # Pass through relation module
        rel_feat = self.relation_module(cat_feat)
        rel_feat = rel_feat.view(rel_feat.size(0), -1)
        
        # Output relation score (similarity)
        rel_score = self.fc(rel_feat) # [N_q * n_way, 1]
        rel_score = rel_score.view(N_q, n_way)
        
        return rel_score
