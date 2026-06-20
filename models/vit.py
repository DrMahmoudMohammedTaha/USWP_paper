import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchEmbedding(nn.Module):
    """
    Splits image into patches and projects them to a vector space of dimension 'embed_dim'.
    Input: [Batch, 1, H, W]
    Output: [Batch, Num_Patches, Embed_Dim]
    """
    def __init__(self, in_channels=1, patch_size=8, embed_dim=128, img_size=88):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # We can implement patch splitting & projection using a single Convolutional layer
        self.projection = nn.Conv2d(
            in_channels, embed_dim, 
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # [B, 1, 88, 88] -> [B, D, 11, 11]
        x = self.projection(x)
        # [B, D, 11, 11] -> [B, D, 121]
        x = x.flatten(2)
        # [B, D, 121] -> [B, 121, D]
        x = x.transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self Attention (MHSA) mechanism.
    """
    def __init__(self, embed_dim=128, num_heads=4, dropout=0.1):
        super(MultiHeadSelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, C = x.shape
        # qkv: [B, N, 3*C] -> [B, N, 3, num_heads, head_dim] -> transpose to [3, B, num_heads, N, head_dim]
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2] # each of size [B, num_heads, N, head_dim]
        
        # Scaled dot-product attention
        # [B, num_heads, N, head_dim] x [B, num_heads, head_dim, N] -> [B, num_heads, N, N]
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        
        # Weighted sum: [B, num_heads, N, N] x [B, num_heads, N, head_dim] -> [B, num_heads, N, head_dim]
        out = attn @ v
        # Transpose back and flatten heads: [B, N, num_heads * head_dim] -> [B, N, C]
        out = out.transpose(1, 2).reshape(B, N, C)
        
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class MLP(nn.Module):
    """
    Feed-forward network inside the Transformer layer.
    """
    def __init__(self, in_features, hidden_features, dropout=0.1):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerEncoderBlock(nn.Module):
    """
    A single Transformer Encoder Block containing LayerNorm, MHSA, and MLP with residual connections.
    """
    def __init__(self, embed_dim=128, num_heads=4, mlp_dim=256, dropout=0.1):
        super(TransformerEncoderBlock, self).__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformerGEI(nn.Module):
    """
    Vision Transformer (ViT) implementation adapted for Gait Energy Images.
    Splits 88x88 grayscale GEIs into patches, projects, adds CLS token, position embedding,
    processes with Transformer Encoder blocks, and classifies CLS token output.
    """
    def __init__(self, img_size=88, patch_size=8, num_classes=4, 
                 embed_dim=128, depth=4, num_heads=4, mlp_dim=256, dropout=0.1):
        super(VisionTransformerGEI, self).__init__()
        
        self.patch_embed = PatchEmbedding(
            in_channels=1, 
            patch_size=patch_size, 
            embed_dim=embed_dim, 
            img_size=img_size
        )
        num_patches = self.patch_embed.num_patches
        
        # Learnable Class Token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # 1D Positional Embedding (+1 for CLS token)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        
        # Stack of Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_dim, dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Classification Head
        self.head = nn.Linear(embed_dim, num_classes)

        # Initialize parameters
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        B = x.shape[0]
        # 1. Project patches
        x = self.patch_embed(x) # [B, num_patches, embed_dim]
        
        # 2. Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1) # [B, 1, embed_dim]
        x = torch.cat((cls_tokens, x), dim=1) # [B, num_patches + 1, embed_dim]
        
        # 3. Add position embeddings
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # 4. Pass through Transformer Blocks
        for block in self.blocks:
            x = block(x)
            
        # 5. Extract CLS token representation
        x = self.norm(x)
        cls_token_out = x[:, 0] # [B, embed_dim]
        
        # 6. Classification layer
        out = self.head(cls_token_out)
        return out
