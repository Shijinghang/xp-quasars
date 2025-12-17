import torch
import torch.nn as nn
from typing import Dict, List
from copy import deepcopy


class MLPEncoder(nn.Module):
    """Simple Multi-Layer Perceptron for coefficient input processing.
    
    This encoder transforms coefficient inputs through a series of linear layers
    with layer normalization, ReLU activation, and dropout for regularization.
    """

    def __init__(self, input_dim: int, hidden_dims: List[int]):
        super().__init__()
        prev_dim = input_dim
        layers = []
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            prev_dim = h
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SeparableConvBlock(nn.Module):
    """Depthwise Separable Convolution Block.
    
    Implements depthwise separable convolution which factorizes a standard convolution
    into a depthwise convolution and a pointwise convolution for efficiency.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class FluxCNN(nn.Module):
    """Separable Convolutional Neural Network for internal flux input processing.
    
    This network processes flux data using separable convolution blocks followed by
    adaptive pooling to extract meaningful features from spectral flux data.
    """

    def __init__(self, input_channels: int = 1, channels: List[int] = [64, 128, 256]):
        super().__init__()
        layers = []
        prev_c = input_channels
        for c in channels:
            layers.append(SeparableConvBlock(prev_c, c, kernel_size=10, padding=5))
            prev_c = c
        self.conv = nn.Sequential(*layers)
        self.pool1 = nn.AdaptiveAvgPool1d(1)
        self.pool2 = nn.AdaptiveMaxPool1d(1)

    def forward(self, x: torch.Tensor):
        x = self.conv(x)
        x1 = self.pool1(x).squeeze(-1)
        x2 = self.pool2(x).squeeze(-1)
        x = torch.concat([x1, x2], dim=-1)
        return x


class GatedFusion(nn.Module):
    """Gated Fusion Module for combining features from different modalities.
    
    This module uses a gating mechanism to selectively combine features from two
    different input sources, allowing the model to learn optimal fusion strategies.
    """

    def __init__(self, dim1: int, dim2: int, hidden_dim: int):
        super().__init__()
        self.fc = nn.Linear(dim1 + dim2, hidden_dim)
        self.gate = nn.Sequential(nn.Linear(dim1 + dim2, hidden_dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor):
        concat = torch.cat([feat1, feat2], dim=-1)
        fused = self.fc(concat)
        g = self.gate(concat)
        fused = fused * g  # Gated fusion
        fused = self.norm(fused)
        fused = self.relu(fused)
        fused = self.dropout(fused)
        return fused


class Head(nn.Module):

    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int, dropout: float = 0.3):
        super().__init__()
        prev_dim = input_dim
        layers = []
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.LayerNorm(dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        return self.head(x)


class SpecNet(nn.Module):
    """
    Cross-modal model with gated fusion: processes coefficient + internal flux data.
    
    This model combines coefficient data (processed by MLP) and flux data (processed by
    SeparableCNN) through a gated fusion mechanism for stellar classification.
    
    Args:
        coeff_input_dim: Dimension of coefficient input
        coeff_hidden_dims: Hidden layer dimensions for coefficient encoder
        flux_input_channels: Number of input channels for flux data
        flux_channels: Channel dimensions for flux encoder
        fusion_hidden: Hidden dimension for fusion layer
        head_layers: Dimensions for classification head layers
        output_dim: Number of output classes
        dropout: Dropout rate
        get_feature: Whether to return features instead of predictions
    """

    def __init__(self,
                 coeff_input_dim: int,
                 coeff_hidden_dims: List[int],
                 flux_input_channels: int,
                 flux_channels: List[int],
                 fusion_hidden: int,
                 head_layers: List[int],
                 output_dim: int = 3,
                 dropout: float = 0.3,
                 get_feature: bool = False):
        super().__init__()
        self.get_feature = get_feature
        self.coeff_encoder = MLPEncoder(coeff_input_dim, coeff_hidden_dims)

        self.flux_encoder = FluxCNN(flux_input_channels, flux_channels)

        coeff_feature_dim = coeff_hidden_dims[-1]
        flux_feature_dim = flux_channels[-1] * 2
        self.gate_fusion = GatedFusion(coeff_feature_dim, flux_feature_dim, fusion_hidden)

        self.head = Head(fusion_hidden, head_layers, output_dim, dropout)

    def forward(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
        coeff_input = data['coeff']
        flux_input = data['flux']
        coeff_feature = self.coeff_encoder(coeff_input)
        flux_feature = self.flux_encoder(flux_input)
        fused = self.gate_fusion(coeff_feature, flux_feature)
        if self.get_feature:
            return self.head(fused), fused
        else:
            return self.head(fused)


class FeatureTokenizer(nn.Module):
    """Feature Tokenizer for converting tabular data into token embeddings.
    
    This module converts continuous and categorical features into embeddings
    suitable for transformer-based processing.
    """

    def __init__(self, num_continuous: int, categories: List[int], dim: int):
        super().__init__()
        self.num_continuous = num_continuous
        self.num_categories = len(categories)

        self.cat_embeds = nn.ModuleList([nn.Embedding(card, dim) for card in categories]) if self.num_categories > 0 else None
        self.cont_embeds = nn.ModuleList([nn.Linear(1, dim) for _ in range(num_continuous)]) if num_continuous > 0 else None

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor):
        embeds = []
        if self.num_categories > 0:
            for i, emb in enumerate(self.cat_embeds):
                embeds.append(emb(x_cat[:, i]))
        if self.num_continuous > 0:
            for i, emb in enumerate(self.cont_embeds):
                embeds.append(emb(x_cont[:, i].unsqueeze(1)))
        return torch.stack(embeds, dim=1)


class CatNet(nn.Module):

    def __init__(self,
                 num_continuous: int,
                 categories: List[int],
                 d_model: int = 128,
                 n_heads: int = 4,
                 num_layers: int = 4,
                 output_dim: int = 3,
                 dropout: float = 0.1,
                 head_layers: List[int] = [],
                 get_feature: bool = False):
        super().__init__()
        self.num_continuous = num_continuous
        self.get_feature = get_feature

        self.feature_tokenizer = FeatureTokenizer(num_continuous, categories, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model,
                                                   nhead=n_heads,
                                                   dim_feedforward=d_model * 2,
                                                   dropout=dropout,
                                                   batch_first=True,
                                                   activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        self.head = Head(d_model, head_layers, output_dim, dropout)

    def forward(self, data: Dict[str, torch.Tensor]):
        x = data['catalog']
        continuous = x[:, :self.num_continuous]
        categories = deepcopy(x[:, self.num_continuous:]).long()
        tokens = self.feature_tokenizer(continuous, categories)
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)
        feature = self.transformer(tokens)[:, 0, :]
        if self.get_feature:
            return self.head(feature), feature
        else:
            return self.head(feature)


class BilinearFusion(nn.Module):

    def __init__(self, dim1=256, dim2=128, hidden_dim=256):
        super().__init__()
        self.proj1 = nn.Sequential(nn.Linear(dim1, hidden_dim), nn.ReLU(inplace=True), nn.LayerNorm(hidden_dim))
        self.proj2 = nn.Sequential(nn.Linear(dim2, hidden_dim), nn.ReLU(inplace=True), nn.LayerNorm(hidden_dim))
        self.out = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True), nn.LayerNorm(hidden_dim))

    def forward(self, feat1, feat2):
        f1 = self.proj1(feat1)
        f2 = self.proj2(feat2)
        inter = f1 * f2  # Hadamard product (explicit interaction)
        fused = self.out(inter + f1 + f2)  # residual + interaction
        return fused


class FusionNet(nn.Module):

    def set_catnet(self, pretrain: str):
        model_cfg = {
            'num_continuous': 11,
            'categories': [2, 2],
            'd_model': 128,
            'n_heads': 4,
            'num_layers': 4,
            'head_layers': [128],
            'get_feature': True,
            'output_dim': 3,
        }
        self.catnet = CatNet(**model_cfg)

        if pretrain:
            checkpoint = torch.load(pretrain, map_location='cuda', weights_only=False)
            self.catnet.load_state_dict(checkpoint['model'])
            self.catnet = self.catnet.float()

    def set_specnet(self, pretrain: str):
        model_cfg = {
            'coeff_input_dim': 110,
            'coeff_hidden_dims': [128, 128, 256, 256],
            'flux_input_channels': 1,
            'flux_channels': [16, 32, 64, 128],
            'fusion_hidden': 256,
            'head_layers': [128],
            'get_feature': True,
            'output_dim': 3,
        }
        self.specnet = SpecNet(**model_cfg)

        if pretrain:
            checkpoint = torch.load(pretrain, map_location='cuda', weights_only=False)
            self.specnet.load_state_dict(checkpoint['model'])
            self.specnet = self.specnet.float()

    def __init__(self,
                 fusion_hidden: int,
                 head_layers: List[int],
                 dropout: float = 0.3,
                 output_dim: int = 3,
                 meter_pretrain: str = '',
                 spectra_pretrain: str = ''):
        super().__init__()

        self.set_catnet(meter_pretrain)
        self.set_specnet(spectra_pretrain)

        for p in self.catnet.parameters():
            p.requires_grad = False
        for p in self.specnet.parameters():
            p.requires_grad = False
        self.gate_fusion = BilinearFusion(dim1=256, dim2=128, hidden_dim=fusion_hidden)
        self.head = Head(fusion_hidden, head_layers, output_dim, dropout)

    def forward(self, data: Dict[str, torch.Tensor]):
        _, cat_feature = self.catnet(data)
        _, spec_feature = self.specnet(data)
        feature = self.gate_fusion(spec_feature, cat_feature)
        return self.head(feature)

    def train(self, mode: bool = True):
        super().train(mode)
        self.catnet.eval()
        self.specnet.eval()
        return self
