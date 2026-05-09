import torch
import torch.nn as nn


class Encoder(nn.Module):
    """
    KRSRL 使用的 Siamese 子网络。
    两个 Siamese 分支共享这个 Encoder。

    默认结构：
    input_dim -> 300 -> 50 -> repr_dim
    """

    def __init__(
            self,
            input_dim: int = 96,
            hidden_dim1: int = 300,
            hidden_dim2: int = 50,
            repr_dim: int = 50,
            dropout: float = 0.0,
    ):
        super().__init__()

        layers = [
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
        ]

        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        layers.extend([
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
        ])

        if repr_dim != hidden_dim2:
            layers.append(nn.Linear(hidden_dim2, repr_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_encoder_from_config(cfg: dict) -> Encoder:
    mcfg = cfg["model"]

    return Encoder(
        input_dim=mcfg.get("input_dim", 96),
        hidden_dim1=mcfg.get("hidden_dim1", 300),
        hidden_dim2=mcfg.get("hidden_dim2", 50),
        repr_dim=mcfg.get("repr_dim", 50),
        dropout=mcfg.get("dropout", 0.0),
    )
# Siamese encoder / representation model.
