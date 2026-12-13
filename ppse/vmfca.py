import torch
from torch import nn


class VMFCA(nn.Module):
    """Eq. 17–19 with spatial visual tokens within each frame."""

    def __init__(self, context, channels, width, heads):
        super().__init__()
        self.motion = nn.Linear(context, width)
        self.visual = nn.Linear(channels, width)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width * 2, width),
        )
        self.project = nn.Linear(2 * width, context)

    def forward(self, context, tokens):
        b, t, _ = context.shape
        if tokens.ndim != 4 or tokens.shape[:2] != (b, t) or tokens.size(2) < 2:
            raise ValueError(
                "VMFCA requires [B,T,N,C] with at least two spatial tokens"
            )
        query = self.motion(context.flatten(0, 1)).unsqueeze(1)
        image = self.visual(tokens.flatten(0, 1))
        attended, weights = self.attend(query, image, image)
        detail = self.ffn(query + attended + image.mean(1, keepdim=True))
        fused = self.project(torch.cat((detail, query), -1))
        return fused.reshape(b, t, -1), weights.reshape(b, t, -1)
