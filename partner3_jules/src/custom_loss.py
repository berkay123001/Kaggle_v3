import torch
import torch.nn as nn
import torch.nn.functional as F

class CompetitionLoss(nn.Module):
    """
    Combined Loss function for Echoes of Silenced Genes competition.
    Optimizes a combination of WMAE and Wcos.

    Loss = lambda_wmae * WMAE_Loss + lambda_wcos * (1 - Wcos_Score)
    """
    def __init__(self, lambda_wmae=1.0, lambda_wcos=1.0, alpha=0.2, beta=2.0):
        super(CompetitionLoss, self).__init__()
        self.lambda_wmae = lambda_wmae
        self.lambda_wcos = lambda_wcos
        self.alpha = alpha
        self.beta = beta

    def smoothstep(self, x):
        """Smoothstep function: 3x^2 - 2x^3"""
        return 3 * x**2 - 2 * x**3

    def compute_weights(self, y_true, epsilon=1e-8):
        """
        Compute weights based on ground truth absolute values.
        Corresponds to the competition metric where weights emphasize
        highly expressed/changed genes.
        """
        abs_values = torch.abs(y_true)
        # Sum over genes (dim 1)
        sum_abs = torch.sum(abs_values, dim=1, keepdim=True)
        return abs_values / (sum_abs + epsilon)

    def wmae_loss(self, y_pred, y_true):
        """
        Weighted Mean Absolute Error Loss.
        """
        weights = self.compute_weights(y_true)
        # Element-wise weighted absolute error
        loss = torch.sum(weights * torch.abs(y_true - y_pred), dim=1)
        return torch.mean(loss)

    def wcos_loss(self, y_pred, y_true):
        """
        Weighted Cosine Similarity Loss.
        We maximize similarity, so we minimize (1 - similarity).
        """
        abs_true = torch.abs(y_true)
        max_val, _ = torch.max(abs_true, dim=1, keepdim=True)

        # Avoid division by zero
        max_val = max_val + 1e-8

        # Normalize
        normalized = abs_true / max_val

        # Smoothstep gating
        # clip((x - alpha) / (beta - alpha), 0, 1)
        x_clamped = torch.clamp((normalized - self.alpha) / (self.beta - self.alpha), 0, 1)
        gate_weights = self.smoothstep(x_clamped)

        weights_sq = gate_weights ** 2

        # Weighted Cosine
        # sum(w^2 * y_true * y_pred)
        numerator = torch.sum(weights_sq * y_true * y_pred, dim=1)

        # sqrt(sum(w^2 * y_true^2)) * sqrt(sum(w^2 * y_pred^2))
        denom_true = torch.sqrt(torch.sum(weights_sq * y_true ** 2, dim=1))
        denom_pred = torch.sqrt(torch.sum(weights_sq * y_pred ** 2, dim=1))

        denominator = denom_true * denom_pred + 1e-8

        wcos = numerator / denominator

        # We want to maximize wcos, so minimize 1 - wcos
        return torch.mean(1.0 - wcos)

    def forward(self, y_pred, y_true):
        loss_wmae = self.wmae_loss(y_pred, y_true)
        loss_wcos = self.wcos_loss(y_pred, y_true)

        total_loss = self.lambda_wmae * loss_wmae + self.lambda_wcos * loss_wcos

        return total_loss, loss_wmae, loss_wcos
