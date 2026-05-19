import torch
import torch.nn as nn


class FactorizationMachine(nn.Module):
    """
    Factorization Machine for CTR prediction.

    The model contains:

    1. Global bias
    2. Linear term
    3. Second-order feature interaction term

    Formula
    -------
    y = bias
        + sum_i w_i x_i
        + 1/2 * sum_f [ (sum_i v_if x_i)^2 - sum_i (v_if x_i)^2 ]

    where:
        w_i is the linear weight for feature i
        v_i is the embedding vector for feature i
    """

    def __init__(
        self,
        num_features: int,
        embed_dim: int = 8,
    ):
        super().__init__()

        self.num_features = num_features
        self.embed_dim = embed_dim

        self.bias = nn.Parameter(torch.zeros(1))

        self.linear = nn.Embedding(
            num_embeddings=num_features,
            embedding_dim=1,
        )

        self.embedding = nn.Embedding(
            num_embeddings=num_features,
            embedding_dim=embed_dim,
        )

        self._init_weights()

    def _init_weights(self):
        """
        Initialize FM parameters.
        """
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.01)

    def forward(
        self,
        feature_indices: torch.Tensor,
        feature_values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        feature_indices:
            LongTensor with shape [batch_size, num_fields]

        feature_values:
            FloatTensor with shape [batch_size, num_fields]

        Returns
        -------
        logits:
            FloatTensor with shape [batch_size]
        """
        values = feature_values.unsqueeze(-1)

        linear_terms = self.linear(feature_indices) * values
        linear_output = linear_terms.sum(dim=1)

        embeddings = self.embedding(feature_indices) * values

        square_of_sum = embeddings.sum(dim=1) ** 2
        sum_of_square = (embeddings ** 2).sum(dim=1)

        interaction_output = 0.5 * (
            square_of_sum - sum_of_square
        ).sum(dim=1, keepdim=True)

        logits = self.bias + linear_output + interaction_output

        return logits.squeeze(1)