import torch
import torch.nn as nn


class DeepFM(nn.Module):
    """
    DeepFM model for CTR prediction.

    DeepFM contains three parts:

    1. Linear part:
        Learns first-order feature effects.

    2. FM part:
        Learns second-order feature interactions.

    3. Deep part:
        Learns high-order nonlinear feature interactions from embeddings.
    """

    def __init__(
        self,
        num_features: int,
        num_fields: int,
        embed_dim: int = 8,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [128, 64]

        self.num_features = num_features
        self.num_fields = num_fields
        self.embed_dim = embed_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout

        self.bias = nn.Parameter(torch.zeros(1))

        self.linear = nn.Embedding(
            num_embeddings=num_features,
            embedding_dim=1,
        )

        self.embedding = nn.Embedding(
            num_embeddings=num_features,
            embedding_dim=embed_dim,
        )

        self.deep = self._build_mlp(
            input_dim=num_fields * embed_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

        self._init_weights()

    def _build_mlp(
        self,
        input_dim: int,
        hidden_dims: list[int],
        dropout: float,
    ) -> nn.Sequential:
        """
        Build the deep neural network part.
        """
        layers = []
        current_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim

        layers.append(nn.Linear(current_dim, 1))

        return nn.Sequential(*layers)

    def _init_weights(self):
        """
        Initialize model parameters.
        """
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.01)

        for module in self.deep:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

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

        # 1. Linear part
        linear_terms = self.linear(feature_indices) * values
        linear_output = linear_terms.sum(dim=1)

        # 2. Shared embeddings
        embeddings = self.embedding(feature_indices) * values

        # 3. FM second-order interaction part
        square_of_sum = embeddings.sum(dim=1) ** 2
        sum_of_square = (embeddings ** 2).sum(dim=1)

        fm_output = 0.5 * (
            square_of_sum - sum_of_square
        ).sum(dim=1, keepdim=True)

        # 4. Deep part
        deep_input = embeddings.reshape(embeddings.size(0), -1)
        deep_output = self.deep(deep_input)

        logits = self.bias + linear_output + fm_output + deep_output

        return logits.squeeze(1)