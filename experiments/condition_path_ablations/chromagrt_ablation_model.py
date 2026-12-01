"""Experimental ChromaGRT variants with one condition-integration path."""

from __future__ import annotations

import torch

from src.training.model_backends.chromagrt_model import ChromaGRTRegressor


def _mean_pool_atoms(x, padding_mask):
    valid_nodes = (~padding_mask).unsqueeze(-1)
    return (x * valid_nodes).sum(dim=1) / valid_nodes.sum(dim=1).clamp(min=1)


class FilmOnlyChromaGRTRegressor(ChromaGRTRegressor):
    """Condition the pooled molecular representation through FiLM only."""

    def __init__(self, condition_dim, target_mean, target_std, config):
        super().__init__(condition_dim, target_mean, target_std, config)
        del self.condition_node_projection
        del self.condition_node_bias

    def forward(self, batch):
        x = self._node_features(batch)
        attn_bias = self.distance_bias(batch["distance"])
        padding_mask = batch["padding_mask"]
        condition_embedding = self._encode_conditions(batch)

        for layer in self.layers:
            x = layer(x, attn_bias, padding_mask)

        graph_embedding = _mean_pool_atoms(x, padding_mask)
        gamma, beta = self.film(condition_embedding).chunk(2, dim=1)
        model_input = graph_embedding * (1 + gamma) + beta
        return self.regression_head(model_input)


class GlobalNodeOnlyChromaGRTRegressor(ChromaGRTRegressor):
    """Condition the molecular graph through the global condition node only."""

    def __init__(self, condition_dim, target_mean, target_std, config):
        super().__init__(condition_dim, target_mean, target_std, config)
        del self.film

    def forward(self, batch):
        x = self._node_features(batch)
        attn_bias = self.distance_bias(batch["distance"])
        atom_padding_mask = batch["padding_mask"]
        condition_embedding = self._encode_conditions(batch)

        batch_size = x.shape[0]
        condition_node = self.condition_node_projection(condition_embedding).unsqueeze(1)
        x = torch.cat([x, condition_node], dim=1)
        condition_padding = torch.zeros(
            (batch_size, 1),
            dtype=torch.bool,
            device=atom_padding_mask.device,
        )
        padding_mask = torch.cat([atom_padding_mask, condition_padding], dim=1)
        attn_bias = self._append_attention_node(attn_bias, self.condition_node_bias)

        for layer in self.layers:
            x = layer(x, attn_bias, padding_mask)

        graph_embedding = _mean_pool_atoms(x[:, :-1], atom_padding_mask)
        return self.regression_head(graph_embedding)


ABLATION_MODELS = {
    "film_only": FilmOnlyChromaGRTRegressor,
    "global_node_only": GlobalNodeOnlyChromaGRTRegressor,
}

