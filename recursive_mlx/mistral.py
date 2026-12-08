"""Pinned MLX-LM projections with Mistral's all-layer local attention."""
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import RotatingKVCache
from mlx_lm.models.llama import Model as Llama, ModelArgs


class Model(Llama):
    """Use the identical Llama module/weight mapping, but Mistral's causal mask."""

    def make_cache(self):
        window = self.args.sliding_window
        if window is None:
            return super().make_cache()
        return [RotatingKVCache(max_size=window) for _ in self.layers]

    def supplied_hidden(self, embeds, cache):
        window = self.args.sliding_window
        if cache is None:
            cache = (None,) * len(self.layers)
        mask = create_attention_mask(embeds, cache[0], window_size=window)
        hidden = embeds
        for layer, state in zip(self.layers, cache, strict=True):
            hidden = layer(hidden, mask=mask, cache=state)
        return self.model.norm(hidden)


def classes(config):
    if config.get('model_type') != 'mistral':
        raise ValueError('Mistral loader requires a Mistral config')
    return Model, ModelArgs
