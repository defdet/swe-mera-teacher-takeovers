"""Select a representative layer subset for the optional short warmup."""

def partial_layers(order, layer_types):
    gdn = [i for i in order if layer_types[i] == 'linear_attention']
    attn = [i for i in order if layer_types[i] == 'full_attention']
    if len(gdn) < 2 or not attn:
        raise ValueError('partial warmup requires at least two GDN and one full-attention layer')
    # The lowest LoRA layer skips mixer backward; another GDN above it is
    # essential for warming the ordinary recurrent backward path.
    return [i for i in order if i in {gdn[0], gdn[1], attn[0]}]
