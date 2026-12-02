"""Cache Qwen's output-head inputs as the final standard layerwise unit."""
from collections.abc import MutableSequence
from contextlib import contextmanager
import hashlib
import inspect


class DecoderHeadView(MutableSequence):
    def __init__(self,model):self.model=model
    @property
    def layers(self):return self.model.model.language_model.layers
    def __len__(self):return len(self.layers)+1
    def __getitem__(self,index):
        if isinstance(index,slice):return [self[i] for i in range(*index.indices(len(self)))]
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        return self.model.lm_head if index==len(self.layers) else self.layers[index]
    def __setitem__(self,index,value):
        if index<0:index+=len(self)
        if index==len(self.layers):self.model.lm_head=value
        elif 0<=index<len(self.layers):self.layers[index]=value
        else:raise IndexError(index)
    def __delitem__(self,index):raise TypeError('Fixed calibration unit view')
    def insert(self,index,value):raise TypeError('Fixed calibration unit view')


@contextmanager
def cache_output_head():
    from modelopt.torch.quantization.utils.layerwise_calib import LayerActivationCollector
    original=LayerActivationCollector.get_decoder_layers
    source=inspect.getsource(original)
    if 'LayerActivationCollector._decoder_layer_support' not in source:raise RuntimeError('Installed decoder discovery changed')
    def discover(model):
        if type(model).__name__=='Qwen3_5ForConditionalGeneration':return DecoderHeadView(model)
        return original(model)
    LayerActivationCollector.get_decoder_layers=staticmethod(discover)
    try:yield {'discovery_source_sha256':hashlib.sha256(source.encode()).hexdigest()}
    finally:LayerActivationCollector.get_decoder_layers=staticmethod(original)
