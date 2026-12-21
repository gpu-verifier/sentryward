# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/05-layer-norm.py
"""Triton tutorial 05 _layer_norm_bwd_dwdb: column sums of the fp16 partial-gradient buffers, f32 accumulation,
stored as fp16 (dw = _dw.sum(0), db = _db.sum(0))."""
import torch


def reference(DW, DB):
    return DW.float().sum(dim=0).to(DW.dtype), DB.float().sum(dim=0).to(DB.dtype)
