# Third-party notices

## ONNX Runtime Web 1.31.1

Files under `vendor/onnxruntime/` are unmodified distribution files from
`onnxruntime-web@1.31.1` (WASM build):

- `ort.wasm.min.js`
- `ort-wasm-simd-threaded.mjs`
- `ort-wasm-simd-threaded.wasm`

Copyright (c) Microsoft Corporation. ONNX Runtime is distributed under the
MIT License. Source: https://github.com/microsoft/onnxruntime

## Zero-DCE++

The Zero-DCE++ architecture and `zerodcepp_Epoch99.pth` weights are from the
official Zero-DCE_extension project by Chongyi Li et al. The project's
`zerodcepp_numpy.py` identifies that upstream as MIT licensed.

The browser port in `worker.js` is a JavaScript translation of the course
project's NumPy inference; `models/zerodcepp_weights.js` is a lossless base64
encoding of the supplied Float32 checkpoint tensors.

Source: https://github.com/Li-Chongyi/Zero-DCE_extension

## Retinexformer

`models/retinexformer.onnx` is an inference export of the official
Retinexformer architecture and the supplied official `LOL_v1.pth` checkpoint.
`models/retinexformer_ft_l1.onnx` and
`models/retinexformer_ft_dark_l1.onnx` are exports of the two 500-pair
fine-tuned checkpoints supplied with project version `(2)`. They share the
official architecture and are loaded only on demand for the exploratory panel.
See the upstream project and checkpoint terms before redistributing beyond
this course workbench.

Source: https://github.com/caiyuanhao1998/Retinexformer
