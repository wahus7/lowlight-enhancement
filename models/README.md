# Browser model assets

These files are generated from project versions (1) and (2) and are served as
static assets. No Python or PyTorch is needed when visiting the workbench.

| File | Source | SHA-256 |
|---|---|---|
| `zerodcepp_weights.js` | `lowlight/weights/zerodcepp_Epoch99.pth`, converted with `zerodcepp_numpy._load_pth()` | `4fdf34de89474307850a15fe66b80c52fe340d786ced7856187db3d51d26269b` |
| `retinexformer.onnx` | `lowlight/weights/LOL_v1.pth` + `lowlight/vendor/rf_arch/RetinexFormer_arch.py`, exported with dynamic H/W axes at opset 18 | `562f1cf771a4d88fc1b364021db26668b6b785cf5cfa30543a6e7caa58ef9f21` |
| `retinexformer_ft_l1.onnx` | `(2)` `lowlight/weights/retinexformer_finetuned500_l1.pth`, same architecture and export settings | `046b63ab27a1cff32dfaf342e6bec6f8beba3a426f7d7e708b6995824e99f703` |
| `retinexformer_ft_dark_l1.onnx` | `(2)` `lowlight/weights/retinexformer_finetuned500_dark_l1.pth`, same architecture and export settings | `f3a84021fae8599d4135e26ae434a50b0aa5c4fc1d56dc667d1895097ebef54f` |

Each ONNX graph was checked against its own PyTorch checkpoint on multiple
input sizes. After applying the wrapper's `[0, 1]` clamp, the maximum absolute
difference is below `1e-5`. In the browser, both fine-tuned outputs also matched
a Python ONNX Runtime reference within one 8-bit rounding level.

Rebuild from the workbench repository root:

```bash
python tools/export_models.py \
  --lowlight-dir "../低照度图像增强_工程文件 (2)/lowlight"
```

The official model and Zero-DCE++ are used by the main comparison. The two
fine-tuned Retinexformer files are exploratory assets and are fetched only when
selected in the collapsed panel. The earlier `(1)` 8/10-pair exploratory
checkpoints are intentionally not exported.
