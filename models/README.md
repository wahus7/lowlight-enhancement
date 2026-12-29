# Browser model assets

These files are generated from the new project version and are served as static
assets. No Python or PyTorch is needed when visiting the workbench.

| File | Source | SHA-256 |
|---|---|---|
| `zerodcepp_weights.js` | `lowlight/weights/zerodcepp_Epoch99.pth`, converted with `zerodcepp_numpy._load_pth()` | `4fdf34de89474307850a15fe66b80c52fe340d786ced7856187db3d51d26269b` |
| `retinexformer.onnx` | `lowlight/weights/LOL_v1.pth` + `lowlight/vendor/rf_arch/RetinexFormer_arch.py`, exported with dynamic H/W axes at opset 18 | `562f1cf771a4d88fc1b364021db26668b6b785cf5cfa30543a6e7caa58ef9f21` |

The ONNX graph was checked against the original PyTorch `Retinexformer` raw
output on multiple input sizes. After applying the wrapper's `[0, 1]` clamp,
the maximum absolute difference is below `1e-5`.

Rebuild from the workbench repository root:

```bash
python tools/export_models.py \
  --lowlight-dir "../低照度图像增强_工程文件 (1)/lowlight"
```

Only the official pretrained inference weights used by the new version's main
comparison are exported. The exploratory fine-tuned checkpoints are not part
of this workbench.
