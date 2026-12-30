# 低照度图像增强对比工作台

第六组课程项目的对比页面，对齐工程文件 `(2)` 的 8 种主对比方法，并额外提供默认折叠的 500 对合成数据微调探索。页面在浏览器本地完成全部推理，不上传图片，也不需要独立后端。

## 方法分组

页面按新版工程的主对比实验展示 8 种方法和原始输入：

| 分组 | 方法 |
|---|---|
| 传统图像处理 | 直接 Gamma (0.45)、直方图均衡 HE、CLAHE、Retinex（高斯光照）、Retinex（引导光照） |
| 神经网络 | Zero-DCE++（官方预训练，仅推理）、Retinexformer（官方 `LOL_v1` 权重，仅推理） |
| 我们的方法 | 引导滤波 + 暗部加权 NLM + 自适应输出端后处理 |

`(2)` 的 Ours 默认参数为 `gamma=0.50`、`denoise_h=0.18`。输出端后处理按输入噪声自适应：输入噪声估计低于 `0.03` 时关闭；高噪声输入使用滑块设定的强度（默认 `0.05`）。

神经网络分组标题下保留主对比说明“官方预训练权重，仅推理”。其下另有默认折叠的 **微调探索（500 对合成数据）**，不计入主对比 8 种方法：

| 选择 | 使用的权重 |
|---|---|
| 官方 | 官方 `LOL_v1`，与主对比的 Retinexformer 相同 |
| L1 微调 | `(2)` 的 500 对合成微调权重，普通 L1 |
| 暗部加权 L1 | `(2)` 的 500 对合成微调权重，暗部加权 L1 |
| 噪声门控 | 复用主页面已有的输入噪声估计：`<0.03` 用官方，`>=0.03` 用普通 L1 微调 |

探索面板内固定显示范围提示：“合成域探索；部分训练、验证图源与原基准重复，结果不代表真实夜景泛化。”该提示来自对 `(2)` 数据源的核对：`extra_src` 中部分照片与原 `src_*` 或课程 `p2` 同源，因此微调结果只作探索展示。

两个微调 ONNX 均按需加载：默认页面只请求官方 `retinexformer.onnx`；展开面板时默认复用官方主结果，不额外下载；只有选中 L1 微调或暗部加权 L1（或高噪声下运行门控）时才请求对应微调文件。门控不会融合两个输出，只做模型切换。

## 运行与审核

推荐通过 HTTP(S) 打开，GitHub Pages 会自动部署 `main` 分支：

https://wahus7.github.io/lowlight-enhancement/

本地审核：

```bash
python3 -m http.server 8000
# 打开 http://127.0.0.1:8000/
```

直接双击 `index.html` 时，传统方法、Zero-DCE++ 与 Ours 仍可运行；Retinexformer 主卡片与微调探索需要加载 ONNX 模型和 WebAssembly，浏览器会阻止 `file://` 下的这类请求，因此对应区域会明确显示“模型不可用”，请改用上面的 HTTP(S) 入口。

上传或拖入图片后会自动计算全部方法。调整 Gamma、反射层去噪 `h` 和高噪声后处理强度后，点击右侧刷新按钮重新计算。点击结果图片可滑动对比原图，点击下载按钮可保存 PNG 或当前 Ours 结果。

最大边长决定实际计算及导出尺寸（480、640 或 960 像素）。Zero-DCE++ 与 Retinexformer 的输出都会按新版工程脚本对齐、裁剪到当前计算尺寸。

## 推理实现

- `worker.js`：浏览器端传统算法、Ours 和 Zero-DCE++；Zero-DCE++ 是 `lowlight/src/zerodcepp_numpy.py` 的 JavaScript 移植，权重以 base64 Float32 随 `models/zerodcepp_weights.js` 分发。
- `app.js`：页面分组、指标、交互、Retinexformer 的 ONNX Runtime Web 推理，以及折叠的微调探索面板。推理在 4 像素反射填充后运行，输入输出裁剪与 `lowlight/src/retinexformer_torch.py` 一致；探索面板复用了 Worker 返回的输入噪声估计。
- `models/retinexformer.onnx`：官方 `LOL_v1.pth` 导出的动态尺寸 ONNX（opset 18）。
- `models/retinexformer_ft_l1.onnx`、`models/retinexformer_ft_dark_l1.onnx`：`(2)` 两个 500 对微调权重的动态尺寸 ONNX（opset 18），只在探索面板选中对应模型时按需下载。
- `vendor/onnxruntime/`：随站点分发的 ONNX Runtime Web `1.31.1` WASM 运行时，不依赖 CDN；在普通静态托管上使用单线程 WASM。
- `icons.js`、`samples.js`：离线图标与内嵌样例，保持原有离线样例与拖拽体验。

模型资产的来源、校验和与重建方法见 `models/README.md` 和 `tools/export_models.py`。

## 回归检查

```bash
node tests/worker.test.cjs
```

该检查覆盖 Worker 内的 7 种方法（含 Zero-DCE++）、竖向/横向/小尺寸图像以及固定种子的合成暗光重复性。三份 Retinexformer ONNX 均与各自 PyTorch 权重核对；浏览器端主推理、微调探索四种选择、门控分支、按需加载、下载与移动端布局另通过真实 Chrome 与 Python ONNX Runtime 对照验证。

## 第三方组件

见 `THIRD_PARTY_NOTICES.md`。
