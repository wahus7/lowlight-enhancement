# 低照度图像增强对比工作台

直接双击 `index.html`，使用 Chrome、Edge 或 Safari 打开即可，无需安装依赖或连接网络。请保留整个 `web` 文件夹。

上传或拖入图片后自动计算六种增强结果。调整 Gamma、去噪和后处理参数后，点击右侧刷新按钮重新计算。点击结果图片可滑动对比，点击下载按钮保存 PNG。

最大边长决定实际计算及导出尺寸（480、640 或 960 像素），大尺寸计算需要更长时间。

也可以在此目录运行 `python3 -m http.server 8000`，然后访问 http://localhost:8000。

`worker.js` 包含六种算法，使用独立线程计算；`samples.js` 内嵌样例，避免直接打开本地文件时 Canvas 的跨源限制；`icons.js` 提供离线图标。

运行算法回归检查：`node tests/worker.test.cjs`。
