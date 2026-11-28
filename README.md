# 视频超分辨率与插帧

把 480p 30fps 视频增强为 1920×1080、60fps 的 MP4。
FFmpeg 将输入按原始时间轴采样到 30fps。Real-ESRGAN x2plus 分块放大，RIFE 4.25 在相邻帧之间生成中间帧，NVENC 编码 H.264。
画面按显示宽高比缩放，必要时填充黑边。检测到硬切时沿用上一帧，避免跨镜头插帧。完整处理 AAC 输入时直接复用音轨，片段处理时重新编码对应的音频。

## 获取代码

```powershell
git clone --recursive https://github.com/esch30636/video-enhancement.git
```

模型权重由 Git LFS 托管，克隆时会自动取回。`Practical-RIFE` 是子模块，指向 4.25 所用的提交；忘记 `--recursive` 时执行 `git submodule update --init`。

## 在 legion 上运行

```powershell
Set-Location 'D:\Repositories\video-enhancement'
& 'D:\Applications\Anaconda3\envs\super_res\python.exe' -B .\enhance.py `
  .\input-480p30.mp4 .\output\new-1080p60.mp4
```

将输入和输出替换为实际路径，输出必须是尚不存在的 `.mp4` 文件。用 `--start 10 --duration 3` 处理从第 10 秒开始的 3 秒片段。显存紧张时可降低 `--tile` 或用 `--rife-scale 0.5`。

## 修复已导出的成片

`restore_export.py` 处理已经导出的 1080p60 文件：扫描帧间差异找出重复帧，用 RIFE 在相邻的有效帧之间补出中间帧，硬切处保持原样。`--cadence` 可以复用已扫描的帧差结果。

```powershell
& 'D:\Applications\Anaconda3\envs\super_res\python.exe' -B .\restore_export.py `
  .\export-1080p60.mp4 .\restored-1080p60.mp4
```

## 运行环境

- 支持 CUDA 与 NVENC 的 NVIDIA 显卡。`enhance.py` 在 `torch.cuda.is_available()` 为假时直接报错。
- `super_res` 的 Python 3.9、PyTorch 2.5.1+cu121、Torchvision 0.20.1、BasicSR 1.4.2 和 Real-ESRGAN 0.3.0。
- `video2mp3\Library\bin` 中的 FFmpeg 和 FFprobe。用 `--ffmpeg-dir` 可指定其他支持 NVENC 的构建。
- [Real-ESRGAN x2plus](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1) 权重位于 `models\RealESRGAN_x2plus.pth`。
- [Practical-RIFE](https://github.com/hzwer/Practical-RIFE/tree/bbfd2ea90910789a860ea3e2b32a240cd577b75e) 源码位于 `Practical-RIFE`，4.25 官方权重及推理模块位于 `models\train_log`。

## 样片

输入取自项目第一段素材，经 FFmpeg 转为 854×480、30fps，共 3 秒；成片为 1920×1080、60fps。`output` 目录只保存本地成片，不纳入版本库。
