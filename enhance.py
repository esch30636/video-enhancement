import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as vision_transforms

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
FFMPEG_DIR = Path("D:/Applications/Anaconda3/envs/video2mp3/Library/bin")
INPUT_FPS = 30
OUTPUT_FPS = 60
CANVAS = (1920, 1080)

# BasicSR 1.4.2 imports rgb_to_grayscale from Torchvision's removed module.
sys.modules["torchvision.transforms.functional_tensor"] = vision_transforms
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

sys.path.insert(0, str(ROOT / "Practical-RIFE"))
sys.path.insert(0, str(MODELS))
from model.pytorch_msssim import ssim_matlab
from train_log.RIFE_HDv3 import Model as RIFEModel


def load_models(tile):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Run with legion's super_res Python.")
    net = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64,
        num_block=23, num_grow_ch=32, scale=2,
    )
    upscaler = RealESRGANer(
        scale=2, model_path=str(MODELS / "RealESRGAN_x2plus.pth"),
        model=net, tile=tile, tile_pad=16, half=True, gpu_id=0,
    )
    rife = RIFEModel()
    rife.load_model(str(MODELS / "train_log"), -1)
    rife.eval()
    rife.device()
    return upscaler, rife


def video_layout(stream):
    width, height = stream["width"], stream["height"]
    sar = stream.get("sample_aspect_ratio", "1:1")
    pixel_aspect = 1.0
    if ":" in sar and sar != "0:1":
        sar_num, sar_den = map(int, sar.split(":"))
        pixel_aspect = sar_num / sar_den
    rotation = next(
        (int(item["rotation"]) for item in stream.get("side_data_list", [])
         if "rotation" in item),
        0,
    )
    if rotation % 180 == 90:
        width, height = height, width
        pixel_aspect = 1 / pixel_aspect

    display_width = width * pixel_aspect
    fit = min(CANVAS[0] / display_width, CANVAS[1] / height)
    scaled_width = max(2, 2 * round(display_width * fit / 2))
    scaled_height = max(2, 2 * round(height * fit / 2))
    return width, height, scaled_width, scaled_height


def interpolate(rife, previous, current, scale):
    if np.array_equal(previous, current):
        return previous, "static"
    height, width = previous.shape[:2]
    frames = np.stack((previous, current))[:, :, :, ::-1].copy()
    pair = torch.from_numpy(frames).to("cuda").permute(0, 3, 1, 2).float() / 255
    small = F.interpolate(pair, (32, 32), mode="bilinear", align_corners=False)
    if ssim_matlab(small[0:1], small[1:2]).item() < 0.2:
        return previous, "cut"
    block = int(128 / scale)
    pair = F.pad(pair, (0, -width % block, 0, -height % block))
    middle = rife.inference(pair[0:1], pair[1:2], 0.5, scale)
    middle = middle[0, [2, 1, 0], :height, :width].permute(1, 2, 0)
    return (middle * 255).round().clamp(0, 255).byte().cpu().numpy(), "ai"


@torch.inference_mode()
def process(args, ffmpeg, stream, scratch):
    width, height, scaled_width, scaled_height = video_layout(stream)
    size = scaled_width, scaled_height
    upscaler, rife = load_models(args.tile)
    torch.cuda.reset_peak_memory_stats()
    print(f"{torch.cuda.get_device_name(0)} | {width}x{height} -> {size[0]}x{size[1]}", flush=True)
    decode = ffmpeg + [
        "-ss", str(args.start), "-i", str(args.input),
        "-map", f"0:{stream['index']}", "-vf", "fps=30:start_time=0",
    ]
    if args.duration is not None:
        decode += ["-frames:v", str(round(args.duration * INPUT_FPS))]
    decode += ["-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]

    video = scratch / "video.mp4"
    encode = ffmpeg + [
        "-f", "rawvideo", "-pixel_format", "bgr24",
        "-video_size", f"{size[0]}x{size[1]}", "-framerate", str(OUTPUT_FPS),
        "-i", "pipe:0", "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq",
        "-rc", "vbr", "-cq", "19", "-b:v", "0", str(video),
    ]

    started = time.monotonic()
    frame_bytes = width * height * 3
    previous = None
    count = 0
    midpoints = {"ai": 0, "cut": 0, "static": 0}
    with subprocess.Popen(decode, stdout=subprocess.PIPE) as reader, \
            subprocess.Popen(encode, stdin=subprocess.PIPE) as writer:
        while raw := reader.stdout.read(frame_bytes):
            if len(raw) != frame_bytes:
                raise RuntimeError("FFmpeg returned a truncated frame.")
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            enhanced, _ = upscaler.enhance(frame, outscale=2)
            current = cv2.resize(enhanced, size, interpolation=cv2.INTER_LANCZOS4)
            if previous is not None:
                middle, kind = interpolate(rife, previous, current, args.rife_scale)
                writer.stdin.write(previous.tobytes())
                writer.stdin.write(middle.tobytes())
                midpoints[kind] += 1
            previous = current
            count += 1
            if count % INPUT_FPS == 0:
                print(f"{count} source frames in {time.monotonic() - started:.1f}s", flush=True)

        if reader.wait() or previous is None:
            raise RuntimeError("FFmpeg could not decode video frames.")
        # Hold the final original frame for one extra slot to preserve duration.
        writer.stdin.write(previous.tobytes())
        writer.stdin.write(previous.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("FFmpeg could not encode the output.")

    reserved = torch.cuda.max_memory_reserved() / 2**30
    print(f"{count} -> {count * 2} frames | midpoints: {midpoints} | "
          f"PyTorch peak reserved: {reserved:.2f} GiB", flush=True)
    return video, count / INPUT_FPS


def main():
    parser = argparse.ArgumentParser(description="Real-ESRGAN and RIFE to 1080p60")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="Path to a new MP4 file")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    parser.add_argument("--duration", type=float, help="Maximum duration in seconds")
    parser.add_argument("--tile", type=int, default=256, help="Real-ESRGAN tile size")
    parser.add_argument("--rife-scale", type=float, choices=(0.5, 1.0), default=1.0)
    parser.add_argument("--ffmpeg-dir", type=Path, default=FFMPEG_DIR)
    args = parser.parse_args()
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    if not args.input.is_file():
        parser.error("input file does not exist")
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("output must be a new .mp4 file")
    if not math.isfinite(args.start) or args.start < 0:
        parser.error("--start must be a finite non-negative number")
    if args.duration is not None and (
        not math.isfinite(args.duration) or args.duration < 1 / INPUT_FPS
    ):
        parser.error("--duration must span at least one source frame")
    if args.tile < 32:
        parser.error("--tile must be at least 32")

    ffmpeg = [str(args.ffmpeg_dir / "ffmpeg.exe"), "-hide_banner", "-loglevel", "error", "-nostdin"]
    probe = subprocess.check_output([
        str(args.ffmpeg_dir / "ffprobe.exe"), "-v", "error",
        "-show_streams", "-of", "json", str(args.input),
    ])
    streams = json.loads(probe)["streams"]
    stream = next((item for item in streams if item["codec_type"] == "video"
                   and not item.get("disposition", {}).get("attached_pic")), None)
    if stream is None:
        parser.error("input has no video stream")
    audio = [item for item in streams if item["codec_type"] == "audio"]
    full_length = args.start == 0 and args.duration is None
    audio_options = ["-c:a", "aac", "-b:a", "192k"]
    if full_length and all(item["codec_name"] == "aac" for item in audio):
        audio_options = ["-c:a", "copy"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".enhance-", dir=args.output.parent) as folder:
        scratch = Path(folder)
        video, duration = process(args, ffmpeg, stream, scratch)
        muxed = scratch / "muxed.mp4"
        subprocess.run(ffmpeg + [
            "-i", str(video), "-ss", str(args.start), "-t", f"{duration:.9f}",
            "-i", str(args.input), "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy",
            *audio_options, "-movflags", "+faststart", str(muxed),
        ], check=True)
        os.rename(muxed, args.output)
    print(f"Output: {args.output}", flush=True)


if __name__ == "__main__":
    main()
