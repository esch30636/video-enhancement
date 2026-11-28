import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
FFMPEG = "D:/Applications/Anaconda3/envs/video2mp3/Library/bin/ffmpeg.exe"
WIDTH, HEIGHT, FPS = 1920, 1080, 60
FRAME_BYTES = WIDTH * HEIGHT * 3

sys.path.insert(0, str(ROOT / "Practical-RIFE"))
sys.path.insert(0, str(ROOT / "models"))
from model.pytorch_msssim import ssim_matlab
from train_log.RIFE_HDv3 import Model

FFMPEG_FLAGS = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin"]


def frames_from(stream, frame_bytes):
    while data := stream.read(frame_bytes):
        if len(data) != frame_bytes:
            raise RuntimeError("FFmpeg returned an incomplete frame.")
        yield data


def scan_cadence(source):
    width, height = 320, 180
    cmd = FFMPEG_FLAGS + [
        "-threads", "3", "-i", str(source), "-map", "0:v:0", "-vf",
        f"scale={width}:{height}:flags=area,format=gray",
        "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1",
    ]
    scores = []
    previous = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as reader:
        for raw in frames_from(reader.stdout, width * height):
            current = np.frombuffer(raw, np.uint8).astype(np.int16)
            if previous is not None:
                delta = np.abs(current - previous)
                scores.append((delta.mean(), (delta > 4).mean(), (delta > 16).mean()))
            previous = current
        if reader.wait():
            raise RuntimeError("FFmpeg could not scan the source.")
    return np.asarray(scores, dtype=np.float32)


def find_gaps(scores):
    mean, area_4, _ = scores.T
    repeated = (mean <= 0.10) & (area_4 <= 0.012)
    anchors = np.r_[0, np.flatnonzero(~repeated) + 1]
    gaps = {}
    for left, right in zip(anchors, anchors[1:]):
        # Keep long held frames and interpolate brief repeats between moving anchors.
        count = int(right - left - 1)
        if 1 <= count <= 2 and mean[right - 1] >= 0.14:
            gaps[int(left)] = count
    return gaps


def load_rife():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Use legion's super_res Python.")
    model = Model()
    model.load_model(str(ROOT / "models" / "train_log"), -1)
    model.eval()
    model.device()
    model.flownet.to(memory_format=torch.channels_last)
    return model


def make_frames(model, first, second, count, cut_score):
    mean, _, area_16 = cut_score
    if mean >= 16 and area_16 >= 0.32:
        return None

    pair = np.stack([
        np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH, 3)
        for raw in (first, second)
    ])
    pair = torch.from_numpy(pair).to("cuda").permute(0, 3, 1, 2).float() / 255
    small = F.interpolate(pair, (32, 32), mode="bilinear", align_corners=False)
    if ssim_matlab(small[:1], small[1:]).item() < 0.28:
        return None

    scale = 0.5
    # Pad using the block size required by Practical-RIFE at this flow scale.
    block = int(128 / scale)
    pair = F.pad(pair, (0, -WIDTH % block, 0, -HEIGHT % block))
    first = pair[:1].expand(count, -1, -1, -1)
    second = pair[1:].expand(count, -1, -1, -1)
    times = torch.arange(1, count + 1, device="cuda", dtype=pair.dtype)
    times = (times / (count + 1)).view(-1, 1, 1, 1)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        result = model.inference(first, second, times, scale)
    result = result[:, :, :HEIGHT, :WIDTH].permute(0, 2, 3, 1)
    return (result * 255).round().clamp(0, 255).byte().cpu().numpy()


@torch.inference_mode()
def restore(source, destination, scores, gaps):
    started = time.monotonic()
    frame_count = len(scores) + 1
    targets = sum(gaps.values())
    model = load_rife()
    torch.cuda.reset_peak_memory_stats()
    print(f"Source: {frame_count} frames. Candidate replacements: {targets}.", flush=True)
    decode = FFMPEG_FLAGS + [
        "-threads", "4", "-i", str(source), "-map", "0:v:0",
        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    encode = FFMPEG_FLAGS + [
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0",
        "-i", str(source), "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,unsharp=5:5:0.27:5:5:0",
        "-color_range", "tv", "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq",
        "-rc", "vbr", "-cq", "17", "-b:v", "0", "-spatial-aq", "1",
        "-c:a", "copy", "-movflags", "+faststart", str(destination),
    ]

    index = generated = kept_at_cuts = 0
    next_report = 300
    with subprocess.Popen(decode, stdout=subprocess.PIPE) as reader, \
            subprocess.Popen(encode, stdin=subprocess.PIPE) as writer:
        frames = frames_from(reader.stdout, FRAME_BYTES)
        current = next(frames, None)
        while current is not None:
            writer.stdin.write(current)
            count = gaps.get(index, 0)
            if count:
                duplicates = [next(frames) for _ in range(count)]
                later = next(frames)
                result = make_frames(model, current, later, count, scores[index + count])
                if result is None:
                    for original in duplicates:
                        writer.stdin.write(original)
                    kept_at_cuts += count
                else:
                    for restored in result:
                        writer.stdin.write(restored.tobytes())
                    generated += count
                index += count + 1
                current = later
            else:
                index += 1
                current = next(frames, None)
            if index >= next_report:
                elapsed = time.monotonic() - started
                print(f"{index}/{frame_count} frames ({index / FPS:.1f}s of video) | "
                      f"RIFE {generated}/{targets} | elapsed {elapsed:.0f}s", flush=True)
                next_report += 300
        if reader.wait() or frame_count != index:
            raise RuntimeError(f"Decoded {index} of {frame_count} expected frames.")
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("FFmpeg could not encode the output.")

    peak = torch.cuda.max_memory_reserved() / 2**30
    elapsed = time.monotonic() - started
    print(f"Frames: {index}; generated: {generated}; kept at cuts: {kept_at_cuts}; "
          f"PyTorch peak: {peak:.2f} GiB; elapsed: {elapsed:.1f}s.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Restore motion in a 1080p60 MP4 export")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cadence", type=Path, help="Reuse a frame-difference scan of this source")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not source.is_file():
        parser.error("source file does not exist")
    if output.suffix.lower() != ".mp4" or output.exists():
        parser.error("output must be a new MP4 path")
    scores = np.load(args.cadence) if args.cadence else scan_cadence(source)
    gaps = find_gaps(scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".restore-", dir=output.parent) as folder:
        partial = Path(folder) / "restore.mp4"
        restore(source, partial, scores, gaps)
        partial.rename(output)
    print(f"Output: {output}", flush=True)


if __name__ == "__main__":
    main()
