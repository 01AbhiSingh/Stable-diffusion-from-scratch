#!/usr/bin/env python3
"""Record a side-by-side race of the three samplers as an MP4 for LinkedIn.

    python3 race_video.py --checkpoint ../BruteForce_DDPM/checkpoints/ddpm_mnist_epoch_15.pt
    python3 race_video.py --render-only          # change text or colours without the GPU

Each version runs ALONE on the GPU, so they do not slow each other down. Every frame is
stored with the GPU time at which it was ready. The video then plays all three together,
in real time: a lane showing 4.6 s took 4.6 s.
"""
import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LANES = {  # key: (title, subtitle, colour)
    "brute": ("Brute force Python", "plain PyTorch, FP32", (255, 122, 107)),
    "python": ("Optimized Python", "PyTorch eager, mixed precision (BF16)", (96, 165, 250)),
    "compile": ("Python + torch.compile", "compiled, BF16, rebuilt UNet", (196, 160, 255)),
    "cuda": ("Optimized C++ / CUDA", "custom kernels + CUDA graph", (74, 222, 128)),
}


# ============================================================ 1. record on the GPU
def record(args):
    import torch
    sys.path.insert(0, str(ROOT / "CUDA_DDPM_Phase5"))
    import paths  # noqa: F401  (adds Phase 4 and Phase 2 to the path)
    from common import load_unet
    from diffusion.scheduler import ddpmScheduler
    from diffusion.sampling import sample_step as phase2_step

    unet, cfg = load_unet(args.checkpoint)
    sched = ddpmScheduler(cfg["diffusion"], device="cuda")
    T, shape = sched.T, (16, 1, 32, 32)
    start_noise = torch.randn(shape, device="cuda", generator=torch.Generator("cuda").manual_seed(args.seed))

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # Each builder returns (reset, step). step(t) returns the image after that step.
    def brute():
        step_fn = load(ROOT / "BruteForce_DDPM" / "sampling.py", "phase1_sampling").sample_step
        s1 = load(ROOT / "BruteForce_DDPM" / "scheduler.py", "phase1_scheduler").ddpmScheduler(T=T, device="cuda")
        state = {}

        def step(t):
            state["x"] = step_fn(unet, state["x"], torch.full((shape[0],), t, device="cuda"), s1)
            return state["x"]
        return lambda: state.update(x=start_noise.clone()), step

    def python(model=unet, autocast=True):
        state = {}

        def step(t):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                state["x"] = phase2_step(model, state["x"], t, sched)
            return state["x"]
        return lambda: state.update(x=start_noise.clone()), step

    def compiled():
        from types import SimpleNamespace
        import torch_ops
        from fused_unet import FusedUNet
        m = torch.compile(FusedUNet(unet, torch_ops, timesteps=T), mode="reduce-overhead")
        return python(lambda x, t: SimpleNamespace(sample=m(x, t, False)[0]), autocast=False)

    def cuda():
        import ddpm_fused
        from fast_sampler import FastSampler
        from fused_unet import FusedUNet
        s = FastSampler(FusedUNet(unet, ddpm_fused, timesteps=T), sched, shape)

        def step(t):
            s.run(1)
            return s.x
        return lambda: s.reset(args.seed, start_noise), step

    builders = {"brute": brute, "python": python, "compile": compiled, "cuda": cuda}

    @torch.inference_mode()
    def run(key):
        reset, step = builders[key]()
        reset()
        for t in range(T - 1, T - 31, -1):  # warm-up, not recorded
            step(t)
        reset()
        shots = list(range(args.every, T, args.every)) + [T]  # steps done at each snapshot
        frames = torch.empty((len(shots), *shape), device="cuda")
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(shots) + 1)]
        torch.cuda.synchronize()
        events[0].record()
        n = 0
        for done in range(1, T + 1):
            x = step(T - done)
            if done == shots[n]:
                frames[n].copy_(x)          # stays on the GPU, so nothing waits for the CPU
                events[n + 1].record()
                n += 1
        torch.cuda.synchronize()
        times = [0.0] + [events[0].elapsed_time(e) / 1000 for e in events[1:]]
        frames = torch.cat([start_noise[None], frames])
        images = ((frames.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()[:, :, 0]
        return images, np.array(times), np.array([0] + shots)

    data = {"gpu": torch.cuda.get_device_name(0), "T": T, "lanes": np.array(args.lanes)}
    for key in args.lanes:
        images, times, steps = run(key)
        data.update({f"{key}_images": images, f"{key}_times": times, f"{key}_steps": steps})
        print(f"{LANES[key][0]:26s} {times[-1]:6.2f} s for 16 images, {T} steps")
        torch.cuda.empty_cache()
    np.savez_compressed(args.data, **data)
    print("Saved", args.data)


# =============================================================== 2. draw the video
W, H = 1080, 1350                     # 4:5 portrait fills most of a phone screen
FPS, INTRO, OUTRO = 30, 1.5, 4.0
BG, CARD, WHITE, GREY, TRACK = (11, 14, 20), (22, 27, 38), (245, 247, 250), (160, 170, 186), (42, 49, 64)


def font(size, bold=True, mono=False):
    names = (["DejaVuSansMono-Bold.ttf", "UbuntuMono-B.ttf", "LiberationMono-Bold.ttf"] if mono else
             ["Inter-Bold.otf", "Ubuntu-B.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"] if bold else
             ["Inter-Regular.otf", "Ubuntu-R.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            hits = [p for root in ("/usr/share/fonts", str(Path.home() / ".fonts")) for p in Path(root).rglob(name)]
            if hits:
                return ImageFont.truetype(str(hits[0]), size)
    return ImageFont.load_default(size)


def fit(draw, text, size, width, **kw):
    """Largest font up to `size` that keeps text within `width`."""
    while size > 14 and draw.textlength(text, font=font(size, **kw)) > width:
        size -= 1
    return font(size, **kw)


class Renderer:
    def __init__(self, data, args):
        self.args, self.T, self.keys = args, int(data["T"]), [str(k) for k in data["lanes"]]
        self.runs = {k: (data[f"{k}_images"], data[f"{k}_times"], data[f"{k}_steps"]) for k in self.keys}
        self.total = {k: float(self.runs[k][1][-1]) for k in self.keys}
        self.slowest = max(self.keys, key=self.total.get)
        self.winner = min(self.keys, key=self.total.get)
        self.gpu = str(data["gpu"]).replace("NVIDIA GeForce ", "").replace(" GPU", "")
        n = len(self.keys)
        self.top, gap, bottom = 186, 18, 70
        self.lane_h = (H - self.top - bottom - gap * (n - 1)) // n
        self.y = [self.top + i * (self.lane_h + gap) for i in range(n)]
        self.cell = min(96, (self.lane_h - (142 if n < 4 else 154)) // 2)          # whole pixels: 3x at three lanes
        self.fonts = {"timer": font(62, mono=True), "big": font(50), "small": font(24, bold=False),
                      "step": font(34, mono=True)}
        self.base = self._static()

    def _static(self):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        for key, y in zip(self.keys, self.y):
            title, sub, colour = LANES[key]
            d.rounded_rectangle((36, y, W - 36, y + self.lane_h), 24, fill=CARD)
            d.rounded_rectangle((36, y + 24, 44, y + 88), 4, fill=colour)
            d.text((66, y + 18), title, font=fit(d, title, 38, 620), fill=WHITE)
            d.text((66, y + 66), sub, font=fit(d, sub, 26, 620, bold=False), fill=GREY)
        note = f"DDPM on MNIST, {self.gpu}. Same weights and start noise. Each version ran alone; shown together."
        d.text((W / 2, H - 38), note, font=fit(d, note, 24, W - 72, bold=False), fill=GREY, anchor="mm")
        return img

    def frame(self, clock):
        """clock: seconds since the start gun. Negative during the intro."""
        img = self.base.copy()
        d = ImageDraw.Draw(img)
        finished = clock >= self.total[self.slowest]
        if finished:
            ratio = self.total[self.slowest] / self.total[self.winner]
            head = f"{LANES[self.winner][0]}: {ratio:.1f}x faster"
            sub = (f"{self.total[self.winner]:.2f} s instead of {self.total[self.slowest]:.2f} s "
                   f"with {LANES[self.slowest][0][0].lower() + LANES[self.slowest][0][1:]}")
            colour = LANES[self.winner][2]
        else:
            head, sub, colour = self.args.title, f"16 images, {self.T} denoising steps, real time", WHITE
        d.text((W / 2, 72), head, font=fit(d, head, 62, W - 80), fill=colour, anchor="mm")
        d.text((W / 2, 136), sub, font=fit(d, sub, 34, W - 80, bold=False), fill=GREY, anchor="mm")
        for key, y in zip(self.keys, self.y):
            self._lane(img, d, key, y, clock)
        if self.args.watermark:
            d.text((W / 2, 164), self.args.watermark, font=font(20), fill=(255, 210, 90), anchor="mm")
        return img

    def _lane(self, img, d, key, y, clock):
        images, times, steps = self.runs[key]
        total, colour = self.total[key], LANES[key][2]
        t = min(max(clock, 0.0), total)
        i = int(np.searchsorted(times, t, side="right")) - 1   # newest image that was ready
        done = clock >= total
        d.text((W - 62, y + 52), f"{t:.2f}s", font=self.fonts["timer"], fill=colour if done else WHITE, anchor="rm")

        c, gap, x0, y0 = self.cell, 8, 66, y + 110
        for n in range(16):
            digit = Image.fromarray(images[i, n]).resize((c, c), Image.Resampling.NEAREST if c % 32 == 0
                                                         else Image.Resampling.LANCZOS)
            img.paste(digit.convert("RGB"), (x0 + (n % 8) * (c + gap), y0 + (n // 8) * (c + gap)))

        mid, cy = (x0 + 8 * (c + gap) + W - 36) / 2, y0 + c + gap / 2
        if done:
            ratio = self.total[self.slowest] / total
            label = "baseline" if key == self.slowest else "faster"
            text = f"{ratio:.1f}x"
            d.text((mid, cy - 18), text, font=fit(d, text, 50, 125), fill=colour, anchor="mm")
            d.text((mid, cy + 26), label, font=self.fonts["small"], fill=GREY, anchor="mm")
        else:
            d.text((mid, cy - 14), str(int(steps[i])), font=self.fonts["step"], fill=WHITE, anchor="mm")
            d.text((mid, cy + 22), f"of {self.T}", font=self.fonts["small"], fill=GREY, anchor="mm")

        left, right, by = 66, W - 62, y + self.lane_h - 20
        d.rounded_rectangle((left, by, right, by + 8), 4, fill=TRACK)
        width = (right - left) * float(np.interp(t, times, steps)) / self.T
        if width >= 8:
            d.rounded_rectangle((left, by, left + width, by + 8), 4, fill=colour)


def ffmpeg_path():
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found. Run: sudo apt install ffmpeg   (or: pip install imageio-ffmpeg)")


def render(args):
    with np.load(args.data) as f:
        data = {k: f[k] for k in f.files}
    r = Renderer(data, args)
    seconds = INTRO + r.total[r.slowest] + OUTRO
    count = int(seconds * FPS)
    cmd = [ffmpeg_path(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.output]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for n in range(count):
        proc.stdin.write(r.frame(n / FPS - INTRO).tobytes())
        if n % 60 == 0:
            print(f"\rRendering {n * 100 // count}%", end="", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("\nffmpeg failed")
    cover = str(Path(args.output).with_suffix("")) + "_cover.png"
    r.frame(seconds).save(cover)
    print(f"\rSaved {args.output} ({seconds:.1f} s, {W}x{H}) and {cover}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(ROOT / "BruteForce_DDPM/checkpoints/ddpm_mnist_epoch_15.pt"))
    p.add_argument("--lanes", nargs="+", choices=list(LANES), default=["brute", "python", "cuda"])
    p.add_argument("--title", default="Same AI model. 3 codebases.")
    p.add_argument("--seed", type=int, default=42, help="change it to get different digits")
    p.add_argument("--every", type=int, default=2, help="store an image every N steps")
    p.add_argument("--data", default=str(HERE / "race_data.npz"))
    p.add_argument("--output", default=str(HERE / "race.mp4"))
    p.add_argument("--render-only", action="store_true")
    p.add_argument("--watermark", default="", help=argparse.SUPPRESS)
    args = p.parse_args()
    if len(args.lanes) < 2 or len(set(args.lanes)) != len(args.lanes) or args.every < 1:
        p.error("need at least two different lanes and --every >= 1")
    if not args.render_only:
        ffmpeg_path()  # fail before the GPU work, not after
        if not Path(args.checkpoint).exists():
            p.error(f"checkpoint not found: {args.checkpoint}")
        record(args)
    render(args)


if __name__ == "__main__":
    main()
