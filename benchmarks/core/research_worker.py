"""Run the isolated Tencent shape pipeline on ViewSculpt's four side views."""

import json
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx
import psutil
import torch
from PIL import Image


def monitor(stop, peaks):
    process = psutil.Process()
    while not stop.wait(0.2):
        peaks["rss"] = max(peaks["rss"], process.memory_info().rss)
        peaks["driver"] = max(peaks["driver"], torch.mps.driver_allocated_memory())


@torch.inference_mode()
def main(model, folder, seed):
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS required")
    sys.path.insert(0, str(model / "tencent"))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "integrations/2mv"))
    from generate import VIEWS, apple_pipeline

    start = time.monotonic()
    pipe = apple_pipeline(model, Hunyuan3DDiTFlowMatchingPipeline)
    torch.mps.synchronize()
    load_time = time.monotonic() - start
    print("loaded", load_time)
    peaks = dict(rss=0, driver=0)
    stop = threading.Event()
    worker = threading.Thread(target=monitor, args=(stop, peaks), daemon=True)
    worker.start()
    start = time.monotonic()
    images = {
        k: Image.open(folder / f"{v}.png").convert("RGBA") for k, v in VIEWS.items()
    }
    latent = pipe(
        image=images,
        num_inference_steps=12,
        guidance_scale=5.5,
        generator=torch.Generator().manual_seed(seed),
        output_type="latent",
    )
    torch.mps.synchronize()
    print("latent", time.monotonic() - start)
    if not torch.isfinite(latent).all().item():
        raise ValueError("Nonfinite latent")
    mesh = pipe._export(latent, "trimesh", octree_resolution=128, num_chunks=4096)[0]
    mesh.export(folder / "raw.glb")
    stop.set()
    worker.join()
    stats = dict(
        seed=seed,
        seconds=time.monotonic() - start,
        load_time=load_time,
        mlx=mx.get_peak_memory(),
        **peaks,
    )
    print(stats)
    (folder / "stats.json").write_text(json.dumps(stats))
    torch.mps.empty_cache()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
