"""Run Tencent shape generation independently of the ViewSculpt evaluator."""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from PIL import Image

# Input names are camera locations. Tencent uses the side of the object.
VIEWS = {"front": "front", "left": "right", "back": "back", "right": "left"}


def apple_pipeline(model, pipeline):
    # Low-memory M4 port: same weights, Metal attention, no CPU fallback.
    import mlx.core as mx
    import numpy as np
    from accelerate import init_empty_weights
    from safetensors import safe_open

    def attention(q, k, v):
        args = [mx.array(x.contiguous().cpu().numpy()) for x in (q, k, v)]
        y = mx.fast.scaled_dot_product_attention(*args, scale=q.shape[-1] ** -0.5)
        return torch.from_numpy(np.array(y)).to(q.device)

    from hy3dgen.shapegen.models.denoisers import hunyuan3ddit
    from hy3dgen.shapegen.pipelines import instantiate_from_config

    hunyuan3ddit.scaled_dot_product_attention = attention
    mx.set_cache_limit(256 * 1024**2)
    config = yaml.safe_load((model / "config.yaml").read_text())
    parts = {}
    with safe_open(model / "model.fp16.safetensors", framework="pt") as weights:
        for name in ("model", "conditioner", "vae"):
            with init_empty_weights():
                module = instantiate_from_config(config[name])
            state = {
                key.split(".", 1)[1]: weights.get_tensor(key)
                for key in weights.keys()
                if key.startswith(name + ".")
            }
            missing, _ = module.load_state_dict(
                state, assign=True, strict=name != "vae"
            )
            if any(not k.startswith(("encoder.", "pre_kl.")) for k in missing):
                raise ValueError(missing[:6])
            if missing:
                module.encoder = None
                module.pre_kl = None
            parts[name] = module.eval().to("mps", torch.float16)
            del state
    return pipeline(
        **parts,
        device="mps",
        dtype=torch.float16,
        image_processor=instantiate_from_config(config["image_processor"]),
        scheduler=instantiate_from_config(config["scheduler"]),
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path, help="RGBA cutouts named by camera location")
    p.add_argument("out", type=Path)
    p.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / ".runtime/models/2mv",
    )
    p.add_argument("--device", choices=["cuda", "mps"], required=True)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--resolution", type=int, default=380)
    p.add_argument("--chunks", type=int, default=20000)
    p.add_argument("--seed", type=int, default=12345)
    args = p.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".glb":
        p.error("Choose a new .glb file")
    images = {
        k: Image.open(args.images / f"{name}.png").convert("RGBA")
        for k, name in VIEWS.items()
    }
    model = args.model_dir.resolve()
    sys.path.insert(0, str(model / "tencent"))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline as pipeline

    if args.device == "mps":
        if not torch.backends.mps.is_available():
            p.error("Metal is unavailable")
        pipe = apple_pipeline(model, pipeline)
    else:
        if not torch.cuda.is_available():
            p.error("CUDA is unavailable")
        pipe = pipeline.from_single_file(
            str(model / "model.fp16.safetensors"),
            str(model / "config.yaml"),
            device="cuda",
            dtype=torch.float16,
            use_safetensors=True,
        )
    mesh = pipe(
        image=images,
        num_inference_steps=args.steps,
        octree_resolution=args.resolution,
        num_chunks=args.chunks,
        generator=torch.manual_seed(args.seed),
        output_type="trimesh",
    )[0]
    if mesh is None or not len(mesh.faces):
        raise RuntimeError("2mv returned no surface. No GLB was written.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    mesh.export(args.out)


if __name__ == "__main__":
    main()
