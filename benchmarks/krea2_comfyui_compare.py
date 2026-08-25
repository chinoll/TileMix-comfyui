"""End-to-end Krea 2 comparison inside ComfyUI: stock attention vs the TileMix node.

Submits the same text-to-image workflow (UNETLoader -> [Krea2TileMixAttentionPatch]
-> KSampler -> VAEDecode -> SaveImage) through the ComfyUI HTTP API, once with
ComfyUI's default attention and once per TileMix setting, with identical seeds.
The KSampler node's wall time is measured from ComfyUI's websocket
``executing`` events (model loading, text encoding and VAE decode are
excluded).  Variants are executed in alternation so ComfyUI's node cache never
serves a sampler result; the first pass over every variant is a warm-up
(kernel compilation) and only the second pass is reported.  Output images are
fetched, compared with PSNR against the stock image, and tiled side by side.
``zero`` (all image tiles FP16) shows the numeric noise floor of the FP16 tile
path alone; ``zero`` with ``qk32`` adds fp32 score accumulation.

Example:
    python benchmarks/krea2_comfyui_compare.py --server http://127.0.0.1:8195 \
        --sizes 1024x1024,768x1536,1536x1536 --settings band:0.5,band:0.75,one:1.0 --out ~/tilemix_results/e2e
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import io
import json
import os
import time
import urllib.parse
import urllib.request
import uuid

import aiohttp

import numpy as np
from PIL import Image
from tqdm import tqdm

PROMPT = (
    "A composed seventeen-year-old Japanese high-school girl with a calm oval face, cool pale skin, "
    "misted grey-brown eyes, straight black chin-length hair, wearing a navy sailor uniform, standing on a "
    "rainy Tokyo street at dusk, neon reflections on wet asphalt, cinematic lighting, highly detailed"
)


def base_workflow(width: int, height: int, seed: int, steps: int, unet: str, clip: str, vae: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "krea2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["2", 0]}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                "denoise": 1.0, "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "tilemix_compare", "images": ["8", 0]}},
    }


def with_tilemix(workflow: dict, pattern: str, percentage: float, qk_fp32: bool) -> dict:
    wf = copy.deepcopy(workflow)
    wf["10"] = {
        "class_type": "Krea2TileMixAttentionPatch",
        "inputs": {
            "model": ["1", 0], "enabled": True, "pattern": pattern, "percentage": percentage, "min_tokens": 1024,
            "smooth_k": True, "qk_fp32_accumulate": qk_fp32, "strict": True,
        },
    }
    wf["7"]["inputs"]["model"] = ["10", 0]
    return wf


class Comfy:
    def __init__(self, server: str):
        self.server = server.rstrip("/")
        self.client_id = str(uuid.uuid4())

    def _get(self, path: str):
        with urllib.request.urlopen(f"{self.server}{path}", timeout=60) as resp:
            return resp.read()

    def queue(self, workflow: dict) -> str:
        body = json.dumps({"prompt": workflow, "client_id": self.client_id}).encode()
        req = urllib.request.Request(f"{self.server}/prompt", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            reply = json.loads(resp.read())
        if reply.get("node_errors"):
            raise RuntimeError(json.dumps(reply["node_errors"], indent=1)[:2000])
        return reply["prompt_id"]

    def wait(self, prompt_id: str, timeout: float = 3600) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            history = json.loads(self._get(f"/history/{prompt_id}"))
            if prompt_id in history:
                entry = history[prompt_id]
                if entry.get("status", {}).get("completed") or entry.get("outputs"):
                    return entry
                if entry.get("status", {}).get("status_str") == "error":
                    raise RuntimeError(json.dumps(entry["status"], indent=1)[:3000])
            time.sleep(1.0)
        raise TimeoutError(prompt_id)

    async def _time_node(self, prompt_id: str, node: str) -> float:
        """Seconds between the websocket 'executing' event for ``node`` and the next node change."""
        ws_url = self.server.replace("http", "ws", 1) + f"/ws?clientId={self.client_id}"
        started = None
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(ws_url, max_msg_size=0) as ws:
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    event = json.loads(msg.data)
                    data = event.get("data", {})
                    if data.get("prompt_id") != prompt_id:
                        continue
                    if event["type"] == "executing":
                        if data.get("node") == node and started is None:
                            started = time.perf_counter()
                        elif data.get("node") != node and started is not None:
                            return time.perf_counter() - started
                    if event["type"] in ("execution_error", "execution_interrupted"):
                        raise RuntimeError(json.dumps(data)[:2000])
        raise RuntimeError("websocket closed before the sampler finished")

    def run(self, workflow: dict, timed_node: str = "7") -> tuple[float, Image.Image]:
        prompt_id = self.queue(workflow)
        seconds = asyncio.run(self._time_node(prompt_id, timed_node))
        entry = self.wait(prompt_id)
        image_info = entry["outputs"]["9"]["images"][0]
        query = urllib.parse.urlencode({"filename": image_info["filename"], "subfolder": image_info.get("subfolder", ""), "type": image_info["type"]})
        image = Image.open(io.BytesIO(self._get(f"/view?{query}"))).convert("RGB")
        return seconds, image


def psnr(a: Image.Image, b: Image.Image) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    mse = np.mean((x - y) ** 2)
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://127.0.0.1:8195")
    parser.add_argument("--sizes", default="1024x1024,768x1536,1536x1536,2048x2048")
    parser.add_argument("--settings", default="zero:0,zero:0:qk32,band:0.5,band:0.75,one:1.0", help="pattern:int8_fraction[:qk32]")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3230923967)
    parser.add_argument("--unet", default="krea2_turbo_bf16.safetensors")
    parser.add_argument("--clip", default="qwen_3_VL_4b.safetensors")
    parser.add_argument("--vae", default="qwen_image_vae.safetensors")
    parser.add_argument("--out", default="tilemix_e2e")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    comfy = Comfy(args.server)

    settings = []
    for spec in args.settings.split(","):
        parts = spec.split(":")
        settings.append((parts[0], float(parts[1]), len(parts) > 2 and parts[2] == "qk32"))
    results = []
    for size in tqdm(args.sizes.split(","), desc="sizes"):
        width, height = (int(x) for x in size.lower().split("x"))
        tokens = (width // 16) * (height // 16)
        def make_variants(seed):
            stock = base_workflow(width, height, seed, args.steps, args.unet, args.clip, args.vae)
            return [("stock", stock)] + [
                (f"tilemix_{p}@{pct:.2f}" + ("_qk32" if qk32 else ""), with_tilemix(stock, p, pct, qk32))
                for p, pct, qk32 in settings
            ]

        # Warm-up and timed passes use different seeds so ComfyUI's node cache
        # never serves a stored KSampler result on the timed run; all timed
        # variants share one seed and stay mutually comparable.
        images = {}
        for name, workflow in tqdm(make_variants(args.seed), desc=f"{size} warm-up", leave=False):
            comfy.run(workflow)  # model load / kernel compilation
        for name, workflow in tqdm(make_variants(args.seed + 1), desc=size, leave=False):
            seconds, image = comfy.run(workflow)
            images[name] = image
            image.save(os.path.join(args.out, f"{size}_{name}.png"))
            results.append({"size": size, "image_tokens": tokens, "variant": name, "seconds": seconds,
                            "psnr_vs_stock": psnr(images["stock"], image) if name != "stock" else float("inf")})
            print(f"{size} {name:24s} {seconds:7.2f}s  psnr_vs_stock={results[-1]['psnr_vs_stock']:.2f} dB")
        tile_w = min(768, width)
        tile_h = int(height * tile_w / width)
        sheet = Image.new("RGB", (tile_w * len(images), tile_h))
        for i, (name, image) in enumerate(images.items()):
            sheet.paste(image.resize((tile_w, tile_h)), (i * tile_w, 0))
        sheet.save(os.path.join(args.out, f"{size}_contact_sheet.png"))
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    stock_time = {r["size"]: r["seconds"] for r in results if r["variant"] == "stock"}
    print(f"\n{'size':10s} {'variant':26s} {'seconds':>8s} {'speedup':>8s} {'PSNR(dB)':>9s}")
    for r in results:
        print(f"{r['size']:10s} {r['variant']:26s} {r['seconds']:8.2f} {stock_time[r['size']] / r['seconds']:7.2f}x {r['psnr_vs_stock']:9.2f}")


if __name__ == "__main__":
    main()
