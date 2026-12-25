"""RunPod video worker. Only the server environment can enable LoRA and select weights."""
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.request
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
OUTPUT = ROOT / "output"
COMFY = "http://127.0.0.1:8188"
PROCESS = None
SCHEMA = {}
DEFAULT_DURATION = 6
VAES = {"fp16": "minimax_h3_video_vae_fp16.safetensors",
        "int8": "MiniMax/minimax_h3_video_vae_int8_convrot.safetensors"}
S3_VARS = ("S3_BUCKET_NAME", "S3_ACCESS_KEY", "S3_SECRET_KEY")


def safe(message):
    text = re.sub(r"https?://\S+|rpa_[\w-]+|Bearer\s+\S+", "[redacted]", str(message))
    for key in ("S3_ACCESS_KEY", "S3_SECRET_KEY", "RUNPOD_API_KEY"):
        if os.getenv(key):
            text = text.replace(os.environ[key], "[redacted]")
    return text[:800]


def reachable(graph):
    result, visiting = {}, set()

    def visit(node):
        if node in visiting:
            raise ValueError(f"Workflow cycle at {node}")
        if node not in graph:
            raise ValueError(f"Missing node {node}")
        if node in result:
            return
        visiting.add(node)
        for link in graph[node]["inputs"].values():
            if isinstance(link, list):
                visit(link[0])
        visiting.remove(node)
        result[node] = graph[node]

    visit("9546")
    return result


def build_graph(data):
    graph = json.loads((ROOT / "minimax_api_ready.json").read_text(encoding="utf-8"))

    def put(node, **values):
        graph[node]["inputs"].update(values)

    vae = os.getenv("VIDEO_VAE", "fp16")
    if vae not in VAES:
        raise ValueError("VIDEO_VAE must be fp16 or int8")
    put("9859:9854", vae_name=VAES[vae])
    for key in ("generate_audio", "require_audio", "use_video_audio", "use_refiner", "exact_duration"):
        if key in data and not isinstance(data[key], bool):
            raise ValueError(f"{key} must be true or false")
    groups = {}
    for kind, limit in (("image", 9), ("video", 3), ("audio", 3)):
        urls = data.get(kind + "_urls") or []
        if isinstance(urls, str):
            urls = json.loads(urls) if urls.lstrip().startswith("[") else [urls]
        if not isinstance(urls, list) or len(urls) > limit or any(
                not isinstance(url, str) or not url.strip() for url in urls):
            raise ValueError(f"Invalid {kind}_urls (maximum {limit})")
        groups[kind] = urls
        put("9860", **{kind + "_urls": json.dumps(urls)})
    # Keep explicit audio requests from v3 clients working.
    needs_audio = bool(groups["audio"] or data.get("require_audio") or
                       (groups["video"] and data.get("use_video_audio")))
    audio = data.get("generate_audio", needs_audio)
    if needs_audio and not audio:
        raise ValueError("Audio references or audio flags conflict with generate_audio=false")
    if audio and os.getenv("DECODE_AUDIO", "1") == "0":
        raise ValueError("Audio disabled on endpoint: set DECODE_AUDIO=1 and install the audio VAE")
    if not audio:
        del graph["9547"]["inputs"]["audio"]
        del graph["9589"]["inputs"]["audio_vae"]
    source = "9589" if any(groups.values()) else "9607"
    for kind, offset in (("image", 0), ("video", 9), ("video_audio", 12), ("audio", 15)):
        if kind == "video_audio" and not (audio and data.get("use_video_audio", True) is True):
            continue
        for i in range(len(groups[kind.split("_")[0]])):
            put("9589", **{f"ref_{kind}s.ref_{kind}_{i}": ["9862", offset + i]})

    duration = float(data.get("duration", DEFAULT_DURATION))
    side = int(data.get("longest_side") or data.get("scale_to_length") or 853)
    ratio = data.get("aspect_ratio", "16:9")
    steps = int(data.get("steps", 10))
    if not 0 < duration <= 15 or not 256 <= side <= 1280 or not 1 <= steps <= 100:
        raise ValueError("Expected duration (0,15], side 256..1280 and steps 1..100")
    if ratio not in ("16:9", "9:16", "1:1", "3:4", "4:3", "21:9", "9:21", "3:2", "2:3"):
        raise ValueError("Unsupported aspect_ratio")
    a, b = map(int, ratio.split(":"))
    width, height = (max(32, round(side * n / max(a, b) / 32) * 32) for n in (a, b))
    frames = max(5, round(duration * 24))
    frames += (5 - frames) % 17
    put("9860", video_frames=frames, use_video_audio=audio and data.get("use_video_audio", True) is True)
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing prompt")
    put(source, width=width, height=height, length=frames,
        prompt=f"Базовый промпт:\n{prompt}\n\nДлительность генерируемого видео: {duration:g} секунд.")
    seed = int(data.get("seed", time.time_ns()))
    sampler, scheduler = data.get("sampler_name", "euler"), data.get("scheduler", "simple")
    put("9572", noise_seed=seed)
    put("9575", latent_image=[source, 1])
    put("9", conditioning=[source, 0])
    put("10", sampler_name=sampler)
    put("9571", scheduler=scheduler, steps=steps)
    if data.get("use_refiner") is True:
        total, count = int(data.get("refiner_thick", 20)), int(data.get("refiner_steps", 4))
        if not 1 <= count <= total <= 100:
            raise ValueError("Invalid refiner steps")
        put("9591", conditioning=[source, 0])
        put("9574", positive=[source, 0], steps=total, start_at_step=total-count,
            noise_seed=seed, sampler_name=sampler, scheduler=scheduler)
        put("9582", samples=["9574", 0])

    loras = data.get("loras") or []
    if loras and os.getenv("ENABLE_LORAS") != "1":
        raise ValueError("LoRAs requested but disabled: set ENABLE_LORAS=1")
    if not isinstance(loras, list) or len(loras) > 4:
        raise ValueError("Maximum four LoRAs")
    prev = "47"
    for i, row in enumerate(loras, 1):
        if not isinstance(row, dict):
            raise ValueError(f"LoRA #{i} must contain a name and optional strength")
        name = row.get("name") or row.get("file") or ""
        if not isinstance(name, str) or not re.fullmatch(r"[\w. -]+", name):
            raise ValueError("Invalid LoRA file name")
        if not name.endswith(".safetensors"):
            name += ".safetensors"
        strength = float(row.get("strength", 1.0))
        if not math.isfinite(strength):
            raise ValueError("Invalid LoRA strength")
        node = f"9657:{i}"
        graph[node] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": [prev, 0], "lora_name": name, "strength_model": strength}}
        prev = node
    for node in ("9", "9571", "9574"):
        put(node, model=[prev, 0])
    put("9546", filename_prefix="MMH3/" + uuid4().hex)
    return reachable(graph)


def preflight(graph, schema):
    issues = []
    missing = {n["class_type"] for n in graph.values()} - set(schema)
    if missing:
        issues.append("Unregistered nodes: " + ", ".join(sorted(missing)))
    for node, entry in graph.items():
        for field, folder in (("model_name", "diffusion_models"), ("clip_name", "text_encoders"),
                              ("vae_name", "vae"), ("lora_name", "loras")):
            name = entry["inputs"].get(field)
            if name:
                path = MODELS / folder / name
                if not path.is_file() or path.stat().st_size == 0:
                    issues.append(f"{node}: missing or empty model /runpod-volume/ComfyUI/models/{folder}/{name}")
    missing_vars = [key for key in S3_VARS if not os.getenv(key)]
    if missing_vars:
        issues.append("Missing S3 settings: " + ", ".join(missing_vars))
    if issues:
        raise RuntimeError(" | ".join(issues))


def api(path, body=None, timeout=15):
    request = urllib.request.Request(COMFY + path, headers={"Content-Type": "application/json"},
                                     data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            error = json.loads(raw)
            reasons = [f"{node} {info.get('class_type')}: {e.get('message')} {e.get('details')}"
                       for node, info in error.get("node_errors", {}).items()
                       for e in info.get("errors", [])]
            detail = " | ".join(reasons) or str(error.get("error", {}).get("message"))
        except (ValueError, AttributeError):
            detail = "Invalid ComfyUI response"
        raise RuntimeError(f"HTTP {exc.code}: {safe(detail)}") from None


def start():
    global PROCESS, SCHEMA
    for package in ("torch", "triton", "comfy-kitchen", "sageattention", "av", "runpod"):
        try:
            print(package, importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            print(package, "not installed")
    PROCESS = subprocess.Popen(["python", "-u", "main.py", "--listen", "127.0.0.1",
                                "--port", "8188", "--reserve-vram", "2.0",
                                "--preview-method", "none", "--disable-metadata"], cwd=ROOT)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if PROCESS.poll() is not None:
            raise RuntimeError(f"ComfyUI exited: {PROCESS.returncode}")
        try:
            SCHEMA = api("/object_info", timeout=30)
            if SCHEMA:
                print("[startup] registered nodes:", len(SCHEMA))
                return
        except (OSError, ValueError):
            pass
        time.sleep(2)
    raise TimeoutError("ComfyUI startup exceeded 300s")


def wait_result(pid, graph):
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        if PROCESS is not None and PROCESS.poll() is not None:
            raise RuntimeError(f"ComfyUI exited during generation: {PROCESS.returncode}")
        job = api("/history/" + pid).get(pid)
        if job:
            status = job.get("status", {})
            for event, details in status.get("messages", []):
                if event in ("execution_error", "execution_interrupted"):
                    node = str(details.get("node_id"))
                    kind = graph.get(node, {}).get("class_type", "?")
                    raise RuntimeError(f"{event} {node} {kind}: {details.get('exception_type', '')} "
                                       f"{safe(details.get('exception_message', ''))}")
            if status.get("status_str") != "success":
                raise RuntimeError("ComfyUI did not report success")
            media = job.get("outputs", {}).get("9546", {})
            for field in ("videos", "gifs", "images"):
                for item in media.get(field, []):
                    file = (OUTPUT / item.get("subfolder", "") / item["filename"]).resolve()
                    if file.is_relative_to(OUTPUT.resolve()) and file.suffix.lower() == ".mp4":
                        if file.is_file() and file.stat().st_size:
                            return file
            raise RuntimeError("9546 SaveVideo: missing or empty MP4")
        time.sleep(2)
    api("/interrupt", {"prompt_id": pid})
    raise TimeoutError("ComfyUI exceeded 1800s")


def upload(file, pid):
    import boto3
    bucket = os.environ["S3_BUCKET_NAME"]
    endpoint = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net").rstrip("/")
    base = os.getenv("S3_PUBLIC_DOMAIN") or f"{endpoint}/{bucket}"
    # Set only via a trusted server/worker configuration. Never trust a browser user_id.
    prefix = os.getenv("VIDEO_OUTPUT_PREFIX", "outputs").strip("/")
    if not re.fullmatch(r"outputs|users/user_[1-9][0-9]*/output", prefix):
        raise ValueError("Invalid VIDEO_OUTPUT_PREFIX")
    key = f"{prefix}/{pid}_{file.name}"
    s3 = boto3.client("s3", endpoint_url=endpoint, region_name="ru-central1",
                      aws_access_key_id=os.environ["S3_ACCESS_KEY"],
                      aws_secret_access_key=os.environ["S3_SECRET_KEY"])
    s3.upload_file(str(file), bucket, key, ExtraArgs={"ContentType": "video/mp4"})
    return {"filename": file.name, "url": base.rstrip("/") + "/" + key, "s3_key": key}


def conform(file, frames, duration, audio):
    # Preserve the final shot when MiniMax rounds 336 up to 345 frames.
    target = round(duration * 24)
    if target < 1:
        raise ValueError("Requested duration shorter than one frame")
    out = file.with_name(file.stem + "_exact.mp4")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(file),
           "-map", "0:v:0", "-vf", f"settb=AVTB,setpts=(PTS-STARTPTS)*{target}/{frames},fps=24,tpad=stop_mode=clone:stop_duration=1,trim=end_frame={target}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-map", "0:a:0", "-af", f"atempo={frames/target},apad,atrim=duration={target/24}",
                "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    subprocess.run(cmd + ["-movflags", "+faststart", str(out)], check=True, timeout=180)
    if not out.stat().st_size:
        raise RuntimeError("Empty final MP4")
    file.unlink()
    return out


def graph_metrics(graph, data):
    fields = (graph.get("9589") or graph["9607"])["inputs"]
    result = dict(width=fields["width"], height=fields["height"], frames=fields["length"],
                  duration=float(data.get("duration", DEFAULT_DURATION)),
                  exact_duration=data.get("exact_duration", True),
                  seed=graph["9572"]["inputs"]["noise_seed"],
                  steps=graph["9571"]["inputs"]["steps"],
                  sampler_name=graph["10"]["inputs"]["sampler_name"],
                  scheduler=graph["9571"]["inputs"]["scheduler"],
                  video_vae=graph["9859:9854"]["inputs"]["vae_name"],
                  audio="9580" in graph, refiner="9574" in graph,
                  video_audio="ref_video_audios.ref_video_audio_0" in fields,
                  loras=[])
    for kind in ("image", "video", "audio"):
        result[kind + "_refs"] = sum(k.startswith(f"ref_{kind}s.") for k in fields)
    for node in graph.values():
        if node["class_type"] == "LoraLoaderModelOnly":
            inputs = node["inputs"]
            result["loras"].append(dict(name=inputs["lora_name"], strength=inputs["strength_model"]))
    if result["refiner"]:
        ref = graph["9574"]["inputs"]
        result.update(refiner_thick=ref["steps"], refiner_steps=ref["steps"] - ref["start_at_step"])
    return result


def inspect_video(file, metrics):
    import av
    with av.open(str(file)) as container:
        video = container.streams.video[0]
        has_audio = bool(container.streams.audio)
        if has_audio != metrics["audio"]:
            raise RuntimeError(f"MP4 audio mismatch: expected {metrics['audio']}, got {has_audio}")
        metrics.update(output_width=video.width, output_height=video.height, output_audio=has_audio)
        if video.frames:
            metrics["output_frames"] = video.frames
            if metrics["exact_duration"] and video.frames != round(metrics["duration"] * 24):
                raise RuntimeError(f"Unexpected MP4 frame count: {video.frames}")
        if video.duration is not None:
            metrics["output_seconds"] = round(float(video.duration * video.time_base), 3)


def handler(event):
    begin = time.monotonic()
    metrics = {}
    stage, pid = "workflow", None
    try:
        graph = build_graph(event["input"])
        metrics = graph_metrics(graph, event["input"])
        stage = "preflight"
        if PROCESS is not None and PROCESS.poll() is not None:
            start()
        preflight(graph, SCHEMA)
        source = graph.get("9589") or graph["9607"]
        fields = source["inputs"]
        print("[ready]", source["class_type"], fields["width"], fields["height"],
              "frames", fields["length"], "vae", graph["9859:9854"]["inputs"]["vae_name"],
              "decode_audio", "9580" in graph)
        if event["input"].get("check_only") is True:
            return {"status": "ready", "nodes": len(graph), "metrics": metrics}
        stage = "validation"
        pid = api("/prompt", {"prompt": graph}, timeout=60)["prompt_id"]
        print("[queued]", pid, "nodes", len(graph))
        stage = "execution"
        file = wait_result(pid, graph)
        metrics["comfy_seconds"] = round(time.monotonic() - begin, 2)
        if metrics["exact_duration"]:
            stage = "conform"
            file = conform(file, fields["length"], metrics["duration"], metrics["audio"])
        stage = "inspect"
        inspect_video(file, metrics)
        stage = "s3"
        upload_start = time.monotonic()
        video = upload(file, pid)
        metrics["upload_seconds"] = round(time.monotonic() - upload_start, 2)
        metrics["total_seconds"] = round(time.monotonic() - begin, 2)
        print("[uploaded]", pid, file.stat().st_size, "bytes")
        try:
            file.unlink()
        except OSError:
            print("[warning] local MP4 cleanup failed")
        return {"status": "success", "prompt_id": pid, "videos": [video], "metrics": metrics}
    except Exception as exc:
        message = f"{stage}: {type(exc).__name__}: {safe(exc)}"
        print("[failure]", pid, message)
        return {"status": "incomplete_or_failed", "prompt_id": pid, "stage": stage,
                "error": message, "videos": [], "metrics": metrics}


if __name__ == "__main__":
    import runpod
    start()
    runpod.serverless.start({"handler": handler})


