import io
import json
import av
import numpy as np
from PIL import Image
import requests
import torch


import os
from urllib.parse import urlsplit


class MiniMax_S3_BatchLoader:
    MAX_VIDEO_SIDE = 768
    TARGET_VIDEO_FPS = 24.0
    MAX_VIDEO_FRAMES = 241  # ~10 секунд при 24 fps

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "image_urls": ("STRING", {"multiline": True, "default": "[]"}),
                "video_urls": ("STRING", {"multiline": True, "default": "[]"}),
                "audio_urls": ("STRING", {"multiline": True, "default": "[]"}),
            },
        }

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("references",)
    FUNCTION = "load_media"
    CATEGORY = "MiniMax/Serverless"

    def _download_bytes(self, url):
        parsed = urlsplit(url)
        bucket = os.environ["S3_BUCKET_NAME"]
        if (parsed.scheme != "https" or parsed.netloc != "storage.yandexcloud.net"
                or not parsed.path.startswith("/" + bucket + "/")):
            raise ValueError("Reference must be an HTTPS URL in the configured Yandex bucket")
        buf = io.BytesIO()
        with requests.get(url, timeout=(10, 60), stream=True, allow_redirects=False) as res:
            if res.status_code != 200:
                raise ValueError(f"S3 reference HTTP {res.status_code}")
            for part in res.iter_content(1024 * 1024):
                if buf.tell() + len(part) > 256 * 1024 * 1024:
                    raise ValueError("Reference exceeds 256 MiB")
                buf.write(part)
        buf.seek(0)
        return buf

    def _load_image(self, url):
        buf = self._download_bytes(url)
        img = Image.open(buf).convert("RGB")
        img_np = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(img_np)[None, ...]

    def _decode_audio_from_container(self, container):
        """Универсальное декодирование аудиопотока через PyAV в формат ComfyUI AUDIO."""
        if len(container.streams.audio) == 0:
            return None

        audio_stream = container.streams.audio[0]
        target_rate = audio_stream.rate or 44100
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=target_rate)

        chunks = []
        for frame in container.decode(audio=0):
            resampled_frames = resampler.resample(frame)
            for rf in resampled_frames:
                arr = rf.to_ndarray()  # shape: (channels, samples), float32
                chunks.append(arr)

        # Сбрасываем буфер ресемплера
        for rf in resampler.resample(None):
            chunks.append(rf.to_ndarray())

        if not chunks:
            return None

        waveform_np = np.concatenate(chunks, axis=1)  # (channels, total_samples)
        waveform = torch.from_numpy(waveform_np).unsqueeze(0).float()  # (1, channels, samples)
        return {"waveform": waveform, "sample_rate": int(target_rate)}

    def _resize_pil_frame(self, pil_img):
        w, h = pil_img.size
        longest = max(w, h)
        if longest > self.MAX_VIDEO_SIDE:
            scale = self.MAX_VIDEO_SIDE / float(longest)
            new_w = max(2, int(round((w * scale) / 2.0) * 2))
            new_h = max(2, int(round((h * scale) / 2.0) * 2))
            return pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        # Гарантируем чётность сторон
        new_w = max(2, (w // 2) * 2)
        new_h = max(2, (h // 2) * 2)
        if (new_w, new_h) != (w, h):
            return pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return pil_img

    def _load_video(self, url):
        buf = self._download_bytes(url)
        container = av.open(buf)

        if len(container.streams.video) == 0:
            raise ValueError("В файле отсутствует видеопоток")

        v_stream = container.streams.video[0]
        src_fps = float(v_stream.average_rate) if v_stream.average_rate else self.TARGET_VIDEO_FPS
        step = max(1, int(round(src_fps / self.TARGET_VIDEO_FPS))) if src_fps > self.TARGET_VIDEO_FPS + 2 else 1

        frames = []
        for idx, frame in enumerate(container.decode(video=0)):
            if idx % step != 0:
                continue
            pil_img = self._resize_pil_frame(frame.to_image().convert("RGB"))
            img_np = np.array(pil_img, dtype=np.float32) / 255.0
            frames.append(img_np)
            if len(frames) >= self.MAX_VIDEO_FRAMES:
                break

        if not frames:
            raise ValueError("Не удалось декодировать ни одного кадра из видео")

        video_tensor = torch.from_numpy(np.stack(frames))  # (F, H, W, C)
        print(
            f"[MiniMax_S3] Видео декодировано: {video_tensor.shape[0]} кадров, "
            f"разрешение {video_tensor.shape[2]}x{video_tensor.shape[1]} (исх. ~{src_fps:.1f} fps)",
            flush=True,
        )

        # Извлекаем аудиодорожку из того же буфера
        audio_dict = None
        if len(container.streams.audio) > 0:
            buf.seek(0)
            with av.open(buf) as audio_container:
                audio_dict = self._decode_audio_from_container(audio_container)
                if audio_dict:
                    print(
                        f"[MiniMax_S3] Аудио из видео извлечено: "
                        f"{audio_dict['waveform'].shape[-1]} сэмплов @ {audio_dict['sample_rate']} Hz",
                        flush=True,
                    )

        container.close()
        return video_tensor, audio_dict

    def _load_audio(self, url):
        buf = self._download_bytes(url)
        with av.open(buf) as container:
            audio_dict = self._decode_audio_from_container(container)
        if not audio_dict:
            raise ValueError("Не удалось декодировать аудиопоток из файла")
        print(
            f"[MiniMax_S3] Аудио декодировано: "
            f"{audio_dict['waveform'].shape[-1]} сэмплов @ {audio_dict['sample_rate']} Hz",
            flush=True,
        )
        return audio_dict

    def load_media(self, image_urls="[]", video_urls="[]", audio_urls="[]", **kwargs):
        def parse_urls(raw):
            raw = str(raw).strip()
            if not raw or raw == "[]":
                return []
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, list) else [parsed]
            except Exception:
                return [
                    line.strip()
                    for line in raw.split("\n")
                    if line.strip().startswith("http")
                ]

        img_list = parse_urls(image_urls)[:9]
        vid_list = parse_urls(video_urls)[:3]
        aud_list = parse_urls(audio_urls)[:3]

        print(
            f"=== [MiniMax_S3] Запрошено: картинок={len(img_list)}, "
            f"видео={len(vid_list)}, аудио={len(aud_list)} ===",
            flush=True,
        )

        refs = {"pictures": [], "videos": [], "video_audios": [], "audios": []}

        for kind, urls, decode in (
            ("pictures", img_list, self._load_image),
            ("videos", vid_list, self._load_video),
            ("audios", aud_list, self._load_audio),
        ):
            for index, url in enumerate(urls, 1):
                try:
                    value = decode(url)
                    if kind == "videos":
                        value, audio = value
                        refs["video_audios"].append(audio)
                    refs[kind].append(value)
                except Exception as exc:
                    info = str(exc) if str(exc).startswith("S3 reference HTTP ") else type(exc).__name__
                    raise RuntimeError(f"Reference {kind} #{index}: {info}") from None
        return (refs,)


class MiniMaxH3ReferenceSplitter:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"references": ("*",)}}

    RETURN_NAMES = (
        "picture_1", "picture_2", "picture_3", "picture_4", "picture_5",
        "picture_6", "picture_7", "picture_8", "picture_9",
        "video_1", "video_2", "video_3",
        "video_audio_1", "video_audio_2", "video_audio_3",
        "audio_1", "audio_2", "audio_3",
        "pictures", "videos", "audios",
    )
    RETURN_TYPES = tuple(["IMAGE"] * 12 + ["AUDIO"] * 6 + ["*"] * 3)
    FUNCTION = "split"
    CATEGORY = "MiniMax"

    def split(self, references=None):
        if not isinstance(references, dict):
            return tuple([None] * len(self.RETURN_NAMES))

        pics = references.get("pictures", [])
        vids = references.get("videos", [])
        v_auds = references.get("video_audios", [])
        auds = references.get("audios", [])

        out = []
        for i in range(9):
            out.append(pics[i] if i < len(pics) else None)
        for i in range(3):
            out.append(vids[i] if i < len(vids) else None)
        for i in range(3):
            out.append(v_auds[i] if i < len(v_auds) else None)
        for i in range(3):
            out.append(auds[i] if i < len(auds) else None)
        out.extend([pics, vids, auds])

        return tuple(out)


NODE_CLASS_MAPPINGS = {
    "CFSReferenceLoader": MiniMax_S3_BatchLoader,
    "CFSReferenceSplitter": MiniMaxH3ReferenceSplitter,
}
