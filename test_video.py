"""No GPU, credentials, models or network needed."""
import importlib, sys
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock
import rp_handler as h


class VideoTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, VIDEO_VAE="fp16", DECODE_AUDIO="1", ENABLE_LORAS="0")
        env.start()
        self.addCleanup(env.stop)
        self.data = {"prompt": "A bird", "seed": 0, "duration": 2, "longest_side": 853}

    def graph(self, **kw):
        return h.build_graph({**self.data, **kw})

    def test_log38_links_and_refiner(self):
        g = self.graph(use_refiner=True)
        for node in ("9", "9571", "9574"):
            self.assertEqual(g[node]["inputs"]["model"], ["47", 0])
        self.assertEqual(g["9582"]["inputs"]["samples"], ["9574", 0])
        self.assertEqual(g["9572"]["inputs"]["noise_seed"], 0)

    def test_reject_corruption(self):
        for bad in ("9440:9347", "9552:9550", "9"):
            g = self.graph()
            g["9"]["inputs"]["model"] = [bad, 0]
            with self.assertRaises(ValueError):
                h.reachable(g)

    def test_full_scene(self):
        g = self.graph(duration=14, video_urls=["v"], image_urls=["a","b"],
                       use_video_audio=False, audio_urls=["builtin:room-foley"], require_audio=True)
        n = g["9589"]["inputs"]
        self.assertEqual(n["length"], 345)
        self.assertEqual(g["9860"]["inputs"]["video_frames"], 345)
        self.assertFalse(g["9860"]["inputs"]["use_video_audio"])
        self.assertNotIn("ref_video_audios.ref_video_audio_0", n)
        self.assertEqual(n["ref_audios.ref_audio_0"], ["9862", 15])
        self.assertIn("9580", g)
        self.assertNotIn("9574", g)
        with self.assertRaises(ValueError):
            self.graph(duration=16)

    def test_text(self):
        g = self.graph(generate_audio=True)
        self.assertNotIn("9860", g)
        self.assertNotIn("9574", g)
        self.assertIn("9580", g)
        n = g["9607"]["inputs"]
        self.assertEqual((n["width"], n["height"], n["length"]), (864, 480, 56))

    def test_log44_references(self):
        g = self.graph(image_urls=["a","b","c"], video_urls=["v"], generate_audio=True)
        n = g["9589"]["inputs"]
        self.assertEqual(n["ref_images.ref_image_2"], ["9862", 2])
        self.assertEqual(n["ref_videos.ref_video_0"], ["9862", 9])
        self.assertEqual(n["ref_video_audios.ref_video_audio_0"], ["9862", 12])
        self.assertEqual(g["9575"]["inputs"]["latent_image"], ["9589", 1])
        self.assertNotIn("9607", g)

    def test_lora_switch(self):
        items = [{"name": "example"}] * 4
        with self.assertRaisesRegex(ValueError, "ENABLE_LORAS=1"):
            self.graph(loras=items)
        os.environ["ENABLE_LORAS"] = "1"
        for count in range(1, 5):
            g = self.graph(loras=items[:count])
            self.assertEqual(g["9"]["inputs"]["model"], [f"9657:{count}", 0])
            for i in range(2, count + 1):
                self.assertEqual(g[f"9657:{i}"]["inputs"]["model"], [f"9657:{i-1}", 0])

    def test_audio_isolation(self):
        os.environ.update(VIDEO_VAE="int8", DECODE_AUDIO="0")
        for refs in ([], ["a"]):
            g = self.graph(image_urls=refs)
            self.assertNotIn("9859:9855", g)
            self.assertNotIn("9580", g)
            self.assertEqual(g["9859:9854"]["inputs"]["vae_name"], h.VAES["int8"])

    def test_preflight(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(h, "MODELS", Path(folder)):
            with self.assertRaisesRegex(RuntimeError, "Unregistered nodes.*minimax_h3_audio_vae_fp32"):
                h.preflight(self.graph(generate_audio=True), {})

    def test_error_node(self):
        status = {"messages": [["execution_error", {"node_id": "9580", "exception_message": "test"}]]}
        with patch.object(h, "api", return_value={"p": {"status": status}}):
            with self.assertRaisesRegex(RuntimeError, "9580 VAEDecodeAudio"):
                h.wait_result("p", self.graph(generate_audio=True))

    def test_missing_and_uploaded_video(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(h, "OUTPUT", Path(folder)):
            f = h.OUTPUT / "video.mp4"
            job = {"outputs": {"9546": {"images": [{"filename": f.name}]}},
                   "status": {"status_str": "success"}}
            with patch.object(h, "api", return_value={"p": job, "prompt_id": "p"}), \
                 patch.object(h, "preflight"), patch.object(h, "inspect_video"), \
                 patch.object(h, "upload") as upload:
                def run():
                    return h.handler({"input": dict(self.data, exact_duration=False)})
                self.assertEqual(run()["status"], "incomplete_or_failed")
                upload.assert_not_called()
                f.write_bytes(b"mock")
                upload.side_effect = OSError("storage unavailable")
                self.assertEqual(run()["stage"], "s3")
                self.assertTrue(f.exists())
                upload.side_effect = None
                upload.return_value = {"url": "https://example.invalid/video.mp4"}
                self.assertEqual(run()["videos"][0]["url"], upload.return_value["url"])
                self.assertFalse(f.exists())

    def test_defaults(self):
        with patch.object(h, "preflight"), patch.object(h, "api") as api:
            response = h.handler({"input": {"prompt": "bird", "check_only": True}})
            api.assert_not_called()
        self.assertEqual(response["status"], "ready")
        m = response["metrics"]
        for key, value in dict(width=864, height=480, steps=10, duration=6, frames=158,
                               audio=False, refiner=False, exact_duration=True, loras=[]).items():
            self.assertEqual(m[key], value)

    def test_audio_toggle(self):
        for flag in (True, False, True):
            g = self.graph(generate_audio=flag, video_urls=["v"])
            self.assertEqual("9580" in g, flag)
            self.assertEqual("9859:9855" in g, flag)
            self.assertEqual(g["9860"]["inputs"]["use_video_audio"], flag)
        self.assertIn("9580", self.graph(audio_urls=["a"]))
        self.assertIn("9580", self.graph(require_audio=True))
        for bad in (dict(generate_audio="false"), dict(generate_audio=False, audio_urls=["a"]),
                    dict(generate_audio=False, require_audio=True)):
            with self.assertRaises(ValueError):
                self.graph(**bad)
        os.environ["DECODE_AUDIO"] = "0"
        with self.assertRaisesRegex(ValueError, "DECODE_AUDIO=1"):
            self.graph(generate_audio=True)

    def test_graph_metrics(self):
        os.environ["ENABLE_LORAS"] = "1"
        items = [dict(name="first.safetensors", strength=0.5), dict(name="second.safetensors", strength=0.8)]
        data = dict(self.data, loras=items, image_urls=["a", "b"], use_refiner=True,
                    generate_audio=True, video_urls=["v"], use_video_audio=False)
        g = h.build_graph(data)
        m = h.graph_metrics(g, data)
        self.assertEqual(m["loras"], items)
        self.assertEqual((m["image_refs"], m["video_refs"], m["audio_refs"]), (2, 1, 0))
        self.assertEqual((m["refiner_steps"], m["seed"], m["video_audio"]), (4, 0, False))
        with tempfile.TemporaryDirectory() as folder, patch.object(h, "MODELS", Path(folder)):
            with self.assertRaisesRegex(RuntimeError, "loras/first.safetensors"):
                h.preflight(g, {})

    def test_mp4_metadata(self):
        av = MagicMock()
        streams = av.open.return_value.__enter__.return_value.streams
        streams.video = [MagicMock(width=864, height=480, frames=144, duration=144, time_base=1/24)]
        streams.audio = []
        m = dict(audio=False, duration=6, exact_duration=True)
        with patch.dict(sys.modules, av=av):
            h.inspect_video("test.mp4", m)
            self.assertEqual((m["output_frames"], m["output_seconds"]), (144, 6))
            streams.audio = [object()]
            with self.assertRaisesRegex(RuntimeError, "audio mismatch"):
                h.inspect_video("test.mp4", m)

    def test_loader_slots_and_errors(self):
        mocks = {name: MagicMock() for name in ("torch", "PIL", "requests", "av", "numpy")}
        with patch.dict(sys.modules, mocks):
            mod = importlib.import_module("minimax_s3_loader")
            loader = mod.MiniMax_S3_BatchLoader()
            loader._load_image = lambda url: url
            loader._load_video = lambda url, *args: ("video", "soundtrack")
            loader._load_audio = lambda url: "sound"
            refs, = loader.load_media('["a", "b", "c"]', '["v"]', '["s"]')
            out = mod.MiniMaxH3ReferenceSplitter().split(refs)
            self.assertEqual((out[2], out[9], out[12], out[15]), ("c", "video", "soundtrack", "sound"))
            loader._load_image = MagicMock(side_effect=ValueError("S3 reference HTTP 403"))
            with self.assertRaisesRegex(RuntimeError, "pictures #1: S3 reference HTTP 403"):
                loader.load_media('["a"]')

    def test_no_secret_in_error(self):
        with patch.dict(os.environ, S3_SECRET_KEY="test-value"):
            self.assertNotIn("test-value", h.safe("error test-value https://example.invalid/?test-value"))


if __name__ == "__main__":
    unittest.main()

