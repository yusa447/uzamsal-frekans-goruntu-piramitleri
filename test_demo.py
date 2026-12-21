import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import numpy as np

from demo import compare_pair, full_pyramid_analysis, procedural_scene, run


class TestDemo(unittest.TestCase):
    def test_demo(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            stdout = StringIO()
            with redirect_stdout(stdout):
                run(output)
            metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics, json.loads(stdout.getvalue()))
            self.assertLess(metrics["mae"], 1e-5)
            self.assertEqual(metrics["direct"]["shape"], [24, 24])
            self.assertEqual(metrics["gaussian"]["shape"], [24, 24])
            self.assertEqual(metrics["mean_ranges"], {
                "direct": {"min": 0, "max": 255, "span": 255},
                "gaussian": {"min": 127.5, "max": 127.5, "span": 0}})
            odd = metrics["odd_pyramid"]
            self.assertEqual(odd["pyramid_shapes"],
                             [[63, 65], [32, 33], [16, 17], [8, 9], [4, 5]])
            self.assertLess(odd["mae"], 1e-5)
            self.assertLess(odd["max_abs_error"], 5e-5)
            self.assertEqual(len(metrics["sampling"]), 4)
            with Image.open(output / "comparison.png") as png:
                self.assertEqual(png.format, "PNG")
                self.assertEqual(png.size, (1200, 1120))
                for i, record in enumerate(metrics["sampling"]):
                    self.assertEqual(record["origin"], [i // 2, i % 2])
                    expected = [0, 255, 255, 0][i]
                    for method, mean in (("direct", expected), ("gaussian", 127.5)):
                        self.assertEqual(record[method]["shape"], [24, 24])
                        self.assertEqual(record[method]["mean"], mean)
                    x = 376 + 232 * i
                    self.assertEqual(png.getpixel((x, 264))[0], expected)
                    self.assertIn(png.getpixel((x, 519))[0], (127, 128))
                for y in (829, 941):
                    for x in (40, 424, 808):
                        tile = png.crop((x, y, x + 352, y + 96)).convert("L")
                        low, high = tile.getextrema()
                        self.assertLess(low, high)

    def test_extended_outputs_and_cli(self):
        demo_path = Path(__file__).resolve().parent / "demo.py"
        with TemporaryDirectory() as directory:
            output = Path(directory) / "clean_out"
            proc = subprocess.run(
                [sys.executable, str(demo_path), "--output", str(output)],
                cwd=directory,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics, json.loads(proc.stdout))

            for filename, expected_size in (
                ("comparison.png", (1200, 1120)),
                ("pyramids.png", (1440, 960)),
                ("photo_comparison.png", (1440, 1020)),
            ):
                png_path = output / filename
                self.assertTrue(png_path.is_file(), f"Eksik çıktı: {filename}")
                self.assertGreater(png_path.stat().st_size, 0)
                with Image.open(png_path) as img:
                    self.assertEqual(img.format, "PNG")
                    self.assertEqual(img.size, expected_size)

            # Detail loss measurements
            dl = metrics["detail_loss"]
            self.assertIn("blocks_4x4", dl)
            self.assertIn("small_text", dl)
            for key in ("blocks_4x4", "small_text"):
                self.assertLess(
                    dl[key]["gaussian"]["mean_abs_gradient"],
                    dl[key]["direct"]["mean_abs_gradient"],
                )
            self.assertLess(
                dl["small_text"]["gaussian"]["contrast_range"],
                dl["small_text"]["direct"]["contrast_range"],
            )

            # Pyramid analysis: coarse-only error >> full reconstruction error
            pa = metrics["pyramid_analysis"]
            for key in ("checkerboard_48x48", "odd_multitone_63x65"):
                full_mae = pa[key]["full_reconstruction"]["mae"]
                g1_mae = pa[key]["coarse_only_upsampling"]["level_1"]["mae"]
                g4_mae = pa[key]["coarse_only_upsampling"]["level_4"]["mae"]
                self.assertLess(full_mae, 1e-5)
                self.assertGreater(g1_mae, full_mae + 1.0)
                self.assertGreater(g4_mae, full_mae + 1.0)

            # Photo analysis (original procedural scene)
            photo = metrics["photo"]
            self.assertIsNotNone(photo)
            self.assertEqual(photo["shape"], [160, 256])
            self.assertIn("prosedürel", photo["source"])
            sample_path = Path(__file__).resolve().parent / "assets" / "sample_scene.png"
            with Image.open(sample_path) as sample_img:
                np.testing.assert_array_equal(np.asarray(sample_img), procedural_scene())
            self.assertLess(
                photo["sampling_2x"]["gaussian"]["mean_abs_gradient"],
                photo["sampling_2x"]["direct"]["mean_abs_gradient"],
            )
            self.assertLess(photo["pyramid"]["full_reconstruction"]["mae"], 1e-5)
            self.assertGreater(
                photo["pyramid"]["coarse_only_upsampling"]["level_4"]["mae"],
                photo["pyramid"]["coarse_only_upsampling"]["level_1"]["mae"],
            )

    def test_missing_explicit_image_fails(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                run(Path(directory), photo_path=Path(directory) / "does_not_exist.png")

    def test_codex_findings_fixed(self):
        # Bulgu 1: cok kucuk fotograf (2x1) ValueError ile reddedilmeli
        with TemporaryDirectory() as directory:
            tiny_path = Path(directory) / "tiny.png"
            Image.fromarray(np.array([[0, 255]], dtype=np.uint8)).save(tiny_path)
            with self.assertRaises(ValueError):
                run(Path(directory) / "out", photo_path=tiny_path)

        # Bulgu 2: degisken levels parametresi dinamik anahtar uretmeli
        img = np.random.default_rng(1).integers(0, 256, size=(16, 16), dtype=np.uint8).astype(np.float32)
        pa3 = full_pyramid_analysis(img, levels=3)
        self.assertIn("level_1", pa3["coarse_only_upsampling"])
        self.assertIn("level_2", pa3["coarse_only_upsampling"])
        self.assertNotIn("level_4", pa3["coarse_only_upsampling"])

        # Bulgu 3: sifir paydali oranlar None donmeli
        direct_flat = np.zeros((4, 4), dtype=np.float32)
        gauss_nonzero = np.full((4, 4), 10.0, dtype=np.float32)
        gauss_nonzero[0, 0] = 20.0
        comp = compare_pair(direct_flat, gauss_nonzero)
        self.assertIsNone(comp["gradient_ratio"])
        self.assertIsNone(comp["contrast_ratio"])

        # Bulgu 4: doku kesiti olcumleri metrics.json icinde yer almali
        with TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            run(out)
            data = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
            crop = data["photo"]["texture_crop_2x"]
            self.assertEqual(crop["bounds"], [48, 112, 40, 136])
            self.assertEqual(round(crop["mean_abs_diff"], 2), 45.71)
            self.assertEqual(round(crop["max_abs_diff"], 1), 122.7)
