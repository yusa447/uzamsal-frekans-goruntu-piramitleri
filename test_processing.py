"""pytest ile keşfedilen, unittest ile de çalışabilen sayısal testler."""
import unittest

import numpy as np

from demo import multitone
from processing import (checkerboard, downsample, mae, mean_abs_gradient,
                        pyramids, reconstruct, reconstruction_errors,
                        upsample_from_level)


class TestProcessing(unittest.TestCase):
    def test_four_origins(self):
        board = checkerboard(48, 48)
        ramp = np.arange(48 * 48, dtype=np.float32).reshape(48, 48)
        for origin, brightness in [((0, 0), 0), ((0, 1), 255), ((1, 0), 255), ((1, 1), 0)]:
            row, col = origin
            for filtered in (False, True):
                with self.subTest(origin=origin, filtered=filtered):
                    image = downsample(board, filtered, origin)
                    self.assertEqual(image.shape, (24, 24))
                    np.testing.assert_array_equal(image, 127.5 if filtered else brightness)
                    result = downsample(ramp, filtered, origin)
                    np.testing.assert_array_equal(result[1:-1, 1:-1],
                                                  ramp[row::2, col::2][1:-1, 1:-1])

    def test_filter_before_offset(self):
        impulse = np.zeros((8, 8), dtype=np.float32)
        impulse[0, 0] = 1
        self.assertEqual(downsample(impulse, True, (1, 1))[0, 0], 1 / 16)
        with self.assertRaises(ValueError):
            downsample(impulse, origin=(2, 0))

    def test_multitone_pyramid(self):
        image = multitone()
        np.testing.assert_array_equal(image, multitone())
        self.assertGreater(np.unique(image).size, 256)
        gaussian, laplacian = pyramids(image, 5)
        for pyramid in (gaussian, laplacian):
            self.assertEqual([level.shape for level in pyramid],
                             [(63, 65), (32, 33), (16, 17), (8, 9), (4, 5)])
        restored = reconstruct(laplacian)
        self.assertEqual(restored.dtype, np.float32)
        delta = np.abs(image.astype(np.float64) - restored)
        errors = reconstruction_errors(image, restored)
        self.assertEqual(errors["mae"], delta.mean())
        self.assertEqual(errors["max_abs_error"], delta.max())
        self.assertLess(errors["mae"], 1e-5)
        self.assertLess(errors["max_abs_error"], 5e-5)

    def test_fractional_errors(self):
        errors = reconstruction_errors(np.array([0, 255]), np.array([-0.125, 255.375]))
        self.assertEqual(errors, {"mae": 0.25, "max_abs_error": 0.375})

    def test_constant(self):
        image = np.full((31, 42), 73, dtype=np.uint8)
        for filtered in (False, True):
            np.testing.assert_array_equal(downsample(image, filtered), 73)
        gaussian, laplacian = pyramids(image, 4)
        for level in gaussian:
            np.testing.assert_array_equal(level, 73)
        for detail in laplacian[:-1]:
            np.testing.assert_array_equal(detail, 0)

    def test_checkerboard(self):
        board = checkerboard(7, 9)
        np.testing.assert_array_equal(board[:2, :3], [[0, 255, 0], [255, 0, 255]])
        np.testing.assert_array_equal(downsample(board), np.zeros((4, 5)))
        np.testing.assert_array_equal(downsample(board, True), np.full((4, 5), 127.5))

    def test_sampling_origin(self):
        ramp = np.arange(99, dtype=np.float32).reshape(9, 11)
        np.testing.assert_array_equal(downsample(ramp), ramp[::2, ::2])
        # Simetrik çekirdek, kenarlardan uzakta doğrusal rampayı korur.
        blurred = downsample(ramp, True)
        self.assertEqual(blurred.shape, (5, 6))
        np.testing.assert_array_equal(blurred[1:-1, 1:-1], ramp[2:-2:2, 2:-2:2])

    def test_signed_details(self):
        _, laplacian = pyramids(checkerboard(32, 32), 3)
        self.assertTrue(all(level.dtype == np.float32 for level in laplacian))
        np.testing.assert_array_equal(np.unique(laplacian[0]), [-127.5, 127.5])

    def test_odd_pyramid(self):
        image = np.random.default_rng(311).integers(256, size=(65, 97), dtype=np.uint8)
        gaussian, laplacian = pyramids(image, 5)
        for pyramid in (gaussian, laplacian):
            self.assertEqual([x.shape for x in pyramid],
                             [(65, 97), (33, 49), (17, 25), (9, 13), (5, 7)])
        restored = reconstruct(laplacian)
        self.assertEqual(restored.shape, image.shape)
        self.assertLess(mae(image, restored), 1e-5)
        np.testing.assert_allclose(restored, image, atol=5e-5, rtol=0)

    def test_level_count(self):
        image = checkerboard(5, 8)
        _, laplacian = pyramids(image, 1)
        np.testing.assert_array_equal(reconstruct(laplacian), image)
        with self.assertRaises(ValueError):
            pyramids(image, 0)

    def test_mae_unsigned(self):
        a = np.array([0, 255], dtype=np.uint8)
        self.assertEqual(mae(a, a[::-1]), 255)

    def test_mean_abs_gradient(self):
        self.assertEqual(mean_abs_gradient(np.full((8, 8), 100, dtype=np.float32)), 0.0)
        self.assertEqual(mean_abs_gradient(checkerboard(8, 8)), 255.0)
        self.assertEqual(mean_abs_gradient(np.array([[42.0]], dtype=np.float32)), 0.0)
        self.assertEqual(mean_abs_gradient(np.array([[0.0, 255.0]], dtype=np.float32)), 0.0)

    def test_upsample_from_level(self):
        board = checkerboard(16, 16)
        gaussian, _ = pyramids(board, 4)
        np.testing.assert_array_equal(upsample_from_level(gaussian, 0), board)
        coarse_1 = upsample_from_level(gaussian, 1)
        self.assertEqual(coarse_1.shape, board.shape)
        np.testing.assert_array_equal(coarse_1, np.full((16, 16), 127.5, dtype=np.float32))
        self.assertEqual(mae(board, coarse_1), 127.5)
        with self.assertRaises(ValueError):
            upsample_from_level(gaussian, -1)
        with self.assertRaises(ValueError):
            upsample_from_level(gaussian, len(gaussian))
