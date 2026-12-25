import unittest
import torch
from src.model import build_model


class PerCellTests(unittest.TestCase):
    def test_cell_order_and_independence(self):
        model = build_model("pctcn", hidden_channels=8, input_mean=25., input_std=2.).eval()
        x = torch.randn(2, 14, 12, 14) + 25
        with torch.no_grad():
            before = model(x)
            self.assertEqual(before.shape, (2, 3, 12, 14))
            single = model(x[:, :, 2:3, 7:8])
            torch.testing.assert_close(before[:, :, 2:3, 7:8], single)
            x[:, :, 2, 7] += 1
            after = model(x)
            after[:, :, 2, 7] = before[:, :, 2, 7]
            torch.testing.assert_close(after, before)
