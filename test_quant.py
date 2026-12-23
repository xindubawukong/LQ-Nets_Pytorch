"""Regression tests for the reference (non-Triton) implementation."""
import unittest

import torch
from quant import ActivationQuantizer, WeightQuantizer, QuantConv2d
from utils import get_accuracy
from vgg_quant import vgg11_bn


class QuantizationTest(unittest.TestCase):
    def test_one_filter_is_still_signed(self):
        q = WeightQuantizer(2, num_filters=1)
        x = torch.tensor([[-5., 5.]], requires_grad=True)
        y = q(x)
        self.assertLess(y[0, 0], 0.)
        torch.testing.assert_close(y[0, 0], -y[0, 1])
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_activation_mode_and_checkpoint(self):
        q = WeightQuantizer(2, num_filters=1, is_activation=True)
        compat = ActivationQuantizer(2)
        self.assertEqual(set(compat.state_dict()), {'basis', 'codes'})
        q.load_state_dict(compat.state_dict(), strict=True)
        x = torch.tensor([[0., 0.5], [0.9, 2.]])
        y = q(x, training=True)
        self.assertEqual(y.unique().numel(), 4)
        self.assertEqual(y[0, 0], 0.)
        self.assertEqual(q.record[0].shape, (1, 1, 2))
        torch.testing.assert_close(y, compat(x, training=True))
        torch.testing.assert_close(q.record[0], compat.record[0])

    def test_activation_levels_and_ste(self):
        for bits in range(1, 5):
            q = ActivationQuantizer(bits)
            x = torch.linspace(0., 3., 30001, requires_grad=True)
            y = q(x)
            self.assertEqual(y.unique().numel(), 2**bits)
            self.assertEqual(y[0].item(), 0.)
            y.sum().backward()
            torch.testing.assert_close(x.grad, (x <= 1.349).float())

    def test_activation_fit(self):
        for bits in range(1, 5):
            q = ActivationQuantizer(bits)
            q.basis.copy_(q.basis.flip(1))
            x = torch.linspace(0, 2, 1200).reshape(30, 40).t()
            levels = q.codes @ q.basis[0]
            ids = (x.reshape(-1, 1) - levels).abs().argmin(1)
            torch.testing.assert_close(q(x, training=True), levels[ids].reshape_as(x))
            ref = torch.linalg.lstsq(q.codes[ids].double(), x.reshape(-1, 1).double()).solution
            torch.testing.assert_close(q.record.pop().view(bits), ref.float().view(bits),
                                       atol=2e-5, rtol=1e-4)
            q(torch.zeros_like(x), training=True)
            torch.testing.assert_close(q.record.pop()[0], q.basis)

    def test_singular_weight_channel(self):
        for bits in range(1, 5):
            for width in (3, 4608):
                q = WeightQuantizer(bits, 2)
                x = torch.stack([torch.zeros(width), torch.linspace(-1, 1, width)])
                q(x, training=True)
                fit = q.record.pop()[0]
                self.assertTrue(fit.isfinite().all())
                self.assertFalse(torch.equal(fit[1], q.basis[1]))

    def test_rank_one_fit_preserves_unobserved_weight_component(self):
        q = WeightQuantizer(2, 2)
        q(torch.zeros(2, 4608), training=True)
        # The selected code is (+1, -1), so the orthogonal sum is unchanged.
        torch.testing.assert_close(q.record.pop()[0].sum(1), q.basis.sum(1))

    def test_kernel_scale(self):
        small, large = [QuantConv2d(w_bit=2, in_channels=8, out_channels=4,
                                    kernel_size=k) for k in (1, 3)]
        torch.testing.assert_close(small.weight_quantizer.basis, 3*large.weight_quantizer.basis)

    def test_training_and_eval(self):
        for method in ('QEM', 'BP'):
            for bits in (0, 2):
                layer = QuantConv2d(w_bit=2, a_bit=bits, method=method, in_channels=8,
                                    out_channels=4, kernel_size=3)
                x = torch.rand(4, 8, 8, 8, requires_grad=True)
                layer(x).square().mean().backward()
                self.assertTrue(x.grad.isfinite().all() and layer.weight.grad.isfinite().all())
                if bits and method == 'BP':
                    self.assertGreater(layer.activation_quantizer.basis.grad.abs().sum(), 0)
                if bits and method == 'QEM':
                    self.assertEqual(len(layer.activation_quantizer.record), 1)
                    layer.activation_quantizer.record.clear()
                layer.eval()
                self.assertTrue(layer(x).isfinite().all())
                self.assertFalse(getattr(layer.activation_quantizer, 'record', None))

    def test_classifier_and_topk(self):
        with torch.device('meta'):
            net = vgg11_bn(num_classes=10, w_bit=2, a_bit=2, method='QEM')
        self.assertEqual(net.classifier[-1].out_features, 10)
        self.assertEqual([v.item() for v in get_accuracy(torch.eye(10), torch.arange(10))],
                         [100., 100.])


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
