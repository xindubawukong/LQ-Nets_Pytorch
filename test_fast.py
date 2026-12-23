import unittest

import torch
from quant import ActivationQuantizer, WeightQuantizer


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
def test_fast():
    torch.manual_seed(123)
    for weight in (True, False):
        q = (WeightQuantizer(2, 128) if weight else ActivationQuantizer(2)).cuda()
        x = torch.randn(128, 128, 3, 3, device='cuda')
        if not weight:
            x = x.relu()
        x = x.contiguous(memory_format=torch.channels_last).requires_grad_()
        for mode in (False, True):
            q.fast_qem = mode
            y = q(x, training=True)
            grad, = torch.autograd.grad(y.sum(), x)
            fit = q.record.pop()
            if mode:
                for a, b in zip((y, grad, fit), ref):
                    torch.testing.assert_close(a, b, rtol=2e-5, atol=1e-5)
            else:
                ref = y, grad, fit
        print('Pass', type(q).__name__, 'forward, gradient and basis')


if __name__ == '__main__':
    if torch.cuda.is_available():
        test_fast()
    else:
        print('Skipped CUDA tests (no CUDA device available)')
