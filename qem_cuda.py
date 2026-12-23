"""Optional two-bit QEM kernels. Inputs are dense, with positive ordered bases."""
import torch
import triton
import triton.language as tl


@triton.jit
def _weights(X, Basis, Y, Fit, N: tl.constexpr, BLOCK: tl.constexpr, TRAIN: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    a = tl.load(Basis + 2 * row)
    b = tl.load(Basis + 2 * row + 1)
    x = tl.load(X + row * N + i, i < N, 0.).to(tl.float32)
    # For {-1,1}^2 the inner and outer magnitudes are orthogonal coordinates.
    outer = (x > b) | (x <= -b)
    y = tl.where(outer, b + a, b - a)
    tl.store(Y + row * N + i, tl.where(x > 0, y, -y), i < N)
    if TRAIN:
        n = tl.sum(outer.to(tl.int32), 0)
        so = tl.sum(tl.where(outer, tl.abs(x), 0.), 0)
        si = tl.sum(tl.where(outer, 0., tl.abs(x)), 0)
        reg = tl.maximum(0.00005, N * 1.1920929e-7)
        hi = (so + reg * (b + a)) / (n + reg)
        lo = (si + reg * (b - a)) / (N - n + reg)
        tl.store(Fit + 2 * row, (hi - lo) * 0.5)
        tl.store(Fit + 2 * row + 1, (hi + lo) * 0.5)


@triton.jit
def _activations(X, Basis, Y, Mask, Stats, N: tl.constexpr, BLOCK: tl.constexpr,
                 TRAIN: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0.).to(tl.float32)
    a = tl.load(Basis)
    b = tl.load(Basis + 1)
    high = x > (a + b) * 0.5
    both = x > b + 0.5 * a
    low = ((x > a * 0.5) & ~high) | both
    tl.store(Y + i, tl.where(low, a, 0.) + tl.where(high, b, 0.), i < N)
    if TRAIN:
        tl.store(Mask + i, x <= a + b, i < N)
        # Five sufficient statistics for the 2x2 normal equations.
        tl.store(Stats + pid * 5, tl.sum(low.to(tl.int32), 0))
        tl.store(Stats + pid * 5 + 1, tl.sum(high.to(tl.int32), 0))
        tl.store(Stats + pid * 5 + 2, tl.sum(both.to(tl.int32), 0))
        tl.store(Stats + pid * 5 + 3, tl.sum(tl.where(low, x, 0.), 0))
        tl.store(Stats + pid * 5 + 4, tl.sum(tl.where(high, x, 0.), 0))


class _WeightSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, basis, training):
        n = x.numel() // x.size(0)
        y, fit = torch.empty_like(x), torch.empty_like(basis)
        _weights[(x.size(0),)](x, basis, y, fit, n, triton.next_power_of_2(n), training)
        ctx.mark_non_differentiable(fit)
        return y, fit

    @staticmethod
    def backward(ctx, grad, unused):
        return grad, None, None


class _ActivationSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, basis, training):
        blocks = triton.cdiv(x.numel(), 2048)
        y = torch.empty_like(x)
        mask = torch.empty_like(x, dtype=torch.bool) if training else None
        stats = basis.new_empty((blocks, 5)) if training else None
        _activations[(blocks,)](x, basis, y, mask, stats, x.numel(), 2048, training)
        ctx.save_for_backward(mask)
        fit = basis
        if training:
            u, v, w, p, q = stats.sum(0).unbind()
            det = u * v - w * w
            # Use the previous basis on unobserved directions for rank one.
            full = torch.stack((v * p - w * q, u * q - w * p)) / det.clamp_min(1)
            a, b = basis[0].unbind()
            residual = torch.stack((p - u * a - w * b, q - w * a - v * b))
            singular = basis[0] + residual / (u + v).clamp_min(1)
            fit = torch.where(det > 0, full, singular).view_as(basis)
        ctx.mark_non_differentiable(fit)
        return y, fit

    @staticmethod
    def backward(ctx, grad, unused):
        mask, = ctx.saved_tensors
        return grad * mask, None, None


def quantize(module, x, training, weight):
    if not x.is_contiguous(memory_format=torch.channels_last):
        x = x.contiguous()
    kernel = _WeightSTE if weight else _ActivationSTE
    y, fit = kernel.apply(x, module.basis, training)
    if training:
        module.record.append(fit.unsqueeze(0))
    return y
