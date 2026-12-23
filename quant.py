import torch
import torch.nn as nn


NORM_PPF_0_75 = 0.6745


class WeightQuantizer(nn.Module):
    """Learn signed per-filter weights or unsigned per-layer ReLU activations."""

    def __init__(self, nbit, num_filters, method='QEM', kernel_size=(3, 3), *,
                 is_activation=False):
        super().__init__()
        self.nbit = nbit
        self.is_activation = is_activation
        if nbit == 0:
            return
        if is_activation and num_filters != 1:
            raise ValueError("Activation quantization uses one basis per layer")
        self.num_filters = num_filters
        self.method = method
        self.record = []
        self.fast_qem = False

        num_levels = 2 ** nbit
        powers = 2 ** torch.arange(nbit)
        codes = ((torch.arange(num_levels)[:, None] // powers) % 2).float()
        if is_activation:
            scale = 2 * NORM_PPF_0_75 / (num_levels - 1)
            self.register_buffer('codes', codes)
        else:
            if isinstance(kernel_size, int):
                kernel_size = (kernel_size, kernel_size)
            n = num_filters * kernel_size[0] * kernel_size[1]
            scale = NORM_PPF_0_75 * (2. / n) ** 0.5 / (2 ** (nbit - 1))
            self.register_buffer('level_multiplier', 2 * codes - 1)
            self.register_buffer('eps', torch.eye(nbit))
            # Keep the original weight checkpoint key for strict loading.
            self.register_buffer('level_codes_channelwise',
                                 torch.zeros(num_filters, num_levels, nbit))

        init_basis = (scale * powers.float()).repeat(num_filters, 1)
        self.basis = nn.Parameter(init_basis, requires_grad=(method == 'BP'))
        eye = torch.eye(num_levels)
        self.register_buffer('thrs_multiplier', (eye[1:] + eye[:-1]) * 0.5,
                             persistent=not is_activation)

    @torch.no_grad()
    def _record_fit(self, data, codes):
        transposed = codes.transpose(1, 2)
        gram = torch.bmm(transposed, codes)
        rhs = torch.bmm(transposed, data.to(codes.dtype).unsqueeze(-1))
        old = self.basis.unsqueeze(-1)
        if self.is_activation:
            # Preserve unobserved directions, including an all-zero ReLU batch.
            fit = old + torch.linalg.pinv(gram, hermitian=True) @ (rhs - gram @ old)
        else:
            # Solve the small regularized systems in double precision so the
            # prior is retained even when a weight channel is rank deficient.
            reg = max(1e-4, torch.finfo(gram.dtype).eps * codes.size(1) * self.nbit)
            fit = torch.linalg.solve(gram.double() + reg * self.eps.double(),
                                     rhs.double() + reg * old.double())
        self.record.append(fit.to(self.basis.dtype).squeeze(-1).unsqueeze(0))

    def forward(self, x, training=False):
        if self.nbit == 0:
            return x
        if not self.is_activation and x.size(0) != self.num_filters:
            raise ValueError("Expected one weight filter per output channel")
        if (self.fast_qem and x.is_cuda and self.nbit == 2 and self.method == 'QEM'
                and (training or not torch.is_grad_enabled())):
            from qem_cuda import quantize
            return quantize(self, x, training, weight=not self.is_activation)

        codes = self.codes if self.is_activation else self.level_multiplier
        levels, order = (self.basis @ codes.t()).sort(dim=1)
        data = x.reshape(self.num_filters, -1)
        with torch.no_grad():
            thresholds = levels @ self.thrs_multiplier.t()
            bins = torch.searchsorted(thresholds.contiguous(), data.contiguous())
            if training and self.method == 'QEM':
                self._record_fit(data, codes[order.gather(1, bins)])
        y = levels.gather(1, bins).reshape_as(x)
        ste = x.clamp(max=levels[0, -1].detach()) if self.is_activation else x
        return y + (ste - ste.detach())


class ActivationQuantizer(WeightQuantizer):
    """Keep the activation API and checkpoint layout while sharing the algorithm."""

    def __init__(self, nbit, method='QEM'):
        super().__init__(nbit, num_filters=1, method=method, is_activation=True)


class QuantConv2d(nn.Conv2d):

    def __init__(self, w_bit=0, a_bit=0, method='QEM', **kwargs):
        super().__init__(**kwargs)
        self.w_bit = w_bit
        self.a_bit = a_bit
        self.weight_quantizer = WeightQuantizer(w_bit, self.out_channels, method=method, kernel_size=self.kernel_size)
        self.activation_quantizer = ActivationQuantizer(a_bit, method=method)
    
    def forward(self, x):
        if (self.in_channels > 3):
            x = self.activation_quantizer(x, training=self.training)
            new_weight = self.weight_quantizer(self.weight, training=self.training)
        else:
            new_weight = self.weight
        y = nn.functional.conv2d(x, new_weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return y


if __name__ == '__main__':
    torch.manual_seed(0)
    l = QuantConv2d(w_bit=3, a_bit=0, method='BP', in_channels=4, out_channels=3, kernel_size=1)
    x = torch.randn(1, 4, 3, 3)
    y = l(x)
    loss = y.sum()
    loss.backward()
    print(l.weight_quantizer.basis.grad)
    print(l.weight.grad)
