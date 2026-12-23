"""Single-GPU CIFAR-10 reproduction of Microsoft LQ-Nets VGG-Small W2A2."""
import argparse
import copy
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
from quant import QuantConv2d

BATCH = 100


def vgg_small(fast=False):
    layers = []
    channels = 3
    for i, width in enumerate([128, 128, 256, 256, 512, 512]):
        args = dict(in_channels=channels, out_channels=width, kernel_size=3,
                    padding=1, bias=False)
        conv = QuantConv2d(w_bit=2, a_bit=2, **args) if i else nn.Conv2d(**args)
        nn.init.kaiming_normal_(conv.weight, mode='fan_in')
        if i:
            conv.weight_quantizer.fast_qem = conv.activation_quantizer.fast_qem = fast
        layers.append(conv)
        if i % 2:
            layers.append(nn.MaxPool2d(2))
        layers.extend([nn.BatchNorm2d(width, momentum=0.1), nn.ReLU()])
        channels = width
    head = nn.Linear(512 * 4 * 4, 10)
    nn.init.kaiming_normal_(head.weight, mode='fan_in')
    nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, nn.Flatten(), head)


def data(root):
    def load(train):
        ds = CIFAR10(root, train=train, download=True)
        return torch.as_tensor(ds.data, device='cuda'), torch.tensor(ds.targets, device='cuda')
    x, y = load(True)
    test, labels = load(False)
    mean = x.float().mean(0)
    padded = F.pad(x, (0, 0, 4, 4, 4, 4))
    test = ((test.float() - mean) / 128).permute(0, 3, 1, 2)
    return padded, y, mean, test, labels


def lr_for(epoch):
    return 0.02 * 0.1 ** sum(epoch >= m for m in (80, 160, 300))


def main(args):
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    if not args.resume and (out / 'last.pth').exists():
        raise FileExistsError('Select a fresh run directory or pass --resume')
    torch.manual_seed(args.seed)
    print(args, torch.__version__, torch.cuda.get_device_name())
    x, y, mean, test, labels = data(args.data)
    net = vgg_small(True).cuda().to(memory_format=torch.channels_last)
    params = [p for p in net.parameters() if p.requires_grad]
    velocity = [torch.zeros_like(p) for p in params]
    weights = [p for p in params if p.ndim > 1]
    quantizers = [m for m in net.modules() if hasattr(m, 'record')]
    bases = [q.basis for q in quantizers]
    index = torch.arange(BATCH, device='cuda')
    axis = torch.arange(32, device='cuda')
    lr = torch.tensor(lr_for(1), device='cuda')
    totals = torch.zeros(2, device='cuda')
    correct = torch.zeros((), device='cuda')
    rng = torch.Generator(device='cuda').manual_seed(args.seed)
    start, best = 1, 0.
    if args.resume:
        ck = torch.load(out / 'last.pth', map_location='cpu', weights_only=True)
        net.load_state_dict(ck['model'])
        for v, saved in zip(velocity, ck['velocity']):
            v.copy_(saved)
        start, best = ck['epoch'] + 1, ck['best']
        rng.set_state(ck['rng'])

    def train_step():
        # RandomCrop from a 40x40 zero-padded image, then horizontal flip.
        r = torch.randint(9, (2, BATCH, 1, 1), device='cuda', generator=rng)
        flip = torch.rand((BATCH, 1, 1), device='cuda', generator=rng) < .5
        row = r[0] + axis[:, None]
        col = r[1] + torch.where(flip, 31 - axis, axis)
        batch = x[index[:, None, None], row, col]
        images = ((batch.float() - mean) / 128).permute(0, 3, 1, 2)
        target = y[index]
        net.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = net(images)
            loss = F.cross_entropy(logits, target)
        loss.backward()
        with torch.no_grad():
            totals[0].add_(loss)
            totals[1].add_((logits.argmax(1) == target).sum())
            # Tensor-valued LR for graph replay. Decay only convolution and FC weights.
            torch._foreach_add_([p.grad for p in weights], weights, alpha=5e-4)
            torch._foreach_mul_(velocity, .9)
            torch._foreach_add_(velocity, [p.grad for p in params])
            torch._foreach_add_(params, torch._foreach_mul(velocity, -lr))
            torch._foreach_lerp_(bases, [q.record.pop()[0] for q in quantizers], .1)

    @torch.no_grad()
    def test_step():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = net(test[index])
        correct.add_((logits.argmax(1) == labels[index]).sum())

    # Warm up outside capture. Restore the precise starting state before epoch 1.
    state = copy.deepcopy(net.state_dict())
    old_v = [v.clone() for v in velocity]
    rng_state = rng.get_state()
    train_graph, test_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    train_graph.register_generator_state(rng)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for training, step, graph in [(True, train_step, train_graph), (False, test_step, test_graph)]:
            net.train(training)
            for _ in range(4):
                step()
            with torch.cuda.graph(graph, stream=stream):
                step()
    torch.cuda.current_stream().wait_stream(stream)
    net.load_state_dict(state)
    for v, saved in zip(velocity, old_v):
        v.copy_(saved)
    rng.set_state(rng_state)
    torch.cuda.synchronize()
    print('Graph ready', len(quantizers), 'quantizers', len(x), len(test))
    indices = torch.arange(len(test), device='cuda')
    for epoch in range(start, args.epochs + 1):
        t = time.monotonic()
        lr.fill_(lr_for(epoch))
        totals.zero_()
        net.train()
        order = torch.randperm(len(x), device='cuda', generator=rng)
        for batch in order.split(BATCH):
            index.copy_(batch)
            train_graph.replay()
        net.eval()
        correct.zero_()
        for batch in indices.split(BATCH):
            index.copy_(batch)
            test_graph.replay()
        loss, hits = totals.tolist()
        acc = 100 * correct.item() / len(test)
        levels = torch.cat(bases)
        if not (math.isfinite(loss) and torch.isfinite(levels).all()
                and (levels[:, 1] > levels[:, 0]).all() and (levels[:, 0] > 0).all()):
            raise RuntimeError('Invalid loss or unordered two-bit basis')
        improved = acc > best
        best = max(best, acc)
        stats = dict(epoch=epoch, lr=round(lr_for(epoch), 7), loss=round(loss * BATCH / len(x), 5),
                     train=100 * hits / len(x), test=acc, best=best, seconds=round(time.monotonic()-t, 3))
        print(json.dumps(stats), flush=True)
        with (out / 'metrics.jsonl').open('a') as log:
            print(json.dumps(stats), file=log)
        if improved or epoch % 10 == 0 or epoch == args.epochs or epoch == 1:
            ck = dict(model=net.state_dict(), epoch=epoch, best=best, test=acc, seed=args.seed)
            if improved:
                torch.save(ck, out / 'best.pth')
            torch.save(dict(ck, velocity=velocity, rng=rng.get_state()), out / 'last.pth')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='log/w2a2')
    parser.add_argument('--data', default='data')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
