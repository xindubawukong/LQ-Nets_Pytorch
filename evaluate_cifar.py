"""Independent CIFAR-10 evaluation using the ordinary PyTorch quantizers."""
import argparse
from pathlib import Path

import torch
from torchvision.datasets import CIFAR10
from cifar_w2a2 import vgg_small


@torch.inference_mode()
def evaluate(args):
    train = CIFAR10(args.data, train=True, download=True)
    test = CIFAR10(args.data, train=False, download=True)
    mean = torch.as_tensor(train.data.mean(0), dtype=torch.float32)
    images = ((torch.from_numpy(test.data).float() - mean) / 128).permute(0, 3, 1, 2)
    labels = torch.tensor(test.targets)
    model = vgg_small(fast=False).eval().to(args.device)
    if args.check_bf16:
        fast = vgg_small(fast=True).eval().to('cuda', memory_format=torch.channels_last)
    for path in args.checkpoint:
        ck = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(ck['model'], strict=True)
        if args.check_bf16:
            fast.load_state_dict(ck['model'], strict=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                fast_preds = torch.cat([fast(batch.cuda()).argmax(1).cpu()
                                        for batch in images.split(100)])
            fast_hits = (fast_preds == labels).sum().item()
            print(f'{path} BF16 reload={fast_hits}/{len(test)} ({100*fast_hits/len(test):.2f}%)')
        preds = []
        for batch in images.split(100):
            scores = model(batch.to(args.device))
            preds.append(scores.argmax(1).cpu())
        hits = (torch.cat(preds) == labels).sum().item()
        print(f'{path} epoch={ck["epoch"]} seed={ck["seed"]} '
              f'FP32={hits}/{len(test)} ({100*hits/len(test):.2f}%) '
              f'training-log BF16={ck["test"]:.2f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path, nargs='+')
    parser.add_argument('--data', default='data')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--check-bf16', action='store_true',
                        help='Also re-evaluate the CUDA BF16 training path without graph replay.')
    evaluate(parser.parse_args())
