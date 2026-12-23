# LQ-Nets in PyTorch

Unofficial implementation of [LQ-Nets, ECCV 2018](https://arxiv.org/pdf/1807.10029).
Weights use signed codes per output channel. Post-ReLU activations use unsigned
codes per layer, including an exact zero. At two bits this gives four nonnegative
levels instead of two. The two bases are fitted separately.

## CIFAR-10 W2A2 reproduction

The target is **93.5%** Top-1 in Table 4 for VGG-Small, with two-bit weights
and two-bit activations. The [Microsoft CIFAR-10 script](https://github.com/microsoft/LQ-Nets/blob/4f3ea9b/cifar10-vgg-small.py)
uses six convolutions and a single fully connected layer. The first convolution
and classifier stay floating point. The other five convolutions quantize their
weights and inputs. The original VGG11 and ResNet18 entry point remains available.

Run from this directory on a single CUDA GPU supporting BF16 and Triton.
The training run used Python 3.12, torch 2.13.0+cu129, torchvision 0.28.0+cu129
and Triton 3.7.1. CIFAR-10 downloads into `data/` on first use.

```bash
python test_quant.py
python test_fast.py
python -u cifar_w2a2.py --seed 0 --epochs 400 --out log/w2a2
python evaluate_cifar.py --check-bf16 log/w2a2/last.pth log/w2a2/best.pth
```

- Training uses batches of 100, SGD with momentum 0.9, and weight decay 0.0005
  on convolutional and classifier weights. The learning rate starts at 0.02
  and falls tenfold at epochs 80, 160 and 300. The QEM decay is 0.9.
- Training images are padded by four pixels with zeros, randomly cropped
  and horizontally flipped. Both splits use the training per-pixel mean
  and a divisor of 128. Test images receive no augmentation.
- CUDA graphs and the two-bit Triton kernels accelerate training. These kernels
  require ordered positive bases. Training checks this invariant each epoch.
  BF16 autocast is used for convolutions and the classifier. Basis fitting
  and optimizer state use FP32. This is a PyTorch port, so initialization,
  batch normalization and numerical precision can differ from TensorFlow.
- `metrics.jsonl` records online train accuracy, training loss and test Top-1
  by epoch. `last.pth` includes optimizer momentum and RNG state. Use
  `python cifar_w2a2.py --resume` to continue from the last saved epoch.
  `best.pth` is selected by peak test accuracy, so report the final epoch
  separately. The evaluation command checks all 10,000 test examples again
  using ordinary PyTorch in FP32 without CUDA graphs or Triton.
- The general quantizer in `quant.py` supports 1–4 bits and 0 for bypass.
  Its activation fit preserves basis components unobserved by the batch.
  Its regularized weight solve avoids skipping a layer when one filter is
  rank deficient. A new checkpoint is required for the unsigned activations
  and corrected CIFAR-10 VGG classifier.

## Single-seed results (RTX 4090)

Seed 0 ran for 400 epochs, 200,000 SGD steps. Each checkpoint was reloaded
and evaluated over all 10,000 test images in both modes.

| Checkpoint | BF16 with two-bit kernels | FP32 with standard PyTorch quantizers |
| --- | ---: | ---: |
| Final, epoch 400 | 93.30% | 93.33% |
| Highest BF16 test accuracy, epoch 291 | 93.62% | 93.44% |

The mean BF16 test accuracy across epochs 351–400 was 93.40%. The paper
reports 93.5%. Peak test accuracy is selected across 400 evaluations.
The port changes both quantization and the training setup, so this run
does not isolate the contribution of the activation fix.

Local artifacts in `log/w2a2/` include both checkpoints, `metrics.jsonl`,
`verify.txt`, `run.log` and `SHA256SUMS`. Git ignores that directory.

## Original training entry point

```bash
python train.py --device cuda --gpu 0 --dataset cifar10 --model vgg --w_bit 2 --a_bit 2
python train.py --device cuda --gpu 0 --dataset cifar10 --model resnet --w_bit 2 --a_bit 0
```

These commands train the original VGG11-BN or ResNet18 with the original
schedule, preprocessing and checkpoint conventions. Their results are not
directly comparable to the VGG-Small table. Use `python train.py --help`
for additional options.
