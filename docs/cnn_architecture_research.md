# Basic CNN architectures and the design of UrbanSoundCNN

This note covers Step 2.2.1 (research basic CNN architectures) and explains how that research shaped the custom CNN in `src/model.py`.

## 1. Building blocks

| Block | What it does | Why it matters for spectrograms |
|---|---|---|
| Convolution | Slides small learned filters over the input; the same weights are reused at every position | Detects local time-frequency patterns (onsets, harmonics, noise bands) wherever they occur in the clip |
| ReLU | Keeps positive values, sets negative ones to zero | Adds non-linearity cheaply and avoids the vanishing gradients of sigmoid/tanh |
| Max pooling | Keeps the largest value in each small window | Halves the resolution, makes features tolerant to small shifts in time and pitch, and widens the receptive field of later layers |
| Batch normalization | Normalizes each channel over the batch, then rescales | Stabilizes and speeds up training; allows higher learning rates |
| Dropout | Randomly zeroes activations during training | Reduces overfitting, which matters with only 7,000 training clips |
| Fully connected | Combines all features into class scores | Maps the learned features to the 10 sound classes |

## 2. Reference architectures

| Architecture | Year | Key idea | Parameters |
|---|---|---|---|
| LeNet-5 (LeCun et al.) | 1998 | Conv → pool → conv → pool → FC; first practical CNN, for handwritten digits | about 60 thousand |
| AlexNet (Krizhevsky et al.) | 2012 | Deeper network with ReLU, dropout and GPU training; won ImageNet 2012 | about 60 million, mostly in the FC layers |
| VGG (Simonyan & Zisserman) | 2014 | Only 3×3 convolutions, stacked in blocks; filters double after each pooling | 138 million (VGG-16), mostly in the FC layers |
| Network in Network / GoogLeNet | 2013–2014 | 1×1 convolutions and **global average pooling** instead of large FC layers | about 7 million (GoogLeNet) |
| ResNet (He et al.) | 2015 | Residual (skip) connections let very deep networks train | 11.7 million (ResNet-18), about 1.8 G multiply-accumulates at 224×224 |
| MobileNetV2 (Sandler et al.) | 2018 | Depthwise separable convolutions and inverted residuals for mobile devices | 3.4 million, about 300 M multiply-accumulates at 224×224 |

CNNs on log-mel spectrograms are the standard approach for environmental sound classification. Piczak (2015) and Salamon & Bello (2017) used small CNNs of two to three convolutional layers on UrbanSound8K, and Hershey et al. (2017) showed that image architectures such as VGG and ResNet transfer well to audio spectrograms at a larger scale.

## 3. Design choices in UrbanSoundCNN

The custom network is a compact VGG-style CNN with a GoogLeNet-style head:

```
Input 1 × 128 × 173
→ 4 blocks: [Conv 3×3 → BatchNorm → ReLU] × 2 → MaxPool 2×2 → Dropout2d(0.1)
  filters 32 → 64 → 128 → 256, resolution 128×173 → 8×10
→ Global average pooling → 256
→ Dropout(0.3) → FC 256→128 → ReLU → Dropout(0.3) → FC 128→10 (logits)
```

| Choice | Taken from | Reason |
|---|---|---|
| Stacks of two 3×3 convolutions | VGG | Two 3×3 layers see a 5×5 area with 18C² weights instead of 25C² for one 5×5 layer, and add an extra ReLU |
| Filters double when resolution halves | VGG | Keeps the computation per block roughly constant while features become more abstract |
| BatchNorm after every convolution, no conv bias | Ioffe & Szegedy | Faster, more stable training; BatchNorm's shift makes the bias redundant |
| Global average pooling before the classifier | Network in Network, GoogLeNet | Flattening the final 256 × 8 × 10 map into FC 128 would need about 2.6 million weights, more than all convolutions together. Average pooling needs none, reduces overfitting and makes the model independent of the input width (useful for random time crops) |
| Spatial dropout in the blocks, dropout in the head | Srivastava et al.; Tompson et al. | Dropout2d removes whole feature maps, which suits correlated neighbouring spectrogram pixels |
| Kaiming initialization | He et al. | Initialization designed for ReLU networks, so activations neither vanish nor explode at the start |
| Four blocks, no residual connections | Salamon & Bello, VGG | Deep enough to reach a receptive field covering broad time-frequency patterns, but shallow enough to train from scratch on 7,000 clips; residual connections mainly pay off in much deeper networks |

ResNet-18 and MobileNetV2 are not used for the custom model because they are the pretrained transfer learning baselines of Member 4. The custom CNN is the from-scratch comparison point.

## 4. Size compared with the references

| Model | Parameters | Multiply-accumulates per input |
|---|---|---|
| LeNet-5 | 0.06 M | very small (32 × 32 input) |
| **UrbanSoundCNN** | **1.21 M** | **1.12 G (128 × 173 input)** |
| MobileNetV2 | 3.4 M | 0.3 G (224 × 224 input) |
| ResNet-18 | 11.7 M | 1.8 G (224 × 224 input) |
| VGG-16 | 138 M | 15.5 G (224 × 224 input) |

The custom model is ten times smaller than ResNet-18 in parameters, which suits the dataset size, while keeping enough convolutional capacity at high resolution.

## 5. Hyperparameters exposed for Step 3

`UrbanSoundCNN(n_blocks, base_filters, convs_per_block, conv_dropout, fc_hidden, dropout)` covers the experiments planned for Member 3: number of convolutional layers (`n_blocks`, `convs_per_block`), number of filters (`base_filters`) and dropout rates. `python -m scripts.model_summary --n-blocks 3 --base-filters 16` prints the size of any variant.

## References

- Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. *Gradient-based learning applied to document recognition.* Proceedings of the IEEE, 1998.
- A. Krizhevsky, I. Sutskever, G. Hinton. *ImageNet classification with deep convolutional neural networks.* NeurIPS, 2012.
- K. Simonyan, A. Zisserman. *Very deep convolutional networks for large-scale image recognition.* arXiv:1409.1556, 2014.
- M. Lin, Q. Chen, S. Yan. *Network in network.* arXiv:1312.4400, 2013.
- C. Szegedy et al. *Going deeper with convolutions.* arXiv:1409.4842, 2014.
- S. Ioffe, C. Szegedy. *Batch normalization.* arXiv:1502.03167, 2015.
- N. Srivastava et al. *Dropout: a simple way to prevent neural networks from overfitting.* JMLR, 2014.
- J. Tompson et al. *Efficient object localization using convolutional networks.* arXiv:1411.4280, 2014.
- K. He, X. Zhang, S. Ren, J. Sun. *Delving deep into rectifiers.* arXiv:1502.01852, 2015.
- K. He, X. Zhang, S. Ren, J. Sun. *Deep residual learning for image recognition.* arXiv:1512.03385, 2015.
- M. Sandler et al. *MobileNetV2: inverted residuals and linear bottlenecks.* arXiv:1801.04381, 2018.
- K. J. Piczak. *Environmental sound classification with convolutional neural networks.* IEEE MLSP, 2015.
- J. Salamon, J. P. Bello. *Deep convolutional neural networks and data augmentation for environmental sound classification.* IEEE Signal Processing Letters, 2017 (arXiv:1608.04363).
- S. Hershey et al. *CNN architectures for large-scale audio classification.* ICASSP, 2017 (arXiv:1609.09430).
