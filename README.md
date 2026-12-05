# Artistic Neural Transfer

A PyTorch implementation of **Neural Style Transfer** (Gatys et al.). It takes the *content* of one image and the *style* of another (for example, a painting) and makes a new image that combines the two. It uses a pretrained **VGG-19** network as a feature extractor and optimizes the output image directly with **L-BFGS**.

![NST illustration](NST%20illustration.jpeg)

## Features

- 🎨 **Flexible style control**: adjustable content and style weights for fine-tuning results.
- 🚀 **Apple Silicon support**: runs on the MPS backend on M1/M2/M3 Macs and falls back to the CPU elsewhere.
- 📓 **Script or notebook**: run `main.py` directly, or step through `main.ipynb` cell by cell.

## Results

| Content | Style | Generated |
|:---:|:---:|:---:|
| ![content](TESTS/Test%202%3A%20512x512%20%28600%29/content_image.jpeg) | ![style](TESTS/Test%202%3A%20512x512%20%28600%29/style_image.jpeg) | ![generated](TESTS/Test%202%3A%20512x512%20%28600%29/generated_image.jpg) |

More runs (different resolutions, step counts and loss weights) are in the [`TESTS/`](TESTS) folder:

| Test | Setting |
|---|---|
| Test 1 | 256×256, 300 steps |
| Test 2 | 512×512, 600 steps |
| Test 3 | Different content/style weights |

## How it works

1. **Load images.** The content and style images are resized to 512×512 and converted to tensors.
2. **Extract features.** A frozen, pretrained VGG-19 (`torchvision.models.vgg19`) provides feature maps.
   - Content layer: `conv_4`
   - Style layers: `conv_1` to `conv_5`
3. **Compute losses.**
   - *Content loss*: the mean squared error between the feature maps of the generated image and the content image.
   - *Style loss*: the mean squared error between the **Gram matrices** of the generated and style feature maps, normalized per layer.
4. **Optimize.** The generated image starts as a copy of the content image. L-BFGS updates its pixels to minimize
   `content_weight * content_loss + style_weight * style_loss`.

![VGG-19 architecture](VGG%2019%20architecture.png)

## Getting started

### Prerequisites

- Python 3.9+
- PyTorch and torchvision. CUDA, MPS (Apple Silicon) and CPU builds all work.

### Installation

```bash
git clone https://github.com/elatedblade/Artistic-Neural-Transfer.git
cd Artistic-Neural-Transfer

python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision pillow
```

> `requirements.txt` holds the full environment the project was developed in, including Jupyter and TensorFlow. Only `torch`, `torchvision` and `pillow` are needed to run `main.py`.

### Usage

1. Replace `content_image.jpeg` and `style_image.jpeg` in the project root with your own images, or change the paths in `main.py`.
2. Run:

   ```bash
   python main.py
   ```

3. The result is saved as `generated_image.jpg`. Progress is logged every 25 steps.

### Tuning

Edit these values in `main.py`:

| Parameter | Default | Effect |
|---|---|---|
| `max_size` (in `load_image`) | `512` | Output resolution. Higher values give more detail but run slower. |
| `num_steps` | `500` | Number of optimization steps. |
| `content_weight` | `1e5` | How closely the output keeps the content image's structure. |
| `style_weight` | `1e6` | How strongly the style is applied. |

## Project structure

```
.
├── main.py              # Style transfer script
├── main.ipynb           # The same pipeline as a Jupyter notebook
├── content_image.jpeg   # Example content image
├── style_image.jpeg     # Example style image
├── TESTS/               # Sample runs with different settings
├── Documentation/       # Project report and research paper drafts
└── requirements.txt     # Full development environment
```

## References

- Leon A. Gatys, Alexander S. Ecker, Matthias Bethge. [*A Neural Algorithm of Artistic Style*](https://arxiv.org/abs/1508.06576), 2015.
- Karen Simonyan, Andrew Zisserman. [*Very Deep Convolutional Networks for Large-Scale Image Recognition*](https://arxiv.org/abs/1409.1556) (VGG), 2014.

## License

This project is licensed under the [MIT License](LICENSE).
