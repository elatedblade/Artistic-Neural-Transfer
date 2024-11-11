# Artistic Neural Transfer

This project implements Neural Style Transfer using PyTorch to generate stunning artwork by blending the style of one image with the content of another. With this repository, you can easily create unique, stylized images using a pretrained neural network model.

## Features

-   🎨Flexible Style Control: Adjustable style and content weights for fine-tuning results.
-   🚀 Apple M1 Compatibility: Runs smoothly on Apple Silicon with the MPS backend.
-   💻 Easy Setup and Execution: Simple script with clear instructions for running the model.

## Screenshots

![Content Image](https://imgur.com/0E9EWYi.jpeg)
![Style Image](https://imgur.com/Mo40a7A.jpeg)
![Generated Image](https://imgur.com/wbmbEra.jpeg)

### Prerequisites

-   Python 3.7+
-   PyTorch with support for your device (CPU, GPU, or MPS for Mac M1)

## Installation

1. Clone this repository:

```bash
git clone https://github.com/your_username/Artistic-Neural-Style-Transfer.git
cd Artistic-Neural-Style-Transfer

```

2. Install dependencies:

```bash
pip install torch torchvision
```

3. Place your content and style images in the project directory.

## References

This implementation is based on the paper A Neural Algorithm of Artistic Style by Leon A. Gatys, Alexander S. Ecker, and Matthias Bethge.
