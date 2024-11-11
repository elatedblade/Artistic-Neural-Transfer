import torch
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F

# Load and preprocess images
def load_image(img_path, max_size=512):
    image = Image.open(img_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((max_size, max_size)),
        transforms.ToTensor()
    ])
    image = transform(image).unsqueeze(0)  # Add batch dimension
    return image

# Paths to images
content_image_path = "content_image.jpeg"
style_image_path = "style_image.jpeg"

# Load and transform images
content_image = load_image(content_image_path)
style_image = load_image(style_image_path)

# Set device to MPS if available, else CPU
device = torch.device("mps" if torch.has_mps else "cpu")
content_image = content_image.to(device)
style_image = style_image.to(device)

# Load the pretrained VGG19 model
vgg = models.vgg19(pretrained=True).features.to(device).eval()

# Define content and style layers
content_layers = {4: 'conv_4'}
style_layers = {0: 'conv_1', 2: 'conv_2', 5: 'conv_3', 7: 'conv_4', 10: 'conv_5'}

# Extract features function
def get_features(image, model, layers):
    features = {}
    x = image
    for name, layer in model._modules.items():
        x = layer(x)
        layer_index = int(name)
        if layer_index in layers:
            features[layers[layer_index]] = x
    return features

# Content loss function
def content_loss(gen_features, content_features):
    if gen_features.shape[2:] != content_features.shape[2:]:
        gen_features = F.interpolate(gen_features, size=content_features.shape[2:])
    min_channels = min(gen_features.shape[1], content_features.shape[1])
    gen_features = gen_features[:, :min_channels, :, :]
    content_features = content_features[:, :min_channels, :, :]
    return torch.mean((gen_features - content_features) ** 2)

# Gram matrix function for style loss calculation
def gram_matrix(tensor):
    _, d, h, w = tensor.size()
    tensor = tensor.view(d, h * w)
    gram = torch.mm(tensor, tensor.t())
    return gram

# Style loss function
def style_loss(gen_features, style_grams):
    loss = 0
    for layer in gen_features:
        gen_gram = gram_matrix(gen_features[layer])
        style_gram = style_grams[layer]
        _, d, h, w = gen_features[layer].shape
        layer_loss = torch.mean((gen_gram - style_gram) ** 2)
        loss += layer_loss / (d * h * w)
    return loss

# Initialize generated image
generated_image = content_image.clone().requires_grad_(True).to(device)

# Optimizer
optimizer = optim.LBFGS([generated_image])

# Define weights for content and style
content_weight = 1e5
style_weight = 1e6

# Extract features from content and style images
content_features = get_features(content_image, vgg, content_layers)
style_features = get_features(style_image, vgg, style_layers)
style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_features}

# Optimization loop
num_steps = 500

# Closure function for optimization with debugging
def closure():
    optimizer.zero_grad()
    
    # Extract features from the generated image
    gen_features = get_features(generated_image, vgg, {**content_layers, **style_layers})
    
    # Calculate content loss
    c_loss = content_loss(gen_features['conv_4'], content_features['conv_4']) * content_weight
    
    # Calculate style loss
    s_loss = style_loss(gen_features, style_grams) * style_weight
    
    # Calculate total loss
    total_loss = c_loss + s_loss
    
    # Backpropagation
    total_loss.backward(retain_graph=True)
    
    # Print progress
    if step % 25 == 0:
        print(f'Step {step}, Total loss: {total_loss.item()}, Content loss: {c_loss.item()}, Style loss: {s_loss.item()}')
    
    return total_loss

# Run the optimizer with the closure function
for step in range(num_steps):
    optimizer.step(closure)

# Save the generated image
def save_image(tensor, path):
    image = tensor.clone().detach().squeeze(0)
    image = transforms.ToPILImage()(image.cpu())
    image.save(path)

save_image(generated_image, "generated_image.jpg")
