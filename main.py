import torch
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn

# Preprocessing transformations
def load_image(img_path, max_size=512):
    image = Image.open(img_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((max_size, max_size)),
        transforms.ToTensor()
    ])
    # Add batch dimension
    image = transform(image).unsqueeze(0)
    return image

content_image_path = "content_image.jpeg"
style_image_path = "style_image.jpeg"

# Define transform to resize and convert to tensor
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
])

# Load and transform images
content_image = transform(Image.open(content_image_path)).unsqueeze(0)
style_image = transform(Image.open(style_image_path)).unsqueeze(0)

device = torch.device("mps" if torch.has_mps else "cpu")
content_image = content_image.to(device)
style_image = style_image.to(device)
print(device)


# Load the pretrained VGG19 model
vgg = models.vgg19(pretrained=True).features.to(device).eval()
print(vgg)

# Define layers to use for content and style representations
# These are layers commonly used in neural style transfer
# Update content and style layers to dictionary format with specific layer indices
content_layers = {4: 'conv_4'}  # Using layer index 4 for content
style_layers = {0: 'conv_1', 2: 'conv_2', 5: 'conv_3', 7: 'conv_4', 10: 'conv_5'}

# Updated get_features function
def get_features(image, model, layers):
    features = {}
    x = image
    for name, layer in model._modules.items():
        x = layer(x)
        # Check if the current layer index is in the layers dictionary
        layer_index = int(name)
        if layer_index in layers:
            features[layers[layer_index]] = x
    return features




import torch.nn.functional as F

def content_loss(gen_features, content_features):
    # Ensure spatial dimensions match
    if gen_features.shape[2:] != content_features.shape[2:]:
        gen_features = F.interpolate(gen_features, size=content_features.shape[2:])
    
    # Ensure channel dimensions match
    min_channels = min(gen_features.shape[1], content_features.shape[1])
    gen_features = gen_features[:, :min_channels, :, :]
    content_features = content_features[:, :min_channels, :, :]
    
    return torch.mean((gen_features - content_features) ** 2)



# Calculate the style loss using Gram Matrix
def gram_matrix(tensor):
    _, d, h, w = tensor.size()  # Batch, Depth, Height, Width
    tensor = tensor.view(d, h * w)
    gram = torch.mm(tensor, tensor.t())
    return gram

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
content_weight = 1e4
style_weight = 1e-2

# Extract features from content and style images
content_features = get_features(content_image, vgg, content_layers)
style_features = get_features(style_image, vgg, style_layers)
style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_features}

# Optimization loop
num_steps = 600

for step in range(num_steps):
    def closure():
        optimizer.zero_grad()
        
        # Extract features from the generated image
        gen_features = get_features(generated_image, vgg, {**content_layers, **style_layers})
        
        # Calculate content loss using the 'conv_4' layer
        c_loss = content_loss(gen_features['conv_4'], content_features['conv_4']) * content_weight
        
        # Calculate style loss
        s_loss = style_loss(gen_features, style_grams) * style_weight
        
        # Calculate total loss
        total_loss = c_loss + s_loss
        
        # Backpropagation with retain_graph=True for LBFGS
        total_loss.backward(retain_graph=True)
        
        # Optional: Print progress every 25 steps
        if step % 25 == 0:
            print(f'Step {step}, Total loss: {total_loss.item()}')
        
        return total_loss


    
    optimizer.step(closure)

# Convert tensor to image and save
def save_image(tensor, path):
    image = tensor.clone().detach().squeeze(0)
    image = transforms.ToPILImage()(image.cpu())
    image.save(path)

save_image(generated_image, "generated_image.jpg")
