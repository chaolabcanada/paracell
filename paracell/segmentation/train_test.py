import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import CellposeDataset, get_transform  # Import dataset functions

# Dummy file paths for testing (These should be replaced with actual images/masks in practice)
image_paths = ["/mnt/RSX/cellpose_3ch/Dataset/train/000.tif", "/mnt/RSX/cellpose_3ch/Dataset/train/100.tif"]
mask_paths = ["/mnt/RSX/cellpose_3ch/Dataset/train/000_seg.npy", "/mnt/RSX/cellpose_3ch/Dataset/train/100_seg.npy"]

# Dummy model for testing
class DummyModel(nn.Module):
    def __init__(self):
        super(DummyModel, self).__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.out_conv = nn.Conv2d(16, 3, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.relu(self.conv(x))
        x = self.out_conv(x)
        return x

# Test function
def test_training_pipeline():
    batch_size = 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize dataset and dataloader
    try:
        transform = get_transform(train=True)
        dataset = CellposeDataset(image_paths, mask_paths, transforms=transform, resize=(224, 224), normalize=True)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

        print("✅ Dataset initialized successfully.")
    except Exception as e:
        print("❌ Dataset initialization failed:", e)
        return
    
    # Initialize model
    model = DummyModel().to(device)
    
    # Initialize optimizer
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    # Simulate one training step
    try:
        images, masks = next(iter(dataloader))
        images, masks = images.to(device), masks.to(device)

        # Forward pass
        outputs = model(images)
        
        # Check output shape
        assert outputs.shape == masks.shape, f"❌ Output shape mismatch: {outputs.shape} != {masks.shape}"

        # Compute loss (simplified version)
        loss_fn = nn.MSELoss()
        loss = loss_fn(outputs, masks.float())

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print("✅ Training step executed successfully.")
    except Exception as e:
        print("❌ Training step failed:", e)

# Run the test
test_training_pipeline()
