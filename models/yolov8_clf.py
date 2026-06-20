import torch
import torch.nn as nn
import torch.nn.functional as F
import os

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False


class ConvBlock(nn.Module):
    """
    Standard YOLOv3/v5/v8 Conv layer: Conv2D + BatchNorm2D + SiLU (Swish).
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU() # YOLOv8 uses SiLU activation

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """
    Standard bottleneck block in YOLOv8 (with optional residual connection).
    """
    def __init__(self, c, shortcut=True, g=1, e=0.5):
        super(Bottleneck, self).__init__()
        c_ = int(c * e) # hidden channels
        self.cv1 = ConvBlock(c, c_, 3, 1, 1, groups=g)
        self.cv2 = ConvBlock(c_, c, 3, 1, 1, groups=g)
        self.add = shortcut

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    """
    YOLOv8 CSP Bottleneck with 2 convolutions (C2f).
    Introduces skip connections and dense paths for better feature integration.
    """
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super(C2f, self).__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = ConvBlock(c1, 2 * self.c, 1, 1, 0)
        self.cv2 = ConvBlock((2 + n) * self.c, c2, 1, 1, 0)
        self.m = nn.ModuleList(Bottleneck(self.c, shortcut, g, e=1.0) for _ in range(n))

    def forward(self, x):
        # Split features into two branches
        y = list(self.cv1(x).chunk(2, 1))
        # Feed one branch through bottlenecks and collect intermediate outputs
        y.extend(m(y[-1]) for m in self.m)
        # Concatenate and project back to c2
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """
    Spatial Pyramid Pooling - Fast (SPPF) layer by Glenn Jocher for YOLOv5/v8.
    """
    def __init__(self, c1, c2, k=5):
        super(SPPF, self).__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = ConvBlock(c1, c_, 1, 1, 0)
        self.cv2 = ConvBlock(c_ * 4, c2, 1, 1, 0)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat((x, y1, y2, y3), 1))


class YOLOv8ClfPyTorch(nn.Module):
    """
    High-fidelity PyTorch implementation of YOLOv8-cls (Image Classification).
    Uses C2f, SPPF blocks, and Global Average Pooling head.
    Inputs: [Batch, 1, 88, 88]
    Outputs: [Batch, num_classes]
    """
    def __init__(self, num_classes=4):
        super(YOLOv8ClfPyTorch, self).__init__()
        
        # Stem
        self.stem = ConvBlock(1, 16, 3, 2, 1) # 88x88 -> 44x44
        
        # Backbone (stages of Conv and C2f blocks)
        self.stage1 = nn.Sequential(
            ConvBlock(16, 32, 3, 2, 1), # 44x44 -> 22x22
            C2f(32, 32, n=1)
        )
        
        self.stage2 = nn.Sequential(
            ConvBlock(32, 64, 3, 2, 1), # 22x22 -> 11x11
            C2f(64, 64, n=2)
        )
        
        self.stage3 = nn.Sequential(
            ConvBlock(64, 128, 3, 2, 1), # 11x11 -> 6x6 (padding=1)
            C2f(128, 128, n=2),
            SPPF(128, 128, k=5)
        )
        
        # Classification Head (Global Average Pooling + Linear projection)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.clf = nn.Sequential(
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.clf(x)
        return x


class YOLOv8Classifier:
    """
    Wrapper for YOLOv8 Classification.
    If ultralytics package is installed, uses ultralytics YOLO API.
    Otherwise, uses the custom PyTorch implementation of YOLOv8-cls.
    """
    def __init__(self, num_classes=4, use_pytorch=True):
        self.num_classes = num_classes
        self.use_pytorch = use_pytorch or (not ULTRALYTICS_AVAILABLE)
        
        if self.use_pytorch:
            print("Initializing YOLOv8-cls in pure PyTorch mode...")
            self.model = YOLOv8ClfPyTorch(num_classes=num_classes)
        else:
            print("Initializing YOLOv8-cls using ultralytics package...")
            self.model = None # Will instantiate dynamically during training/evaluation

    def fit_pytorch(self, train_loader, val_loader, epochs=10, lr=0.01, device="cpu"):
        """Trains the pure PyTorch version of YOLOv8-cls."""
        if not self.use_pytorch:
            raise NotImplementedError("This method is only for pure PyTorch mode.")
            
        self.model.to(device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()
        
        best_acc = 0.0
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            correct = 0
            total = 0
            
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = self.model(imgs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * imgs.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
            train_loss /= total
            train_acc = correct / total
            
            # Validation
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    outputs = self.model(imgs)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item() * imgs.size(0)
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
                    
            val_loss /= val_total
            val_acc = val_correct / val_total
            
            print(f"YOLOv8 PyTorch Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
            
    def fit_ultralytics(self, data_path, epochs=10, imgsz=88):
        """Trains the ultralytics package version of YOLOv8-cls."""
        if self.use_pytorch or not ULTRALYTICS_AVAILABLE:
            raise NotImplementedError("This method requires ultralytics packages and use_pytorch=False.")
            
        print("Starting Ultralytics YOLOv8 training...")
        # Load classification model (yolov8n-cls.pt or create from yaml)
        self.model = YOLO('yolov8n-cls.pt')
        self.model.train(data=data_path, epochs=epochs, imgsz=imgsz)
        print("Ultralytics YOLOv8 training complete.")
