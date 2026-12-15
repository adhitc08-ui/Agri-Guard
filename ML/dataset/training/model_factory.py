"""Optional PyTorch model factory. Import does not require PyTorch."""
def build_model(architecture, num_classes, pretrained=False):
    try:
        import torch.nn as nn
        from torchvision import models
    except ImportError as exc:
        raise RuntimeError("Install compatible torch and torchvision in an isolated environment to construct models") from exc
    weights_flag=None
    if architecture=="mobilenet_v3_small":
        weights_flag=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m=models.mobilenet_v3_small(weights=weights_flag); m.classifier[3]=nn.Linear(m.classifier[3].in_features,num_classes)
    elif architecture=="mobilenet_v3_large":
        weights_flag=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        m=models.mobilenet_v3_large(weights=weights_flag); m.classifier[3]=nn.Linear(m.classifier[3].in_features,num_classes)
    elif architecture=="resnet18":
        weights_flag=models.ResNet18_Weights.DEFAULT if pretrained else None
        m=models.resnet18(weights=weights_flag); m.fc=nn.Linear(m.fc.in_features,num_classes)
    elif architecture=="efficientnet_b0":
        weights_flag=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m=models.efficientnet_b0(weights=weights_flag); m.classifier[1]=nn.Linear(m.classifier[1].in_features,num_classes)
    else: raise ValueError(f"Unsupported architecture: {architecture}")
    return m
