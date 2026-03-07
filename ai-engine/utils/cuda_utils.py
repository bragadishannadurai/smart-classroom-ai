import torch
import numpy as np

def check_cuda():
    """Check CUDA availability and return device info"""
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        return {
            "available": True,
            "device_name": torch.cuda.get_device_name(device),
            "device_count": torch.cuda.device_count(),
            "current_device": device
        }
    else:
        return {
            "available": False,
            "device_name": "CPU",
            "device_count": 0,
            "current_device": -1
        }

def optimize_memory():
    """Clear CUDA cache and optimize memory"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def to_tensor(array, device="cuda"):
    """Convert numpy array to CUDA tensor if available"""
    if torch.cuda.is_available() and device == "cuda":
        return torch.from_numpy(array).cuda()
    return torch.from_numpy(array)

def to_numpy(tensor):
    """Convert tensor to numpy array"""
    if tensor.is_cuda:
        return tensor.cpu().numpy()
    return tensor.numpy()