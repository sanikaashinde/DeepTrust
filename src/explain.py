# Simple Grad-CAM for the final ResNet18 convolutional block (layer4).
import torch, numpy as np
import cv2
from PIL import Image
from src.data import get_transforms

def gradcam(model, image, device, target_class=None):
    model.eval(); activations=None; gradients=None
    target_layer=model.layer4
    def forward_hook(module,inp,out):
        nonlocal activations; activations=out
    def backward_hook(module,grad_in,grad_out):
        nonlocal gradients; gradients=grad_out[0]
    h1=target_layer.register_forward_hook(forward_hook); h2=target_layer.register_full_backward_hook(backward_hook)
    x=get_transforms(False)(image.convert('RGB')).unsqueeze(0).to(device)
    logits=model(x); cls=int(logits.argmax(1).item()) if target_class is None else int(target_class)
    model.zero_grad(); logits[0,cls].backward()
    weights=gradients.mean(dim=(2,3),keepdim=True); cam=(weights*activations).sum(dim=1).squeeze().relu().detach().cpu().numpy()
    cam=cv2.resize(cam,(image.width,image.height)); cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
    heat=cv2.applyColorMap(np.uint8(255*cam),cv2.COLORMAP_JET); heat=cv2.cvtColor(heat,cv2.COLOR_BGR2RGB)
    overlay=np.uint8(0.55*np.asarray(image.convert('RGB'))+0.45*heat)
    h1.remove(); h2.remove(); return Image.fromarray(overlay)
