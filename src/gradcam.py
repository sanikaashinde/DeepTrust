
import torch
import torch.nn.functional as F
import numpy as np


class GradCAM:

    def __init__(self, model, target_layer, device="cpu"):

        self.model = model
        self.target_layer = target_layer
        self.device = device

        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self.save_activation
        )

        self.backward_handle = target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(self, module, inputs, output):

        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):

        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):

        self.model.eval()
        self.model.zero_grad()

        input_tensor = input_tensor.to(self.device)
        input_tensor = input_tensor.detach().requires_grad_(True)

        output = self.model(input_tensor)

        if target_class is None:
            target_class = int(
                output.argmax(dim=1).item()
            )

        score = output[:, target_class]
        score.backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError(
                "Grad-CAM could not capture gradients."
            )

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * self.activations).sum(dim=1)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam, target_class

    def remove_hooks(self):

        self.forward_handle.remove()
        self.backward_handle.remove()
