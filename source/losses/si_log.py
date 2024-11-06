from typing import List

import torch

@torch.jit.script
def masked_mean_var(data: torch.Tensor, mask: torch.Tensor, dim: List[int]):
    if mask is None:
        return data.mean(dim=dim), data.var(dim=dim, unbiased=False)
    mask_sum = torch.sum(mask, dim=dim, keepdim=True)
    mask_mean = torch.sum(data * mask, dim=dim, keepdim=True) / torch.clamp(mask_sum, min=1.0)
    mask_var = torch.sum(mask * (data - mask_mean) ** 2, dim=dim, keepdim=True) / torch.clamp(mask_sum, min=1.0)
    return mask_mean, mask_var


class SILogLoss(torch.nn.Module):
    def __init__(
            self,
            gamma: float = 0.15,
            eps: float = 1e-5
        ):
        super().__init__()
        self.name: str = self.__class__.__name__
        self.gamma: float = gamma
        self.eps = eps
    
    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Avoid dummy channel dimension
        if input.ndim == 4:
            input = input.squeeze(1)
        if target.ndim == 4:
            target = target.squeeze(1)

        # TODO: Implement a proper silog loss and taking into consideration
        # the invalid pixels (target is 0).

        prediction = input.flatten(1)
        groundtruth = target.flatten(1)

        log_difference = torch.log(torch.clamp(groundtruth, min=self.eps)) - torch.log(torch.clamp(prediction, min=self.eps))

        valid_pixel_mask = (groundtruth > self.eps).detach() # & (~torch.isnan(log_difference))

        log_difference[~valid_pixel_mask] = 0.0

        num_samples = valid_pixel_mask.sum(dim=1)

        expected_value = log_difference.sum(dim=1) / num_samples
        variance = torch.square(log_difference).sum(dim=1) / num_samples

        loss = torch.sqrt(torch.clamp(variance - (1.0 - self.gamma) * torch.square(expected_value), min=self.eps))

        # # Different way for loss calc
        # variance = torch.square(log_difference - expected_value.unsqueeze(1) * valid_pixel_mask).sum(dim=1) / num_samples
        # loss = torch.sqrt((variance + self.gamma * torch.square(expected_value)).clamp(min=0.0))

        # # Different way for loss calc
        # mask_mean, mask_var = masked_mean_var(log_difference, valid_pixel_mask, [1])
        # loss = torch.sqrt(torch.clamp(mask_var + self.gamma * torch.square(mask_mean), min=self.eps))

        return loss.mean()

