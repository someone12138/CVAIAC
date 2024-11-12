import torch
import torch.nn.functional as F

from source.models.model_parts import Encoder, get_encoder_channel_counts, ASPP, DecoderDeeplabV3p, segmHead, depthHead

import pdb

class ModelDeepLabV3Plus(torch.nn.Module):
    def __init__(self, cfg, outputs_desc):
        super().__init__()
        self.outputs_desc = outputs_desc
        ch_out = sum(outputs_desc.values())

        ch_depth = outputs_desc["depth"]
        ch_seg = outputs_desc["semseg"]

        self.encoder = Encoder(
            cfg.model_encoder_name,
            pretrained=cfg.pretrained,
            zero_init_residual=True,
            replace_stride_with_dilation=(False, False, True),
        )

        ch_out_encoder_bottleneck, ch_out_encoder_4x = get_encoder_channel_counts(cfg.model_encoder_name)

        self.aspp = ASPP(ch_out_encoder_bottleneck, 256, rates=(12, 24, 36)) # , rates=(6, 12, 18) rates=(12, 24, 36)

        self.decoder = DecoderDeeplabV3p(256, ch_out_encoder_4x, ch_out)

        self.segmentation = segmHead(ch_seg, ch_seg)
        
        self.depth = depthHead(ch_depth, ch_depth)


    def forward(self, x):
        input_resolution = (x.shape[2], x.shape[3])

        features = self.encoder(x)

        # Uncomment to see the scales of feature pyramid with their respective number of channels.
        # print(", ".join([f"{k}:{v.shape[1]}" for k, v in features.items()]))

        lowest_scale = max(features.keys())

        features_lowest = features[lowest_scale]

        features_tasks = self.aspp(features_lowest)

        predictions_4x, _ = self.decoder(features_tasks, features[4])

        # # Initialize list to store task-specific predictions
        # task_predictions = []

        # offset = 0
        # for task, num_ch in self.outputs_desc.items():
        #     # Slice predictions for each task without in-place modification
        #     task_pred = predictions_4x[:, offset:offset + num_ch, :, :]
        #     if task == "depth":
        #         task_pred = self.depth(task_pred)
        #     else:
        #         task_pred = self.segmentation(task_pred)

        #     task_predictions.append(task_pred)
        #     offset += num_ch

        # # Concatenate predictions along the channel dimension to avoid in-place modification
        # predictions_4x_combined = torch.cat(task_predictions, dim=1)

        # predictions_1x = F.interpolate(predictions_4x_combined, size=input_resolution, mode='bilinear', align_corners=True)

        predictions_1x = F.interpolate(predictions_4x, size=input_resolution, mode='bilinear', align_corners=True)

        out = {}
        offset = 0

        # for task, num_ch in self.outputs_desc.items():
        #     current_precition = predictions_1x[:, offset:offset+num_ch, :, :]
            
        #     out[task] = current_precition.exp2().clamp(0.1, 300.0) if task == "depth" else current_precition
        #     offset += num_ch

        for task, num_ch in self.outputs_desc.items():
            current_prediction = predictions_1x[:, offset:offset+num_ch, :, :]

            if task == "depth":
                current_prediction = self.depth(current_prediction)
                out[task] = current_prediction.exp2().clamp(0.1, 300.0)
            else:
                out[task] = self.segmentation(current_prediction)
            
            offset += num_ch

        return out