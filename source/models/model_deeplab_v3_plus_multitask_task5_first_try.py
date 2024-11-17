import torch
import torch.nn.functional as F

from source.models.model_parts import Encoder, get_encoder_channel_counts, ASPP, DecoderDeeplabV3p, segmHead, depthHead, DecoderDeeplabV3pSkips2, DecoderDeeplabV3pSkips3


class ModelDeepLabV3PlusMultiTask(torch.nn.Module):
    def __init__(self, cfg, outputs_desc):
        super().__init__()
        self.outputs_desc = outputs_desc

        ch_depth = outputs_desc["depth"]
        ch_seg = outputs_desc["semseg"]

        self.encoder = Encoder(
            cfg.model_encoder_name,
            pretrained=cfg.pretrained,
            zero_init_residual=True,
            replace_stride_with_dilation=(False, False, True),

            # NOTE: Second Try for Task5. Comment line 19 and uncomment line 22.
            # replace_stride_with_dilation=(False, True, True),
        )
        
        # caculate number of channels for feature 2x and 8x
        ch_out_encoder_2x, ch_out_encoder_4x, ch_out_encoder_8x, ch_out_encoder_bottleneck =  get_encoder_channel_counts(cfg.model_encoder_name)

        # Implement aspps and decoders for each task as a ModuleDict.
        ch_out_semantics, ch_out_depth = outputs_desc['semseg'], outputs_desc['depth'] 

        self.aspps = torch.nn.ModuleDict({
            "semseg": ASPP(ch_out_encoder_bottleneck, 256, rates=(6, 12, 18)),
            "depth": ASPP(ch_out_encoder_bottleneck, 256, rates=(6, 12, 18))
        })

        # add 2x and 8x skip connections for decoer
        self.decoders_3skips = torch.nn.ModuleDict({
            "semseg": DecoderDeeplabV3pSkips3(256, ch_out_encoder_2x, ch_out_encoder_4x, ch_out_encoder_8x, ch_out_semantics),
            "depth": DecoderDeeplabV3pSkips3(256, ch_out_encoder_2x, ch_out_encoder_4x, ch_out_encoder_8x, ch_out_depth)
        })

        # NOTE: Second Try for Task5. Comment line 31-40 and uncomment 42-51.
        # self.aspps = torch.nn.ModuleDict({
        #     "semseg": ASPP(ch_out_encoder_bottleneck, 256, rates=(12, 24, 36)), # , rates=(6, 12, 18) rates=(12, 24, 36)
        #     "depth": ASPP(ch_out_encoder_bottleneck, 256, rates=(12, 24, 36))
        # })

        # self.decoders = torch.nn.ModuleDict({
        #     "semseg": DecoderDeeplabV3p(256, ch_out_encoder_4x, ch_out_semantics),
        #     "depth": DecoderDeeplabV3p(256, ch_out_encoder_4x, ch_out_depth)
        # })

        self.heads = torch.nn.ModuleDict({
            "semseg": segmHead(ch_seg, ch_seg),
            "depth": depthHead(ch_depth, ch_depth)
        })



    def forward(self, x):
        input_resolution = (x.shape[2], x.shape[3])

        features = self.encoder(x)

        lowest_scale = max(features.keys())

        features_lowest = features[lowest_scale]

        out = {}

        # implement the forward pass for each task as in the previous exercise.
        # However, now task's aspp and decoder need to be forwarded separately.

        for task in self.outputs_desc.keys():
            task_features = self.aspps[task](features_lowest)

            # original decoder
            # predictions_4x, _ = self.decoders[task](task_features, features[4])
            # predictions_1x = F.interpolate(predictions_4x, size=input_resolution, mode='bilinear', align_corners=True)

            # 2 skip connections
            # predictions_1x, _ = self.decoders_2skips[task](task_features, features[2], features[4])

            # 3 skip connections
            predictions_1x, _ = self.decoders_3skips[task](task_features, features[2], features[4], features[8])

            predictions = self.heads[task](predictions_1x)

            if task == "depth":
                out[task] = predictions.exp().clamp(0.1, 300.0)
            else:
                out[task] = predictions

        return out
