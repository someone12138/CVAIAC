import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models.resnet as resnet

import pdb

class BasicBlockWithDilation(torch.nn.Module):
    """Workaround for prohibited dilation in BasicBlock in 0.4.0"""
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(BasicBlockWithDilation, self).__init__()
        if norm_layer is None:
            norm_layer = torch.nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        self.conv1 = resnet.conv3x3(inplanes, planes, stride=stride)
        self.bn1 = norm_layer(planes)
        self.relu = torch.nn.ReLU()
        self.conv2 = resnet.conv3x3(planes, planes, dilation=dilation)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


_basic_block_layers = {
    'resnet18': (2, 2, 2, 2),
    'resnet34': (3, 4, 6, 3),
}


# def get_encoder_channel_counts(encoder_name):
#     is_basic_block = encoder_name in _basic_block_layers
#     ch_out_encoder_bottleneck = 512 if is_basic_block else 2048
#     ch_out_encoder_4x = 64 if is_basic_block else 256
#     return ch_out_encoder_bottleneck, ch_out_encoder_4x

def get_encoder_channel_counts(encoder_name):
    is_basic_block = encoder_name in _basic_block_layers
    ch_out_encoder_2x = 64
    ch_out_encoder_4x = 64 if is_basic_block else 256
    ch_out_encoder_8x = 128 if is_basic_block else 512
    ch_out_encoder_bottleneck = 512 if is_basic_block else 2048
    return ch_out_encoder_2x, ch_out_encoder_4x, ch_out_encoder_8x, ch_out_encoder_bottleneck

class Encoder(torch.nn.Module):
    def __init__(self, name, **encoder_kwargs):
        super().__init__()
        encoder = self._create(name, **encoder_kwargs)
        del encoder.avgpool
        del encoder.fc
        self.encoder = encoder

    def _create(self, name, **encoder_kwargs):
        if name not in _basic_block_layers.keys():
            fn_name = getattr(resnet, name)
            model = fn_name(**encoder_kwargs)
        else:
            # special case due to prohibited dilation in the original BasicBlock
            pretrained = encoder_kwargs.pop('pretrained', False)
            progress = encoder_kwargs.pop('progress', True)

            # pdb.set_trace()

            model = resnet._resnet(
                name, BasicBlockWithDilation, _basic_block_layers[name], pretrained, progress, **encoder_kwargs
            )

        replace_stride_with_dilation = encoder_kwargs.get('replace_stride_with_dilation', (False, False, True))
        assert len(replace_stride_with_dilation) == 3
        if replace_stride_with_dilation[0]:
            model.layer2[0].conv2.padding = (2, 2)
            model.layer2[0].conv2.dilation = (2, 2)
        if replace_stride_with_dilation[1]:
            model.layer3[0].conv2.padding = (2, 2)
            model.layer3[0].conv2.dilation = (2, 2)
        if replace_stride_with_dilation[2]:
            model.layer4[0].conv2.padding = (2, 2)
            model.layer4[0].conv2.dilation = (2, 2)

        for name, param in model.named_parameters():
            if name.startswith("layer1") or name.startswith("layer2") or name.startswith("layer3"):
                param.requires_grad = False

        return model

    def update_skip_dict(self, skips, x, sz_in):
        rem, scale = sz_in % x.shape[3], sz_in // x.shape[3]
        assert rem == 0   # remainder
        skips[scale] = x

    def forward(self, x):
        """
        DeepLabV3+ style encoder
        :param x: RGB input of reference scale (1x)
        :return: dict(int->Tensor) feature pyramid mapping downscale factor to a tensor of features
        """
        out = {1: x}
        sz_in = x.shape[3]

        x = self.encoder.conv1(x)
        x = self.encoder.bn1(x)
        x = self.encoder.relu(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.maxpool(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer1(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer2(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer3(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer4(x)
        self.update_skip_dict(out, x, sz_in)

        return out


class DecoderDeeplabV3p(torch.nn.Module):
    def __init__(self, bottleneck_ch, skip_4x_ch, num_out_ch):  # bottleneck: output of ASPP  skip:skip connection
        super(DecoderDeeplabV3p, self).__init__()

#         # TODO: Implement a proper decoder with skip connections instead of the following
#         # self.features_to_predictions = torch.nn.Conv2d(bottleneck_ch, num_out_ch, kernel_size=1, stride=1)

#         self.conv1 = torch.nn.Sequential(
#             torch.nn.Conv2d(skip_4x_ch, 48, 1, bias=False),
#             torch.nn.BatchNorm2d(48),
#             torch.nn.ReLU(),
#         )

#         self.conv2 = torch.nn.Sequential(
#             torch.nn.Conv2d(bottleneck_ch + 48 , bottleneck_ch + 48, 3, padding=1, bias=False),
#             torch.nn.BatchNorm2d(bottleneck_ch + 48),
#             torch.nn.ReLU(),
#             torch.nn.Conv2d(bottleneck_ch + 48 , num_out_ch, 3, padding=1, bias=False),
#             # torch.nn.BatchNorm2d(num_out_ch),
#             # torch.nn.ReLU(),
#         )
        

    def forward(self, features_bottleneck, features_skip_4x):
#         """
#         DeepLabV3+ style decoder
#         :param features_bottleneck: bottleneck features of scale > 4
#         :param features_skip_4x: features of encoder of scale == 4
#         :return: features with 256 channels and the final tensor of predictions
#         """
#         # TODO: Implement a proper decoder with skip connections instead of the following; keep returned
#         #       tensors in the same order and of the same shape.
#         x1 = F.interpolate(features_bottleneck, size=features_skip_4x.shape[2:], mode='bilinear', align_corners=True)
#         # print(f"x1 shape = {x1.shape}")
#         x2 = self.conv1(features_skip_4x)
#         # print(f"x2 shape = {x2.shape}")
#         # pdb.set_trace()

#         features_4x = torch.cat((x1, x2), dim=1)
#         predictions_4x = self.conv2(features_4x)

        # return predictions_4x, features_4x
        raise NotImplementedError

    
class UpSamplingBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, bilinear=True):
        super(UpSamplingBlock, self).__init__()
        if bilinear:
            self.up_sample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up_sample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    # def forward(self, x1, x2):
    #     x1 = self.up_sample(x1)
    #     # Concatenate the skip connection
    #     x = torch.cat([x1, x2], dim=1)
    def forward(self, x):
        x1 = self.up_sample(x)
        # Concatenate the skip connection
        x2 = self.conv(x1)
        return x2
    
class DecoderDeeplabV3pSkips2(torch.nn.Module):
    def __init__(self, bottleneck_ch, skip_2x_ch ,skip_4x_ch, num_out_ch):  # bottleneck: output of ASPP  skip:skip connection
        super(DecoderDeeplabV3pSkips2, self).__init__()

        # TODO: Implement a proper decoder with skip connections instead of the following
        # self.features_to_predictions = torch.nn.Conv2d(bottleneck_ch, num_out_ch, kernel_size=1, stride=1)

        self.conv1_4x = torch.nn.Sequential(
            torch.nn.Conv2d(skip_4x_ch, 48, 1, bias=False),
            torch.nn.BatchNorm2d(48),
            torch.nn.ReLU(),
        )

        self.conv1_2x = torch.nn.Sequential(
            torch.nn.Conv2d(skip_2x_ch, 48, 1, bias=False),
            torch.nn.BatchNorm2d(48),
            torch.nn.ReLU(),
        )

        self.conv1_bottleneck = torch.nn.Sequential(
            torch.nn.Conv2d(bottleneck_ch, 48, 1, bias=False),
            torch.nn.BatchNorm2d(48),
            torch.nn.ReLU(),
        )

        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv2d(48 , 144, 3, padding=1, bias=False),
            torch.nn.BatchNorm2d(144),
            torch.nn.ReLU(),
            torch.nn.Conv2d(144 , num_out_ch, 3, padding=1, bias=False),
            # torch.nn.BatchNorm2d(num_out_ch),
            # torch.nn.ReLU(),
        )

        # self.upsample_bottle = UpSamplingBlock(48, 48)
        self.upsample4x = UpSamplingBlock(96, 48)
        self.upsample2x = UpSamplingBlock(96, 48)
        

    def forward(self, features_bottleneck, features_skip_2x, features_skip_4x):
        """
        DeepLabV3+ style decoder
        :param features_bottleneck: bottleneck features of scale > 4
        :param features_skip_4x: features of encoder of scale == 4
        :return: features with 256 channels and the final tensor of predictions
        """
        # TODO: Implement a proper decoder with skip connections instead of the following; keep returned
        #       tensors in the same order and of the same shape.

        # upsample bootle neck to 4x 
        # x1 = F.interpolate(features_bottleneck, size=features_skip_4x.shape[2:], mode='bilinear', align_corners=True)
        # print(f"x1 shape = {x1.shape}")
        x1 = self.conv1_bottleneck(features_bottleneck)
        x1 = F.interpolate(x1, size=features_skip_4x.shape[2:], mode='bilinear', align_corners=True)
        

        # change channels of 4x to 48
        x2 = self.conv1_4x(features_skip_4x)
        # print(f"x2 shape = {x2.shape}")
        # pdb.set_trace()

        # concate at 4x
        features_4x = torch.cat((x1, x2), dim=1)

        # upsample 4x to 2x
        features_2x = self.upsample4x(features_4x)

        # concat 2x
        features_skip_2x = self.conv1_2x(features_skip_2x)
        features_2x = torch.cat((features_2x, features_skip_2x), dim=1)

        # upsample 2x to 1x 
        features_1x = self.upsample2x(features_2x)
        
        # make prediction
        predictions = self.conv2(features_1x)

        return predictions, features_1x

class DecoderDeeplabV3pSkips3(torch.nn.Module):
    def __init__(self, bottleneck_ch, skip_2x_ch ,skip_4x_ch, skip_8x_ch, num_out_ch):  # bottleneck: output of ASPP  skip:skip connection
        super(DecoderDeeplabV3pSkips3, self).__init__()

        # TODO: Implement a proper decoder with skip connections instead of the following
        # self.features_to_predictions = torch.nn.Conv2d(bottleneck_ch, num_out_ch, kernel_size=1, stride=1)

        self.conv1_2x = torch.nn.Sequential(
            torch.nn.Conv2d(skip_2x_ch, 48, 1, bias=False),
            torch.nn.BatchNorm2d(48),
            torch.nn.ReLU(),
        )

        self.conv1_4x = torch.nn.Sequential(
            torch.nn.Conv2d(skip_4x_ch, 48, 1, bias=False),
            torch.nn.BatchNorm2d(48),
            torch.nn.ReLU(),
        )

        self.conv1_8x = torch.nn.Sequential(
            torch.nn.Conv2d(skip_8x_ch, 48, 1, bias=False),
            torch.nn.BatchNorm2d(48),
            torch.nn.ReLU(),
        )

        self.conv1_bottleneck = torch.nn.Sequential(
            torch.nn.Conv2d(bottleneck_ch, 48, 1, bias=False),
            torch.nn.BatchNorm2d(48),
            torch.nn.ReLU(),
        )

        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv2d(48 , 144, 3, padding=1, bias=False),
            torch.nn.BatchNorm2d(144),
            torch.nn.ReLU(),
            torch.nn.Conv2d(144 , num_out_ch, 3, padding=1, bias=False),
            # torch.nn.BatchNorm2d(num_out_ch),
            # torch.nn.ReLU(),
        )

        # self.upsample_bottle = UpSamplingBlock(48, 48)
        self.upsample8x = UpSamplingBlock(96, 48)
        self.upsample4x = UpSamplingBlock(96, 48)
        self.upsample2x = UpSamplingBlock(96, 48)
        

    def forward(self, features_bottleneck, features_skip_2x, features_skip_4x, features_skip_8x):
        """
        DeepLabV3+ style decoder
        :param features_bottleneck: bottleneck features of scale > 4
        :param features_skip_4x: features of encoder of scale == 4
        :return: features with 256 channels and the final tensor of predictions
        """
        # TODO: Implement a proper decoder with skip connections instead of the following; keep returned
        #       tensors in the same order and of the same shape.

        # upsample bootle neck to 4x 
        # x1 = F.interpolate(features_bottleneck, size=features_skip_4x.shape[2:], mode='bilinear', align_corners=True)
        # print(f"x1 shape = {x1.shape}")
        # pdb.set_trace()
        x1 = self.conv1_bottleneck(features_bottleneck)
        x1 = F.interpolate(x1, size=features_skip_8x.shape[2:], mode='bilinear', align_corners=True)

        # change channels of feature 8x to 48
        x2 = self.conv1_8x(features_skip_8x)
        features_8x = torch.cat((x1, x2), dim = 1)
        
        features_4x = self.upsample8x(features_8x)

        # change channels of 4x to 48
        features_skip_4x = self.conv1_4x(features_skip_4x)

        # concate at 4x
        features_4x = torch.cat((features_4x, features_skip_4x), dim=1)

        # upsample 4x to 2x
        features_2x = self.upsample4x(features_4x)

        # concat 2x
        features_skip_2x = self.conv1_2x(features_skip_2x)
        features_2x = torch.cat((features_2x, features_skip_2x), dim=1)

        # upsample 2x to 1x 
        features_1x = self.upsample2x(features_2x)
        
        # make prediction
        predictions = self.conv2(features_1x)

        return predictions, features_1x


class ASPPpart(torch.nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__(
            torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(),
        )

class ImagePool(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ImagePool, self).__init__()

        self.pool_conv = torch.nn.Sequential(
            # Global Average Pool
            torch.nn.AdaptiveAvgPool2d(1),
            
            # 1x1 Convolution  
            torch.nn.Conv2d(in_channels, out_channels, 1, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU()
            )
        
    def forward(self, x): 
        feature = self.pool_conv(x)
        # bilinearly  upsample feature to desired dimension x.shape:(_, _, h, w)
        upsampled = F.interpolate(feature, size=x.size()[2:], mode='bilinear', align_corners=True)
        return upsampled


class ASPP(torch.nn.Module):
    def __init__(self, in_channels, out_channels, rates=(3, 6, 9)):
        super().__init__()
        # NOTE: Implement ASPP properly instead of the following
        # self.conv_out = ASPPpart(in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1)
        self.conv_out = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, out_channels, 1, bias=False), 
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU()
            )

        self.aspp_block1 = ASPPpart(in_channels, out_channels, kernel_size=3, stride=1, padding=rates[0], dilation=rates[0])
        self.aspp_block2 = ASPPpart(in_channels, out_channels, kernel_size=3, stride=1, padding=rates[1], dilation=rates[1])
        self.aspp_block3 = ASPPpart(in_channels, out_channels, kernel_size=3, stride=1, padding=rates[2], dilation=rates[2])
        
        self.image_pool = ImagePool(in_channels, out_channels)
        
        # self.bottle_neck = ASPPpart(out_channels*5, out_channels, kernel_size=1, stride=1, padding=0, dilation=1)
        self.bottle_neck = nn.Sequential(
            torch.nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(),
            )

    def forward(self, x):
        # NOTE: Implement ASPP properly instead of the following
        x1 = self.conv_out(x)
        x2 = self.aspp_block1(x)
        x3 = self.aspp_block2(x)
        x4 = self.aspp_block3(x)
        x5 = self.image_pool(x)

        x6 = torch.cat([x1, x2, x3, x4, x5], dim=1)
        out = self.bottle_neck(x6)

        return out


class segmHead(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(segmHead, self).__init__()

        self.conv_out = torch.nn.Sequential(
            # torch.nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU()
            )

    def forward(self, x):
        out = self.conv_out(x)
        return out
    
class depthHead(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(depthHead, self).__init__()

        self.conv_out = torch.nn.Sequential(
            # torch.nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            torch.nn.ReLU()
            )

    def forward(self, x):
        out = self.conv_out(x)
        return out


class MLP(torch.nn.Module):
    def __init__(self, dim, expansion):
        super().__init__()
#         self.norm = nn.LayerNorm(dim)
#         self.proj1 = nn.Linear(dim, int(dim * expansion))
#         self.act = nn.GELU()
#         self.proj2 = nn.Linear(int(dim * expansion), dim)

    def forward(self, x):
#         """
#         MLP with pre-normalization with one hidden layer
#         :param x: batched tokens with dimesion dim (B,N,C)
#         :return: tensor (B,N,C)
#         """
#         x = self.norm(x)
#         x = self.proj1(x)
#         x = self.act(x)
#         x = self.proj2(x)
        return x


class SelfAttention(torch.nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.0):
        super().__init__()
#         self.num_heads = num_heads
#         self.out = nn.Linear(dim, dim)
#         self.temperature = 1.0
#         self.dropout = nn.Dropout(dropout)

#         # TODO: Implement self attention, you need a projection
#         # and the normalization layer
         
#         # projection layer
#         self.query = nn.Linear(dim, dim)  # (D, D), can modified to (D, C). D for input channels. C for common channels of attention layers
#         self.key = nn.Linear(dim, dim)
#         self.value = nn.Linear(dim, dim) 

#         # layernorm
#         self.norm = nn.LayerNorm(dim)
        
    def forward(self, x, pos_embed):
#         """
#         Pre-normalziation style self-attetion
#         :param x: batched tokens with dimesion dim (B,N,C)
#         :param pos_embed: batched positional with shape (B, N, C)
#         :return: tensor processed with output shape same as input
#         """
#         B, N, C = x.shape
#         H = self.num_heads


#         # TODO: Implement self attention, you need:
#         # 1. obtain query, key, value
#         # 2. if positional embed is not none add to the query tensor
#         # 3. compute the similairty between query and key (dot product)
#         # 4. obtain the convex combination of the values based on softmax of similarity
#         # Remember that the num_heads speciifc the number of indepdendt heads to unpack
#         # the operation in. Namely 2 heads, means that the channels are unpacked into 
#         # 2 independent: something.reshape(B, N, self.num_heads, C // self.num_heads)
#         # and rearrange accordingly to perform the operation such that you work only with
#         # N and self.dim // self.num_heads
#         # Remember that also the positional embedding needs to follow a similar rearrangement
#         # to be consistent with the shapes of the query
#         # Remember to rearrange the output tensor such that the output shape is B N C again

#         # x = self.norm(x.transpose(1,2)).transpose(1,2)
#         x = self.norm(x)

#         # pdb.set_trace()

#         # 1 projection
#         q = self.query(x).view(B, N, H, C // H).transpose(1, 2)  # (B, H, N, C // H)
#         k = self.key(x).view(B, N, H, C // H).transpose(1, 2)    # (B, H, N, C // H)
#         v = self.value(x).view(B, N, H, C // H).transpose(1, 2)  # (B, H, N, C // H)

#         # 2 position embed
#         if pos_embed is not None:
#             q += pos_embed.view(B, N, H, C // H).transpose(1, 2)

#         # 3 compute similarity
#         attn = (q @ k.transpose(-2, -1)) / self.temperature  # scale product  (B, H, N, N)
#         attn = attn.softmax(dim=-1)
#         attn = self.dropout(attn)

#         # 4 weighted sum
#         out = (attn @ v).transpose(1, 2).contiguous().view(B, N, C)
#         x = self.out(out)
#         return x
        raise NotImplementedError


class TransformerBlock(torch.nn.Module):
    def __init__(self, dim, num_heads=4, expansion=4):
        super().__init__()
#         self.num_heads = num_heads
#         self.hidden_dim = dim
#         self.mlp = MLP(dim, expansion=expansion)
#         self.attn = SelfAttention(dim=dim, num_heads=num_heads)

    def forward(self, x, pos_embed=None):
#         x = self.attn(x, pos_embed) + x
#         x = self.mlp(x) + x
        return x
    

class LatentsExtractor(torch.nn.Module):
    def __init__(self, num_latents: int = 256):
        super().__init__()
#         edge = num_latents ** 0.5
#         assert edge.is_integer(), "Remeber to give num_bins a number whose sqrt is still an integere, e.g., 256"
#         self.edge = int(edge)
    
    def forward(self, x):
#         B, C = x.shape[:2]
#         x_down = F.interpolate(x, size=(self.edge, self.edge), mode="bilinear", align_corners=False)
#         x_down_flat = x_down.permute(0, 2, 3, 1).view(B, self.edge*self.edge, C)
#         return x_down_flat
        raise NotImplementedError
