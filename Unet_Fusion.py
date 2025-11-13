import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

from blocks import *


# class Unet_Fusion(nn.Module):
#     def __init__(self, output=1):
#         super(Unet_Fusion, self).__init__()
#         #########################################################
#
#         self.dwt = DWT()
#         self.iwt = IWT()
#
#         #########################################################
#
#         self.ir_reprocess = ConvLeakyRelu2d(1,4)
#
#         self.ir_head = RGBD(4,8)
#         self.ir_down_1 = RGBD(32, 64)
#         self.ir_down_2 = RGBD(256, 512)
#         # self.ir_head = FeatureExtractor(4)
#         # # self.ir_down_1 = FeatureExtractor(32)
#         # # self.ir_down_2 = FeatureExtractor(256)
#
#         #########################################################
#
#         self.vi_reprocess = ConvLeakyRelu2d(1,4)
#
#         self.vis_head = RGBD(4,8)
#         self.vis_down_1 = RGBD(32, 64)
#         self.vis_down_2 = RGBD(256, 512)
#         # self.vis_head = FeatureExtractor(4)
#         # self.vis_down_1 = FeatureExtractor(32)
#         # self.vis_down_2 = FeatureExtractor(256)
#
#
#         self.GE = Global_extract_layer(channels=1024)
#
#         self.MSAA3 = MSAA(1024, 1024)
#         self.MSAA2 = MSAA(192,192)
#         self.MSAA1 = MSAA(32,32)
#
#         #########################################################
#
#         self.up_2 = ConvBnLeakyRelu2d(1024, 256)
#         self.up_1 = ConvBnLeakyRelu2d(192, 64)
#         self.tail = nn.Sequential(
#             ConvLeakyRelu2d(32, 16),
#             ConvLeakyRelu2d(16, 8),
#             ConvBnTanh2d(8, 1)
#         )
#
#     def forward(self, image_vis,image_ir):
#         #尺寸检查
#         assert image_vis.shape[2:] == image_ir.shape[2:], "image_vis and image_ir must have the same shape"
#         #裁剪
#         if image_vis.shape[2:] != (480, 640):
#             image_vis, image_ir = transforms.CenterCrop((480, 640))(image_vis), transforms.CenterCrop((480, 640))(image_ir)
#
#         # split data into RGB and INF
#         vi_0 = image_vis[:, :1] #[B 1 480 640]
#         ir_0 = image_ir        #[B 1 480 640]
#
#         # encode--vis
#         vis_1 = self.vi_reprocess(vi_0) #[B 4 480 640]
#         vis_1 = self.vis_head(vis_1)    #[B 8 480 640]
#
#         vis_2 = self.dwt(vis_1)         #[B 32 240 320]
#         vis_2 = self.vis_down_1(vis_2)  #[B 64 240 320]
#
#         vis_3 = self.dwt(vis_2)         #[B 256 120 160]
#         vis_3 = self.vis_down_2(vis_3)  #[B 512 120 120]
#
#         # encode--ir
#         ir_1 = self.ir_reprocess(ir_0) #[B 4 480 640]
#         ir_1 = self.ir_head(ir_1)      #[B 8 480 640]
#
#         ir_2 = self.dwt(ir_1)          #[B 32 240 320]
#         ir_2 = self.ir_down_1(ir_2)    #[B 64 240 320]
#
#         ir_3 = self.dwt(ir_2)          #[B 256 120 160]
#         ir_3 = self.ir_down_2(ir_3)    #[B 512 120 160]
#
#
#         ir_vis_3 = torch.cat([ir_3, vis_3], dim=1)  # [B 1024 120 160]
#         ir_vis_3 = self.GE(ir_vis_3)  # [B 1024 120 160]
#
#         #decode
#         ir_vis_3 = self.MSAA3(ir_vis_3)                    #[B 1024 120 160]
#         ir_vis_3 = self.up_2(ir_vis_3)                     #[B 256 120 160]
#         ir_vis_3 = self.iwt(ir_vis_3)                      #[B 64 120 160]
#
#         ir_vis_3 = F.interpolate(ir_vis_3, size=(240, 320), mode='bilinear', align_corners=False) #[B 64 240 320]
#
#         ir_vis_2 = torch.cat([ir_2, vis_2, ir_vis_3], dim=1) #[B 192 240 320]
#         ir_vis_2 = self.MSAA2(ir_vis_2)                             #[B 192 240 320]
#         ir_vis_2 = self.up_1(ir_vis_2)                              #[B 64 240 320]
#         ir_vis_2 = self.iwt(ir_vis_2)                               #[B 16 480 640]
#
#         ir_vis_1 = torch.cat([ir_1, vis_1, ir_vis_2], dim=1) #[B 32 480 640]
#         ir_vis_1 = self.MSAA1(ir_vis_1)                             #[B 32 480 640]
#
#         output = self.tail(ir_vis_1)                                 #[B 1 480 640]
#
#         return output

"""
将多个特征拼接起来
"""
class Unet_Fusion(nn.Module):
    def __init__(self, output=1):
        super(Unet_Fusion, self).__init__()
        #########################################################

        self.dwt = DWT()
        self.iwt = IWT()

        #########################################################

        self.ir_reprocess = ConvLeakyRelu2d(1,4)

        # self.ir_head = RGBD(4,8)
        self.ir_down_1 = RGBD(32, 64)
        self.ir_down_2 = RGBD(256, 512)
        self.ir_head = FeatureExtractor(4)
        # # self.ir_down_1 = FeatureExtractor(32)
        # # self.ir_down_2 = FeatureExtractor(256)

        self.ir_123 = ConvBnLeakyRelu2d(8, 32, 1, 0)
        self.ir_223 = ConvBnLeakyRelu2d(64, 128, 1, 0)

        self.ir_122 = ConvBnLeakyRelu2d(8, 32, 1, 0)

        self.ir_221 = ConvBnLeakyRelu2d(64, 256, 1, 0)

        self.ir_321 = ConvBnLeakyRelu2d(512, 1024, 1, 0)
        #########################################################

        self.vi_reprocess = ConvLeakyRelu2d(1,4)

        # self.vis_head = RGBD(4,8)
        self.vis_down_1 = RGBD(32, 64)
        self.vis_down_2 = RGBD(256, 512)
        self.vis_head = FeatureExtractor(4)
        # self.vis_down_1 = FeatureExtractor(32)
        # self.vis_down_2 = FeatureExtractor(256)

        self.vis_123 = ConvBnLeakyRelu2d(8, 32, 1, 0)
        self.vis_223 = ConvBnLeakyRelu2d(64, 128, 1, 0)

        self.vis_122 = ConvBnLeakyRelu2d(8, 32, 1, 0)

        self.vis_221 = ConvBnLeakyRelu2d(64, 256, 1, 0)

        self.vis_321 = ConvBnLeakyRelu2d(512, 1024, 1, 0)

        #########################################################

        self.GE = Global_extract_layer(channels=1024)

        self.MSAA3 = MSAA(1024, 1024)
        self.MSAA2 = MSAA(512,512)
        self.MSAA1 = MSAA(256,256)

        self.up1 = ConvBnLeakyRelu2d(128, 256, 1, 0)
        self.up2 = ConvBnLeakyRelu2d(16, 128, 1, 0)
        self.up3 = ConvBnLeakyRelu2d(64, 128, 1, 0)

        #########################################################

        self.decode_2 = ConvBnLeakyRelu2d(1024, 512)
        self.decode_1 = ConvBnLeakyRelu2d(512, 256)
        self.tail = nn.Sequential(
            ConvLeakyRelu2d(256, 64),
            ConvLeakyRelu2d(64, 16),
            ConvBnTanh2d(16, 1)
        )

    def forward(self, image_vis,image_ir):
        #尺寸检查
        assert image_vis.shape[2:] == image_ir.shape[2:], "image_vis and image_ir must have the same shape"
        #裁剪成256x256
        if image_vis.shape[2:] != (256, 256):
            image_vis, image_ir = transforms.CenterCrop((256, 256))(image_vis), transforms.CenterCrop((256, 256))(image_ir)

        # split data into RGB and INF
        vi_0 = image_vis[:, :1] #[B 1 256 256]
        ir_0 = image_ir         #[B 1 256 256]

        # encode--vis
        vis_1_0 = self.vi_reprocess(vi_0)   #[B 4 256 256]
        vis_1_1 = self.vis_head(vis_1_0)    #[B 8 256 256]

        vis_2_0 = self.dwt(vis_1_1)         #[B 32 128 128]
        vis_2_1 = self.vis_down_1(vis_2_0)  #[B 64 128 128]

        vis_3_0 = self.dwt(vis_2_1)         #[B 256 64 64]
        vis_3_1 = self.vis_down_2(vis_3_0)  #[B 512 64 64]

        # encode--ir
        ir_1_0 = self.ir_reprocess(ir_0)   #[B 4 256 256]
        ir_1_1 = self.ir_head(ir_1_0)      #[B 8 256 256]

        ir_2_0 = self.dwt(ir_1_1)          #[B 32 128 128]
        ir_2_1 = self.ir_down_1(ir_2_0)    #[B 64 128 128]

        ir_3_0 = self.dwt(ir_2_1)          #[B 256 64 64]
        ir_3_1 = self.ir_down_2(ir_3_0)    #[B 512 64 64]

        #最底层拼接-[B 512 64 64]
        vis_123 = self.dwt(self.dwt(self.vis_123(vis_1_1)))
        vis_223 = self.dwt(self.vis_223(vis_2_1))
        ir_123 = self.dwt(self.dwt(self.ir_123(ir_1_1)))
        ir_223 = self.dwt(self.ir_223(ir_2_1))

        temp1 = torch.cat([ir_123, vis_123], dim=1)
        temp2 = torch.cat([ir_223, vis_223], dim=1)
        temp3 = torch.cat([ir_3_1, vis_3_1], dim=1)


        ir_vis_3_0 = (temp1 + temp2 + temp3) / 3    # [B 1024 64 64]

        ir_vis_3_1 = self.GE(ir_vis_3_0)            # [B 1024 64 64]

        #decode
        ir_vis_3_2 = self.MSAA3(ir_vis_3_1)                    #[B 1024 64 64]
        ir_vis_3_3 = self.decode_2(ir_vis_3_2)                 #[B 512 64 64]
        ir_vis_3_4 = self.iwt(ir_vis_3_3)                      #[B 128 128 128]
        ir_vis_3_4 = self.up1(ir_vis_3_4)                      #[B 256 128 128]

        #倒数第二层拼接-[B 256 128 128]
        vis_122 = self.dwt(self.vis_122(vis_1_1))
        vis_322 = self.iwt(vis_3_1)
        ir_122 = self.dwt(self.ir_122(ir_1_1))
        ir_322 = self.iwt(ir_3_1)

        temp4 = torch.cat([ir_122, vis_122], dim=1)
        temp5 = self.up1(torch.cat([ir_2_1, vis_2_1], dim=1))
        temp6 = torch.cat([ir_322, vis_322], dim=1)
        temp = (temp4 + temp5 + temp6) / 3                              #[B 256 128 128]

        ir_vis_2_0 = torch.cat([ir_vis_3_4, temp], dim=1)       #[B 512 128 128]

        ir_vis_2_1 = self.MSAA2(ir_vis_2_0)                             #[B 512 128 128]
        ir_vis_2_2 = self.decode_1(ir_vis_2_1)                          #[B 256 128 128]
        ir_vis_2_3 = self.up3(self.iwt(ir_vis_2_2) )                    #[B 128 256 256]

        # 倒数第三层拼接-[B 128 256 256]
        vis_221 = self.iwt(self.vis_221(vis_2_1))
        vis_321 = self.iwt(self.iwt(self.vis_321(vis_3_1)))
        ir_221 = self.iwt(self.ir_221(ir_2_1))
        ir_321 = self.iwt(self.iwt(self.ir_321(ir_3_1)))

        temp7 = self.up2(torch.cat([ir_1_1, vis_1_1], dim=1))
        temp8 = torch.cat([ir_221, vis_221], dim=1)
        temp9 = torch.cat([ir_321, vis_321], dim=1)
        temp = (temp7 + temp8 + temp9) / 3                           #[B 128 256 256]

        ir_vis_1_0 = torch.cat([ir_vis_2_3, temp], dim=1)     #[B 256 256 256]

        ir_vis_1_1 = self.MSAA1(ir_vis_1_0)                           #[B 256 256 256]

        output = self.tail(ir_vis_1_1)                                #[B 1 256 256]

        return output

    
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 2

    model = Unet_Fusion().to(device)
    image_vis = torch.randn(batch_size, 3, 120, 640).to(device)
    image_ir = torch.randn(batch_size, 1, 120, 640).to(device)
    output = model(image_vis, image_ir)
    print(output.shape)

    from torchinfo import summary
    summary(model, input_data=[image_vis, image_ir])

        

