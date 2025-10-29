import sys, os
sys.path.append(r"E:\M.tech Dissertation Project Work\privacy-fake-media-app\training")

from inference.local_infer import load_model, predict_image

ckpt = r"E:\M.tech Dissertation Project Work\privacy-fake-media-app\training\checkpoints\df-epoch=04-val_loss=0.2608.ckpt"
img1 = r"E:\M.tech Dissertation Project Work\privacy-fake-media-app\data\val\fake\02_15__secret_conversation__MZWH8ATN_frame_2.jpg"
img2 = r"E:\M.tech Dissertation Project Work\privacy-fake-media-app\data\val\real\id7_0007_frame_2.jpg"

model, device = load_model(ckpt, use_cuda=False)
print("img1 ->", predict_image(model, device, img1))
print("img2 ->", predict_image(model, device, img2))