# Module 09 — Computer Vision and Khmer OCR

## Overview
Covers classical digital image processing (OpenCV, color spaces, spatial filtering, edge detection), Convolutional Neural Networks from scratch (forward & backward convolution/pooling), classic and modern CNN backbones (LeNet, AlexNet, VGG, ResNet, MobileNet, EfficientNet), object detection (IoU, NMS, R-CNN/YOLO), U-Net segmentation, Vision Transformers (ViT), and **Optical Character Recognition (CTC Loss, CRNN, document deskewing/perspective correction, Khmer OCR, and CER/WER evaluation)**.

## Prerequisites
- [Module 08 — Deep Learning and PyTorch](../08_Deep_Learning_and_PyTorch/README.md)

## Recommended Study Order
1. [01_Digital_Images_Color_Spaces_and_OpenCV.ipynb](01_Digital_Images_Color_Spaces_and_OpenCV.ipynb)
2. [02_Image_Filtering_Edge_Detection_and_Preprocessing.ipynb](02_Image_Filtering_Edge_Detection_and_Preprocessing.ipynb)
3. [03_Convolution_Padding_Stride_and_Pooling.ipynb](03_Convolution_Padding_Stride_and_Pooling.ipynb)
4. [04_CNN_Forward_and_Backward_Propagation.ipynb](04_CNN_Forward_and_Backward_Propagation.ipynb)
5. [05_Classic_CNNs_LeNet_AlexNet_VGG.ipynb](05_Classic_CNNs_LeNet_AlexNet_VGG.ipynb)
6. [06_Modern_CNNs_ResNet_MobileNet_EfficientNet.ipynb](06_Modern_CNNs_ResNet_MobileNet_EfficientNet.ipynb)
7. [07_Data_Augmentation_and_Vision_Transfer_Learning.ipynb](07_Data_Augmentation_and_Vision_Transfer_Learning.ipynb)
8. [08_Object_Detection_BBox_IoU_NMS_RCNN_YOLO.ipynb](08_Object_Detection_BBox_IoU_NMS_RCNN_YOLO.ipynb)
9. [09_Semantic_and_Instance_Segmentation_UNet.ipynb](09_Semantic_and_Instance_Segmentation_UNet.ipynb)
10. [10_Vision_Transformers_ViT.ipynb](10_Vision_Transformers_ViT.ipynb)
11. [11_OCR_Fundamentals_CTC_Loss_and_CRNN.ipynb](11_OCR_Fundamentals_CTC_Loss_and_CRNN.ipynb)
12. [12_Document_Preprocessing_Layout_and_Khmer_OCR_CER_WER.ipynb](12_Document_Preprocessing_Layout_and_Khmer_OCR_CER_WER.ipynb)
13. [13_Mini_Project_Khmer_Document_Intelligence_OCR.ipynb](13_Mini_Project_Khmer_Document_Intelligence_OCR.ipynb)

## Learning Objectives
- Compute 2D convolution output shapes, receptive fields, and forward/backward passes from scratch in NumPy.
- Implement Residual, Depthwise Separable (`MobileNet`), U-Net skip connections, and Patch-Embedding ViT blocks in PyTorch.
- Implement **IoU**, **Non-Maximum Suppression (NMS)**, **CTC greedy/beam decoding**, **CER/WER** via Levenshtein edit distance, and OpenCV **perspective homography / deskewing**.
- Build an end-to-end synthetic **Khmer & English document preprocessing + OCR evaluation pipeline**.

## Completion Checklist
- [ ] Completed Lessons 01–12 and exercises
- [ ] Completed Khmer Document Intelligence & OCR Mini-Project (`13_Mini_Project_Khmer_Document_Intelligence_OCR.ipynb`)
- [ ] Passed Module 09 Assessment
