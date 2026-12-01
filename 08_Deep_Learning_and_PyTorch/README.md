# Module 08 — Deep Learning and PyTorch

## Overview
Builds neural networks from first principles—starting from a single Perceptron and a full NumPy reverse-mode automatic differentiation & backpropagation engine—before transitioning cleanly to idiomatic PyTorch (`Tensor`, `autograd`, `Dataset`/`DataLoader`, `nn.Module`, training/validation loops, checkpointing, early stopping, mixed precision, and transfer learning).

## Prerequisites
- [Module 01 — Mathematics for AI](../01_Mathematics_for_AI/README.md) (Matrix Calculus, Chain Rule, Adam/SGD)
- [Module 04 — Supervised Machine Learning](../04_Supervised_Machine_Learning/README.md) (Logistic & Softmax Regression)

## Recommended Study Order
1. [01_Perceptron_and_Artificial_Neural_Networks.ipynb](01_Perceptron_and_Artificial_Neural_Networks.ipynb)
2. [02_MLP_Forward_Propagation_and_Computational_Graphs.ipynb](02_MLP_Forward_Propagation_and_Computational_Graphs.ipynb)
3. [03_Backpropagation_and_Autodiff_From_Scratch.ipynb](03_Backpropagation_and_Autodiff_From_Scratch.ipynb)
4. [04_Activation_Functions_and_Loss_Functions.ipynb](04_Activation_Functions_and_Loss_Functions.ipynb)
5. [05_Weight_Initialization_and_Vanishing_Exploding_Gradients.ipynb](05_Weight_Initialization_and_Vanishing_Exploding_Gradients.ipynb)
6. [06_Regularization_Dropout_BatchNorm_LayerNorm.ipynb](06_Regularization_Dropout_BatchNorm_LayerNorm.ipynb)
7. [07_Deep_Learning_Optimizers_and_LR_Schedulers.ipynb](07_Deep_Learning_Optimizers_and_LR_Schedulers.ipynb)
8. [08_PyTorch_Tensors_and_Autograd.ipynb](08_PyTorch_Tensors_and_Autograd.ipynb)
9. [09_PyTorch_Dataset_DataLoader_and_nn_Module.ipynb](09_PyTorch_Dataset_DataLoader_and_nn_Module.ipynb)
10. [10_Training_Validation_Loops_Checkpointing_EarlyStopping.ipynb](10_Training_Validation_Loops_Checkpointing_EarlyStopping.ipynb)
11. [11_Mixed_Precision_GPU_Training_and_Efficiency.ipynb](11_Mixed_Precision_GPU_Training_and_Efficiency.ipynb)
12. [12_Transfer_Learning_Fundamentals.ipynb](12_Transfer_Learning_Fundamentals.ipynb)
13. [13_Mini_Project_NumPy_NN_Framework_and_PyTorch_Classifier.ipynb](13_Mini_Project_NumPy_NN_Framework_and_PyTorch_Classifier.ipynb)

## Learning Objectives
- Derive and verify matrix backpropagation gradients numerically (`finite differences`).
- Build a scalar/tensor autograd engine and modular MLP framework in pure NumPy.
- Explain Xavier/He initialization, BatchNorm vs LayerNorm, Dropout inverted scaling, and `BCEWithLogitsLoss`/`CrossEntropyLoss` numerical stability.
- Write clean, hardware-aware PyTorch training pipelines (`device = "cuda" if torch.cuda.is_available() else "cpu"`).

## Completion Checklist
- [ ] Completed Lessons 01–12 and exercises
- [ ] Completed NumPy NN Framework & PyTorch Classifier Mini-Project (`13_Mini_Project_NumPy_NN_Framework_and_PyTorch_Classifier.ipynb`)
- [ ] Passed Module 08 Assessment
