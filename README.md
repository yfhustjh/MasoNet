MasoNet

A PyTorch CNN for biomedical imaging classification that fuses a multi-scale attention path with a StarNet-style backbone.

Files

1. MasoNet.py — Defines the MasoNet model and its core building blocks (multi-scale attention fusion, StarNet-style blocks).
2. resnet18.py — A modified ResNet18 branch with ImageNet pretrained weights, used as the multi-scale feature extractor.
3. train.py — Trains the model, saves the best weights (`best.pth`) and class indices (`class_indices.json`).
4. predict.py — Loads the trained model and evaluates it on the test set, outputting metrics and plots.
