# Classifying Cell Images Using Deep Learning Models

Welcome to the HEp-2_cell_classification wiki!

## Purpose

This project is to exercise how to use deep CNN models to classify cell images. Efficient Human Epithelial-2 (HEp-2) cell image classification can facilitate the diagnosis of many autoimmune diseases.

## Data

The HEp-2 cell images are from the international competition on cell image classification hosted by International Conference on Pattern Recognition in 2014. The images have been pre-partitioned into training set (8701 images), validation set (2175 images), and test set (2720 images). In addition, a .csv file is enclosed. It contains the category of each image. This file consists of two columns: the first column is the image IDs of all the 13,596 images, and the IDs are consistent with the names of the images in the three sets; and the second column is the category of the cell image.

## Tasks

Please finetune the pretrained AlexNet model for your cell image classification task. Specifically, you need to: (1) use the architecture of AlexNet to construct your cell image classification model; (2) use the weights in the pretrained AlexNet to initialize the weights of your model; (3) change the number of neurons in the output layer (i.e., number of classes) in your model from 1000 (used by imageNet)  to 6 classes (used in your task); (4) Train your model for a few epochs; (5) Use the finetuned model to classify the test cell images.
