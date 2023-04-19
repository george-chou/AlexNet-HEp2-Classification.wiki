### Aims

This project aims to classify cell images using deep CNN models.
 
Our task consists of five steps: 
1)	Construct our cell image classification model using AlexNet framework; 
2)	Initialise the weights in the pre-trained AlexNet for our model; 
3)	Modify the number of neurons in the output layer in our model into six classes; 
4)	Train our model for a few epochs; 
5)	Classify the test cell images using the fine-tuned model.
 
The training set contains 8,701 images, the validation set includes 2,175 cell images, and the test set contains 2,720 cell images. Besides, there is a label file containing ID and category of the overall 13,596 cell images. These are all our experiment materials from the international competition on cell image classification hosted by the International Conference on Pattern Recognition in 2014 (ICPR2014).

<div align=center><b>Table 1: The usage of three sorts of dataset</b><br></div>

| Dataset type | Usage |
| --- | --- |
| Training set | They are data samples used for model fitting; |
| Validation set | It is a set of samples set aside separately during model training used to adjust the hyperparameters of the model and to conduct a preliminary evaluation of the model's capabilities; |
| Test set | It can evaluate the generalization ability of the final model but not as a basis for algorithm-related selection such as parameter tuning and feature selection. |

### Background

The human epithelial 2 (HEp-2) cells are epithelial cells of carcinoma of the larynx human. They are used for laboratory diagnostics for the detection of autoimmune antibodies and antinuclear antibodies. This specific type of cells represents the substrate of choice for the search for autoimmune antibodies with the indirect immunofluorescence technique due to their tumour nature.

<div align=center>
<img width="605" src="https://user-images.githubusercontent.com/20459298/233107373-c7518fcd-2fae-4e6d-9979-1679345df4cd.png"/><br>
<b>Figure 1: HEp-2 example cell images of ICPR2014 dataset</b>
</div>

Efficient image classification of HEp-2 cells can facilitate the diagnosis of many autoimmune diseases. That is why we make a classification for HEp-2 cells. However, image classification is a heavy workload and requires high accuracy. Manual search is unrealistic; traditional image segmentation algorithms are not enough to meet the demand. Therefore, the use of a deep CNN-based image segmentation algorithm is more appropriate.