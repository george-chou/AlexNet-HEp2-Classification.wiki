The main technical methods used in the whole experiment are listed below:

### Python

Python is a cross-platform programming language, as well as a high-level scripting language that combines interpretation, compilation, interactivity and object-oriented, which was initially designed by shell coders. With the continuous update of the version and the addition of new language features, the more it is used for the development of independent and large-scale projects.

Python’s package management, which is a collection of modules, can provide us with functions written by others. For example, the API of the CSV module implements the reading and writing of form data in CSV format; its mean syntax is as follow:

```
import csv 
 with open('gt_training.csv',"rt", encoding="utf-8") as csvfile: 
    reader = csv.reader(csvfile)
    rows = [row for row in reader]
    for row in rows:
        ...
```

### Deep Learning

Deep learning is a sort of AI function that mimics the way the human brain worked when processing data used to detect objects, recognise speech, translate language and make decisions. Deep learning AI can learn unsupervised from unstructured and unlabelled data. The process of deep learning is equivalent to the operation of regression. A neural network is a model that contains a large number of undetermined parameters. The learning process is to fill in these uncertain parameters. This process needs to refer to the backpropagation algorithm.
 
The backpropagation algorithm works by calculating the gradient of the loss function for each weight through a chain rule, one slope at a time, iterating backwards from the last level to avoid redundant calculation of intermediate terms in the chain rule. The steps to perform a deep learning model is as follow:
 
1)	Design layer structures;
2)	Set up deep learning layers;
3)	Define loss function and optimiser;
4)  Train the model with training data;
5)  Predict the test data.

### CNN

The CNN stands for the convolutional neural network, which is a kind of feedforward neural network that includes convolution computing and has a fully connected system. As one of the usual methods in deep learning, CNN has representative learning capabilities and can do the shift-invariant classification of input information due to its hierarchical structure, so they are also named shift-invariant artificial neural networks.

<div align=center>
<img width="605" src="https://user-images.githubusercontent.com/20459298/233107716-956f513f-f866-4160-bf12-d8f7523451c3.png"/><br>
<b>Figure 2: The architecture of original CNN</b>
</div>

The training steps of CNN model are as below: 
 
1)	Input the training data into the model;
2)	Obtain the result from the current model;
3)	Calculate the loss with loss functions;
4)	Gain gradients by backpropagating the loss;
5)	Update model weights with gradient vectors and pre-defined learning rate.

### Pytorch

PyTorch is an open-source library for Python machine learning, based on Torch, C++ implements the bottom layer, and it plays an essential role in AI fields, such as natural language processing. It was initially developed by Facebook’s AI research team and used in Uber’s probabilistic programming software Pyro. PyTorch has two main features: Tensor calculation like NumPy, which can be accelerated by GPU;
 
To install it via pip, we can use the command line generator on Pytorch official index (https://pytorch.org/get-started/locally/) to automatically create the installation command line and copy it into the terminal of our system. Directly using ‘pip install pytorch’ or ‘pip3 install --upgrade alexnet_pytorch’ may cause pip to return errors.

<div align=center>
<img width="605" src="https://user-images.githubusercontent.com/20459298/233107811-bd66a2e9-ddc9-42d1-920d-810313250912.png"/><br>
<b>Figure 3: The command line generator on Pytorch official website</b>
</div>

### AlexNet

AlexNet took part in the ImageNet Large-Scale Visual Recognition Challenge on 30 September 2012. The network's top 5 errors were 15.3%, 10.8 percentage points lower than the second place. The main result of the original paper was that the depth of the model was critical to its high performance and that the model was computationally expensive but feasible due to the use of a GPU in the training process.

<div align=center>
<img width="605" src="https://user-images.githubusercontent.com/20459298/233107927-487cb63c-4895-44b8-9007-bda42ae1c661.png"/><br>
<b>Figure 4: The structure of the AlexNet</b>
</div>

The steps to finetune the pre-trained AlexNet on Pytorch are as follow: 
 
1)	Construct the cell image classification model; 
2)	Initialise the weights of the model from the pre-trained model; 
3)	Modify class number to six; 
4)	Train the model with preferred epochs; 
5)	Justify the accuracy of the model by test sets.

### Data Augmentation

Data augmentation is like an image pre-processing in the training phase. When our dataset is not enough for training, and we cannot find more images to supplement our dataset, data augmentation is a good way to expand our dataset. This process is like the practice questions for students are not enough, change the existing questions and continue to train the students. There are many data augmentation methods, such as:

1) Crop, rotation, flip, hue, saturation, exposure, aspect;
2) MixUp;
3)	CutMix;
4)	Mosaic;
5) Blur;

<div align=center>
<img width="605" src="https://user-images.githubusercontent.com/20459298/233108002-d4be2fe8-8bea-4e62-a1f8-c6accd52b3d0.png"/><br>
<b>Figure 5: All kinds of data augmentation methods</b>
</div>

But we need to pay attention to maintaining the correctness of the answer when performing data augmentation, or our model would learn the wrong knowledge.