### Dataset loading and pre-processing

In this section, we finish the dataset loading and pre-processing task.
 
First, we want to use the “ImageFolder” function to finish the load the dataset and finish the transform process. Therefore, due to the limitation of “ImageFolder” function, we must put all train, validation and test images to different folders that use their label name to name the file name. Therefore, we can use the package from “csv”, “shutil” and “os” to move images to the folder which correspond to their labels.

We use the “csv.reader” function to read the csv file which has the information of the images’ file names and labels. Then we use the “os.path.exist” function to search the filename and follow the first row in the csv file. Finally, we use the “shutil.move” function to move the files to their corresponding files. Overall, we finish the pre-process of using “ImageFolder” function.

Then we use pytorch function to load and move dataset to dataloader of model.

We use the “transforms.Compose” function to conclude several augmentation functions that we use in this task. For example, using the “Resize” to change the image size. This is because the initial image size is small which cannot provide enough information for the image classification process. In addition, we use the “CenterCrop” to cut image to square input due to the demand of the AlexNet model. The “Normalize” function is to finish the normalization process and can decrease the contrast issue of initial data. Furthermore, the “RandomAffine” function is used to increase the amount and randomicity of input data.

Then we use the “DataLoader” function to make the dataset to several load groups. The batch size is used to control the number of datasets in one loader group. According to the experiment experience, too small batch size will lead to the fluctuating training process, which is hard to train. In addition, too large batch size will increase the memory of GPU and lead to the decline of model generalization ability. Therefore, we apply batch size to 4 in this task.

### Deep learning model

Then we develop the AlexNet model and the whole code is shown below:

```
model = torch.hub.load('pytorch/vision:v0.6.0', 'alexnet', pretrained=True)

for parma in model.parameters():
    parma.requires_grad = False
          
model.classifier = torch.nn.Sequential(nn.Dropout(),
                                       nn.Linear(256 * 6 * 6, 4096),
                                       nn.ReLU(inplace=True),
                                       nn.Dropout(),
                                       nn.Linear(4096, 4096),
                                       nn.ReLU(inplace=True),
                                       nn.Dropout(0.5),
                                       nn.Linear(4096, 1000),
                                       nn.ReLU(inplace=True),
                                       nn.Linear(1000,6))
```

First we use the “torch.hub.load” function to load the pretrained AlexNet. Then due to the classification target of this task being 6, we must change the fully connected layers. We must use the “require_grad=False” function to set the returned grad to none. This is because the pretrained model has their own grad which we do not know. In addition, the change of model architecture will also lead to the change of grad. Therefore, in order to change some parts of the pretrained net, we want to freeze some parts of the model and cannot return the grad again. So, we have to set the returned grad to “False”. Then we rewrite the classifier layer of the AlexNet and add one dropout layer to avoid the overfitting, one activation function (“Relu”) to increase non-linear and one linear layer to change the final output channels to finish the classify task. We can use the “model.eval()” to evaluate the whole model, which is shown as follow:

```
AlexNet(
  (features): Sequential(
    (0): Conv2d(3, 64, kernel_size=(11, 11), stride=(4, 4), padding=(2, 2))
    (1): ReLU(inplace=True)
    (2): MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1, ceil_mode=False)
    (3): Conv2d(64, 192, kernel_size=(5, 5), stride=(1, 1), padding=(2, 2))
    (4): ReLU(inplace=True)
    (5): MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1, ceil_mode=False)
    (6): Conv2d(192, 384, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (7): ReLU(inplace=True)
    (8): Conv2d(384, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (9): ReLU(inplace=True)
    (10): Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (11): ReLU(inplace=True)
    (12): MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1, ceil_mode=False)
  )
  (avgpool): AdaptiveAvgPool2d(output_size=(6, 6))
  (classifier): Sequential(
    (0): Dropout(p=0.5, inplace=False)
    (1): Linear(in_features=9216, out_features=4096, bias=True)
    (2): ReLU(inplace=True)
    (3): Dropout(p=0.5, inplace=False)
    (4): Linear(in_features=4096, out_features=4096, bias=True)
    (5): ReLU(inplace=True)
    (6): Dropout(p=0.5, inplace=False)
    (7): Linear(in_features=4096, out_features=1000, bias=True)
    (8): ReLU(inplace=True)
    (9): Linear(in_features=1000, out_features=6, bias=True)
  )
)
```

We can see that the final output channels are changed from 1,000 to 6.

### Training and evaluation process

Then we set some basic functions of the training process such as loss function, optimizer function, learning rate schedule and GPU CUDA setting. The whole code is shown below:

```
import torch.optim as optim
lr=0.001
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.classifier.parameters(), lr, momentum=0.9)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.1, patience=5, verbose=True,
        threshold=lr, threshold_mode='rel', cooldown=0, min_lr=0, eps=1e-08)

torch.cuda.empty_cache()
model=model.cuda()
criterion = criterion.cuda()
for state in optimizer.state.values():
    for k, v in state.items():
        if isinstance(v, torch.Tensor):
            state[k] = v.cuda()
```

We use the cross-entropy loss in this task. This is because this cross-entropy loss has been approved to perform well in image classification tasks. Then we use the “SGD” optimizer to optimize the model. It is important that we only change the parameters of the classifier layer, this is because the pretrained model already trained well for the initial convolutional layer. Then we use the “ReduceLROnPlateau” function to decrease the learning rate to one tenth if the loss hasn't changed too much for 5 epochs. This function requires us to input the loss to finish. Finally, we put model, data and criterion to GPU to increase the training speed.

Then we develop the training and evaluation function of this task, which is shown as follow:

```
epoch_num=40
iteration=10

for epoch in range(epoch_num):  # loop over the dataset multiple times
    epoch_str = f' Epoch {epoch + 1}/{epoch_num} '
    print(f'{epoch_str:-^40s}')
    print(f'Learning rate: {optimizer.param_groups[0]["lr"]}')
    running_loss = 0.0
    for i, data in enumerate(trainloader, 0):
        # get the inputs
        inputs, labels = data[0].cuda(),data[1].cuda()
        # zero the parameter gradients
        optimizer.zero_grad()

        # forward + backward + optimize
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # print statistics
        running_loss += loss.item()
        if i % iteration == iteration - 1:    # print every 2000 mini-batches
            print('[%d, %5d] loss: %.3f' % (epoch + 1, i + 1, running_loss / iteration))
            loss_list.append(running_loss / iteration)
        running_loss = 0.0
    eval_model_train(model, trainloader, tra_acc_list)            
    eval_model_validation(model, validationloader, val_acc_list)
    scheduler.step(loss.item())

print('Finished Training')


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

def eval_model_train(model, trainLoader, tra_acc_list):
    correct = 0
    total = 0
    with torch.no_grad():
        for data in trainLoader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print('Accuracy of trainloader: %d %%' % (100 * correct / total))
    tra_acc_list.append(100 * correct / total) 
    
def eval_model_validation(model, validationLoader, val_acc_list):
    correct = 0
    total = 0
    with torch.no_grad():
        for data in validationLoader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print('Accuracy of validationloader: %d %%' % (100 * correct / total))
    val_acc_list.append(100 * correct / total)
```
```
cuda:0
```

For the training process, we first get the input data and move them to GPU. Then we use this model to train the input image and receive output results. After this process, we use loss function to calculate the loss by predicting output and ground truth label and move this loss backwards for the optimizer function. After several iterations, we collect the average loss in order to draw the loss curve. In addition, we run evaluation functions to evaluate the training results by accuracy. In the final of one epoch training, we use the schedule function to change the learning rate for the next epoch.

For the evaluation process, we input the image and use the model to finish the classification process and receive one classification result. Then we compare this predicted result with the ground truth label to calculate the accuracy. We need to evaluate the training dataset accuracy and validation dataset accuracy in the training process. The main purpose of collecting validation accuracy is to avoid overfitting.

Then we use the “matplot” function to plot the loss curve and accuracy curve. The code is shown below:

```
import matplotlib.pyplot as plt
import numpy as np

def show_point(max_id, list):
    show_max='['+str(max_id+1)+' '+str(list[max_id])+']'
    plt.annotate(show_max, xytext=(max_id+1, list[max_id]), xy=(max_id+1, list[max_id]))

plt.figure(1)
plt.axis([0, 260, 0, 0.01])
plt.plot(iter_list, loss_list, label="loss", color="red", linestyle="-", linewidth=1)
plt.xlabel("validation iteration")
plt.ylabel("loss")
plt.title("loss curve")
plt.legend()
plt.show()

x_acc=[]
for i in range(len(tra_acc_list)):
    x_acc.append(i+1)

x=np.array(x_acc)
y1=np.array(tra_acc_list)
y2=np.array(val_acc_list)
max1=np.argmax(y1)
max2=np.argmax(y2)
plt.title('Accuracy of training and validation')
plt.xlabel('Epoch')
plt.ylabel('Acc(%)')
plt.plot(x, y1, label="Training")
plt.plot(x, y2, label="Validation")
plt.plot(1+max1, y1[max1], 'r-o')
plt.plot(1+max2, y2[max2], 'r-o')
show_point(max1, y1)
show_point(max2, y2)
plt.legend()
plt.show()
```

Then we can receive the loss curve and show it in the following picture:

<div align=center>
<img width="605" src="https://user-images.githubusercontent.com/20459298/233108330-9b671a37-c4c7-409f-a305-9a58e3b58a87.png"/><br>
<b>Figure 6: Loss curve</b>
</div>

Although the loss is fluctuating during the whole process, the main trend of this curve is in decreasing.

Then we plot the accuracy curve of training and validation data loader, which is shown as follow:

<div align=center>
<img width="605" src="https://user-images.githubusercontent.com/20459298/233108425-a9268ec2-1334-4643-acc8-bf81e4099003.png"/><br>
<b>Figure 7: Training and validation accuracy</b>
</div>

We can find that the training and validation accuracy are increasing at beginning and levelling off after about 20 epochs. In addition, the accuracy curve of training and validation dataset are separated at about 20 epochs, this is because of the influence of overfitting.

Then we test the accuracy on the test loader and get 92% accuracy, which is shown below:

```
def eval_model_test(model, testLoader):
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testLoader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print('Accuracy of test: %d %%' % (100 * correct / total))

eval_model_test(model, testloader)
```
```
Accuracy of test: 92 %
```