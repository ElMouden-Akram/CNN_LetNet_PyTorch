import torch
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from model import LetNet
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
import numpy as np

import os


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch_size = 256

    # Load/Download the MNIST train and test dataset :
    train_dataset = MNIST(
        root = "./data/mnist", # where to save the dataset
        train = True,  # train set
        download = True,
        transform= ToTensor() # because by default the image are PIL datatype
    )
    test_dataset = MNIST(
        root = "./data/mnist", 
        train = False,  # test set
        download = False,
        transform= ToTensor() 
    )

    # DataLoader :
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    model = LetNet().to(device)

    optimiser = SGD(
        params = model.parameters(),
        lr =1e-1
    )

    loss_fct = CrossEntropyLoss()

    num_epochs = 100
    prev_acc = 0

    for epoch in range(num_epochs):
        model.train() # set the model in 'train' mode. And this is crutial for layers like nn.Dropout and nn.BatchNorm which behave differently during training vs evaluation
        
        for batch_idx, (train_x, train_label) in enumerate(train_loader): # for each epoch iterate on att batches
            x = train_x.to(device) # (batch_size, 1, 28, 28)
            y_true = train_label.to(device) # (batch_size)

            optimiser.zero_grad() # clear the gradients from previous step.
            y_hat = model(x) # Forward Pass: The data is passed through the neural network to get predictions.
            loss = loss_fct(y_hat, y_true)
            
            loss.backward() # Backward pass : Calculates the gradient of the loss with respect to every weight in the network.
            optimiser.step() # update the weights using the calculated gradient
            
            # print(f"Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.4f}")
            # break 
        # break
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")
        
        
        model.eval()
        all_correct_num = 0
        all_sample_num = 0
        for batch_idx, (test_x, test_label) in enumerate(test_loader):
            x = test_x.to(device)
            y_true = test_label.to(device)
            y_hat = model(x)
            y_hat = torch.argmax(y_hat.data, dim=-1)

            # Accuracy calculation:
            current_correct_num = y_hat == y_true
            all_correct_num += np.sum(current_correct_num.to('cpu').numpy(), axis=-1)
            all_sample_num += current_correct_num.shape[0]
        acc = all_correct_num / all_sample_num
        print('accuracy: {:.3f}'.format(acc), flush=True)

        if not os.path.isdir("models"):
            os.mkdir("models")

        # save only the best model:
        torch.save(model, 'models/mnist_{:.3f}.pkl'.format(acc))
        if abs(acc - prev_acc) < 1e-4:
            break
        prev_acc = acc
    print("Model finished training")




