# importing the libraries
import numpy as np

# for creating validation set
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.nn import Linear, ReLU, CrossEntropyLoss, Sequential, Conv2d, MaxPool2d, Module, Softmax, BatchNorm2d, Dropout, MSELoss
from torch.optim import Adam, SGD
from torch.utils.data import Dataset, DataLoader


class fos_net(nn.Module):

    def __init__(self, num_classes=10):
        super(fos_net, self).__init__()
        self.conv1 = nn.Conv3d(in_channels=1, out_channels=12, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 =  nn.Conv3d(in_channels=12, out_channels=24, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool3d(kernel_size=4)
        self.conv3 = nn.Conv3d(in_channels=24, out_channels=48, kernel_size=3, stride=1, padding=1)
        self.relu3 = nn.ReLU()
        self.conv4 = nn.Conv3d(in_channels=48, out_channels=24, kernel_size=3, stride=1, padding=1)
        self.relu4 = nn.ReLU()

        # fix the sizes
        self.fc1 = nn.Linear(in_features= 48, out_features=10)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Linear(in_features = 10, out_features = num_classes)


    def forward(self, input):
        output = self.conv1(input)
        output = self.relu1(output)
        output = self.pool(output)
        output = self.conv2(output)
        output = self.relu2(output)
        output = self.pool(output)
        output = self.conv3(output)
        output = self.relu3(output)
        output = self.pool(output)
        output = output.reshape(output.size(0),-1)

        print(output.size)
        output = self.fc1(output)
        output = self.act1(output)
        output = self.fc2(output)

        return output



class PrepareData(Dataset):
    def __init__(self, X, y, scale_X=False):
        if not torch.is_tensor(X):
            self.X = torch.from_numpy(X).float()
        if not torch.is_tensor(y):
            self.y = torch.from_numpy(y)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]



def train(epoch, loader, loss_list, model, optimizer, criterion):
    model.train()
    tr_loss = 0
    for i, (inputs,targets) in enumerate(loader):
        if torch.cuda.is_available():
            inputs = inputs.cuda()
            targets = targets.cuda()
        # clearing the Gradients of the model parameters
        optimizer.zero_grad()
        # prediction for trainingset
        output_train = model(inputs)
        # computing the training loss
        # targets = targets.unsqueeze(1)
        loss_train = criterion(output_train, targets)
        tr_loss = tr_loss + loss_train
        # computing the updated weights of all the model parameters
        loss_train.backward()
        optimizer.step()
    loss_list.append(tr_loss)
    if epoch%5 == 0:
        # printing the train loss
        print('Epoch : ',epoch+1, '\t', 'loss :', tr_loss)
        torch.save({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
        }, '/Users/tannerwatts/Desktop/SerotoninNetworks/data/fos_prediction/checkpoint.pth.tar')



def evaluate(loader, model):
    batch_accuracies = []
    model.eval()
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(loader):
            if torch.cuda.is_available():
                inputs = inputs.cuda()
                targets = targets.cuda()
            # predictions
            # targets = torch.unsqueeze(targets, 1)
            out = model(inputs)
            out = torch.argmax(out, dim=1)
            acc = torch.sum(out == targets) / targets.shape[0]
            batch_accuracies.append(acc.item())
    return(np.mean(batch_accuracies))





def main():
    '''
    This method will import the .csv file from data and then call...
    :return:
    '''

    # file imports
    # change these paths!
    with open("/Users/tannerwatts/Desktop/SerotoninNetworks/data/fos_prediction/Xall.csv") as file_name:
        Xall = np.loadtxt(file_name, delimiter=",")
    with open("/Users/tannerwatts/Desktop/SerotoninNetworks/data/fos_prediction/dims.csv") as file_name:
        dims = np.loadtxt(file_name, delimiter=",")
        dims = dims.astype(int)
    with open("/Users/tannerwatts/Desktop/SerotoninNetworks/data/fos_prediction/drugs.csv") as file_name:
        y = np.loadtxt(file_name, delimiter=",")
        y = y.astype(int)
        y = y - 1

    # put the tensor in the right shape
    Xtensor = np.reshape(Xall, np.append((np.shape(Xall)[0], 1), dims), order='F')
    train_x, val_x, train_y, val_y = train_test_split(Xtensor, y, test_size=0.1)

    train_ds = PrepareData(train_x, y=train_y)
    val_ds = PrepareData(val_x, y=val_y)

    batch_size = 32
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=True)

    # defining the model
    model = fos_net()
    print(model)
    # defining the optimizer
    optimizer = Adam(model.parameters(), lr=0.0005)
    # defining the loss function
    criterion = CrossEntropyLoss()
    # checking if GPU is available
    if torch.cuda.is_available():
        model = model.cuda()
        criterion = criterion.cuda()

    # call train
    train_losses = []
    n_epochs = 3
    # train loop
    for epoch in range(n_epochs):
        train(epoch,train_loader, train_losses, model, optimizer, criterion)

    print(evaluate(train_loader, model))
    print(evaluate(val_loader, model))


if __name__ == '__main__':
    main()
