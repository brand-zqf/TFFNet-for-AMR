import random
import argparse
import torch.nn as nn
import torch.optim as optim

from datetime import datetime
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.datasets import *
from model.tff_net import TFFNet
from utils.utils import precompute_swt_images


def parser_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', default=128, type=int)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--lr', type=float, default=1e-3, metavar='LR')
    parser.add_argument('--output-dir', default='./runs', help='path where to save, empty for no saving')
    return parser.parse_args()


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed(42)

import sys
import torch
from tqdm import tqdm


def train_one_epoch(model, device, train_loader, optimizer, criterion, epoch, writer):
    model.train()
    running_loss = 0.0
    running_corrects = 0

    for iq, swt, labels in tqdm(train_loader, file=sys.stdout, colour='WHITE', ncols=80):
        iq = iq.to(device)
        swt = swt.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(iq, swt)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = iq.size(0)
        running_loss += loss.item() * batch_size
        _, preds = torch.max(outputs, 1)
        running_corrects += torch.sum(preds == labels)

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = running_corrects.double() / len(train_loader.dataset)

    writer.add_scalar('training loss', epoch_loss, epoch)
    writer.add_scalar('training accuracy', epoch_acc, epoch)
    lr = optimizer.param_groups[0]['lr']
    print(f'epoch: {epoch}, train_loss: {epoch_loss:.4f}, train_acc: {epoch_acc:.4f}, lr: {lr:.6f}')


def validate_one_epoch(model, device, validate_loader, criterion, epoch, writer):
    model.eval()
    running_loss = 0.0
    running_corrects = 0

    with torch.no_grad():
        for iq, swt, labels in tqdm(validate_loader, file=sys.stdout, colour='CYAN', ncols=80):
            iq = iq.to(device)
            swt = swt.to(device)
            labels = labels.to(device)

            outputs = model(iq, swt)
            loss = criterion(outputs, labels)

            batch_size = iq.size(0)
            running_loss += loss.item() * batch_size
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels)

    epoch_loss = running_loss / len(validate_loader.dataset)
    epoch_acc = running_corrects.double() / len(validate_loader.dataset)

    writer.add_scalar('validation loss', epoch_loss, epoch)
    writer.add_scalar('validation accuracy', epoch_acc, epoch)
    print(f'epoch: {epoch}, valid_loss: {epoch_loss:.4f}, valid_acc: {epoch_acc:.4f}')

    return epoch_loss, epoch_acc


def test_model(model, test_loader, loss_function, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0

    with torch.no_grad():
        for iq, swt, labels in tqdm(test_loader, file=sys.stdout, colour='BLUE', ncols=80):
            iq = iq.to(device)
            swt = swt.to(device)
            labels = labels.to(device)

            outputs = model(iq, swt)
            loss = loss_function(outputs, labels)

            batch_size = iq.size(0)
            running_loss += loss.item() * batch_size
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels)

    test_loss = running_loss / len(test_loader.dataset)
    test_acc = running_corrects.double() / len(test_loader.dataset)

    print(f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}')
    return test_loss, test_acc


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    current_time = datetime.now().strftime('%b%d_%H-%M-%S')
    writer = SummaryWriter(log_dir=f'runs/CLDNN1D_2048/{current_time}')

    # dataset = RML2016Dataset('/home/xx/Workspace/datasets/RML2016.10a_dict.pkl')
    dataset = RML2018Dataset('/home/xx/Workspace/datasets/RML2018A(-20~18dB).hdf5')
    swt_np = precompute_swt_images(dataset.samples, wavelet="db4", J=6, save_path="rml2018_swt_db4_J6.npy")
    dataset = DualBranchDataset(dataset.samples, dataset.labels, swt_np)

    train_size = int(0.6 * len(dataset))
    val_size = int(0.2 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    validate_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, pin_memory=True)
    print(f"Using {len(train_dataset)} samples for training, "
          f"{len(val_dataset)} samples for validation, "
          f"{len(test_dataset)} samples for testing.")

    model = TFFNet()
    model.to(device)

    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)

    best_acc = 0.0
    best_model_path = None

    for epoch in range(args.epochs):
        lr = optimizer.param_groups[0]['lr']
        if lr <= 1.0e-5:
            break
        train_one_epoch(model, device, train_loader, optimizer, loss_function, epoch, writer)
        epoch_loss, epoch_acc = validate_one_epoch(model, device, validate_loader, loss_function, epoch, writer)
        scheduler.step(epoch_loss)

        if epoch_acc > best_acc:
            best_acc = epoch_acc
            print(f'Find better model in epoch {epoch}, saving model.best_acc {best_acc:.4f}')
            best_model_path = f'{args.output_dir}/epoch_{epoch}_{(100 * best_acc):>0.2f}%.pth'
            torch.save(model.state_dict(), best_model_path)

    writer.close()
    print("Training finished. Testing on test set...")
    model.load_state_dict(torch.load(best_model_path))
    test_model(model, test_loader, loss_function, device)
    print('Testing Finished')


if __name__ == '__main__':
    main(parser_opt())
