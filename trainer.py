import os
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from metrics import RMSE_MAE_MAPE, MAE
import numpy as np
import datetime

class Trainer:
    def __init__(self, model, scaler, loaders, optimizer, logger=None, scheduler=None, device=None, checkpoint='default.pth'):

        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = model.to(self.device)
        self.scaler = scaler
        self.train_loader, self.val_loader, self.test_loader = loaders
        
        self.criterion = MaskedMAELoss() # torch.nn.HuberLoss()  MaskedMAELoss()
        self.optimizer = optimizer
        self.logger = logger
        self.scheduler = scheduler
        self.checkpoint = checkpoint

        
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        step = 0
        num_batch = len(self.train_loader)
        for batch in self.train_loader:
            x, y = batch # (B, L, M, D)
            x = x.to(self.device)
            y = y.to(self.device)[...,:1]
            out = self.model(x)
            out = self.scaler.inverse_transform(out)

            self.optimizer.zero_grad()

            loss = self.criterion(out, y)
            self.logger.add_scalar('Step/Loss(train)', loss.item(), epoch * num_batch + step)
            self.logger.add_scalar(f'Step/LR', self.optimizer.param_groups[0]['lr'], epoch * num_batch + step)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            step += 1

        self.logger.add_scalar('Epoch/Loss(train)', total_loss / num_batch, epoch)
        return total_loss / num_batch
    
    @torch.no_grad()
    def evaluate(self, epoch, type='val'):
        self.model.eval()

        total_loss = 0
        step = 0
        
        ys = []
        outs = []

        if type == 'test': loader = self.test_loader
        else: loader = self.val_loader

        num_batch = len(loader)
        for batch in loader:
            x, y = batch # (B, L, M, D)
            x = x.to(self.device)
            y = y.to(self.device)[...,:1]
            out = self.model(x)
            out = self.scaler.inverse_transform(out)

            ys.append(y)
            outs.append(out)

            loss = self.criterion(out, y)
            self.logger.add_scalar(f'Step/Loss({type})', loss.item(), epoch * num_batch + step)
            
            total_loss += loss.item()
            step += 1

        ys = torch.cat(ys, dim=0)
        outs = torch.cat(outs, dim=0)
        mae = MAE(ys.cpu().numpy(), outs.cpu().numpy())
        self.logger.add_scalar(f'Epoch/Loss({type})', total_loss / num_batch, epoch)
        self.logger.add_scalar(f'Epoch/MAE({type})', mae, epoch)
        # self.logger.add_scalar(f'Epoch/MAPE({type})', mape, epoch)
        # self.logger.add_scalar(f'Epoch/RMSE({type})', rmse, epoch)

        return total_loss / num_batch
    
    def save_checkpoint(self, checkpoint, filename):
        if not os.path.exists('checkpoints'):
            os.makedirs('checkpoints')
        filepath = os.path.join('checkpoints', filename)
        torch.save(checkpoint, filepath)
    
    def load_checkpoint(self, filename):
        checkpoint = torch.load(f'./checkpoints/{filename}')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return checkpoint['epoch'], checkpoint['loss']


    def train(self, epochs=200, early_stopping=20, verbose=True, checkpoint=None):
        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0
        
        # train_losses = []
        # val_losses = []
        # test_losses = []
        
        if checkpoint is not None:
            best_epoch, best_val_loss = self.load_checkpoint(checkpoint)
            
        for epoch in range(epochs):

            loss = self.train_epoch(epoch)
            # train_losses.append(loss)
            
            # evaluate
            val_loss = self.evaluate(epoch, 'val')
            test_loss = self.evaluate(epoch, 'test')
            
            # val_losses.append(val_loss)
            # test_losses.append(test_loss)
            
            # learning rate
            if self.scheduler is not None:
                self.scheduler.step()
            
            # early stop
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0

                checkpoint = {
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'epoch': best_epoch,
                    'loss': best_val_loss,
                }
                self.save_checkpoint(checkpoint, self.checkpoint)

            else:
                patience_counter += 1
                
            if patience_counter >= early_stopping:
                print(f'Early stopping at epoch {epoch}.')
                break
            
            print(f'{datetime.datetime.now()}: Epoch {epoch:03d}, Loss: {loss:.4f}, '
                    f'Val Loss: {val_loss:.4f}, Test Loss: {test_loss:.4f}')
    
    @torch.no_grad()
    def test(self, loader):
        # loading model
        self.load_checkpoint(self.checkpoint)
        self.model.eval()

        ys = []
        outs = []
        for batch in loader:
            x, y = batch # (B, L, M, D)
            x = x.to(self.device)
            y = y.to(self.device)[...,:1]
            out = self.model(x)
            out = self.scaler.inverse_transform(out)

            ys.append(y)
            outs.append(out)

        ys = torch.cat(ys, dim=0).cpu().numpy()
        outs = torch.cat(outs, dim=0).cpu().numpy()
        for i in range(ys.shape[1]):
            rmse, mae, mape = RMSE_MAE_MAPE(ys[:,i,:,:], outs[:,i,:,:])
            print('Step@{}: MAE: {}, RMSE: {}, MAPE: {}'.format(i+1, mae, rmse, mape))
        rmse, mae, mape = RMSE_MAE_MAPE(ys, outs)
        print('Avg. : MAE: {}, RMSE: {}, MAPE: {}'.format(mae, rmse, mape))
        return ys, outs
        
        
def masked_mae_loss(preds, labels, null_val=0.0):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels != null_val
    mask = mask.float()
    mask /= torch.mean((mask))
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(preds - labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


class MaskedMAELoss:
    def _get_name(self):
        return self.__class__.__name__

    def __call__(self, preds, labels, null_val=0.0):
        return masked_mae_loss(preds, labels, null_val)
