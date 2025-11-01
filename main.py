import argparse
from prepare import *
from modules.STCamba import STCamba, CambaConfig
from trainer import Trainer
from torch.utils.tensorboard import SummaryWriter
import random
import os    

parser = argparse.ArgumentParser(description='Train & Test ST-Camba for traffic forecasting')

parser.add_argument('-dataset', type=str, default='PEMS04', help='which dataset to run. [options: PEMS04, PEMS07, PEMS08, PEMS-BAY, METR-LA]')
parser.add_argument('-model', type=str, default='STCamba', help='which model to train & test. [options: STCamba]')
parser.add_argument('-log_tag', type=str, default='train', help='name of logger’s dir.')
parser.add_argument('-seq_len', type=int, default=12, help='number of input sequense lengths.')
parser.add_argument('-seed', type=int, default=42, help='random seed')

args = parser.parse_args()

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(args.seed)

print("\nRandom seed =", args.seed)

print("\nPreparing train/test data...")

train_loader, val_loader, test_loader, Gdata, scaler = PrepareDataset(
                                                            args.dataset, 
                                                            batch_size=64, 
                                                            seq_len=args.seq_len,
                                                            pred_len=args.seq_len,
                                                            train_propotion=0.7,
                                                            valid_propotion=0.1,
                                                    )

logger = SummaryWriter(log_dir=f'./logs/{args.dataset}/{args.model}_{args.log_tag}')


if args.model == 'STCamba':
    config = CambaConfig(
        num_nodes=Gdata.num_nodes,
        seq_len=args.seq_len,
        d_model=72,
        in_dim=24,
        ada_emb_d=72,
        steps_per_day=288,
        tod_emb_d=24,
        days_per_week=7,
        dow_emb_d=24,
        num_heads=1,
        d_state=4,
        dropout=0.1,
        use_spetral=False,
        n_layers=1,
        adj=Gdata.adj,
        eigenvectors=Gdata.eigenvectors,
        eigenvalues=Gdata.eigenvalues,
        norm_lap=Gdata.L,
    )
    model = STCamba(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=3e-4)
    trainer =  Trainer( model, 
                        scaler,
                        (train_loader, val_loader, test_loader),
                        optimizer=optimizer,
                        logger=logger,
                        scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 50, 90], gamma=0.5),
                        device=torch.device('cuda:2'),
                        checkpoint='checkpoint_stcamba_pems04.pth',
    )
    print("\nTraining STCamba model...")
    trainer.train(epochs=200, early_stopping=20)
    
    print("\nTesting STCamba model...")
    ys, outs = trainer.test(test_loader)

else:
    print("\nNo model...")
