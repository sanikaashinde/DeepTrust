import argparse, random
import numpy as np
import torch
from torch import nn
from pathlib import Path
from src.data import make_loader
from src.model import build_model
from config.settings import MODEL_DIR

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/raw/images'); p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=8); p.add_argument('--lr',type=float,default=1e-4)
    args=p.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader,train_ds=make_loader(args.data,'train',args.batch_size,True)
    val_loader,val_ds=make_loader(args.data,'val',args.batch_size,False)
    if train_ds.classes != val_ds.classes: raise ValueError('Train and val class folders differ')
    model=build_model(True).to(device)
    criterion=nn.CrossEntropyLoss(); optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    MODEL_DIR.mkdir(parents=True,exist_ok=True); best=float('inf')
    for epoch in range(1,args.epochs+1):
        model.train(); total=0; correct=0; loss_sum=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                logits=model(x); loss=criterion(logits,y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            loss_sum+=loss.item()*y.size(0); correct+=(logits.argmax(1)==y).sum().item(); total+=y.size(0)
        model.eval(); vloss=0; vtotal=0
        with torch.no_grad():
            for x,y in val_loader:
                x,y=x.to(device),y.to(device); logits=model(x); loss=criterion(logits,y)
                vloss+=loss.item()*y.size(0); vtotal+=y.size(0)
        train_loss=loss_sum/max(total,1); val_loss=vloss/max(vtotal,1)
        print(f'Epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} train_acc={correct/max(total,1):.3f} val_loss={val_loss:.4f}')
        if val_loss<best:
            best=val_loss
            torch.save({'model_state':model.state_dict(),'classes':train_ds.classes,'image_size':224,'val_loss':best},MODEL_DIR/'best.pt')
            print('Saved best checkpoint:',MODEL_DIR/'best.pt')
    print('Training finished. Best validation loss:',best)
if __name__=='__main__': main()
