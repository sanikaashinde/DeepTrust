import argparse, torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from src.data import make_loader
from src.model import build_model
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/raw/images'); p.add_argument('--checkpoint',default='outputs/models/best.pt'); p.add_argument('--batch-size',type=int,default=8); args=p.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); loader,ds=make_loader(args.data,'test',args.batch_size,False)
    ck=torch.load(args.checkpoint,map_location=device,weights_only=False); model=build_model(False); model.load_state_dict(ck['model_state']); model.to(device).eval()
    ytrue=[]; pred=[]; prob=[]
    with torch.no_grad():
        for x,y in loader:
            logits=model(x.to(device)); p1=torch.softmax(logits,1)[:,1].cpu().numpy(); pr=logits.argmax(1).cpu().numpy()
            ytrue.extend(y.numpy()); pred.extend(pr); prob.extend(p1)
    print('Classes (index mapping):',ds.classes); print(classification_report(ytrue,pred,target_names=ds.classes,zero_division=0)); print('Accuracy:',accuracy_score(ytrue,pred))
    try: print('ROC-AUC (class index 1):',roc_auc_score(ytrue,prob))
    except ValueError as e: print('ROC-AUC unavailable:',e)
    cm=confusion_matrix(ytrue,pred); Path('outputs/plots').mkdir(parents=True,exist_ok=True)
    plt.figure(); plt.imshow(cm); plt.title('Test Confusion Matrix'); plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.xticks(range(len(ds.classes)),ds.classes); plt.yticks(range(len(ds.classes)),ds.classes); plt.colorbar(); plt.tight_layout(); plt.savefig('outputs/plots/confusion_matrix.png',dpi=160); plt.close()
if __name__=='__main__': main()
