import torch
from PIL import Image
from src.data import get_transforms
from src.model import build_model

def load_predictor(checkpoint_path='outputs/models/best.pt'):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(checkpoint_path,map_location=device,weights_only=False)
    model=build_model(False); model.load_state_dict(ck['model_state']); model.to(device).eval()
    classes=ck.get('classes',['fake','real'])
    def predict(image):
        if not isinstance(image,Image.Image): image=Image.open(image)
        image=image.convert('RGB'); x=get_transforms(False)(image).unsqueeze(0).to(device)
        with torch.no_grad(): probs=torch.softmax(model(x),1)[0].cpu().numpy()
        idx=int(probs.argmax()); return {'label':classes[idx],'confidence':float(probs[idx]),'probabilities':{classes[i]:float(probs[i]) for i in range(len(classes))}}
    return predict,model,device,classes
