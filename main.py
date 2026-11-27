import io
import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File
from torchvision import transforms
import uvicorn
from PIL import Image

class EuroSat(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(
         nn.Conv2d(3, 32, 3, padding=1),
         nn.ReLU(inplace=True),
         nn.MaxPool2d(2),

         nn.Conv2d(32, 64, 3, padding=1),
         nn.ReLU(inplace=True),
         nn.MaxPool2d(2),

         nn.Conv2d(64, 64, 3, padding=1),
         nn.ReLU(inplace=True),
         nn.MaxPool2d(2)
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(64 * 8 * 8, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(128, 10)
    )

  def forward(self, y):
    y = self.first(y)
    y = self.second(y)
    return y

transforms = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

app = FastAPI()
model = EuroSat()
model.load_state_dict(torch.load('model.pth', map_location='cpu', weights_only=True))
classes = [
 'AnnualCrop',
 'Forest',
 'HerbaceousVegetation',
 'Highway',
 'Industrial',
 'Pasture',
 'PermanentCrop',
 'Residential',
 'River',
 'SeaLake']

@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    tensor = transforms(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor)
        prediction = outputs.argmax(dim=1).item()
    return {'prediction': classes[prediction], 'class_index': prediction}


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)




