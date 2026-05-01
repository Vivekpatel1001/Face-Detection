from PIL import Image
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

img_path = 'data/test_images/angelina_jolie/1.jpg'
print('Loading image:', img_path)
img = Image.open(img_path).convert('RGB')

# Setup MTCNN and resnet
mtcnn = MTCNN(select_largest=False)
resnet = InceptionResnetV1(pretrained=None).eval()

# Detect and crop face
img_cropped = mtcnn(img)
if img_cropped is None:
    print('No face detected')
else:
    print('Cropped tensor shape:', img_cropped.shape)
    # Add batch dim and run through resnet
    with torch.no_grad():
        emb = resnet(img_cropped.unsqueeze(0))
    print('Embedding shape:', emb.shape)
    print('Embedding (first 5):', emb[0][:5].tolist())
