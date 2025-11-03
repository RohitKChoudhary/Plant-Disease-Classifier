from fastai.vision.all import *
import gradio as gr
import json
import torch

# Load class names
with open('classes.json', 'r') as f:
    labels = json.load(f)

# Create a proper fastai learner with correct architecture
# We need to match exactly how it was trained
class DummyDataset:
    def __init__(self):
        self.vocab = labels
        self.c = len(labels)

# Build the model the fastai way
arch = resnet34
body = create_body(arch())
nf = num_features_model(body)
head = create_head(nf, len(labels))
model = nn.Sequential(body, head)

# Load weights
state_dict = torch.load('model_weights.pth', map_location='cpu')
model.load_state_dict(state_dict)
model.eval()

# Preprocessing
def preprocess_image(img):
    img = img.convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img).astype(np.float32) / 255.0
    
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_array = (img_array - mean) / std
    
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0).float()
    return img_tensor

def predict(img):
    img_tensor = preprocess_image(img)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output[0], dim=0)
    
    top3_probs, top3_idx = torch.topk(probs, 3)
    top3_labels = [labels[i] for i in top3_idx]
    
    confidence = float(top3_probs[0])
    confidence_gap = float(top3_probs[0] - top3_probs[1])
    
    if confidence < 0.7:
        return {
            "status": "⚠️ Low Confidence",
            "message": "Model not confident.",
            "predictions": {label: f"{float(prob):.2%}" for label, prob in zip(top3_labels, top3_probs)}
        }
    elif confidence_gap < 0.2:
        return {
            "status": "⚠️ Uncertain", 
            "message": "Multiple diseases similar.",
            "top_3": {label: f"{float(prob):.2%}" for label, prob in zip(top3_labels, top3_probs)}
        }
    else:
        return {
            "status": "✅ Confident",
            "result": top3_labels[0],
            "confidence": f"{confidence:.2%}",
            "top_3": {label: f"{float(prob):.2%}" for label, prob in zip(top3_labels, top3_probs)}
        }

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🌿 Plant Disease Classifier")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil")
            predict_btn = gr.Button("Analyze", variant="primary")
        with gr.Column():
            output = gr.JSON(label="Results")
    
    with gr.Accordion("📚 Diseases", open=False):
        gr.Markdown("\n".join([f"- {l}" for l in sorted(labels)]))
    
    predict_btn.click(predict, image_input, output)
    
    gr.Markdown("*98.5% accuracy*")

demo.launch()