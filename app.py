from fastai.vision.all import *
import gradio as gr
import json

# Load class names
with open('classes.json', 'r') as f:
    labels = json.load(f)

# Build model architecture
model = resnet34(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, len(labels))  # 38 classes

# Load trained weights
model.load_state_dict(torch.load('model_weights.pth', map_location='cpu'))
model.eval()

# Image preprocessing
def preprocess(img):
    img = img.resize((224, 224))
    img = torch.tensor(np.array(img)).permute(2, 0, 1).float() / 255.0
    # Normalize with ImageNet stats
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = (img - mean) / std
    return img.unsqueeze(0)

def predict(img):
    img_tensor = preprocess(img)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1)[0]
    
    # Get top 3
    top3_probs, top3_idx = torch.topk(probs, 3)
    top3_labels = [labels[i] for i in top3_idx]
    
    confidence = float(top3_probs[0])
    confidence_gap = float(top3_probs[0] - top3_probs[1])
    
    if confidence < 0.7:
        return {
            "status": "⚠️ Low Confidence",
            "message": "Model is not confident. Ensure clear leaf image with good lighting.",
            "predictions": {label: f"{float(prob):.2%}" for label, prob in zip(top3_labels, top3_probs)}
        }
    elif confidence_gap < 0.2:
        return {
            "status": "⚠️ Uncertain",
            "message": "Multiple diseases detected with similar confidence.",
            "top_3": {label: f"{float(prob):.2%}" for label, prob in zip(top3_labels, top3_probs)}
        }
    else:
        return {
            "status": "✅ Confident Prediction",
            "result": top3_labels[0],
            "confidence": f"{confidence:.2%}",
            "top_3": {label: f"{float(prob):.2%}" for label, prob in zip(top3_labels, top3_probs)}
        }

# Gradio interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🌿 Plant Disease Classifier")
    gr.Markdown("Upload a plant leaf image to identify diseases")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Plant Image")
            predict_btn = gr.Button("Analyze", variant="primary", size="lg")
        with gr.Column():
            output = gr.JSON(label="Results")
    
    with gr.Accordion("📚 Supported Diseases (38 Classes)", open=False):
        gr.Markdown("**Recognized diseases:**\n\n" + 
                   "\n".join([f"- {label}" for label in sorted(labels)]))
    
    with gr.Accordion("💡 Tips", open=False):
        gr.Markdown("""
        - Use clear, well-lit leaf photos
        - Focus on diseased areas
        - Avoid blurry images
        - One plant per image
        """)
    
    predict_btn.click(fn=predict, inputs=image_input, outputs=output)
    
    gr.Markdown("*98.5% validation accuracy on 70k+ images*")

demo.launch()