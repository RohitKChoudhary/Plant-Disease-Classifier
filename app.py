from fastai.vision.all import *
import gradio as gr
import json
import torch

# Load class names
with open('classes.json', 'r') as f:
    labels = json.load(f)

# Create a proper fastai learner with correct architecture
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
            "message": "Model is not confident. Ensure: 1) Clear leaf image, 2) Supported plant type, 3) Good lighting",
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

# Create Gradio interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🌿 Plant Disease Classifier")
    gr.Markdown("Upload a plant leaf image to identify diseases")
    
    gr.Markdown("""
    ⚠️ **Important:** This model recognizes only 38 specific plant diseases. 
    Check the supported list below before uploading.
    """)
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Plant Image")
            predict_btn = gr.Button("Analyze", variant="primary", size="lg")
        
        with gr.Column():
            output = gr.JSON(label="Results")
    
    # Info section
    with gr.Accordion("📚 Supported Plants & Diseases (38 Classes)", open=False):
        gr.Markdown("**This model can identify:**\n\n" + 
                   "\n".join([f"- {label}" for label in sorted(labels)]))
    
    # Tips section
    with gr.Accordion("💡 Tips for Best Results", open=False):
        gr.Markdown("""
        **For accurate predictions:**
        - Use clear, well-lit photos of leaves
        - Focus on diseased/affected areas
        - Avoid blurry or dark images
        - Ensure plant is from the supported list above
        - One plant per image works best
        
        **Note:** Images of unsupported plants will produce unreliable results.
        """)
    
    predict_btn.click(fn=predict, inputs=image_input, outputs=output)
    
    gr.Markdown("---")
    gr.Markdown("*Model trained on 70k+ images with 98.5% validation accuracy*")

demo.launch()