from fastai.vision.all import *
import gradio as gr
import json

# Load class names
with open('classes.json', 'r') as f:
    labels = json.load(f)

# Build fastai learner (matches training structure)
dls = ImageDataLoaders.from_name_func(
    '.', 
    get_image_files('.'), 
    valid_pct=0.2,
    label_func=lambda x: labels[0],  # dummy
    item_tfms=Resize(224)
)

learn = vision_learner(dls, resnet34, n_out=len(labels))

# Load weights
learn.load('model_weights', with_opt=False)
learn.model.eval()

def predict(img):
    pred, pred_idx, probs = learn.predict(img)
    
    # Get top 3
    top3_probs, top3_idx = torch.topk(probs, 3)
    top3_labels = [labels[i] for i in top3_idx]
    
    confidence = float(top3_probs[0])
    confidence_gap = float(top3_probs[0] - top3_probs[1])
    
    if confidence < 0.7:
        return {
            "status": "⚠️ Low Confidence",
            "message": "Model not confident. Ensure clear leaf image.",
            "predictions": {label: f"{float(prob):.2%}" for label, prob in zip(top3_labels, top3_probs)}
        }
    elif confidence_gap < 0.2:
        return {
            "status": "⚠️ Uncertain",
            "message": "Multiple diseases with similar confidence.",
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
            image_input = gr.Image(type="pil", label="Upload Plant Image")
            predict_btn = gr.Button("Analyze", variant="primary")
        with gr.Column():
            output = gr.JSON(label="Results")
    
    with gr.Accordion("📚 Supported Diseases", open=False):
        gr.Markdown("\n".join([f"- {label}" for label in sorted(labels)]))
    
    predict_btn.click(fn=predict, inputs=image_input, outputs=output)
    
    gr.Markdown("*98.5% accuracy on 70k+ images*")

demo.launch()