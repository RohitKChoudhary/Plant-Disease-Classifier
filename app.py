from fastai.vision.all import *
import gradio as gr
import pathlib
import platform

# Fix Windows path issue
if platform.system() != 'Windows':
    temp = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath

# Load model - try/except for better error handling
try:
    learn = load_learner('plant_disease_FINAL.pkl', cpu=True)
except:
    learn = load_learner('plant_disease_FINAL.pkl')

# Restore path
if platform.system() != 'Windows':
    pathlib.PosixPath = temp

# Get all class names for documentation.
labels = learn.dls.vocab

def predict(img):
    pred, pred_idx, probs = learn.predict(img)
    
    # Get top 3 predictions
    top3_probs, top3_idx = torch.topk(probs, 3)
    top3_labels = [labels[i] for i in top3_idx]
    
    # Check confidence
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
            "result": str(pred),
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
        gr.Markdown(f"**This model can identify:**\n\n" + 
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