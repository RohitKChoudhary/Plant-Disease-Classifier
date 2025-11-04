# 🌿 Plant Disease Classifier

Deep learning model for identifying 38 plant diseases from leaf images using ResNet34 and transfer learning.

## 🎯 Live Demo

**Try it here:** [HuggingFace Space](https://huggingface.co/spaces/RohitKchoudhary/Plant_Disease_Classifier)

## 📊 Performance

- **Validation Accuracy:** 98.5%
- **Training Dataset:** 70,000+ images
- **Classes:** 38 plant diseases
- **Architecture:** ResNet34 (pretrained on ImageNet)

## 🚀 Features

- Real-time disease classification
- Confidence scoring with uncertainty handling
- Top-3 predictions for ambiguous cases
- Clean, user-friendly web interface
- Production-ready deployment

## 🛠️ Tech Stack

- **Deep Learning:** PyTorch, FastAI
- **Deployment:** Gradio, HuggingFace Spaces
- **Model:** ResNet34 with custom head
- **Language:** Python 3.10

## 📁 Project Structure
```
Plant_Disease_Classifier/
├── app.py                    # Gradio web interface
├── model_weights.pth         # Trained model weights (not in repo)
├── classes.json              # List of 38 disease classes
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── .gitignore               # Git ignore rules
└── training/                # Training scripts (local only)
    ├── Model_1_plant_disease.py
    └── export_weights.py
```

## 🔧 Installation & Usage

### Online (Recommended)

Visit the [live demo](your-link) and upload a leaf image.

### Local Setup

**1. Clone the repository**
```bash
git clone https://github.com/RohitKChoudhary/Plant-Disease-Classifier.git
cd Plant-Disease-Classifier
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download model weights**

Download `model_weights.pth` from [here](link) and place in project root.

**4. Run the app**
```bash
python app.py
```

**5. Open in browser**

Navigate to `http://localhost:7860`

## 🏗️ Model Architecture
```
ResNet34 Body (pretrained on ImageNet)
    ↓
AdaptiveConcatPool2d
    ↓
Flatten
    ↓
BatchNorm1d → Dropout → Linear → ReLU
    ↓
BatchNorm1d → Dropout → Linear (38 classes)
    ↓
Softmax (for probabilities)
```

## 📸 Preprocessing Pipeline

1. Convert to RGB (if not already)
2. Resize to 224×224 pixels
3. Normalize pixel values to [0, 1]
4. Apply ImageNet statistics (Mean: [0.485, 0.456, 0.406], Std: [0.229, 0.224, 0.225])
5. Convert to PyTorch tensor (C, H, W) format

## 🎯 Confidence Handling

The model implements three confidence levels:

| Confidence | Gap | Behavior |
|------------|-----|----------|
| > 70% | > 20% | ✅ Display top prediction |
| < 70% | Any | ⚠️ Low confidence warning |
| Any | < 20% | ⚠️ Show top 3 predictions |

This prevents overconfident wrong predictions and guides users to provide better images.

## 📚 Supported Diseases (38 Classes)

<details>
<summary>Click to expand full list</summary>

**Apple (4 classes)**
- Apple Scab
- Black Rot
- Cedar Apple Rust
- Healthy

**Blueberry (1 class)**
- Healthy

**Cherry (2 classes)**
- Powdery Mildew
- Healthy

**Corn (4 classes)**
- Gray Leaf Spot
- Common Rust
- Northern Leaf Blight
- Healthy

**Grape (4 classes)**
- Black Rot
- Esca (Black Measles)
- Leaf Blight
- Healthy

**Orange (1 class)**
- Huanglongbing (Citrus Greening)

**Peach (2 classes)**
- Bacterial Spot
- Healthy

**Pepper (2 classes)**
- Bacterial Spot
- Healthy

**Potato (3 classes)**
- Early Blight
- Late Blight
- Healthy

**Raspberry (1 class)**
- Healthy

**Soybean (1 class)**
- Healthy

**Squash (1 class)**
- Powdery Mildew

**Strawberry (2 classes)**
- Leaf Scorch
- Healthy

**Tomato (10 classes)**
- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites
- Target Spot
- Mosaic Virus
- Yellow Leaf Curl Virus
- Healthy

</details>

## 🔬 Technical Decisions

### Why Not `.pkl` Files?

Initially used FastAI's `.export()` which creates pickle files, but encountered deployment issues:

**Problems with pickle:**
- Environment-dependent (breaks across Python/library versions)
- Contains serialized transforms and custom objects
- `ModuleNotFoundError` in different environments
- Difficult to debug

**Solution: Separate Weights + Architecture**
- Save only numerical weights as `.pth`
- Rebuild architecture in deployment code
- Version-independent and portable
- Industry standard for production ML

### Version Matching

Critical to match training and deployment environments:
```
Training: FastAI 2.8.5, PyTorch 2.7.1
Deployment: Must match training versions
NumPy: <2 for compatibility
```

## 💡 What I Learned

**Technical Skills:**
- Production ML deployment patterns
- Model serialization best practices
- FastAI/PyTorch architecture internals
- Debugging deployment issues across environments
- Transfer learning and fine-tuning
- Image preprocessing pipelines
- Confidence calibration

**Tools & Frameworks:**
- PyTorch model loading/saving
- FastAI vision_learner architecture
- Gradio for ML interfaces
- HuggingFace Spaces deployment
- Version management


## 📊 Training Details

**Dataset:** PlantVillage Dataset (70,000+ images)

**Training Setup:**
- Architecture: ResNet34 (pretrained on ImageNet)
- Epochs: 10 (fine-tuning)
- Learning rate: 3e-3
- Batch size: 32
- Optimizer: Adam
- Loss: Cross-entropy
- Training time: ~3 hours

**Augmentations:**
- Rotation: ±20°
- Scaling: 0.5-1.0x
- Lighting adjustments
- Perspective warping

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -m 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Open a Pull Request

## 📝 License

MIT License - feel free to use for learning or projects.

## 🙏 Acknowledgments

- **Dataset:** PlantVillage Dataset creators
- **Framework:** FastAI team
- **Pretrained Model:** PyTorch's ImageNet-pretrained ResNet34
- **Deployment:** HuggingFace for free hosting
- **Learning:** Fast.ai course by Jeremy Howard

## 📧 Contact

**Rohit Choudhary**
- GitHub: [RohitKChoudhary](https://github.com/RohitKChoudhary)
- LinkedIn: [Rohit Kumar](https://www.linkedin.com/in/rohit-kumar-49a1a9331)
- HuggingFace: [RohitKchoudhary/Plant_Disease_Classifier](https://huggingface.co/spaces/RohitKchoudhary/Plant_Disease_Classifier)

---

⭐ Star this repo if you found it helpful!

**Last Updated:** November 2025