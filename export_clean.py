from fastai.vision.all import *

# Path to your dataset (same as training)
path = Path(r'D:\archive\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)')

# Simple datablock for inference (NO augmentations)
dblock = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_items=get_image_files,
    splitter=GrandparentSplitter(train_name='train', valid_name='valid'),
    get_y=parent_label,
    item_tfms=Resize(224)
    # NO batch_tfms!
)

dls = dblock.dataloaders(path, bs=32, num_workers=0)

# Create learner
learn = vision_learner(dls=dls, arch=resnet34, metrics=error_rate)

# Load your trained weights
learn.load('plant-disease-classifier-stage1')

# Export clean
learn.export('plant_disease_model_clean.pkl')

print("✓ Clean model exported!")