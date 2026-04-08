## so I changed 2 places to let it train for 30 more epochs
# I commented out this line
# CRITICAL: Comment this out to reset the LR cycle
    # scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

# then I changed this
# Section 1: CONFIGURATION
# BATCH_SIZE = 256
# LR = 5e-4       # Resetting to a "Fine-tuning" speed (half of your original 1e-3)
# EPOCHS = 60     # Total epochs (30 original + 30 new)
# WARMUP_EPOCHS = 2 # Shorten warmup since the model is already trained


import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
import pandas as pd
import numpy as np
import timm
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from tqdm import tqdm
from huggingface_hub import login



load_dotenv() # This looks for the .env file locally

# Get token from environment variable
hf_token = os.getenv("HF_TOKEN")
login(token=hf_token)


# ==========================================
# 1. CONFIGURATION
# ==========================================
BASE_DIR = '../data/birdclef-data'
BATCH_SIZE = 256
EPOCHS = 60
WARMUP_EPOCHS = 2 # shorten the warmup since the model is already trained
LR = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')







# ==========================================
# 2. DATASET & MODEL DEFINITIONS
# ==========================================
class BirdCLEFDataset(Dataset):
    def __init__(self, df, audio_dir, classes, is_train=True):
        self.df = df.reset_index(drop=True)
        self.audio_dir = audio_dir
        self.is_train = is_train
        self.classes = classes
        self.label_to_id = {label: i for i, label in enumerate(self.classes)}
        
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=32000, 
            n_mels=128, 
            n_fft=2048,    # Add this: increases frequency resolution
            hop_length=512, 
            f_max=16000
        )
        self.db_transform = torchaudio.transforms.AmplitudeToDB(top_db=80)

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filepath = os.path.join(self.audio_dir, row['filename'])
        
        try:
            waveform, sr = torchaudio.load(filepath)
        except:
            waveform = torch.zeros(1, 32000 * 5) # Fallback 5 sec silence
            
        # Ensure 5-second chunk (Simplified for brevity)
        target_len = 32000 * 5
        if waveform.shape[1] > target_len:
            start = torch.randint(0, waveform.shape[1] - target_len, (1,)).item() if self.is_train else 0
            waveform = waveform[:, start:start + target_len]
        else:
            waveform = torch.nn.functional.pad(waveform, (0, target_len - waveform.shape[1]))

        
        
        # Add White Noise 50% of the time during training ---
        if self.is_train and torch.rand(1).item() < 0.5:
            # 0.005 is a subtle noise level; enough to act as grit
            noise = torch.randn_like(waveform) * 0.005 
            waveform = waveform + noise

        mel = self.db_transform(self.mel_transform(waveform))
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)


        mel = mel.expand(3, -1, -1) # Convert to 3 channels for CNN
        
        label = self.label_to_id.get(row['primary_label'], 0)
        return mel, torch.tensor(label, dtype=torch.long)

class BirdCLEFModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model('efficientnet_b0', pretrained=True, in_chans=3, num_classes=num_classes)
    def forward(self, x): return self.backbone(x)








# ==========================================
# 3. PIPELINE SETUP
# ==========================================
print("Setting up pipeline...")
df = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'))
taxonomy_df = pd.read_csv(os.path.join(BASE_DIR, 'taxonomy.csv'))
unique_classes = sorted(taxonomy_df['primary_label'].unique())
num_classes = len(unique_classes)

# Train/Val Split (Stratified to ensure rare birds are in both sets)
# train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['primary_label'], random_state=42)

### since the dataset is very imbalance, we will need another measure# 1. Identify classes with only 1 sample
class_counts = df['primary_label'].value_counts()
singletons = class_counts[class_counts == 1].index.tolist()

# 2. Separate the singletons from the rest of the data
df_singletons = df[df['primary_label'].isin(singletons)]
df_rest = df[~df['primary_label'].isin(singletons)]

# 3. Perform stratified split ONLY on classes with 2 or more samples
train_rest, val_df = train_test_split(
    df_rest, test_size=0.2, stratify=df_rest['primary_label'], random_state=42
)

# 4. Add the singletons back into the training set
train_df = pd.concat([train_rest, df_singletons]).sample(frac=1).reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

print(f"Train size: {len(train_df)} | Val size: {len(val_df)}")


train_loader = DataLoader(
    BirdCLEFDataset(train_df, os.path.join(BASE_DIR, 'train_audio'), unique_classes, is_train=True),
    batch_size=256, 
    shuffle=True, 
    num_workers=16,      # Optimized for your 16-core CPU
    pin_memory=True,
    prefetch_factor=2    # Keep the GPU fed
)
val_loader = DataLoader(
    BirdCLEFDataset(val_df, os.path.join(BASE_DIR, 'train_audio'), unique_classes, is_train=False),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=12, pin_memory=True
)

model = BirdCLEFModel(num_classes=num_classes).to(DEVICE)
# label smoothing for preventing model from aiming for a perfect 1.0 for a correct bird and hard 0 for others
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

scheduler = SequentialLR(optimizer, schedulers=[
    LinearLR(optimizer, start_factor=0.01, total_iters=WARMUP_EPOCHS),
    CosineAnnealingLR(optimizer, T_max=(EPOCHS - WARMUP_EPOCHS), eta_min=1e-6)
], milestones=[WARMUP_EPOCHS])

scaler = torch.amp.GradScaler('cuda')








# ==========================================
# 4. TRAINING & VALIDATION LOOP
# ==========================================
best_val_f1 = 0.0

# --- RESUME FROM CHECKPOINT IF IT EXISTS ---
START_EPOCH = 0
checkpoint_path = 'checkpoint.pth'

if os.path.exists(checkpoint_path):
    print(f"Found checkpoint! Resuming training...")
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


    ########### COMMENT this out to continue the training for 30 more epochs to see if F1 gets better
    # Safely load the scheduler to avoid the warning, or skip it and let it restart if problematic
    # try:
    #     scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    # except Exception as e:
    #     print(f"Could not load scheduler state: {e}. Starting fresh.")
        
    START_EPOCH = checkpoint['epoch']
    best_val_f1 = checkpoint['best_val_f1']
    print(f"Resuming from Epoch {START_EPOCH}")

for epoch in range(START_EPOCH, EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS} [LR: {scheduler.get_last_lr()[0]:.2e}]")
    
    alpha = 0.4  # Mixup parameter
    
    # --- TRAINING PHASE ---
    model.train()
    train_loss = 0.0
    pbar = tqdm(train_loader, desc="Training")

    for inputs, labels in pbar:
        inputs, labels = inputs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        
        # Mixup Logic
        if np.random.rand() < 0.5:
            lam = np.random.beta(alpha, alpha)
            batch_size = inputs.size(0)
            index = torch.randperm(batch_size).to(DEVICE)
            mixed_inputs = lam * inputs + (1 - lam) * inputs[index]
            
            with torch.amp.autocast('cuda'):
                outputs = model(mixed_inputs)
                loss = lam * criterion(outputs, labels) + (1 - lam) * criterion(outputs, labels[index])
        else:
            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        train_loss += loss.item()
        pbar.set_postfix({'loss': f"{train_loss / (pbar.n + 1):.4f}"})

    # ========================================================
    # --- VALIDATION PHASE (MOVED OUTSIDE THE BATCH LOOP) ---
    # ========================================================
    model.eval()
    val_loss = 0.0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        pbar_val = tqdm(val_loader, desc="Validation")
        for inputs, labels in pbar_val:
            inputs, labels = inputs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            
            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
            val_loss += loss.item()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    val_loss /= len(val_loader)
    val_acc = accuracy_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds, average='macro') 
    
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1 (Macro): {val_f1:.4f}")

    # --- SAVE PERIODIC CHECKPOINT (MOVED OUTSIDE THE BATCH LOOP) ---
    checkpoint = {
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_f1': best_val_f1,
    }
    torch.save(checkpoint, 'checkpoint.pth')
    print(f"--- Checkpoint saved at Epoch {epoch+1} ---")

    # --- SAVE BEST MODEL ---
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save(model.state_dict(), 'best_birdclef_model.pth')
        print(f"--> Saved New Best Model! (F1: {best_val_f1:.4f})")

    # Step the learning rate scheduler
    scheduler.step()

print("\nTraining Complete! You can now upload 'best_birdclef_model.pth' to Kaggle.")