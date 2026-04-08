import os
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import multiprocessing
import timm 




class BirdCLEFDataset(Dataset):
    def __init__(self, df_path, audio_dir, target_sr=32000, duration=5, n_mels=128, is_train=True):
        """
        Args:
            df_path (str): Path to the train.csv metadata file.
            audio_dir (str): Path to the directory containing audio files.
            target_sr (int): Target sample rate (32,000 Hz is standard for BirdCLEF).
            duration (int): Length of the audio chunks in seconds.
            n_mels (int): Number of Mel frequency bands.
            is_train (bool): If True, randomly crops audio. If False, takes the center/start crop.
        """
        self.df = pd.read_csv(df_path)
        self.audio_dir = audio_dir
        self.target_sr = target_sr
        self.num_samples = target_sr * duration
        self.is_train = is_train
        
        # Get unique classes and create label mappings
        self.classes = sorted(self.df['primary_label'].unique())
        self.label_to_id = {label: i for i, label in enumerate(self.classes)}
        
        # Define GPU-friendly Torchaudio transformations
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sr,
            n_fft=2048,
            hop_length=512,
            n_mels=n_mels,
            f_min=0,
            f_max=16000 # Birds rarely vocalize above 16kHz
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(top_db=80)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 1. Fetch metadata
        row = self.df.iloc[idx]
        filename = row['filename']
        label_str = row['primary_label']
        label = self.label_to_id[label_str]
        
        filepath = os.path.join(self.audio_dir, filename)

        # 2. Load audio (torchaudio is significantly faster than librosa)
        try:
            waveform, sr = torchaudio.load(filepath)
        except Exception as e:
            # Fallback for corrupted files: return a zero tensor
            waveform = torch.zeros(1, self.num_samples)
            sr = self.target_sr

        # 3. Resample if necessary (mostly a safeguard)
        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.target_sr)
            waveform = resampler(waveform)

        # 4. Convert stereo to mono (if applicable)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # 5. Handle Chunking (Cutting into 5-second segments)
        audio_length = waveform.shape[1]
        
        if audio_length > self.num_samples:
            if self.is_train:
                # Random crop for training (Data Augmentation)
                start = torch.randint(0, audio_length - self.num_samples, (1,)).item()
            else:
                # Center crop for validation
                start = (audio_length - self.num_samples) // 2
            waveform = waveform[:, start:start + self.num_samples]
            
        elif audio_length < self.num_samples:
            # Pad if the audio is shorter than 5 seconds
            pad_length = self.num_samples - audio_length
            waveform = torch.nn.functional.pad(waveform, (0, pad_length))

        # 6. Convert to Mel-Spectrogram
        mel_spec = self.mel_spectrogram(waveform)
        mel_spec = self.amplitude_to_db(mel_spec)

        # 7. Normalize the spectrogram (Crucial for CNN/Transformer convergence)
        # Standardize to have mean 0 and variance 1
        mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-6)

        # PyTorch vision models expect 3 channels (RGB). We duplicate our 1-channel mel-spec.
        mel_spec = mel_spec.expand(3, -1, -1) 

        return mel_spec, torch.tensor(label, dtype=torch.long)
    


# 1. Initialize the Dataset
train_dataset = BirdCLEFDataset(
    df_path=os.path.join(BASE_DIR, 'train.csv'),
    audio_dir=os.path.join(BASE_DIR, 'train_audio'),
    is_train=True
)

# 2. Hardware Optimisation Parameters
# Mel-spectrograms are small (e.g., 3x128x313). With 24GB of VRAM on the 4090, 
# you can push the batch size very high. Start at 128 or 256.
BATCH_SIZE = 128 

# Use a good chunk of your CPU cores to process the audio in parallel
# Leave a few cores free for the OS and GPU scheduling
NUM_WORKERS = max(1, multiprocessing.cpu_count() - 4) 

# 3. Create the DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,          # Shuffle for training
    num_workers=NUM_WORKERS,
    pin_memory=True,       # CRITICAL: Allocates data in page-locked memory for fast GPU transfer
    drop_last=True,        # Drops the last incomplete batch to maintain consistent tensor sizes
    prefetch_factor=2      # Forces workers to fetch 2 batches in advance
)

print(f"DataLoader initialized with {NUM_WORKERS} workers and batch size {BATCH_SIZE}.")
print(f"Total batches per epoch: {len(train_loader)}")




class BirdCLEFModel(nn.Module):
    def __init__(self, model_name='efficientnet_b0', num_classes = 264, pretrained = True):
        """
        Args:
            model_name (str): name of timm architecture to use
            num_classes (int): number of unique bird species in the dataset
            pretrained (bool): whether to use imageNet pre-trained weights
        """

        super().__init__()

        print(f"Loading {model_name} backbone...")

        # timm.create_model automatically downloads the weights and replaces the final ImageNet classififer (1000 classes) with our custom number of classes
        self.backbone = timm.create_model(
            model.name,
            pretrained=pretrained,
            in_chans = 3,
            num_clases = num_classes,
            drop_rate = 0.2,
            drop_path_rate = 0.2
        )

        def forward(self, x):
            # x shape: (Batch, Channels, Mels, Time) -> e.g., (128, 3, 128, 313)
            return self.backbone(x)
        


# --- Replace the old dummy model ---
# model = nn.Linear(128 * 313 * 3, num_classes).to(device) 

# --- With your new Timm Backbone ---
num_classes = len(train_dataset.classes)

# Option A: EfficientNet-B0 (The Kaggle Classic - extremely fast CPU inference)
model = BirdCLEFModel(model_name='efficientnet_b0', num_classes=num_classes).to(device)

# Option B: ConvNeXt (Modern, incredibly powerful, slightly slower)
# model = BirdCLEFModel(model_name='convnext_atto', num_classes=num_classes).to(device)


optimiser = optim.AdamW(model.parameters(), lr =1e-3, weight_decay=1e-4)
EPOCHS = 15
WARMUP_EPOCHS = 3
MAX_LR = 1e-3
MIN_LR = 1e-6





warmup_scheduler = LinearLR(
    optimiser,
    start_factor = 0.01,
    end_factor = 1.0,
    total_iter = WARMUP_EPOCHS
)

cosine_scheduler = CosineAnnealingLR(
    optimiser,
    T_max = (EPOCHS - WARMUP_EPOCHS),
    eta_min = MIN_LR
)

scheduler = SequentialLR(
    optimiser,
    schedulers = [warmup_scheduler, cosine_scheduler],
    milestones = [WARMUP_EPOCHS]
)

print(f"Scheduler setup: {WARMUP_EPOCHS} warmup epochs, {EPOCHS - WARMUP_EPOCHS} cosine decay epochs.")



# updating the training loop
for epoch in range(EPOCHS):
    model.train()
    running_loss = .0

    






