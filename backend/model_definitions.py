import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import numpy as np

def extract_mel_spectrogram(waveform, sr, n_fft=2048, hop_length=512, n_mels=128):
    """
    Extracts a Mel-spectrogram from a waveform and converts it to decibels.
    This must use the same parameters as used during training.
    """
    # Use librosa to create the Mel-spectrogram
    mel_spectrogram = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )
    
    # Convert the power spectrogram to a decibel (log) scale
    # This often works better for neural networks
    log_mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
    
    return log_mel_spectrogram


class AudioCNN(nn.Module):
    """
    This is the exact same SimpleCNN model architecture used during training.
    It's renamed here for clarity in the API context.
    """
    def __init__(self):
        super(AudioCNN, self).__init__()
        # Input shape is assumed to be: [batch, 1, 128, 126] (channels, height, width)
        
        # First convolutional block
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2) # Halves dimensions to 64x63
        
        # Second convolutional block
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2) # Halves dimensions to 32x31
        
        # Third convolutional block
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2) # Halves dimensions to 16x15

        # After 3 pooling layers, the flattened feature size is 64 channels * 16 height * 15 width
        flattened_size = 64 * 16 * 15
        
        # Fully connected layers for classification
        self.fc1 = nn.Linear(flattened_size, 256)
        self.fc2 = nn.Linear(256, 2) # 2 output classes: 0 for 'spoof', 1 for 'bonafide'

    def forward(self, x):
        """Defines the forward pass of the model."""
        # Pass through the convolutional blocks
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        
        # Flatten the output for the fully connected layers
        # The -1 tells PyTorch to infer the batch size
        x = x.view(-1, 64 * 16 * 15)
        
        # Pass through the fully connected layers
        x = F.relu(self.fc1(x))
        x = self.fc2(x) # Final output is raw scores (logits)
        return x

class VideoCNN(nn.Module):
    """
    Simple CNN model for deepfake video frame classification.
    Similar structure to AudioCNN for consistency.
    Input shape: [batch, 3, 128, 128] (RGB frames resized to 128x128)
    Output: 2 logits → 0 = fake, 1 = real
    """
    def __init__(self):
        super(VideoCNN, self).__init__()
        
        # First convolutional block
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 128 → 64
        
        # Second convolutional block
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 64 → 32
        
        # Third convolutional block
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32 → 16
        
        # Fourth convolutional block (for richer features)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)  # 16 → 8
        
        # Fully connected layers
        flattened_size = 256 * 8 * 8  # after 4 poolings from 128x128
        self.fc1 = nn.Linear(flattened_size, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 2)  # 2 classes: fake / real

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = x.view(-1, 256 * 8 * 8)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
