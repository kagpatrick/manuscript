#!/usr/bin/env python3
"""
VideoMAEv2 Finetuning Script
"""
import os, json, time, random, argparse
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import decord
from decord import VideoReader, cpu
import torchvision.transforms as transforms
from tqdm import tqdm
from transformers import VideoMAEConfig, VideoMAEForVideoClassification
import warnings
warnings.filterwarnings('ignore')


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

LABEL_MAP = {'positive': 0, 'negative': 1, 'uncertain video': 2, 'poor quality': 3}
LABEL_NAMES = ['positive', 'negative', 'uncertain video', 'poor quality']


class VideoDataset(Dataset):
    """
    Sliding-window clip dataset for video classification.
    
    This dataset creates overlapping video clips from longer videos using a sliding window approach.
    Each video is divided into fixed-length clips with configurable stride and frame sampling.
    
    For training: all possible clips are extracted (dense sampling)
    For validation/test: evenly spaced clips are extracted (sparse sampling)
    
    Output format: (T, C, H, W) where T=num_frames, C=3 (RGB), H=W=224 (default)
    """

    def __init__(self, video_paths, labels, video_names, transform=None,
                 num_frames=16, frame_interval=4, window_stride=8, mode='train'):
        """
        Initialize VideoDataset.
        
        Args:
            video_paths: List of paths to video files
            labels: List of class labels (strings) corresponding to each video
            video_names: List of video names for tracking
            transform: Optional transform (e.g., VideoTransform) to apply to frames
            num_frames: Number of frames per clip (default: 16)
            frame_interval: Sampling interval between frames within a clip (default: 4)
            window_stride: Stride for sliding window when creating clips (default: 8)
                          - In train mode: stride between consecutive clip starts
                          - In test mode: used to compute number of clips to extract
            mode: 'train' for dense clip extraction, 'test'/'val' for sparse extraction
        """
        self.video_paths = video_paths
        self.labels = labels
        self.video_names = video_names
        self.transform = transform
        self.num_frames = num_frames
        self.frame_interval = frame_interval
        self.window_stride = window_stride
        self.mode = mode
        self.clips = []  # List to store clip metadata (path, frame range, label, etc.)
        self._create_clips()

    def _create_clips(self):
        """
        Create sliding-window clips from all videos.
        
        For training: extracts all possible non-overlapping/overlapping clips based on window_stride
        For evaluation: extracts a fixed number (~3) of evenly spaced clips for fast inference
        """
        print(f"Creating sliding window clips for {self.mode} set...")
        # Total frame count to extract in one clip (accounting for frame_interval sampling)
        clip_length = self.num_frames * self.frame_interval
        
        for idx, video_path in enumerate(tqdm(self.video_paths)):
            try:
                vr = VideoReader(str(video_path), ctx=cpu(0))
                total = len(vr)  # Total number of frames in video
            except Exception as e:
                print(f"Error opening {video_path}: {e}")
                continue
            
            if self.mode == 'train':
                # Dense sampling: extract clips every window_stride frames
                # This creates overlapping clips for data augmentation
                for s in range(0, total - clip_length + 1, self.window_stride):
                    self._push(video_path, idx, s, clip_length)
            else:
                # Sparse sampling for eval: extract ~3 evenly distributed clips
                # Compute number of clips to extract (between 1 and 3)
                n = min(3, max(1, (total - clip_length) // self.window_stride))
                if n == 1:
                    # If only one clip, place it at the middle of the video
                    starts = [max(0, (total - clip_length) // 2)]
                else:
                    # Otherwise, evenly space n clips across the video
                    starts = np.linspace(0, total - clip_length, n, dtype=int)
                for s in starts:
                    self._push(video_path, idx, int(s), clip_length)
        print(f"Created {len(self.clips)} clips for {self.mode} set")

    def _push(self, video_path, idx, start, clip_length):
        """
        Register a single video clip (frame range) in the dataset.
        
        Args:
            video_path: Path to the video file
            idx: Index of video in video_paths list
            start: Start frame index (absolute, in video)
            clip_length: Number of frames to read (will sample every frame_interval)
        """
        self.clips.append({
            'video_path': video_path,
            'video_idx': idx,
            'start_frame': start,
            'end_frame': start + clip_length,
            'label': LABEL_MAP[self.labels[idx].lower()],  # Convert label string to class index
        })

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        """
        Load and preprocess a video clip.
        
        Returns:
            frames: Tensor of shape (T, C, H, W) - the processed video clip
            label: Integer class label
            video_idx: Original video index for clip aggregation
        """
        c = self.clips[idx]  # Get clip metadata
        
        # Load video
        vr = VideoReader(str(c['video_path']), ctx=cpu(0))
        
        # Sample frame indices: start at c['start_frame'], step by frame_interval, take num_frames total
        idxs = list(range(c['start_frame'], c['end_frame'], self.frame_interval))[:self.num_frames]
        
        # Pad with last frame if we don't have enough frames (edge case)
        if len(idxs) < self.num_frames:
            idxs.extend([idxs[-1]] * (self.num_frames - len(idxs)))
        
        # Read frames from video, clamp indices to valid range, stack into array (T, H, W, C)
        frames = np.stack([vr[min(i, len(vr) - 1)].asnumpy() for i in idxs])
        
        # Apply spatial transforms + normalization (outputs T, C, H, W)
        if self.transform:
            frames = self.transform(frames)
        return frames, c['label'], c['video_idx']


class VideoTransform:
    """
    Per-frame video preprocessing and augmentation pipeline.
    
    Applies spatial transforms (resize, crop, flip) and ImageNet normalization
    on a per-frame basis. Converts input from (T, H, W, C) numpy to (T, C, H, W) torch.
    
    Training mode: random augmentation (crop scale, horizontal flip)
    Test mode: deterministic preprocessing (center crop)
    
    Output: (T, C, H, W) tensor normalized for ImageNet-pretrained models
    """

    def __init__(self, mode='train', target_size=(224, 224)):
        self.mode = mode
        if mode == 'train':
            self.spatial = transforms.Compose([
                transforms.RandomResizedCrop(target_size[0], scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
            ])
        else:
            self.spatial = transforms.Compose([
                # Resize to 1.14× target size to preserve aspect ratio during center crop
                # This follows standard ImageNet evaluation protocol
                transforms.Resize(int(target_size[0] * 1.14)),
                # Extract center crop of target_size from resized image
                transforms.CenterCrop(target_size[0]),
            ])
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __call__(self, frames):
        """
        Apply preprocessing pipeline to a video clip.
        
        Args:
            frames: Numpy array of shape (T, H, W, C) in uint8 format (0-255)
        
        Returns:
            Preprocessed frames as torch tensor of shape (T, C, H, W)
            - Values normalized to ImageNet range
            - Spatial transforms applied per-frame
        """
        # Convert numpy to torch and ensure float type for operations
        frames = torch.from_numpy(frames).float()        # (T, H, W, C)
        frames = frames.permute(0, 3, 1, 2) / 255.0       # (T, C, H, W)
        out = []
        for f in frames:
            # Apply spatial augmentation (crop, flip, etc.) then ImageNet normalization
            out.append(self.normalize(self.spatial(f)))
        return torch.stack(out)                           # (T, C, H, W)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

def build_model(num_classes=4):
    cfg = VideoMAEConfig(
        num_frames=16, num_channels=3, image_size=224,
        patch_size=16, tubelet_size=2,
        num_attention_heads=12, num_hidden_layers=12,
        hidden_size=768, intermediate_size=3072,
        num_labels=num_classes,
        id2label={i: n for i, n in enumerate(LABEL_NAMES)},
        label2id={n: i for i, n in enumerate(LABEL_NAMES)},
        use_mean_pooling=True,
    )
    return VideoMAEForVideoClassification(cfg)


def load_k710_pretrained(model: nn.Module, ckpt_path: str) -> dict:
    """Map VideoMAEv2 K710-distilled-from-giant checkpoint keys to HF VideoMAE format
    and load them. Returns a stats dict so the caller can prove the load was real."""
    raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    src = raw['module'] if isinstance(raw, dict) and 'module' in raw else (
          raw['model']  if isinstance(raw, dict) and 'model'  in raw else raw)
    print(f"[K710 loader] source ckpt has {len(src)} keys")

    new_sd = {}
    skipped = []
    for k, v in src.items():
        if k == 'patch_embed.proj.weight':
            new_sd['videomae.embeddings.patch_embeddings.projection.weight'] = v
        elif k == 'patch_embed.proj.bias':
            new_sd['videomae.embeddings.patch_embeddings.projection.bias'] = v
        elif k.startswith('blocks.'):
            _, i, *rest = k.split('.')
            rest = '.'.join(rest)
            base = f'videomae.encoder.layer.{i}'
            if rest == 'attn.qkv.weight':
                q, key, val = v.chunk(3, dim=0)   # (3D, D) → 3×(D, D)
                new_sd[f'{base}.attention.attention.query.weight'] = q
                new_sd[f'{base}.attention.attention.key.weight']   = key
                new_sd[f'{base}.attention.attention.value.weight'] = val
            elif rest == 'attn.q_bias':
                new_sd[f'{base}.attention.attention.q_bias'] = v
            elif rest == 'attn.v_bias':
                new_sd[f'{base}.attention.attention.v_bias'] = v
            elif rest == 'attn.proj.weight':
                new_sd[f'{base}.attention.output.dense.weight'] = v
            elif rest == 'attn.proj.bias':
                new_sd[f'{base}.attention.output.dense.bias'] = v
            elif rest == 'norm1.weight':
                new_sd[f'{base}.layernorm_before.weight'] = v
            elif rest == 'norm1.bias':
                new_sd[f'{base}.layernorm_before.bias'] = v
            elif rest == 'norm2.weight':
                new_sd[f'{base}.layernorm_after.weight'] = v
            elif rest == 'norm2.bias':
                new_sd[f'{base}.layernorm_after.bias'] = v
            elif rest == 'mlp.fc1.weight':
                new_sd[f'{base}.intermediate.dense.weight'] = v
            elif rest == 'mlp.fc1.bias':
                new_sd[f'{base}.intermediate.dense.bias'] = v
            elif rest == 'mlp.fc2.weight':
                new_sd[f'{base}.output.dense.weight'] = v
            elif rest == 'mlp.fc2.bias':
                new_sd[f'{base}.output.dense.bias'] = v
            else:
                skipped.append(k)
        elif k in ('fc_norm.weight', 'fc_norm.bias'):
            new_sd[k] = v
        elif k.startswith('head.'):
            skipped.append(k)   # 710-class head; we have a fresh 4-class classifier
        else:
            skipped.append(k)

    # Snapshot one weight before/after to prove the load was real
    probe_key = 'videomae.embeddings.patch_embeddings.projection.weight'
    before = model.state_dict()[probe_key].detach().clone()
    result = model.load_state_dict(new_sd, strict=False)
    after = model.state_dict()[probe_key].detach().clone()
    probe_max_delta = (after - before).abs().max().item()

    model_total = len(model.state_dict())
    n_mapped = len(new_sd)
    n_missing = len(result.missing_keys)
    n_unexpected = len(result.unexpected_keys)
    stats = {
        'src_keys_total': len(src),
        'mapped_into_hf_format': n_mapped,
        'hf_model_keys_total': model_total,
        'hf_missing_keys': n_missing,
        'hf_missing_examples': result.missing_keys[:6],
        'hf_unexpected_keys': n_unexpected,
        'hf_unexpected_examples': result.unexpected_keys[:6],
        'src_keys_skipped': skipped,
        'probe_key': probe_key,
        'probe_max_delta_after_load': probe_max_delta,
    }
    print(f"[K710 loader] mapped {n_mapped} K710 tensors → HF state_dict")
    print(f"[K710 loader] after load: missing_keys={n_missing} (expect 2 = classifier.*), "
          f"unexpected_keys={n_unexpected} (expect 0)")
    print(f"[K710 loader] probe '{probe_key}' max-abs delta = {probe_max_delta:.3e} (must be > 0)")
    print(f"[K710 loader] skipped from src (e.g. K710 710-class head): {skipped[:4]}{'...' if len(skipped)>4 else ''}")
    return stats


# ----------------------------------------------------------------------------
# Train / Eval
# ----------------------------------------------------------------------------

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0; correct = 0; total = 0
    pbar = tqdm(dataloader, desc="Training")
    for batch_idx, (videos, labels, _) in enumerate(pbar):
        videos = videos.to(device); labels = labels.to(device)
        optimizer.zero_grad()
        out = model(pixel_values=videos, labels=labels)
        out.loss.backward()
        optimizer.step()
        total_loss += out.loss.item()
        preds = out.logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix({'loss': f'{total_loss/(batch_idx+1):.4f}',
                          'acc':  f'{100.*correct/total:.2f}%'})
    return total_loss / len(dataloader), 100. * correct / total


def aggregate_predictions(clip_preds, video_indices, num_videos):
    per_video = {}
    for p, v in zip(clip_preds, video_indices):
        per_video.setdefault(int(v), []).append(int(p))
    out = []
    for v in range(num_videos):
        out.append(int(np.bincount(np.array(per_video[v])).argmax()) if v in per_video else 0)
    return np.array(out)


@torch.no_grad()
def evaluate(model, dataloader, device, num_videos):
    model.eval()
    total_loss = 0.0; clip_preds = []; clip_labels = []; clip_vids = []
    pbar = tqdm(dataloader, desc="Evaluating")
    for videos, labels, vids in pbar:
        videos = videos.to(device); labels = labels.to(device)
        out = model(pixel_values=videos, labels=labels)
        total_loss += out.loss.item()
        clip_preds.extend(out.logits.argmax(dim=1).cpu().numpy().tolist())
        clip_labels.extend(labels.cpu().numpy().tolist())
        clip_vids.extend(vids.numpy().tolist())
    video_preds = aggregate_predictions(clip_preds, clip_vids, num_videos)
    # one label per video (majority of clips, since they should all agree per video)
    video_labels = []
    for v in range(num_videos):
        ls = [clip_labels[i] for i, x in enumerate(clip_vids) if x == v]
        video_labels.append(ls[0] if ls else 0)
    video_labels = np.array(video_labels)
    acc = 100. * (video_preds == video_labels).mean()
    return total_loss / len(dataloader), acc, video_preds, video_labels


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_path', type=str, required=True)
    ap.add_argument('--excel_path', type=str, required=True)
    ap.add_argument('--pretrained_path', type=str, required=True)
    ap.add_argument('--output_dir', type=str, default='./experiments/finetune')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--num_frames', type=int, default=16)
    ap.add_argument('--frame_interval', type=int, default=4)
    ap.add_argument('--window_stride', type=int, default=8)
    ap.add_argument('--train_split', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--smoke_test', action='store_true',
                    help='Build model + load pretrained + one forward/backward on random input; skip real training.')
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ---------- model ----------
    print("Creating HF VideoMAEForVideoClassification (ViT-B, 16 frames, 4 classes)...")
    model = build_model(num_classes=4)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Total params: {n_total:,}")
    load_stats = load_k710_pretrained(model, args.pretrained_path)
    model = model.to(device)

    if args.smoke_test:
        # Fast sanity check: verify the model runs a forward/backward pass before touching real data.
        print("\n--- SMOKE TEST: random forward + backward ---")
        x = torch.randn(1, args.num_frames, 3, 224, 224, device=device)
        y = torch.tensor([0], device=device)
        out = model(pixel_values=x, labels=y)
        out.loss.backward()
        print(f"Smoke test logits shape: {tuple(out.logits.shape)}; loss: {out.loss.item():.4f}; backward OK")
        # Persist load stats
        with open(os.path.join(args.output_dir, 'pretrained_load_stats.json'), 'w') as f:
            json.dump(load_stats, f, indent=2)
        print(f"Saved load stats to {args.output_dir}/pretrained_load_stats.json")
        return

    # ---------- data ----------
    print("Loading data from Excel...")
    df = pd.read_excel(args.excel_path)
    names = df['video_name'].tolist()
    labels = df['original_label'].tolist()
    paths = [os.path.join(args.data_path, n) for n in names]
    valid = [i for i, p in enumerate(paths) if os.path.exists(p)]
    paths = [paths[i] for i in valid]; labels = [labels[i] for i in valid]; names = [names[i] for i in valid]
    print(f"Found {len(paths)} valid videos out of {len(df)}")

    print(f"Stratified split {args.train_split:.0%}/{1-args.train_split:.0%} (seed={args.seed})")
    tr_p, te_p, tr_y, te_y, tr_n, te_n = train_test_split(
        paths, labels, names, test_size=1-args.train_split, stratify=labels, random_state=args.seed)
    print(f"Train videos: {len(tr_p)}, Test videos: {len(te_p)}")

    train_ds = VideoDataset(tr_p, tr_y, tr_n, VideoTransform('train'),
                            args.num_frames, args.frame_interval, args.window_stride, 'train')
    test_ds  = VideoDataset(te_p, te_y, te_n, VideoTransform('test'),
                            args.num_frames, args.frame_interval, args.window_stride * 2, 'test')

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=True)
    test_dl  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True)

    # ---------- optim ----------
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ---------- experiment metadata ----------
    # Collect configuration and metrics in one dict for reproducible experiment logging.
    info = {
        'experiment_name': f"VideoMAEv2_HF_finetune_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        'model': 'HF VideoMAEForVideoClassification (ViT-B)',
        'pretrained_weights': args.pretrained_path,
        'pretrained_load_stats': load_stats,
        'dataset_info': {
            'total_videos': len(paths),
            'train_videos': len(tr_p),
            'test_videos': len(te_p),
            'train_clips': len(train_ds),
            'test_clips': len(test_ds),
            'num_classes': 4,
            'class_names': LABEL_NAMES,
        },
        'hyperparameters': {
            'epochs': args.epochs, 'batch_size': args.batch_size, 'learning_rate': args.lr,
            'optimizer': 'AdamW', 'weight_decay': 0.01, 'scheduler': 'CosineAnnealingLR',
            'num_frames': args.num_frames, 'frame_interval': args.frame_interval,
            'window_stride_train': args.window_stride,
            'window_stride_test': args.window_stride * 2,
            'train_split': args.train_split, 'seed': args.seed,
        },
        'hardware': {'device': str(device), 'cuda_available': torch.cuda.is_available(),
                     'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'},
        'training_history': [],
    }

    # ---------- train ----------
    best_acc = 0.0
    t0 = time.time()
    for epoch in range(args.epochs):
        e0 = time.time()
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        tr_loss, tr_acc = train_epoch(model, train_dl, optimizer, device)
        te_loss, te_acc, _, _ = evaluate(model, test_dl, device, len(te_p))
        scheduler.step()
        et = time.time() - e0
        print(f"  train loss {tr_loss:.4f} acc {tr_acc:.2f}% | test loss {te_loss:.4f} acc {te_acc:.2f}% | {et:.1f}s")
        if te_acc > best_acc:
            best_acc = te_acc
            torch.save({'epoch': epoch+1, 'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(), 'best_acc': best_acc},
                       os.path.join(args.output_dir, 'best_model.pth'))
            print(f"  saved best ({best_acc:.2f}%)")
        info['training_history'].append({
            'epoch': epoch+1, 'train_loss': float(tr_loss), 'train_accuracy': float(tr_acc),
            'test_loss': float(te_loss), 'test_accuracy': float(te_acc),
            'epoch_time_seconds': float(et), 'learning_rate': optimizer.param_groups[0]['lr'],
        })

    train_time = time.time() - t0

    # ---------- final eval ----------
    # Re-run evaluation once after training so the final metrics are recorded from the trained model.
    print("\nFinal evaluation...")
    t1 = time.time()
    te_loss, te_acc, te_preds, te_labels = evaluate(model, test_dl, device, len(te_p))
    test_time = time.time() - t1
    report = classification_report(te_labels, te_preds, target_names=LABEL_NAMES, output_dict=True)
    cm = confusion_matrix(te_labels, te_preds)

    info['results'] = {
        'best_test_accuracy': float(best_acc), 'final_test_accuracy': float(te_acc),
        'total_training_time_seconds': float(train_time),
        'total_training_time_minutes': float(train_time/60),
        'total_training_time_hours': float(train_time/3600),
        'inference_time_seconds': float(test_time),
        'inference_time_per_video_seconds': float(test_time/len(te_p)),
        'classification_report': report, 'confusion_matrix': cm.tolist(),
    }
    info['additional_metrics'] = {
        'parameters_total': sum(p.numel() for p in model.parameters()),
        'parameters_trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'clips_per_second_training': len(train_ds) * args.epochs / train_time,
        'clips_per_second_inference': len(test_ds) / test_time,
    }

    with open(os.path.join(args.output_dir, 'experiment_results.json'), 'w') as f:
        json.dump(info, f, indent=2)

    # CSV summary
    rows = [
        ('Total Videos', len(paths)), ('Train Videos', len(tr_p)), ('Test Videos', len(te_p)),
        ('Train Clips', len(train_ds)), ('Test Clips', len(test_ds)),
        ('Best Test Accuracy (%)', f"{best_acc:.2f}"),
        ('Training Time (hours)', f"{train_time/3600:.2f}"),
        ('Training Time (minutes)', f"{train_time/60:.2f}"),
        ('Inference Time (seconds)', f"{test_time:.2f}"),
        ('Inference Time per Video (seconds)', f"{test_time/len(te_p):.3f}"),
        ('Epochs', args.epochs), ('Batch Size', args.batch_size), ('Learning Rate', args.lr),
        ('Num Frames', args.num_frames), ('Frame Interval', args.frame_interval),
        ('Window Stride (Train)', args.window_stride),
        ('Window Stride (Test)', args.window_stride * 2),
    ]
    for cls in LABEL_NAMES:
        rows.append((f"{cls} - Precision", f"{report[cls]['precision']:.3f}"))
        rows.append((f"{cls} - Recall",    f"{report[cls]['recall']:.3f}"))
        rows.append((f"{cls} - F1-score",  f"{report[cls]['f1-score']:.3f}"))
    pd.DataFrame(rows, columns=['Metric', 'Value']).to_csv(
        os.path.join(args.output_dir, 'experiment_summary.csv'), index=False)

    print("\n" + "="*50)
    print(f"Best Test Accuracy: {best_acc:.2f}%")
    print(f"Total Training Time: {train_time/60:.2f} minutes")
    print(f"Inference: {test_time:.2f}s ({test_time/len(te_p):.3f}s/video)")


if __name__ == "__main__":
    main()
