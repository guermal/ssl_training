# SSL Pretraining

Self-supervised learning (SSL) pretraining algorithms compatible with the data-distributed-execution framework for distributed multi-GPU training.

## Supported Methods

- **SimCLR** - Contrastive learning with NT-Xent loss
- **DINO** - Self-distillation with teacher-student architecture  
- **MAE** - Masked autoencoder for self-supervised learning

## Prerequisites

### 1. AWS Setup
- AWS account with appropriate permissions
- S3 buckets for:
  - **Data bucket**: Contains your training videos
  - **Checkpoint bucket**: Stores model checkpoints
- EC2 instances with GPU support (g4dn.xlarge recommended)

### 2. Data Preparation
- Videos stored in S3 with consistent prefix structure
- Example: `s3://your-data-bucket/training-videos/video1.mp4`

### 3. Environment
- Python 3.8+
- Jupyter notebook access
- SSH access to AWS instances

## Quick Start

### 1. Configure Training
Edit `schedule_training_workflow.ipynb`:

```python
# Example: SimCLR Training
request_training(
    training_name="ssl-simclr-training",
    gpu_instances_count=8,  # Number of GPU nodes
    gpu_instance_type="g4dn.xlarge",
    n_epochs=50,
    training_args=(
        "--method simclr "
        "--s3_bucket your-data-bucket "
        "--s3_videos_prefix training-videos/ "
        "--s3_checkpoint_bucket your-checkpoint-bucket "
        "--training_name ssl-simclr-training "
        "--batch_size 16 "
        "--epochs 50 "
        "--lr 1e-4 "
        "--image_size 336 "
        "--weight_decay 0.05 "
        "--workers 8"
    ),
    gpu_instance_spot=True,
)
```

### 2. Run Training
Execute the notebook cell to launch distributed training.

### 3. Monitor Progress
- Check AWS EC2 console for running instances
- View logs in S3 checkpoint bucket
- Monitor training metrics in `logs/metrics.csv`

## Project Structure

```
ssl_training/
├── algorithmes/
│   ├── deep/
│   │   ├── train.py          # Main entry point
│   │   ├── train_simclr.py   # SimCLR training
│   │   ├── train_dino.py     # DINO training
│   │   └── train_mae.py      # MAE training
│   └── common/
│       ├── distributed_utils.py      # Distributed training utilities
│       └── s3_checkpoint_utils.py    # S3 checkpoint management
├── datasets/
│   └── s3_ssl_iterable.py    # S3 data loading
├── requirements/
│   ├── distributed_training.txt  # Main requirements
│   ├── common.txt
│   ├── base_training.txt
│   ├── common_distributed.txt
│   └── heavy.txt
├── data-distributed-execution/  # Framework
├── schedule_training_workflow.ipynb  # Training configuration
└── setup.py
```

## Configuration Options

### Training Methods

#### SimCLR
```python
training_args=(
    "--method simclr "
    "--s3_bucket your-data-bucket "
    "--s3_videos_prefix training-videos/ "
    "--s3_checkpoint_bucket your-checkpoint-bucket "
    "--training_name ssl-simclr-training "
    "--batch_size 16 "
    "--epochs 50 "
    "--lr 1e-4 "
    "--image_size 336 "
    "--weight_decay 0.05 "
    "--workers 8"
)
```

#### DINO
```python
training_args=(
    "--method dino "
    "--s3_bucket your-data-bucket "
    "--s3_videos_prefix training-videos/ "
    "--s3_checkpoint_bucket your-checkpoint-bucket "
    "--training_name ssl-dino-training "
    "--global_size 336 "
    "--local_size 96 "
    "--local_crops 6 "
    "--batch_size 8 "
    "--epochs 50 "
    "--lr 5e-5 "
    "--weight_decay 0.04 "
    "--workers 8"
)
```

#### MAE
```python
training_args=(
    "--method mae "
    "--s3_bucket your-data-bucket "
    "--s3_videos_prefix training-videos/ "
    "--s3_checkpoint_bucket your-checkpoint-bucket "
    "--training_name ssl-mae-training "
    "--image_size 336 "
    "--mask_ratio 0.6 "
    "--batch_size 16 "
    "--epochs 50 "
    "--lr 5e-5 "
    "--weight_decay 0.05 "
    "--workers 8"
)
```

### Key Parameters

| Parameter | Description | SimCLR | DINO | MAE |
|-----------|-------------|--------|------|-----|
| `--method` | SSL method | simclr | dino | mae |
| `--s3_bucket` | Data bucket name | ✅ | ✅ | ✅ |
| `--s3_videos_prefix` | S3 prefix for videos | ✅ | ✅ | ✅ |
| `--s3_checkpoint_bucket` | Checkpoint bucket | ✅ | ✅ | ✅ |
| `--training_name` | Unique training name | ✅ | ✅ | ✅ |
| `--batch_size` | Batch size per GPU | 16 | 8 | 16 |
| `--epochs` | Number of epochs | 50 | 50 | 50 |
| `--lr` | Learning rate | 1e-4 | 5e-5 | 5e-5 |
| `--image_size` | Image resolution | 336 | 336 | 336 |
| `--workers` | Data loading workers | 8 | 8 | 8 |

## Checkpoint Management

### S3 Structure
```
your-checkpoint-bucket/
└── ssl-training/
    └── {training_name}/
        └── checkpoints/
            ├── last.pt          # Latest checkpoint
            ├── epoch_5.pt       # Every 5 epochs
            ├── epoch_10.pt
            └── ...
```

### Resume Training
To resume from a checkpoint:

1. **Download checkpoint** from S3
2. **Add resume argument**:
   ```python
   training_args=(
       "--method simclr "
       "--resume /path/to/checkpoint.pt "
       # ... other args
   )
   ```

### Checkpoint Contents
Each checkpoint contains:
- `epoch`: Current epoch number
- `visual`: Visual encoder weights
- `projector/head`: Task-specific head weights
- `optimizer`: Optimizer state
- `args`: All training arguments

## Features

- ✅ **Distributed training** with DistributedDataParallel
- ✅ **Multi-node support** with NCCL backend
- ✅ **S3 data streaming** for large datasets
- ✅ **S3 checkpoint saving** for persistence
- ✅ **Progress tracking** and metrics logging
- ✅ **Resume training** support
- ✅ **Spot instances** for cost optimization
- ✅ **Automatic scaling** based on GPU count

## Troubleshooting

### Common Issues

#### 1. Out of Memory (OOM)
- **Solution**: Reduce `--batch_size` per GPU
- **SimCLR/MAE**: Try 8 or 4 instead of 16
- **DINO**: Try 4 instead of 8

#### 2. S3 Access Denied
- **Solution**: Check AWS credentials and bucket permissions
- **Verify**: S3 bucket exists and is accessible

#### 3. Training Stuck
- **Solution**: Check EC2 instance logs
- **Verify**: All instances are running and accessible

#### 4. Checkpoint Upload Failed
- **Solution**: Check S3 checkpoint bucket permissions
- **Verify**: Bucket exists and is writable

### Monitoring

#### Check Training Status
```python
# In the notebook
training_request = get_training_request(training_name="your-training-name")
print("Status:", training_request.status)
```

#### View Logs
- **EC2 Console**: Check instance logs
- **S3**: Download logs from checkpoint bucket
- **Metrics**: Check `logs/metrics.csv` for training progress

## Cost Optimization

### Spot Instances
- Use `gpu_instance_spot=True` for 60-90% cost savings
- Training will automatically restart if spot instance is terminated

### Right-sizing
- Start with smaller instances (g4dn.xlarge)
- Scale up if needed based on performance

### Batch Size
- Larger batch sizes = better GPU utilization
- Balance between memory usage and training efficiency

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review AWS CloudWatch logs
3. Check S3 bucket permissions
4. Verify EC2 instance status

## License

This project is part of the Veesion data-distributed-execution framework.