"""
S3 checkpoint utilities for SSL training.
"""
import os
import boto3
from typing import Optional
import torch


def upload_checkpoint_to_s3(
    checkpoint_path: str,
    s3_bucket: str,
    s3_key: str,
    aws_access_key_id: Optional[str] = None,
    aws_secret_access_key: Optional[str] = None,
    region_name: str = "us-east-1"
) -> bool:
    """
    Upload checkpoint to S3.
    
    Args:
        checkpoint_path: Local path to checkpoint file
        s3_bucket: S3 bucket name
        s3_key: S3 key (path) for the checkpoint
        aws_access_key_id: AWS access key (optional, uses default credentials if None)
        aws_secret_access_key: AWS secret key (optional, uses default credentials if None)
        region_name: AWS region
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Create S3 client
        s3_client = boto3.client(
            's3',
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            region_name=region_name
        )
        
        # Upload checkpoint
        s3_client.upload_file(checkpoint_path, s3_bucket, s3_key)
        print(f"Checkpoint uploaded to s3://{s3_bucket}/{s3_key}")
        return True
        
    except Exception as e:
        print(f"Failed to upload checkpoint to S3: {e}")
        return False


def download_checkpoint_from_s3(
    s3_bucket: str,
    s3_key: str,
    local_path: str,
    aws_access_key_id: Optional[str] = None,
    aws_secret_access_key: Optional[str] = None,
    region_name: str = "us-east-1"
) -> bool:
    """
    Download checkpoint from S3.
    
    Args:
        s3_bucket: S3 bucket name
        s3_key: S3 key (path) for the checkpoint
        local_path: Local path to save the checkpoint
        aws_access_key_id: AWS access key (optional, uses default credentials if None)
        aws_secret_access_key: AWS secret key (optional, uses default credentials if None)
        region_name: AWS region
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Create S3 client
        s3_client = boto3.client(
            's3',
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            region_name=region_name
        )
        
        # Download checkpoint
        s3_client.download_file(s3_bucket, s3_key, local_path)
        print(f"Checkpoint downloaded from s3://{s3_bucket}/{s3_key}")
        return True
        
    except Exception as e:
        print(f"Failed to download checkpoint from S3: {e}")
        return False


def get_s3_checkpoint_key(training_name: str, checkpoint_name: str) -> str:
    """
    Generate S3 key for checkpoint.
    
    Args:
        training_name: Name of the training run
        checkpoint_name: Name of the checkpoint file (e.g., "last.pt", "epoch_10.pt")
    
    Returns:
        str: S3 key for the checkpoint
    """
    return f"ssl-training/{training_name}/checkpoints/{checkpoint_name}"


def save_checkpoint_with_s3(
    checkpoint_data: dict,
    local_path: str,
    s3_bucket: str,
    training_name: str,
    checkpoint_name: str,
    aws_access_key_id: Optional[str] = None,
    aws_secret_access_key: Optional[str] = None,
    region_name: str = "us-east-1"
) -> bool:
    """
    Save checkpoint locally and upload to S3.
    
    Args:
        checkpoint_data: Checkpoint data dictionary
        local_path: Local path to save checkpoint
        s3_bucket: S3 bucket name
        training_name: Name of the training run
        checkpoint_name: Name of the checkpoint file
        aws_access_key_id: AWS access key (optional)
        aws_secret_access_key: AWS secret key (optional)
        region_name: AWS region
    
    Returns:
        bool: True if both local and S3 save successful
    """
    try:
        # Save locally
        torch.save(checkpoint_data, local_path)
        print(f"Checkpoint saved locally: {local_path}")
        
        # Upload to S3
        s3_key = get_s3_checkpoint_key(training_name, checkpoint_name)
        success = upload_checkpoint_to_s3(
            local_path, s3_bucket, s3_key, 
            aws_access_key_id, aws_secret_access_key, region_name
        )
        
        return success
        
    except Exception as e:
        print(f"Failed to save checkpoint: {e}")
        return False
