"""
Distributed training utilities for SSL pretraining.
"""
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import socket


def setup_distributed():
    """Initialize distributed training environment."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    else:
        print('Not using distributed mode')
        return False, 0, 1, 0

    # Set device
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    
    # Initialize process group
    dist.init_process_group(backend='nccl', init_method='env://')
    
    # Set up logging only on rank 0
    if rank == 0:
        print(f'Distributed training initialized: rank={rank}, world_size={world_size}, local_rank={local_rank}')
        print(f'Master address: {os.environ.get("MASTER_ADDR", "unknown")}')
        print(f'Master port: {os.environ.get("MASTER_PORT", "unknown")}')
    
    return True, rank, world_size, local_rank


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    """Check if current process is the main process (rank 0)."""
    return not dist.is_initialized() or dist.get_rank() == 0


def get_rank():
    """Get current process rank."""
    if not dist.is_initialized():
        return 0
    return dist.get_rank()


def get_world_size():
    """Get total number of processes."""
    if not dist.is_initialized():
        return 1
    return dist.get_world_size()


def wrap_model(model, device):
    """Wrap model with DDP if distributed training is enabled."""
    if dist.is_initialized():
        model = model.to(device)
        model = DDP(model, device_ids=[device.index] if device.type == 'cuda' else None)
    else:
        model = model.to(device)
    return model


def get_distributed_sampler(dataset, shuffle=True):
    """Get distributed sampler for dataset."""
    if dist.is_initialized():
        return DistributedSampler(dataset, shuffle=shuffle)
    return None


def save_checkpoint_on_main_process(state_dict, filepath):
    """Save checkpoint only on main process."""
    if is_main_process():
        torch.save(state_dict, filepath)


def all_reduce_tensor(tensor):
    """All-reduce tensor across all processes."""
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= get_world_size()
    return tensor


def barrier():
    """Synchronize all processes."""
    if dist.is_initialized():
        dist.barrier()


def setup_logging(rank, output_dir):
    """Setup logging for distributed training."""
    if rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        logs_dir = os.path.join(output_dir, "logs")
        os.makedirs(logs_dir, exist_ok=True)
        return logs_dir
    return None


def get_device():
    """Get the appropriate device for current process."""
    if torch.cuda.is_available():
        if dist.is_initialized():
            local_rank = int(os.environ.get('LOCAL_RANK', 0))
            return torch.device(f'cuda:{local_rank}')
        else:
            return torch.device('cuda:0')
    return torch.device('cpu')


def print_rank_0(*args, **kwargs):
    """Print only on rank 0."""
    if is_main_process():
        print(*args, **kwargs)
