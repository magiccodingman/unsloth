"""Keep ROCm transfers from dirtying entire private checkpoint mappings."""
from contextlib import contextmanager
import os
from unittest.mock import patch


@contextmanager
def checkpoint_reader():
    if os.environ.get('QWEN4_CHECKPOINT_READER') != 'pread':
        yield
        return

    from transformers import modeling_utils

    safe_open = modeling_utils.safe_open

    def open_with_pread(*args, **kwargs):
        if kwargs.get('backend') == 'mmap' and kwargs.get('device') == 'cpu':
            kwargs['backend'] = 'pread'
        return safe_open(*args, **kwargs)

    with patch.object(modeling_utils, 'safe_open', open_with_pread):
        yield
