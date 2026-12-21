"""Optional small neural evaluator. Classical evaluation remains the fallback."""
from pathlib import Path
import os
import threading
import chess

INPUT_SIZE=769
_lock=threading.Lock()
_model=None
_model_path=None
_device_name=None
_model_signature=None
_load_failure=None
_load_failure_signature=None
_model_request=None
_failure_request=None

def reset_model_cache():
    """Clear cached model/failure state after replacing a checkpoint in-process."""
    global _model,_model_path,_device_name,_model_signature,_load_failure,_load_failure_signature,_model_request,_failure_request
    with _lock:
        _model=None;_model_path=None;_device_name=None;_model_signature=None
        _load_failure=None;_load_failure_signature=None;_model_request=None;_failure_request=None

def encode_board(board):
    """Return 12 absolute-color piece-square planes plus side to move."""
    import torch
    x=torch.zeros(INPUT_SIZE,dtype=torch.float32)
    for color in (chess.WHITE,chess.BLACK):
        for pt in range(chess.PAWN,chess.KING+1):
            channel=(0 if color else 6)+(pt-1)
            for sq in board.pieces(pt,color): x[channel*64+sq]=1.0
    x[768]=1.0 if board.turn==chess.WHITE else 0.0
    return x

def build_model():
    import torch.nn as nn
    return nn.Sequential(nn.Linear(INPUT_SIZE,256),nn.ReLU(),nn.Linear(256,64),nn.ReLU(),nn.Linear(64,1),nn.Tanh())

def load_model(path=None,device='cpu'):
    import torch
    path=Path(path or os.environ.get('CHESS_NN_CHECKPOINT','models/hybrid.pt')).expanduser().resolve()
    requested=str(device)
    if requested!='cpu' and not requested.startswith('cuda'):
        raise ValueError(f'unsupported neural device {requested!r}; use cpu or cuda')
    if requested.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but CUDA is unavailable; use cpu')
        try:
            index=torch.device(requested).index
        except (RuntimeError,ValueError) as exc:
            raise ValueError(f'invalid neural device {requested!r}') from exc
        if index is not None and index>=torch.cuda.device_count():
            raise ValueError(f'CUDA device index {index} is unavailable')
    model=build_model().to(device)
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    if isinstance(checkpoint,dict) and 'state_dict' in checkpoint:
        state=checkpoint['state_dict']
        input_size=checkpoint.get('input_size',INPUT_SIZE)
        if input_size!=INPUT_SIZE:
            raise ValueError(f'checkpoint input_size={input_size}, expected {INPUT_SIZE}')
    else:
        state=checkpoint
    if not isinstance(state,dict) or not state:
        raise ValueError('checkpoint must contain a non-empty state_dict')
    expected=model.state_dict()
    if set(state)!=set(expected):
        missing=sorted(set(expected)-set(state)); extra=sorted(set(state)-set(expected))
        raise ValueError(f'checkpoint parameter keys mismatch (missing={missing}, extra={extra})')
    for key,tensor in state.items():
        if not hasattr(tensor,'shape') or tuple(tensor.shape)!=tuple(expected[key].shape):
            raise ValueError(f'checkpoint tensor {key!r} has incompatible shape')
    model.load_state_dict(state); model.eval()
    return model

def neural_score(board,model):
    """Deterministic side-to-move score in approximate centipawns."""
    import torch
    with torch.inference_mode():
        device=next(model.parameters()).device
        value=float(model(encode_board(board).unsqueeze(0).to(device)).item())*1000.0
    return round(value)

def try_evaluate(board):
    """Return NN score or None when no usable optional checkpoint exists."""
    global _model,_model_path,_device_name,_model_signature,_load_failure,_load_failure_signature,_model_request,_failure_request
    path=os.environ.get('CHESS_NN_CHECKPOINT','models/hybrid.pt')
    requested_device=os.environ.get('CHESS_DEVICE','cpu')
    request=(path,requested_device)
    if request==_failure_request:
        return None
    if _model is not None and request==_model_request:
        try:return neural_score(board,_model)
        except Exception as exc:
            _load_failure=str(exc);_failure_request=request
            if os.environ.get('CHESS_NN_WARN','0')=='1': print(f'Neural inference failed; using classical evaluation: {exc}',file=__import__('sys').stderr)
            return None
    resolved=str(Path(path).expanduser().resolve())
    try:
        stat=Path(resolved).stat()
        signature=(resolved,stat.st_mtime_ns,stat.st_size)
    except OSError:
        signature=(resolved,None,None)
    device=requested_device
    signature=(*signature,device)
    if _load_failure_signature==signature and _load_failure:
        return None
    if signature[1] is None:
        _load_failure='checkpoint file does not exist'
        _load_failure_signature=signature
        _failure_request=request
        if os.environ.get('CHESS_NN_WARN','0')=='1':
            print(f'Neural checkpoint unavailable at {resolved}; using classical evaluation',file=__import__('sys').stderr)
        return None
    try:
        import torch
        if device.startswith('cuda') and not torch.cuda.is_available():
            device='cpu'
        elif device!='cpu' and not device.startswith('cuda'):
            raise ValueError(f'unsupported neural device {device!r}; use cpu or cuda')
        with _lock:
            if _model is None or _model_path!=resolved or _device_name!=device or _model_signature!=signature:
                candidate=load_model(resolved,device)
                _model=candidate;_model_path=resolved;_device_name=device;_model_signature=signature;_model_request=request
            model=_model
        result=neural_score(board,model)
        _load_failure=None;_load_failure_signature=None;_failure_request=None
        return result
    except Exception as exc:
        _load_failure=str(exc);_load_failure_signature=signature;_failure_request=request
        if os.environ.get('CHESS_NN_WARN','0')=='1': print(f'Neural checkpoint unavailable at {resolved}; using classical evaluation: {exc}',file=__import__('sys').stderr)
        return None
