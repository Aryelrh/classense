# classense

# Setup

## NixOS (recomendado)
```bash
direnv allow
```

## Windows / Linux sin Nix

### 1. Instalar torch

**Sin GPU (cualquier PC):**
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**Con GPU Nvidia (recomendado si tienes CUDA):**
```bash
# CUDA 12.1
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
# CUDA 11.8
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```
> Para saber tu versión de CUDA: `nvidia-smi` en la terminal

### 2. Instalar el resto
```bash
pip install -r requirements.txt
```
