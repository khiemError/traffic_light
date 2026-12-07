import torch

print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Capability:", torch.cuda.get_device_capability(0))
    print("Arch list:", torch.cuda.get_arch_list())
    try:
        x = torch.ones(3, device="cuda") + 1
        print("Phep tinh tren GPU OK:", x)
    except Exception as e:
        print("LOI khi chay tren GPU:", e)