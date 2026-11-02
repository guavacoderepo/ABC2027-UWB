import h5py
from pathlib import Path

# Test recording
path = Path("streams/test/stream_00.h5")

with h5py.File(path, "r") as f:

    print("File:", path.name)
    print("Datasets:", list(f.keys()))

    # Inspect datasets and metadata
    for name, data in f.items():
        print(f"\n{name}")
        print("  Shape:", data.shape)
        print("  Dimensions:", data.ndim)
        print("  Data type:", data.dtype)
        print("  Description:", data.attrs.get("description", "Not available"))

    # Radar CIR information
    cir = f["cir"]
    radars, frames, values = cir.shape

    print("\n--- Radar Summary ---")
    print("Number of radars:", radars)
    print("Number of frames:", frames)
    print("Values per frame:", values)
    print("Complex range bins:", values // 2)
    print("I component shape:", cir[:, :1, :values // 2].shape)
    print("Q component shape:", cir[:, :1, values // 2:].shape)

    print("Radar serial numbers:", f["radar_serials"][:])
    print("Recording duration (s):", round(float(f["t"][-1] - f["t"][0]), 3))