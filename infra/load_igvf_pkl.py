import modal

app = modal.App("igvf-pkl-load")
# Try older pandas that might be compatible
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "h5py", "numpy", "pandas==2.2.0", "scipy"
)
data = modal.Volume.from_name("ncft-data", create_if_missing=True)

@app.function(image=image, volumes={"/data": data}, timeout=3600, memory=131072)
def load():
    import pandas as pd
    import numpy as np
    import os
    
    pkl_path = "/data/igvf/IGVFFI9448NBQC.pkl"
    print(f"File size: {os.path.getsize(pkl_path)/1e9:.1f}GB")
    print(f"Pandas version: {pd.__version__}")
    
    print("Loading with pd.read_pickle...")
    try:
        obj = pd.read_pickle(pkl_path)
        print(f"Success! Type: {type(obj)}")
        
        if isinstance(obj, pd.DataFrame):
            print(f"DataFrame shape: {obj.shape}")
            print(f"Columns: {list(obj.columns)[:20]}")
            print(f"Index name: {obj.index.name}")
            print(obj.head().to_string())
            
            # Save a sample
            obj.head(10000).to_csv("/data/igvf/guide_assignments_sample.csv")
            print("Saved sample to /data/igvf/guide_assignments_sample.csv")
            
            # Save full as parquet for efficient storage
            obj.to_parquet("/data/igvf/guide_assignments.parquet")
            print("Saved full to /data/igvf/guide_assignments.parquet")
        elif hasattr(obj, 'shape'):
            print(f"Shape: {obj.shape}")
            print(f"Dtype: {getattr(obj, 'dtype', 'N/A')}")
        elif isinstance(obj, dict):
            print(f"Dict keys: {list(obj.keys())[:20]}")
            
        data.commit()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
