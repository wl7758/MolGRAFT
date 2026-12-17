#!/usr/bin/env python
"""
Automatic dataset download script

Supports automatic downloading of standard molecular datasets from MoleculeNet
"""

import os
import gzip
import sys
import argparse
import urllib.request
from pathlib import Path

DATASETS = {
    "bace": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/bace.csv",
        "filename": "bace.csv",
        "description": "BACE-1 inhibitors (1,513 molecules) - Classification",
        "task_type": "classification"
    },
    "bbbp": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/BBBP.csv",
        "filename": "BBBP.csv",
        "description": "Blood-brain barrier penetration (2,039 molecules) - Classification",
        "task_type": "classification"
    },
    "hiv": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/HIV.csv",
        "filename": "hiv.csv", 
        "description": "HIV replication inhibition (41,127 molecules) - Classification",
        "task_type": "classification"
    },
    "clintox": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/clintox.csv.gz",
        "filename": "clintox.csv",
        "description": "Clinical trial toxicity (1,477 processed molecules) - Multi-label Classification",
        "task_type": "classification"
    },
    "tox21": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/tox21.csv.gz",
        "filename": "tox21.csv",
        "description": "Toxicity across 12 endpoints (7,831 molecules) - Multi-label Classification",
        "task_type": "classification"
    },
    "muv": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/muv.csv",
        "filename": "muv.csv",
        "description": "Maximum unbiased validation (93,087 molecules) - Classification",
        "task_type": "classification"
    },
    "sider": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/sider.csv.gz",
        "filename": "sider.csv",
        "description": "Side effect resource (1,427 molecules) - Multi-label Classification",
        "task_type": "classification"
    },
    "toxcast": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/toxcast_data.csv.gz",
        "filename": "toxcast.csv",
        "description": "ToxCast toxicity forecaster (8,576 processed molecules) - Multi-label Classification",
        "task_type": "classification"
    },
    "esol": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        "filename": "esol.csv",
        "description": "ESOL aqueous solubility (1,128 molecules) - Regression",
        "task_type": "regression"
    },
    "freesolv": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/SAMPL.csv",
        "filename": "freesolv.csv",
        "description": "FreeSolv hydration free energy (642 molecules) - Regression",
        "task_type": "regression"
    },
    "lipophilicity": {
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/Lipophilicity.csv",
        "filename": "lipophilicity.csv",
        "description": "Lipophilicity octanol-water distribution coefficient (4,200 molecules) - Regression",
        "task_type": "regression"
    }
}

def download_file(url: str, filepath: str, description: str = ""):
    """Download file"""
    print(f"📥 Downloading: {description}")
    print(f"   URL: {url}")
    print(f"   Save to: {filepath}")
    
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        # Read the complete response before replacing an existing CSV. A partial
        # download must never be reused as a complete input on the next run.
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
        if url.endswith(".gz"):
            payload = gzip.decompress(payload)
        if not payload or b"," not in payload.split(b"\n", 1)[0]:
            raise ValueError("Expected a nonempty CSV file")
        tmp = Path(str(filepath) + ".partial")
        tmp.write_bytes(payload)
        tmp.replace(filepath)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            size_mb = os.path.getsize(filepath) / 1024 / 1024
            print(f"✅ Download successful! File size: {size_mb:.2f} MB\n")
            return True
        else:
            print(f"❌ Download failed: File is empty or does not exist\n")
            return False
            
    except Exception as e:
        print(f"❌ Download failed: {e}\n")
        return False

def verify_datasets(root_dir: str, datasets: list) -> dict:
    """Verify dataset files"""
    print("🔍 Verifying downloaded datasets...")
    results = {}
    
    for dataset_name in datasets:
        if dataset_name not in DATASETS:
            print(f"⚠️  Unknown dataset: {dataset_name}")
            continue
            
        config = DATASETS[dataset_name]
        filepath = os.path.join(root_dir, config["filename"])
        
        if os.path.exists(filepath):
            size_mb = os.path.getsize(filepath) / 1024 / 1024
            print(f"✅ {dataset_name.upper()}: {filepath} ({size_mb:.2f} MB)")
            results[dataset_name] = True
        else:
            print(f"❌ {dataset_name.upper()}: File does not exist")
            results[dataset_name] = False
    
    return results

def main():
    parser = argparse.ArgumentParser(
        description="Download molecular datasets supported by MolGRAFT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Supported datasets:
  Classification Tasks:
    bace     - BACE-1 inhibitors (1,513 molecules)
    bbbp     - Blood-brain barrier penetration (2,039 molecules) 
    hiv      - HIV replication inhibition (41,127 molecules)
    clintox  - Clinical trial toxicity (1,477 processed molecules)
    tox21    - Toxicity across 12 endpoints (7,831 molecules)
    muv      - Maximum unbiased validation (93,087 molecules)
    sider    - Side effect resource (1,427 molecules)
    toxcast  - Toxicity forecaster (8,576 processed molecules)
  
  Regression Tasks:
    esol          - Aqueous solubility (1,128 molecules)
    freesolv      - Hydration free energy (642 molecules) 
    lipophilicity - Octanol-water distribution coefficient (4,200 molecules)

Examples:
  python scripts/download_datasets.py                    # Download all datasets
  python scripts/download_datasets.py --datasets bace esol   # Download classification and regression datasets
  python scripts/download_datasets.py --verify          # Only verify downloaded files
        """
    )
    
    parser.add_argument(
        "--datasets", 
        nargs="+", 
        choices=list(DATASETS.keys()),
        default=list(DATASETS.keys()),
        help="Select datasets to download (default: all)"
    )
    
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Output directory (default: current directory)"
    )
    
    parser.add_argument(
        "--verify",
        action="store_true", 
        help="Only verify downloaded files, do not download"
    )
    
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download existing files"
    )
    
    args = parser.parse_args()
    
    root_dir = os.path.abspath(args.output_dir)
    print(f"📁 Target directory: {root_dir}")
    print(f"📋 Datasets: {', '.join(args.datasets)}\n")
    
    if args.verify:
        results = verify_datasets(root_dir, args.datasets)
        missing = [name for name, exists in results.items() if not exists]
        if missing:
            print(f"\n⚠️  Missing datasets: {', '.join(missing)}")
            print("Please run download command to get these files")
            sys.exit(1)
        else:
            print(f"\n✅ All dataset files exist!")
            sys.exit(0)
    
    success_count = 0
    total_count = len(args.datasets)
    
    for dataset_name in args.datasets:
        config = DATASETS[dataset_name]
        filepath = os.path.join(root_dir, config["filename"])
        
        if os.path.isfile(filepath) and os.path.getsize(filepath) > 0 and not args.force:
            size_mb = os.path.getsize(filepath) / 1024 / 1024
            print(f"⏭️  Skip {dataset_name.upper()}: File already exists ({size_mb:.2f} MB)")
            success_count += 1
            continue
        
        if download_file(config["url"], filepath, config["description"]):
            success_count += 1
    
    print(f"📊 Download completed: {success_count}/{total_count}")
    
    if success_count == total_count:
        print("✅ All datasets downloaded successfully!")
        print("\n🚀 Next you can run:")
        print(f'   cd "{root_dir}"')
        print(f"   python process_raw_datasets.py --dataset {args.datasets[0]} --model scibert --scibert_path allenai/scibert_scivocab_uncased")
    else:
        print("⚠️  Some datasets failed to download, please check network connection and retry")
        sys.exit(1)

if __name__ == "__main__":
    main()
