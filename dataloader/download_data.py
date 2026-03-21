# from ..signal_biopsy_core.io.file_fetcher import fetch_ush5_file
from google.cloud.storage import Client

from pathlib import Path

BUCKET = "sptb_processed"
exp_name = '0003490e_20250611'
# fetch_ush5_file(exp_name, local_dir = '/home/tom_sharon/Projects/dbua/data')
raw_path = Path(r"https://storage.googleapis.com/sptb_processed/did/raw/") 

def fetch_files(exam_ids: list[str], ftype: str, local_dir: str | Path, bucket=None):
    """
    Fetch files of a specific type (e.g., 'raw', 'can', 'exam') for given exam IDs
    Args:
        exam_ids (list[str]): List of exam IDs to fetch.
        ftype (str): Type of file to fetch ('raw', 'can', 'exam').
        dir (str | Path): Directory where the files will be saved.
        bucket: GCP bucket to use for fetching files.
    """
    if bucket is None:
        bucket = get_bucket()
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(exam_ids, str):
        exam_ids = [exam_ids]
    for eid in exam_ids:
        file_path = local_dir / f"{eid}.{ftype}"
        if not file_path.exists():
            if ftype == 'ush5':
                blob = bucket.blob(f"data/ush5/{eid}.ush5")
            else:
                blob = bucket.blob(f"did/raw/{eid}.{ftype}")
            blob.download_to_filename(str(file_path))

def get_bucket():
    client = Client()
    bucket = client.bucket(BUCKET)
    return bucket



fetch_files(exam_ids=exp_name, ftype='ush5', local_dir=Path("/home/tom_sharon/Projects/cd_feature_extraction/data"))