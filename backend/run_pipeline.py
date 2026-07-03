import sys
import logging
from pathlib import Path

# Add backend directory to path
sys.path.insert(0, str(Path(__file__).parent))

from parser import parse_fasta, get_feature_columns, encode_stachelhaus
from trainer import train_models
from umap_engine import compute_umap, build_umap_plot, save_umap_png
from main import FASTA_PATH, MODELS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger("pipeline")

def run_all():
    logger.info(f"=== Starting End-to-End Pipeline ===")
    logger.info(f"1. Locating FASTA dataset: {FASTA_PATH}")
    
    if not FASTA_PATH.exists():
        logger.error(f"FASTA dataset not found at {FASTA_PATH}!")
        return

    # 1. Parse Data
    logger.info("2. Parsing FASTA (this will extract features using single-pass optimization)...")
    def _parse_prog(c, t):
        if c % 5000 == 0 and c > 0:
            logger.info(f"   Parsed {c}/{t} sequences...")
            
    df = parse_fasta(str(FASTA_PATH), min_length=50, progress_callback=_parse_prog)
    logger.info(f"   Done parsing! Total valid sequences: {len(df)}")
    
    # 2. Encode Stachelhaus
    logger.info("3. Encoding Stachelhaus positions (One-Hot)...")
    df_enc = encode_stachelhaus(df)
    feature_cols = get_feature_columns(df_enc)
    logger.info(f"   Extracted {len(feature_cols)} numeric features.")
    
    # 3. Train ML Models
    logger.info("4. Training Random Forest models with homology-aware splitting...")
    def _train_prog(pct, msg):
        logger.info(f"   [Train {pct}%] {msg}")
        
    results = train_models(df_enc, feature_cols, progress_callback=_train_prog)
    logger.info("   Model training complete and saved to disk.")
    
    # 4. Compute UMAP
    logger.info("5. Computing UMAP dimensionality reduction (may take a minute)...")
    X = df_enc[feature_cols].fillna(0).values
    emb = compute_umap(X, n_neighbors=15, min_dist=0.1)
    
    logger.info("6. Building UMAP plot and saving static PNG...")
    fig_dict = build_umap_plot(emb, df_enc)
    save_umap_png(fig_dict, str(MODELS_DIR.parent / "reports" / "umap_coordinates.png"))
    
    logger.info("=== Pipeline Complete! ===")
    logger.info("You can now run `python backend/main.py` and the pre-trained models will load instantly!")

if __name__ == "__main__":
    run_all()
