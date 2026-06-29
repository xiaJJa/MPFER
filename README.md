# MPFER
## Requirements
```text
PyTorch 2.0.1 
PyTorch Geometric 2.4.0
torch-cluster 1.6.3 
torch-scatter 2.1.2 
torch-sparse 0.6.18 
numpy 1.23.5 
scipy 1.11.1 
scikit-learn 1.6.1 
networkX 3.1 
pandas 2.2.3 
matplotlib 3.7.1
tqdm 4.67.1
```
## Running the Code
```bash
python src/main.py --gnn <gnn_type> --k <gnn_layers> --epochs <num_epochs> --dataset <dataset_name> --use-pe --pe-dim <pe_dimension>
```
