# ST-Camba: A decoupled-free spatiotemporal graph fusion state space model with linear complexity for efficient traffic forecasting

This is the official repository of our work `ST-Camba`, the paper is currently posted on *Information Fusion*.


## Requirements

```bash
einops==0.4.1
mamba_ssm==2.2.6.post3
numpy==1.19.5
scikit_learn==1.7.2
scipy==1.16.3
torch==2.9.0
torchinfo==1.8.0
```

## Model Architecture

![ST-Camba Architecture](figures/architecture.png)

## Datasets

| Name      | Domain          | Length  | Time Series Count |
|-----------|-----------------|---------|-------------------|
| METR-LA   | Traffic Speed   | 34,272  | 207               |
| PEMS-BAY  | Traffic Speed   | 52,116  | 325               |
| PEMS03    | Traffic Flow    | 26,208  | 358               |
| PEMS04    | Traffic Flow    | 16,992  | 307               |
| PEMS07    | Traffic Flow    | 28,224  | 883               |
| PEMS08    | Traffic Flow    | 17,856  | 170               |

> 💡 **Note**: Download datasets from [BasicTS Datasets Repository](https://github.com/GestaltCogTeam/BasicTS/tree/master/datasets)

## Model Training/Testing

Using the following commands to Train/Test ST-Camba model on PEMS03/04/07/08, METR-LA and PEMS-BAY respectively. You can also optionally change the model parameters in the file `main.py`.

```bash
python main.py -dataset=PEMS04 -model=ST-Camba -seq_len=12

```

## Citation

If you find this repository useful in your research, please cite our work:

```bibtex
@article{wang2025stcamba,
    title = {ST-Camba: A decoupled-free spatiotemporal graph fusion state space model with linear complexity for efficient traffic forecasting},
    journal = {Information Fusion},
    volume = {126},
    pages = {103495},
    year = {2026},
    issn = {1566-2535},
    doi = {https://doi.org/10.1016/j.inffus.2025.103495}
}
```

