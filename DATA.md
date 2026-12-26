# Getting the data

We use three categories of the public [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) dataset from the McAuley Lab at UC San Diego. The data is not included in this repository.

Each category needs two files:

- **Ratings:** the 5-core, rating-only file (`<dataset>.csv`)
- **Item metadata:** titles and descriptions (`meta_<dataset>.jsonl`)

## Download

Run this from the repository folder. Remove any dataset you don't need from the first line.

```bash
for DATASET in Grocery_and_Gourmet_Food Beauty_and_Personal_Care Books; do
    URL=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023
    mkdir -p data/$DATASET
    curl -fL $URL/benchmark/5core/rating_only/$DATASET.csv.gz | gunzip > data/$DATASET/$DATASET.csv
    curl -fL $URL/raw/meta_categories/meta_$DATASET.jsonl.gz | gunzip > data/$DATASET/meta_$DATASET.jsonl
done
```
## Expected layout

```
data/
└── Grocery_and_Gourmet_Food/
    ├── Grocery_and_Gourmet_Food.csv
    └── meta_Grocery_and_Gourmet_Food.jsonl
```