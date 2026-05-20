# Last-FM dataset for KGIF-style training

Place the raw Last-FM files inside this folder at `data/lastfm/`:

```
CS_274_Project/
└── data/
    └── lastfm/
        ├── train.txt              # user_id item_id item_id ...
        ├── test.txt               # user_id item_id item_id ...
        ├── kg_final.txt           # head relation tail
        ├── item_list.txt          # original_item_id remap_item_id freebase_id
        ├── entity_list.txt        # original_entity_id remap_entity_id
        └── relation_list.txt      # relation_uri remap_relation_id
```

After preprocessing, the following will be added in the same folder:

```
train_kgif.txt    # 70% per-user split
valid_kgif.txt    # 10% per-user split
test_kgif.txt     # 20% per-user split
```

The KG files (`kg_final.txt`, `item_list.txt`, `entity_list.txt`,
`relation_list.txt`) are **not modified** by preprocessing.

## Approximate KGIF Last-FM statistics

| Quantity                       | KGIF paper |
|--------------------------------|------------|
| Users                          | 23,566     |
| Items                          | 48,123     |
| User-item interactions (raw)   | ~3,034,796 |
| KG triplets                    | 464,567    |
| Relations                      | 9          |
| Total entities (entity_list)   | 106,389    |
| Non-item attribute entities    | 58,266     |

The preprocessing script prints these same statistics from your data so you
can verify the numbers match.
