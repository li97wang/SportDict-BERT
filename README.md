# SportDict-BERT

Lexicon, annotation guideline and code of the paper cited below.

## Files

| Path | Content |
|---|---|
| `lexicon/SportDict.csv` | sports sentiment lexicon, 30,544 entries |
| `annotation_guideline.md` | annotation guideline (Chinese) |
| `reproduce.py` | recomputes the results from the saved outputs of the three paths |
| `requirements.txt` | package versions |

`lexicon/SportDict.csv`:

| Column | Description |
|---|---|
| `word` | entry |
| `polarity` | 1 positive, 0 negative |
| `intensity` | 1 to 9 |
| `source` | `base lexicon` (DUTIR ontology and NTUSD) or `sports vocabulary` (sports terms and entries added from the comments) |

Polarity and intensity are estimated from the 73,723 labelled Sina Weibo comments of the three domains (football, table tennis, and dragon and lion dance), so each entry has one polarity and one intensity. The lexicons used in the experiments of the paper are estimated within each training partition of one domain, and their values therefore differ from those in this file.

## Code

`reproduce.py` contains the lexicon estimation, the rules of the ESR path, the fusion rules, and the evaluation. It reads `data/<domain>.csv` (labels, near-duplicate groups and fold assignments) and `path_outputs/<domain>.csv.gz` (saved outputs of the three paths), which are not in this repository. With these files in place:

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python reproduce.py
```

Tested with Python 3.12 on a CPU; ten to fifteen minutes. The script prints Tables 1 to 5, S5 and S11(a); the external baselines of Table 1 are not recomputed.

## Other materials

The comment texts, their labels, near-duplicate groups and fold assignments, the base list from which the lexicon is estimated, and the saved path outputs are not public. The corresponding author provides them for non-commercial academic research to researchers who agree not to redistribute them and not to identify or contact the authors of the comments.

## License

- **Code** (`reproduce.py`): MIT License, see `LICENSE`.
- **Annotation guideline and lexicon entries whose source is `sports vocabulary`**: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **Lexicon entries whose source is `base lexicon`** follow the licences of the DUTIR affective lexicon ontology (academic research use) and of the National Taiwan University Sentiment Dictionary (NTUSD; MIT), reproduced in `LICENSE`; publications using them should cite the second and third entries below.

## Citation

```
@unpublished{wang2026sportdictbert,
  title  = {Neural-Symbolic Late Fusion with Auditable Path Weights for Chinese Sports Sentiment Analysis},
  author = {Wang, Haitao and Guan, Jianliang and Zhao, Mujuan and Huang, Mengmeng and Tong, Tianchi},
  note   = {Manuscript under review},
  year   = {2026}
}

@article{xu2008affective,
  title   = {Constructing the affective lexicon ontology},
  author  = {Xu, L. and Lin, H. and Pan, Y. and Ren, H. and Chen, J.},
  journal = {Journal of the China Society for Scientific and Technical Information},
  volume  = {27},
  pages   = {180--185},
  year    = {2008}
}

@article{ku2007mining,
  title   = {Mining opinions from the {W}eb: Beyond relevance retrieval},
  author  = {Ku, Lun-Wei and Chen, Hsin-Hsi},
  journal = {Journal of the American Society for Information Science and Technology},
  volume  = {58},
  pages   = {1838--1850},
  year    = {2007}
}
```

## Contact

Tianchi Tong, t_c_tong@163.com, for the other materials.
