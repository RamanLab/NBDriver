# NBDriver

[![Paper](https://img.shields.io/badge/Cancers-10.3390%2Fcancers13102366-2ea44f)](https://doi.org/10.3390/cancers13102366) [![Project page](https://img.shields.io/badge/Project_page-ramanlab.github.io-ee2128)](https://ramanlab.github.io/software/nbdriver/) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
NBDriver (<ins>N</ins>EIGH<ins>B</ins>ORHOOD <ins>Driver</ins>) is a tool used to differentiate between driver and passenger mutations using features derived from the neighborhood sequences of somatic mutations.

## Table of Contents

- [Description](#description)
- [Overall Workflow of NBDriver](#overall-workflow-of-NBDriver)
- [Data](#data)
- [Dependencies](#dependencies)
- [Preprint Link](#links)
- [Acknowledgements](#acknowledgements)

## Description
Using missense mutation data from experimental assays, we build a binary classifier by extracting features from the neighborhood sequences of driver and passenger mutations. Our key results are three-fold. First, we use generative models to derive the distances between the underlying probability estimates of the neighborhood sequences for the two classes of mutations. Then, we build robust classification models using repeated cross-validation experiments to derive the median values of the metrics designed to estimate the classification performances. Finally, we demonstrate our models’ ability to predict unseen coding mutations from independent test datasets derived from large mutational databases. 

## Overall Workflow of NBDriver
The Brown et al. dataset was used as training data for our analysis. Raw nucleotide sequences surrounding the mutations published in this study were extracted from the reference genome build GRCH37. Then, seven feature representations, namely, TFIDF Vectorizer (*k*-mer sizes 2,3 and 4), Count Vectorizer (*k*-mer sizes 2,3 and 4) and One-hot encoding were used to convert the string-based features to numerical formats. This was followed by estimating the underlying probability distributions using kernel density estimation and repeated cross-validation experiments using Random Forests, KDE classifer and Extra Trees classifier. The final model (NBDriver) was obtained using a training set derived after removing all overalapping mutations between Brown et al. and an independent test set published by Martelotto et al. Subsequent validation with four separate independent validation sets containing pathogenic data from landamrk studies was also performed to judge the ability of NBDriver in predicting unseen test instances. The overall workflow is summarized below.  

![workflow](https://user-images.githubusercontent.com/7888886/108258402-f6321b00-7185-11eb-80b5-faaaf5cc03f6.png)

## Data
Training data was derived from a study by Brown et al., where they published mutation data from experimental assays labelled as drivers/passengers.
><cite>Brown AL, Li M, Goncearenco A, Panchenko AR (2019) Finding driver mutations in cancer: Elucidating the role of background mutational processes. PLOS Computational Biology 15(4): e1006981. https://doi.org/10.1371/journal.pcbi.1006981</cite>  

Independent test dataset from a benchamrking study by Martelotto et al. consisted of 989 labelled driver and passenger mutations. 
><cite>Martelotto, L.G., Ng, C.K., De Filippo, M.R. et al. Benchmarking mutation effect prediction algorithms using functionally validated cancer-related missense mutations. Genome Biol 15, 484 (2014). https://doi.org/10.1186/s13059-014-0484-1</cite>  

## Dependencies
scikit-learn - 0.22.1  
pandas - 0.25.3  
numpy - 1.18.5  
imblearn - 0.5.0  
ggplot2 - 3.3.2  
reshape2 - 1.4.4   
stringr - 1.4.0  
tidyr - 1.1.2  
readr - 1.4.0  
caret - 6.0.86

## Citation

If you use NBDriver in your work, please cite:

> Shayantan Banerjee, Karthik Raman, Balaraman Ravindran (2021). Sequence neighborhoods enable reliable prediction of pathogenic mutations in cancer genomes. *Cancers* **13**:2366. [doi:10.3390/cancers13102366](https://doi.org/10.3390/cancers13102366)

```bibtex
@article{Banerjee2021Sequence,
  author  = {Shayantan Banerjee and Karthik Raman and Balaraman Ravindran},
  title   = {Sequence neighborhoods enable reliable prediction of pathogenic mutations in cancer genomes},
  journal = {Cancers},
  year    = {2021},
  volume  = {13},
  pages   = {2366},
  doi     = {10.3390/cancers13102366}
}
```

## Learn more

- **Project page:** [ramanlab.github.io/software/nbdriver](https://ramanlab.github.io/software/nbdriver/): an overview, how others have used it, and related publications
- **Lab:** [Computational Systems Biology Lab, IIT Madras](https://ramanlab.github.io/)

### Acknowledgements
* [Initiative for Biological Systems Engineering](https://ibse.iitm.ac.in/)
* [Robert Bosch Centre for Data Science and Artificial Intelligence (RBCDSAI)](https://rbcdsai.iitm.ac.in/)

<img title="IBSE logo" src="https://github.com/RBC-DSAI-IITM/rbc-dsai-iitm.github.io/blob/master/images/IBSE_logo.png" height="200" width="200"><img title="RBC-DSAI logo" src="https://github.com/RBC-DSAI-IITM/rbc-dsai-iitm.github.io/blob/master/images/logo.jpg" height="200" width="351">

## License

Released under the [MIT License](LICENSE).
