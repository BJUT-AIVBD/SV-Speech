# SV-Speech
**SV-Speech** is a speech dataset designed to evaluate automatic speech recognition (ASR) on colloquial and non-standard speech in short videos. The dataset covers a range of complex speech characteristics and provides a complementary benchmark for evaluating ASR systems in real-world short-video scenarios.

All resources in SV-Speech are available free of charge to research institutions and individuals for academic and non-commercial research. Copyright in the audio materials remains with their respective rights holders. Commercial use is strictly prohibited.

## SV-Speech Dataset Statistics

| Split | Total Utterances | Original Utterances | Source Videos |
| --- | :---: | :---: | :---: |
| Training | 1,392 | 348 | 207 |
| Dev | 288 | 72 | 48 |
| Test | 284 | 71 | 50 |

You can access this dataset via this [link](https://pan.baidu.com/s/1u9a-1j8IK706hZGZszd3JA?pwd=safh).


## Project Page

This [page](https://gala-demo.tail8de666.ts.net/) presents a demo of our work. The corresponding source code is available in the [GALA/](./GALA/) folder.
<img width="865" height="178" alt="image" src="https://github.com/user-attachments/assets/fe948e76-4b6b-4bb7-b355-d246a561d350" />


## WER Evaluation Protocol

To ensure consistency and reproducibility in WER evaluation, we provide the text normalization code used in our experiments in the [GALA/](./GALA/) folder. The script applies consistent normalization to reference transcripts and model recognition outputs before WER calculation.

**The following examples illustrate the text normalization procedure.**


<img width="865" height="445" alt="image" src="https://github.com/user-attachments/assets/62f161d1-f616-4639-9f86-08ca0b9a2473" />
