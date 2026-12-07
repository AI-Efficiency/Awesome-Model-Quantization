# Awesome Model Quantization [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

Awesome Model Quantization is a curated, continuously updated collection of papers, benchmarks, surveys, and open-source implementations on neural network and model quantization. It spans binary and ternary networks, post-training quantization, quantization-aware training, vector and lattice quantization, low-bit LLMs, multimodal and generative models, KV-cache quantization, low-precision training, and hardware-efficient deployment. The project was initiated by [Haotong Qin](https://github.com/htqin). Thanks to all [contributors](https://github.com/AI-Efficiency/Awesome-Model-Quantization/graphs/contributors) for helping grow and maintain this collection.

## Quick Navigation

- [Research Landscape](#research-landscape)
- [Representative Works](#representative-works)
- [Benchmarks](#benchmarks) · [Survey Papers](#survey-papers)
- [Papers by Year](#papers-by-year)<br>
  [2026](#2026) · [2025](#2025) · [2024](#2024) · [2023](#2023) · [2022](#2022) · [2021](#2021) · [2020](#2020) · [2019](#2019) · [2018](#2018) · [2017](#2017) · [2016](#2016) · [2015](#2015) · [2014](#2014)
- [Books](#books) · [Related Repositories](#related-repositories) · [Researcher Homepages](#researcher-homepages) · [Contributing / Scope](#contributing--scope)

## Research Landscape

Model quantization can be organized along five dimensions:

- **Optimization:** post-training quantization (PTQ), quantization-aware training (QAT), quantized fine-tuning, data-free methods, and low-precision training.
- **Representation:** scalar, vector/codebook, lattice, binary-coded, binary/ternary, and mixed-precision quantization.
- **Error reduction:** rotations, outlier smoothing, residual reconstruction, error compensation, and sensitivity-aware methods.
- **Quantized tensors:** weights, activations, KV caches, training states, gradients, and communication.
- **Models and deployment:** vision, language, multimodal, generative, state space, and graph models, alongside edge and hardware systems.

Methods often combine several dimensions, such as PTQ with rotations and vector codebooks.

<details>
<summary><strong>🔎 Explore the taxonomy and method connections · Click to expand</strong></summary>

**Optimization paradigm**

**Post-Training Quantization (PTQ)** converts a pretrained model, often with calibration: GPTQ, SmoothQuant, AWQ, OmniQuant, QuaRot, SpinQuant, FlatQuant, BiLLM. **Quantization-Aware Training (QAT)** models quantization during optimization: PACT, LSQ, IR-Net. **Quantized Fine-Tuning / Parameter-Efficient Fine-Tuning (PEFT)** adapts low-bit models: QLoRA, QA-LoRA, LoftQ, IR-QLoRA, L4Q. **Data-Free / Zero-Shot Quantization** avoids original training data, using model statistics or synthetic samples: ZeroQ, Qimera. **Low-Precision Training** also reduces precision in training computation or stored states: INT8/FP8 training, 8-bit Optimizers.

**Representation / coding structure**

**Scalar quantization** codes individual values; **non-uniform, logarithmic, and floating-point quantization** change the available levels (AdaLog, LLM-FP4). **Vector quantization** jointly codes tuples; **codebook quantization** stores reusable representatives; **product / grouped vector quantization** partitions vectors into groups (GPTVQ, VPTQ, EPQuant). **Lattice quantization** uses structured geometric codebooks (QuIP#, NestQuant, grouped lattice vector quantizers). **Binary-coded quantization** combines binary bases (AnyBCQ); **binary / ternary quantization** constrains values to two / three levels (IR-Net, BiBERT, PT²-LLM). **Mixed precision** allocates different bit widths or formats across tensors or groups (HAWQ, SliM-LLM).

**Transformation / error handling**

**Rotation / orthogonal transforms** redistribute coordinates (QuaRot, SpinQuant); **outlier smoothing / redistribution** balances quantization difficulty (SmoothQuant, AWQ). **Residual / low-rank reconstruction** models remaining errors or outliers (LQER, SVDQuant); **error compensation** corrects quantization effects (GPTQ, First-Order Error Matters). **Saliency-aware / Hessian-aware quantization** uses importance or curvature to guide precision, reconstruction, or rounding (HAWQ, GPTQ, BiLLM). These techniques can accompany scalar or structured coding.

**Quantized object**

**Weights** (GPTQ, AWQ); **activations** (PACT); **weight + activation** (SmoothQuant, BiBERT); **KV cache** (KIVI, KVQuant, ZipCache, PM-KVQ); **training states / optimizer states** (ActNN, 8-bit Optimizers); **gradients / communication** (DoReFa-Net, SDP4Bit). Weight bit width does not imply the same activation, accumulator, or cache precision.

**Model family / deployment**

**CNNs / classical vision** (XNOR-Net, BRECQ); **Vision Transformers** (PTQ4ViT); **Large Language Models** (GPTQ, QLoRA); **multimodal / VLM / VLA** (Q-VLM, MQuant, AutoQVLA); **diffusion / generative models** (PTQ4DM, Q-Diffusion, PTQD, ViDiT-Q, SVDQuant, BinaryDM, Q-VDiT, S²Q-VDiT, QuantSparse); **Mamba / state space models** (Quamba2, SSDi8); **graph / point cloud models** (EPQuant, BiPointNet); **edge / embedded / hardware-oriented systems** (HAQ, FINN, LUT-GEMM).

For the structured-coding lineage, QuIP introduces incoherence processing for low-bit LLM quantization; QuIP# connects this direction to lattice codebooks, while QTIP uses trellis coding. GPTVQ, VPTQ, and NestQuant explore vector or lattice representations. TurboQuant and RaBitQ are also retained for their vector-quantization methodology; RaBitQ targets approximate nearest-neighbor search rather than LLM weight quantization.

Bit width alone does not specify storage overhead, arithmetic precision, or deployment speed.

</details>

## Representative Works

Selected works grouped by technical approach. **Click a category to expand** its papers, authors and method summaries. Each paper has one primary home here; the [yearly collection](#papers-by-year) includes the wider literature.

- **Foundations:** [Classical / QAT](#classical-quantization-and-qat) · [Data-free](#data-free-and-zero-shot-quantization) · [Binary / ternary](#extreme-low-bit-binary-and-ternary) · [Vector / codebook](#vector-lattice-and-codebook-quantization)
- **Language models:** [Transformer / LLM](#transformer-and-llm-quantization) · [Quantized fine-tuning](#quantized-fine-tuning) · [KV cache](#kv-cache-quantization)
- **Models and systems:** [Generative models](#diffusion-and-generative-model-quantization) · [Multimodal / state space](#multimodal-and-state-space-models) · [Vision / hardware](#vision-edge-and-hardware) · [Floating-point formats](#floating-point-and-microscaling-formats) · [Training](#low-precision-training-and-states)

**Reading the links:** Scholar opens a title search on Google Scholar, where citation counts can be viewed. Star badges show the linked GitHub repository’s stars, which may cover several papers. These are discovery aids, not rankings.

<a id="classical-quantization-and-qat"></a>

<details>
<summary><strong>Classical Quantization and QAT</strong> · 11 papers</summary>

From binary weights and learned codebooks to integer arithmetic, learned quantizers and reconstruction-based PTQ.

- **BinaryConnect: Training Deep Neural Networks with binary weights during propagations**<br>
  Matthieu Courbariaux, Yoshua Bengio, Jean-Pierre David<br>
  *NeurIPS 2015* · `Neural Networks` `QAT` `Binary Weights` · [Paper](https://arxiv.org/abs/1511.00363) · [Code](https://github.com/MatthieuCourbariaux/BinaryConnect) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22BinaryConnect%3A%20Training%20Deep%20Neural%20Networks%20with%20binary%20weights%20during%20propagations%22) [![GitHub stars](https://img.shields.io/github/stars/MatthieuCourbariaux/BinaryConnect?style=flat&label=stars&color=555)](https://github.com/MatthieuCourbariaux/BinaryConnect)<br>
  Trains neural networks with binary weights during forward and backward propagation.

- **XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks**<br>
  Mohammad Rastegari, Vicente Ordonez, Joseph Redmon, Ali Farhadi<br>
  *ECCV 2016* · `CNN` `Binary` `Weight + Activation` · [Paper](https://arxiv.org/abs/1603.05279) · [Code](https://github.com/allenai/XNOR-Net) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22XNOR-Net%3A%20ImageNet%20Classification%20Using%20Binary%20Convolutional%20Neural%20Networks%22) [![GitHub stars](https://img.shields.io/github/stars/allenai/XNOR-Net?style=flat&label=stars&color=555)](https://github.com/allenai/XNOR-Net)<br>
  Approximates convolutions with binary weights and inputs for efficient CNN inference.

- **Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding**<br>
  Song Han, Huizi Mao, William J. Dally<br>
  *ICLR 2016* · `CNN` `Weight Sharing` `Codebook` · [Paper](https://arxiv.org/abs/1510.00149) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Deep%20Compression%3A%20Compressing%20Deep%20Neural%20Networks%20with%20Pruning%2C%20Trained%20Quantization%20and%20Huffman%20Coding%22)<br>
  Combines pruning, trained weight sharing and Huffman coding, connecting learned quantization to compressed model storage.

- **PACT: Parameterized Clipping Activation for Quantized Neural Networks**<br>
  Jungwook Choi, Zhuo Wang, Swagath Venkataramani, Pierce I-Jen Chuang, Vijayalakshmi Srinivasan, Kailash Gopalakrishnan<br>
  *ICLR 2018* · `CNN` `QAT` `Activations` · [Paper](https://openreview.net/pdf?id=By5ugjyCb) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22PACT%3A%20Parameterized%20Clipping%20Activation%20for%20Quantized%20Neural%20Networks%22)<br>
  Learns activation clipping thresholds to support low-bit network training.

- **Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference**<br>
  Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, Dmitry Kalenichenko<br>
  *CVPR 2018* · `QAT` `INT8` `Integer-Only Inference` · [Paper](https://openaccess.thecvf.com/content_cvpr_2018/papers/Jacob_Quantization_and_Training_CVPR_2018_paper.pdf) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Quantization%20and%20Training%20of%20Neural%20Networks%20for%20Efficient%20Integer-Arithmetic-Only%20Inference%22)<br>
  Co-designs quantization-aware training and integer arithmetic for mobile inference, including scale and zero-point handling.

- **HAWQ: Hessian AWare Quantization of Neural Networks With Mixed-Precision**<br>
  Zhen Dong, Zhewei Yao, Amir Gholami, Michael W. Mahoney, Kurt Keutzer<br>
  *ICCV 2019* · `Mixed Precision` `Hessian-Aware` · [Paper](https://openaccess.thecvf.com/content_ICCV_2019/html/Dong_HAWQ_Hessian_AWare_Quantization_of_Neural_Networks_With_Mixed-Precision_ICCV_2019_paper.html) · [Code](https://github.com/Zhen-Dong/HAWQ) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22HAWQ%3A%20Hessian%20AWare%20Quantization%20of%20Neural%20Networks%20With%20Mixed-Precision%22) [![GitHub stars](https://img.shields.io/github/stars/Zhen-Dong/HAWQ?style=flat&label=stars&color=555)](https://github.com/Zhen-Dong/HAWQ)<br>
  Uses Hessian information to guide mixed-precision neural network quantization.

- **Learned Step Size Quantization**<br>
  Steven K. Esser, Jeffrey L. McKinstry, Deepika Bablani, Rathinakumar Appuswamy, Dharmendra S. Modha<br>
  *ICLR 2020* · `QAT` `Low-Bit` · [Paper](https://arxiv.org/abs/1902.08153) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Learned%20Step%20Size%20Quantization%22)<br>
  Learns quantizer step sizes alongside network parameters.

- **Up or Down? Adaptive Rounding for Post-Training Quantization**<br>
  Markus Nagel, Rana Ali Amjad, Mart van Baalen, Christos Louizos, Tijmen Blankevoort<br>
  *ICML 2020* · `PTQ` `Rounding` · [Paper](https://arxiv.org/abs/2004.10568) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Up%20or%20Down%3F%20Adaptive%20Rounding%20for%20Post-Training%20Quantization%22)<br>
  Optimizes rounding decisions when converting pretrained weights to low precision.

- **HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks**<br>
  Zhen Dong, Zhewei Yao, Daiyaan Arfeen, Amir Gholami, Michael Mahoney, Kurt Keutzer<br>
  *NeurIPS 2020* · `Mixed Precision` `Hessian-Aware` · [Paper](https://proceedings.neurips.cc/paper/2020/hash/d77c703536718b95308130ff2e5cf9ee-Abstract.html) · [Code](https://github.com/Zhen-Dong/HAWQ) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22HAWQ-V2%3A%20Hessian%20Aware%20trace-Weighted%20Quantization%20of%20Neural%20Networks%22) [![GitHub stars](https://img.shields.io/github/stars/Zhen-Dong/HAWQ?style=flat&label=stars&color=555)](https://github.com/Zhen-Dong/HAWQ)<br>
  Develops trace-weighted Hessian sensitivity for mixed-precision allocation.

- **BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction**<br>
  Yuhang Li, Ruihao Gong, Xu Tan, Yang Yang, Peng Hu, Qi Zhang, Fengwei Yu, Wei Wang, Shi Gu<br>
  *ICLR 2021* · `CNN` `PTQ` `Reconstruction` · [Paper](https://openreview.net/forum?id=POWv6hDd9XH) · [Code](https://github.com/yhhhli/BRECQ) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22BRECQ%3A%20Pushing%20the%20Limit%20of%20Post-Training%20Quantization%20by%20Block%20Reconstruction%22) [![GitHub stars](https://img.shields.io/github/stars/yhhhli/BRECQ?style=flat&label=stars&color=555)](https://github.com/yhhhli/BRECQ)<br>
  Uses block reconstruction to reduce post-training quantization error.

- **QDrop: Randomly Dropping Quantization for Extremely Low-bit Post-Training Quantization**<br>
  Xiuying Wei, Ruihao Gong, Yuhang Li, Xianglong Liu, Fengwei Yu<br>
  *ICLR 2022* · `PTQ` `Activations` `Reconstruction` · [Paper](https://openreview.net/forum?id=ySQH0oDyp7) · [Code](https://github.com/wimh966/QDrop) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QDrop%3A%20Randomly%20Dropping%20Quantization%20for%20Extremely%20Low-bit%20Post-Training%20Quantization%22) [![GitHub stars](https://img.shields.io/github/stars/wimh966/QDrop?style=flat&label=stars&color=555)](https://github.com/wimh966/QDrop)<br>
  Randomly bypasses activation quantization during reconstruction to improve low-bit generalization beyond the calibration data.

</details>

<a id="data-free-and-zero-shot-quantization"></a>

<details>
<summary><strong>Data-Free and Zero-Shot Quantization</strong> · 5 papers</summary>

These methods replace access to the original dataset with model statistics or generated samples; they may still require calibration or optimization.

- **Data-Free Quantization Through Weight Equalization and Bias Correction**<br>
  Markus Nagel, Mart van Baalen, Tijmen Blankevoort, Max Welling<br>
  *ICCV 2019* · `CNN` `PTQ` `Data-Free` · [Paper](https://openaccess.thecvf.com/content_ICCV_2019/html/Nagel_Data-Free_Quantization_Through_Weight_Equalization_and_Bias_Correction_ICCV_2019_paper.html) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Data-Free%20Quantization%20Through%20Weight%20Equalization%20and%20Bias%20Correction%22)<br>
  Equalizes channel ranges and corrects quantization-induced bias using model parameters and statistics.

- **ZeroQ: A Novel Zero Shot Quantization Framework**<br>
  Yaohui Cai, Zhewei Yao, Zhen Dong, Amir Gholami, Michael W. Mahoney, Kurt Keutzer<br>
  *CVPR 2020* · `CNN` `Data-Free` `Mixed Precision` · [Paper](https://arxiv.org/abs/2001.00281) · [Code](https://github.com/amirgholami/ZeroQ) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22ZeroQ%3A%20A%20Novel%20Zero%20Shot%20Quantization%20Framework%22) [![GitHub stars](https://img.shields.io/github/stars/amirgholami/ZeroQ?style=flat&label=stars&color=555)](https://github.com/amirgholami/ZeroQ)<br>
  Synthesizes calibration inputs from batch-normalization statistics to quantize without the original training dataset.

- **Diversifying Sample Generation for Accurate Data-Free Quantization**<br>
  Xiangguo Zhang, Haotong Qin, Yifu Ding, Ruihao Gong, Qinghua Yan, Renshuai Tao, Yuhang Li, Fengwei Yu, Xianglong Liu<br>
  *CVPR 2021* · Oral · `CNN` `Data-Free` `Synthetic Data` `PTQ` · [Paper](https://arxiv.org/abs/2103.01049) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Diversifying%20Sample%20Generation%20for%20Accurate%20Data-Free%20Quantization%22)<br>
  Relaxes batch-normalization statistic matching and varies layer-wise emphasis to diversify synthetic calibration samples for data-free quantization.

- **Diverse Sample Generation: Pushing the Limit of Generative Data-Free Quantization**<br>
  Haotong Qin, Yifu Ding, Xiangguo Zhang, Jiakai Wang, Xianglong Liu, Jiwen Lu<br>
  *IEEE TPAMI 2023* · `CNN` `Data-Free` `PTQ + QAT` `Sample Diversity` · [Paper](https://doi.org/10.1109/TPAMI.2023.3272925) · [Code](https://github.com/htqin/DSG) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Diverse%20Sample%20Generation%3A%20Pushing%20the%20Limit%20of%20Generative%20Data-Free%20Quantization%22) [![GitHub stars](https://img.shields.io/github/stars/htqin/DSG?style=flat&label=stars&color=555)](https://github.com/htqin/DSG)<br>
  Extends the CVPR 2021 DSG method with theoretical analysis and inter-sample decorrelation, improving synthetic-data generation for both PTQ and QAT.

- **LLM-QAT: Data-Free Quantization Aware Training for Large Language Models**<br>
  Zechun Liu, Barlas Oguz, Changsheng Zhao, Ernie Chang, Pierre Stock, Yashar Mehdad, Yangyang Shi, Raghuraman Krishnamoorthi, Vikas Chandra<br>
  *ACL Findings 2024* · `LLM` `QAT` `Data-Free` `KV Cache` · [Paper](https://aclanthology.org/2024.findings-acl.26/) · [Code](https://github.com/facebookresearch/LLM-QAT) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22LLM-QAT%3A%20Data-Free%20Quantization%20Aware%20Training%20for%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/facebookresearch/LLM-QAT?style=flat&label=stars&color=555)](https://github.com/facebookresearch/LLM-QAT)<br>
  Uses the pretrained model’s generated text for distillation-based QAT of weights, activations and KV caches.

</details>

<a id="transformer-and-llm-quantization"></a>

<details>
<summary><strong>Transformer and LLM Quantization</strong> · 11 papers</summary>

Weight-only compression, weight–activation quantization and QAT address different deployment needs. Sparse outlier handling and rotations offer complementary ways to control error.

- **LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale**<br>
  Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer<br>
  *NeurIPS 2022* · `Transformer` `INT8` `Mixed Precision` · [Paper](https://arxiv.org/abs/2208.07339) · [Code](https://github.com/bitsandbytes-foundation/bitsandbytes) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22LLM.int8%28%29%3A%208-bit%20Matrix%20Multiplication%20for%20Transformers%20at%20Scale%22) [![GitHub stars](https://img.shields.io/github/stars/bitsandbytes-foundation/bitsandbytes?style=flat&label=stars&color=555)](https://github.com/bitsandbytes-foundation/bitsandbytes)<br>
  Enables 8-bit matrix multiplication at transformer scale while handling outlier features in higher precision.

- **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers**<br>
  Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh<br>
  *ICLR 2023* · `LLM` `PTQ` `Weights` · [Paper](https://arxiv.org/abs/2210.17323) · [Code](https://github.com/IST-DASLab/gptq) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22GPTQ%3A%20Accurate%20Post-Training%20Quantization%20for%20Generative%20Pre-trained%20Transformers%22) [![GitHub stars](https://img.shields.io/github/stars/IST-DASLab/gptq?style=flat&label=stars&color=555)](https://github.com/IST-DASLab/gptq)<br>
  Uses approximate second-order information and error compensation for low-bit weight quantization.

- **SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models**<br>
  Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, Song Han<br>
  *ICML 2023* · `LLM` `PTQ` `Weight + Activation` · [Paper](https://arxiv.org/abs/2211.10438) · [Code](https://github.com/mit-han-lab/smoothquant) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22SmoothQuant%3A%20Accurate%20and%20Efficient%20Post-Training%20Quantization%20for%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/mit-han-lab/smoothquant?style=flat&label=stars&color=555)](https://github.com/mit-han-lab/smoothquant)<br>
  Redistributes activation outlier difficulty into weights to enable low-precision matrix multiplication.

- **AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration**<br>
  Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, Song Han<br>
  *MLSys 2024* · `LLM` `PTQ` `Weights` `Saliency-Aware` · [Paper](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html) · [Code](https://github.com/mit-han-lab/llm-awq) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22AWQ%3A%20Activation-aware%20Weight%20Quantization%20for%20On-Device%20LLM%20Compression%20and%20Acceleration%22) [![GitHub stars](https://img.shields.io/github/stars/mit-han-lab/llm-awq?style=flat&label=stars&color=555)](https://github.com/mit-han-lab/llm-awq)<br>
  Uses activation information to guide weight quantization for on-device compression and acceleration.

- **OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models**<br>
  Wenqi Shao, Mengzhao Chen, Zhaoyang Zhang, Peng Xu, Lirui Zhao, Zhiqian Li, Kaipeng Zhang, Peng Gao, Yu Qiao, Ping Luo<br>
  *ICLR 2024* · `LLM` `PTQ` `Calibration` · [Paper](https://openreview.net/forum?id=8Wuvhh0LYW) · [Code](https://github.com/OpenGVLab/OmniQuant) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22OmniQuant%3A%20Omnidirectionally%20Calibrated%20Quantization%20for%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/OpenGVLab/OmniQuant?style=flat&label=stars&color=555)](https://github.com/OpenGVLab/OmniQuant)<br>
  Optimizes clipping and equivalent transformations to calibrate low-bit LLMs.

- **QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs**<br>
  Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, James Hensman<br>
  *NeurIPS 2024* · `LLM` `PTQ` `4-Bit` `Rotation` · [Paper](https://arxiv.org/abs/2404.00456) · [Code](https://github.com/spcl/QuaRot) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QuaRot%3A%20Outlier-Free%204-Bit%20Inference%20in%20Rotated%20LLMs%22) [![GitHub stars](https://img.shields.io/github/stars/spcl/QuaRot?style=flat&label=stars&color=555)](https://github.com/spcl/QuaRot)<br>
  Uses rotations to suppress outliers and enable 4-bit inference.

- **SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression**<br>
  Tim Dettmers, Ruslan Svirschevski, Vage Egiazarian, Denis Kuznedelev, Elias Frantar, Saleh Ashkboos, Alexander Borzunov, Torsten Hoefler, Dan Alistarh<br>
  *ICLR 2024* · `LLM` `PTQ` `Weights` `Sparse Outliers` · [Paper](https://openreview.net/forum?id=Q1u25ahSuy) · [Code](https://github.com/Vahe1994/SpQR) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22SpQR%3A%20A%20Sparse-Quantized%20Representation%20for%20Near-Lossless%20LLM%20Weight%20Compression%22) [![GitHub stars](https://img.shields.io/github/stars/Vahe1994/SpQR?style=flat&label=stars&color=555)](https://github.com/Vahe1994/SpQR)<br>
  Separates sensitive outlier weights into a sparse higher-precision component while quantizing the remaining weights.

- **SqueezeLLM: Dense-and-Sparse Quantization**<br>
  Sehoon Kim, Coleman Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W. Mahoney, Kurt Keutzer<br>
  *ICML 2024* · `LLM` `PTQ` `Non-uniform` `Sparse Outliers` · [Paper](https://openreview.net/forum?id=0jpbpFia8m) · [Code](https://github.com/SqueezeAILab/SqueezeLLM) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22SqueezeLLM%3A%20Dense-and-Sparse%20Quantization%22) [![GitHub stars](https://img.shields.io/github/stars/SqueezeAILab/SqueezeLLM?style=flat&label=stars&color=555)](https://github.com/SqueezeAILab/SqueezeLLM)<br>
  Combines sensitivity-weighted non-uniform scalar quantization with a sparse component for outlier weights.

- **SpinQuant: LLM Quantization with Learned Rotations**<br>
  Zechun Liu, Changsheng Zhao, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, Tijmen Blankevoort<br>
  *ICLR 2025* · `LLM` `PTQ` `Learned Rotation` · [Paper](https://iclr.cc/virtual/2025/poster/28338) · [Code](https://github.com/facebookresearch/SpinQuant) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22SpinQuant%3A%20LLM%20Quantization%20with%20Learned%20Rotations%22) [![GitHub stars](https://img.shields.io/github/stars/facebookresearch/SpinQuant?style=flat&label=stars&color=555)](https://github.com/facebookresearch/SpinQuant)<br>
  Learns rotations to make LLM representations more amenable to quantization.

- **FlatQuant: Flatness Matters for LLM Quantization**<br>
  Yuxuan Sun, Ruikang Liu, Haoli Bai, Han Bao, Kang Zhao, Yuening Li, Jiaxin Hu, Xianzhi Yu, Lu Hou, Chun Yuan, Xin Jiang, Wulong Liu, Jun Yao<br>
  *ICML 2025* · `LLM` `PTQ` `Transformation` · [Paper](https://proceedings.mlr.press/v267/sun25l.html) · [Code](https://github.com/ruikangliu/FlatQuant) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22FlatQuant%3A%20Flatness%20Matters%20for%20LLM%20Quantization%22) [![GitHub stars](https://img.shields.io/github/stars/ruikangliu/FlatQuant?style=flat&label=stars&color=555)](https://github.com/ruikangliu/FlatQuant)<br>
  Targets distribution flatness to improve LLM quantization.

- **EfficientQAT: Efficient Quantization-Aware Training for Large Language Models**<br>
  Mengzhao Chen, Wenqi Shao, Peng Xu, Jiahao Wang, Peng Gao, Kaipeng Zhang, Ping Luo<br>
  *ACL 2025* · `LLM` `QAT` `Low-Bit` · [Paper](https://aclanthology.org/2025.acl-long.498/) · [Code](https://github.com/OpenGVLab/EfficientQAT) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22EfficientQAT%3A%20Efficient%20Quantization-Aware%20Training%20for%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/OpenGVLab/EfficientQAT?style=flat&label=stars&color=555)](https://github.com/OpenGVLab/EfficientQAT)<br>
  Trains block parameters first, then quantization parameters end to end, to reduce the cost of LLM QAT.

</details>

<a id="quantized-fine-tuning"></a>

<details>
<summary><strong>Quantized Fine-Tuning</strong> · 6 papers</summary>

QLoRA and related methods adapt low-bit bases with low-rank updates; PV-Tuning also optimizes discrete compressed representations.

- **QLoRA: Efficient Finetuning of Quantized LLMs**<br>
  Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer<br>
  *NeurIPS 2023* · `LLM` `PEFT` `4-Bit` · [Paper](https://neurips.cc/virtual/2023/poster/71815) · [Code](https://github.com/artidoro/qlora) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QLoRA%3A%20Efficient%20Finetuning%20of%20Quantized%20LLMs%22) [![GitHub stars](https://img.shields.io/github/stars/artidoro/qlora?style=flat&label=stars&color=555)](https://github.com/artidoro/qlora)<br>
  Fine-tunes low-rank adapters through a frozen 4-bit quantized base model.

- **QA-LoRA: Quantization-Aware Low-Rank Adaptation of Large Language Models**<br>
  Yuhui Xu, Lingxi Xie, Xiaotao Gu, Xin Chen, Heng Chang, Hengheng Zhang, Zhengsu Chen, Xiaopeng Zhang, Qi Tian<br>
  *ICLR 2024* · `LLM` `PEFT` `Quantization-Aware` · [Paper](https://openreview.net/forum?id=WvFoJccpo8) · [Code](https://github.com/yuhuixu1993/qa-lora) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QA-LoRA%3A%20Quantization-Aware%20Low-Rank%20Adaptation%20of%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/yuhuixu1993/qa-lora?style=flat&label=stars&color=555)](https://github.com/yuhuixu1993/qa-lora)<br>
  Combines quantization-aware optimization with low-rank adaptation.

- **LoftQ: LoRA-Fine-Tuning-aware Quantization for Large Language Models**<br>
  Yixiao Li, Yifan Yu, Chen Liang, Pengcheng He, Nikos Karampatziakis, Weizhu Chen, Tuo Zhao<br>
  *ICLR 2024* · `LLM` `PEFT` `Low-Bit` · [Paper](https://openreview.net/forum?id=LzPWWPAdY4) · [Code](https://github.com/yxli2123/LoftQ) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22LoftQ%3A%20LoRA-Fine-Tuning-aware%20Quantization%20for%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/yxli2123/LoftQ?style=flat&label=stars&color=555)](https://github.com/yxli2123/LoftQ)<br>
  Aligns quantization with LoRA initialization to reduce the error encountered during adaptation.

- **Accurate LoRA-Finetuning Quantization of LLMs via Information Retention**<br>
  Haotong Qin, Xudong Ma, Xingyu Zheng, Xiaoyang Li, Yang Zhang, Shouda Liu, Jie Luo, Xianglong Liu, Michele Magno<br>
  *ICML 2024* · `LLM` `PEFT` `Information-Aware` · [Paper](https://proceedings.mlr.press/v235/qin24b.html) · [Code](https://github.com/htqin/IR-QLoRA) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Accurate%20LoRA-Finetuning%20Quantization%20of%20LLMs%20via%20Information%20Retention%22) [![GitHub stars](https://img.shields.io/github/stars/htqin/IR-QLoRA?style=flat&label=stars&color=555)](https://github.com/htqin/IR-QLoRA)<br>
  Uses information retention to improve low-bit quantization and LoRA adaptation.

- **PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression**<br>
  Vladimir Malinovskii, Denis Mazur, Ivan Ilin, Denis Kuznedelev, Konstantin Burlachenko, Kai Yi, Dan Alistarh, Peter Richtarik<br>
  *NeurIPS 2024* · `LLM` `Quantized Fine-Tuning` `Discrete Optimization` · [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/091166620a04a289c555f411d8899049-Abstract-Conference.html) · [Code](https://github.com/Vahe1994/AQLM) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22PV-Tuning%3A%20Beyond%20Straight-Through%20Estimation%20for%20Extreme%20LLM%20Compression%22) [![GitHub stars](https://img.shields.io/github/stars/Vahe1994/AQLM?style=flat&label=stars&color=555)](https://github.com/Vahe1994/AQLM)<br>
  Alternates continuous and discrete optimization to fine-tune extremely compressed models, including additive-codebook representations.

- **L4Q: Parameter Efficient Quantization-Aware Fine-Tuning on Large Language Models**<br>
  Hyesung Jeon, Yulhwa Kim, Jae-Joon Kim<br>
  *ACL 2025* · `LLM` `PEFT` `QAT` · [Paper](https://aclanthology.org/2025.acl-long.99/) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22L4Q%3A%20Parameter%20Efficient%20Quantization-Aware%20Fine-Tuning%20on%20Large%20Language%20Models%22)<br>
  Combines parameter-efficient fine-tuning with quantization-aware training.

</details>

<a id="extreme-low-bit-binary-and-ternary"></a>

<details>
<summary><strong>Extreme Low-Bit, Binary and Ternary</strong> · 10 papers</summary>

Binary CNNs and transformers, post-training binarization, and native ternary pretraining have different training costs and arithmetic requirements.

- **Bi-Real Net: Enhancing the Performance of 1-bit CNNs With Improved Representational Capability and Advanced Training Algorithm**<br>
  Zechun Liu, Baoyuan Wu, Wenhan Luo, Xin Yang, Wei Liu, Kwang-Ting Cheng<br>
  *ECCV 2018* · `CNN` `Binary` `QAT` · [Paper](https://openaccess.thecvf.com/content_ECCV_2018/papers/zechun_liu_Bi-Real_Net_Enhancing_ECCV_2018_paper.pdf) · [Code](https://github.com/liuzechun/Bi-Real-net) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Bi-Real%20Net%3A%20Enhancing%20the%20Performance%20of%201-bit%20CNNs%20With%20Improved%20Representational%20Capability%20and%20Advanced%20Training%20Algorithm%22) [![GitHub stars](https://img.shields.io/github/stars/liuzechun/Bi-Real-net?style=flat&label=stars&color=555)](https://github.com/liuzechun/Bi-Real-net)<br>
  Connects real-valued intermediate activations through shortcuts to improve information flow in 1-bit CNNs.

- **Forward and Backward Information Retention for Accurate Binary Neural Networks**<br>
  Haotong Qin, Ruihao Gong, Xianglong Liu, Mingzhu Shen, Ziran Wei, Fengwei Yu, Jingkuan Song<br>
  *CVPR 2020* · `CNN` `QAT` `Binary` `1-Bit` · [Paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Qin_Forward_and_Backward_Information_Retention_for_Accurate_Binary_Neural_Networks_CVPR_2020_paper.pdf) · [Code](https://github.com/htqin/IR-Net) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Forward%20and%20Backward%20Information%20Retention%20for%20Accurate%20Binary%20Neural%20Networks%22) [![GitHub stars](https://img.shields.io/github/stars/htqin/IR-Net?style=flat&label=stars&color=555)](https://github.com/htqin/IR-Net)<br>
  Retains information in both forward activations and backward gradients when training binary neural networks.

- **ReActNet: Towards Precise Binary Neural Network with Generalized Activation Functions**<br>
  Zechun Liu, Zhiqiang Shen, Marios Savvides, Kwang-Ting Cheng<br>
  *ECCV 2020* · `CNN` `Binary` `QAT` · [Paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123590137.pdf) · [Code](https://github.com/liuzechun/ReActNet) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22ReActNet%3A%20Towards%20Precise%20Binary%20Neural%20Network%20with%20Generalized%20Activation%20Functions%22) [![GitHub stars](https://img.shields.io/github/stars/liuzechun/ReActNet?style=flat&label=stars&color=555)](https://github.com/liuzechun/ReActNet)<br>
  Learns activation shifts and reshaping functions to reduce the accuracy gap between binary and real-valued networks.

- **BiBERT: Accurate Fully Binarized BERT**<br>
  Haotong Qin, Yifu Ding, Mingyuan Zhang, Qinghua Yan, Aishan Liu, Qingqing Dang, Ziwei Liu, Xianglong Liu<br>
  *ICLR 2022* · `Transformer` `NLP` `Binary` `Weight + Activation` · [Paper](https://openreview.net/forum?id=5xEgrl_5FAJ) · [Code](https://github.com/htqin/BiBERT) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22BiBERT%3A%20Accurate%20Fully%20Binarized%20BERT%22) [![GitHub stars](https://img.shields.io/github/stars/htqin/BiBERT?style=flat&label=stars&color=555)](https://github.com/htqin/BiBERT)<br>
  Targets fully binarized BERT, extending binary networks to transformer language models.

- **BiLLM: Pushing the Limit of Post-Training Quantization for LLMs**<br>
  Wei Huang, Yangdong Liu, Haotong Qin, Ying Li, Shiming Zhang, Xianglong Liu, Michele Magno, Xiaojuan Qi<br>
  *ICML 2024* · `LLM` `PTQ` `Binary` `Extreme Low-Bit` · [Paper](https://openreview.net/forum?id=qOl2WWOqFg) · [Code](https://github.com/Aaronhuang-778/BiLLM) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22BiLLM%3A%20Pushing%20the%20Limit%20of%20Post-Training%20Quantization%20for%20LLMs%22) [![GitHub stars](https://img.shields.io/github/stars/Aaronhuang-778/BiLLM?style=flat&label=stars&color=555)](https://github.com/Aaronhuang-778/BiLLM)<br>
  Uses saliency-aware binarization to push pretrained LLM weights into the extreme low-bit regime.

- **DB-LLM: Accurate Dual-Binarization for Efficient LLMs**<br>
  Hong Chen, Chengtao Lv, Liang Ding, Haotong Qin, Xiabin Zhou, Yifu Ding, Xuebo Liu, Min Zhang, Jinyang Guo, Xianglong Liu, Dacheng Tao<br>
  *ACL Findings 2024* · `LLM` `Dual Binarization` `Extreme Low-Bit` · [Paper](https://aclanthology.org/2024.findings-acl.516/) · [Code](https://github.com/Hon-Chen/DB-LLM) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22DB-LLM%3A%20Accurate%20Dual-Binarization%20for%20Efficient%20LLMs%22) [![GitHub stars](https://img.shields.io/github/stars/Hon-Chen/DB-LLM?style=flat&label=stars&color=555)](https://github.com/Hon-Chen/DB-LLM)<br>
  Uses dual binarization to compress LLMs while retaining accuracy.

- **The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits**<br>
  Shuming Ma, Hongyu Wang, Lingxiao Ma, Lei Wang, Wenhui Wang, Shaohan Huang, Li Dong, Ruiping Wang, Jilong Xue, Furu Wei<br>
  *arXiv 2024* · `LLM` `QAT` `Ternary Weights` `8-Bit Activations` · [Paper](https://arxiv.org/abs/2402.17764) · [Code](https://github.com/microsoft/BitNet) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22The%20Era%20of%201-bit%20LLMs%3A%20All%20Large%20Language%20Models%20are%20in%201.58%20Bits%22) [![GitHub stars](https://img.shields.io/github/stars/microsoft/BitNet?style=flat&label=stars&color=555)](https://github.com/microsoft/BitNet)<br>
  Extends BitNet’s quantization-aware pretraining to ternary weights; this is a training recipe, distinct from post-training binarization.

- **ARB-LLM: Alternating Refined Binarizations for Large Language Models**<br>
  Zhiteng Li, Xianglong Yan, Tianao Zhang, Haotong Qin, Dong Xie, Jiang Tian, Zhongchao Shi, Linghe Kong, Yulun Zhang, Xiaokang Yang<br>
  *ICLR 2025* · `LLM` `Binary` `Extreme Low-Bit` · [Paper](https://openreview.net/forum?id=ZU8OdDLTts) · [Code](https://github.com/ZHITENGLI/ARB-LLM) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22ARB-LLM%3A%20Alternating%20Refined%20Binarizations%20for%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/ZHITENGLI/ARB-LLM?style=flat&label=stars&color=555)](https://github.com/ZHITENGLI/ARB-LLM)<br>
  Refines alternating binarizations for low-bit LLM representation.

- **PTQ1.61: Push the Real Limit of Extremely Low-Bit Post-Training Quantization Methods for Large Language Models**<br>
  Jiaqi Zhao, Miao Zhang, Ming Wang, Yuzhang Shang, Kaihao Zhang, Weili Guan, Yaowei Wang, Min Zhang<br>
  *ACL 2025* · `LLM` `PTQ` `Extreme Low-Bit` · [Paper](https://aclanthology.org/2025.acl-long.225/) · [Code](https://github.com/zjq0455/PTQ1.61) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22PTQ1.61%3A%20Push%20the%20Real%20Limit%20of%20Extremely%20Low-Bit%20Post-Training%20Quantization%20Methods%20for%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/zjq0455/PTQ1.61?style=flat&label=stars&color=555)](https://github.com/zjq0455/PTQ1.61)<br>
  Explores extremely low-bit post-training quantization for LLMs.

- **PT²-LLM: Post-Training Ternarization for Large Language Models**<br>
  Xianglong Yan, Chengzhu Bao, Zhiteng Li, Tianao Zhang, Kaicheng Yang, Haotong Qin, Ruobing Xie, Xingwu Sun, Yulun Zhang<br>
  *ICLR 2026* · `LLM` `PTQ` `Ternary` · [Paper](https://openreview.net/forum?id=7QZanjCD6M) · [Code](https://github.com/XIANGLONGYAN/PT2-LLM) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22PT%C2%B2-LLM%3A%20Post-Training%20Ternarization%20for%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/XIANGLONGYAN/PT2-LLM?style=flat&label=stars&color=555)](https://github.com/XIANGLONGYAN/PT2-LLM)<br>
  Converts pretrained large language models to ternary representations.

</details>

<a id="vector-lattice-and-codebook-quantization"></a>

<details>
<summary><strong>Vector, Lattice and Codebook Quantization</strong> · 12 papers</summary>

From CNN product quantization to LLM additive, lattice and trellis codes. QuIP provides the incoherence-processing precursor; RaBitQ contributes vector-search methodology.

- **Compressing Deep Convolutional Networks using Vector Quantization**<br>
  Yunchao Gong, Liu Liu, Ming Yang, Lubomir Bourdev<br>
  *arXiv 2014* · `CNN` `Vector Quantization` `Product Quantization` · [Paper](https://arxiv.org/abs/1412.6115) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Compressing%20Deep%20Convolutional%20Networks%20using%20Vector%20Quantization%22)<br>
  Studies clustering and product quantization of CNN parameters as early approaches to reducing model storage.

- **QuIP: 2-Bit Quantization of Large Language Models With Guarantees**<br>
  Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, Christopher De Sa<br>
  *NeurIPS 2023* · `LLM` `PTQ` `2-Bit` `Incoherence` · [Paper](https://neurips.cc/virtual/2023/poster/69982) · [Code](https://github.com/jerry-chee/QuIP) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QuIP%3A%202-Bit%20Quantization%20of%20Large%20Language%20Models%20With%20Guarantees%22) [![GitHub stars](https://img.shields.io/github/stars/jerry-chee/QuIP?style=flat&label=stars&color=555)](https://github.com/jerry-chee/QuIP)<br>
  Uses incoherence processing for low-bit quantization with guarantees, forming a precursor to the QuIP# lattice-codebook lineage.

- **QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks**<br>
  Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa<br>
  *ICML 2024* · `LLM` `Lattice` `Codebook` `Hadamard` · [Paper](https://arxiv.org/abs/2402.04396) · [Code](https://github.com/Cornell-RelaxML/quip-sharp) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QuIP%23%3A%20Even%20Better%20LLM%20Quantization%20with%20Hadamard%20Incoherence%20and%20Lattice%20Codebooks%22) [![GitHub stars](https://img.shields.io/github/stars/Cornell-RelaxML/quip-sharp?style=flat&label=stars&color=555)](https://github.com/Cornell-RelaxML/quip-sharp)<br>
  Combines Hadamard incoherence processing with lattice codebooks for LLM quantization.

- **QTIP: Quantization with Trellises and Incoherence Processing**<br>
  Albert Tseng, Qingyao Sun, David Hou, Christopher De Sa<br>
  *NeurIPS 2024* · `LLM` `Trellis Coding` `Incoherence` · [Paper](https://arxiv.org/abs/2406.11235) · [Code](https://github.com/Cornell-RelaxML/qtip) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QTIP%3A%20Quantization%20with%20Trellises%20and%20Incoherence%20Processing%22) [![GitHub stars](https://img.shields.io/github/stars/Cornell-RelaxML/qtip?style=flat&label=stars&color=555)](https://github.com/Cornell-RelaxML/qtip)<br>
  Combines trellis-based quantization with incoherence processing for compact LLM representation.

- **GPTVQ: The Blessing of Dimensionality for LLM Quantization**<br>
  Mart van Baalen, Andrey Kuzmin, Ivan Koryakovskiy, Markus Nagel, Peter Couperus, Cedric Bastoul, Eric Mahurin, Tijmen Blankevoort, Paul Whatmough<br>
  *arXiv 2024* · `LLM` `Vector Quantization` `Weights` · [Paper](https://arxiv.org/abs/2402.15319) · [Code](https://github.com/qualcomm-ai-research/gptvq) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22GPTVQ%3A%20The%20Blessing%20of%20Dimensionality%20for%20LLM%20Quantization%22) [![GitHub stars](https://img.shields.io/github/stars/qualcomm-ai-research/gptvq?style=flat&label=stars&color=555)](https://github.com/qualcomm-ai-research/gptvq)<br>
  Exploits joint quantization of multiple weight coordinates rather than coding each weight independently.

- **VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models**<br>
  Yifei Liu, Jicheng Wen, Yang Wang, Shengyu Ye, Li Lyna Zhang, Ting Cao, Cheng Li, Mao Yang<br>
  *EMNLP 2024* · `LLM` `PTQ` `Vector Quantization` `Extreme Low-Bit` · [Paper](https://aclanthology.org/2024.emnlp-main.467/) · [Code](https://github.com/microsoft/VPTQ) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22VPTQ%3A%20Extreme%20Low-bit%20Vector%20Post-Training%20Quantization%20for%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/microsoft/VPTQ?style=flat&label=stars&color=555)](https://github.com/microsoft/VPTQ)<br>
  Uses vector post-training quantization for extremely low-bit LLM compression.

- **RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search**<br>
  Jianyang Gao, Cheng Long<br>
  *SIGMOD 2024* · `Vector Quantization` `Binary Codes` `Vector Search` · [Paper](https://dl.acm.org/doi/10.1145/3654970) · [Code](https://github.com/gaoj0017/RaBitQ) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22RaBitQ%3A%20Quantizing%20High-Dimensional%20Vectors%20with%20a%20Theoretical%20Error%20Bound%20for%20Approximate%20Nearest%20Neighbor%20Search%22) [![GitHub stars](https://img.shields.io/github/stars/gaoj0017/RaBitQ?style=flat&label=stars&color=555)](https://github.com/gaoj0017/RaBitQ)<br>
  Quantizes high-dimensional vectors with a theoretical error bound for approximate nearest-neighbor search.

- **Extreme Compression of Large Language Models via Additive Quantization**<br>
  Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, Dan Alistarh<br>
  *ICML 2024* · `LLM` `PTQ` `Additive Codebooks` `2–3 Bit` · [Paper](https://openreview.net/forum?id=5mCaITRTmO) · [Code](https://github.com/Vahe1994/AQLM) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Extreme%20Compression%20of%20Large%20Language%20Models%20via%20Additive%20Quantization%22) [![GitHub stars](https://img.shields.io/github/stars/Vahe1994/AQLM?style=flat&label=stars&color=555)](https://github.com/Vahe1994/AQLM)<br>
  Represents weight vectors as sums of learned codewords and jointly optimizes codebooks within transformer blocks.

- **NestQuant: nested lattice quantization for matrix products and LLMs**<br>
  Semyon Savkin, Eitan Porat, Or Ordentlich, Yury Polyanskiy<br>
  *ICML 2025* · `LLM` `Lattice` `Matrix Products` · [Paper](https://arxiv.org/abs/2502.09720) · [Code](https://github.com/cookiedoth/nestquant) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22NestQuant%3A%20nested%20lattice%20quantization%20for%20matrix%20products%20and%20LLMs%22) [![GitHub stars](https://img.shields.io/github/stars/cookiedoth/nestquant?style=flat&label=stars&color=555)](https://github.com/cookiedoth/nestquant)<br>
  Uses nested lattice quantization for matrix products and LLMs.

- **Learning Grouped Lattice Vector Quantizers for Low-Bit Large Language Models**<br>
  Xi Zhang, Xiaolin Wu, Jiamang Wang, Weisi Lin<br>
  *NeurIPS 2025* · `LLM` `Grouped Vector Quantization` `Lattice` · [Paper](https://neurips.cc/virtual/2025/poster/117396) · [Code](https://github.com/xzhang9308/GLVQ) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Learning%20Grouped%20Lattice%20Vector%20Quantizers%20for%20Low-Bit%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/xzhang9308/GLVQ?style=flat&label=stars&color=555)](https://github.com/xzhang9308/GLVQ)<br>
  Learns grouped lattice vector quantizers for low-bit LLM representation.

- **AnyBCQ: Hardware Efficient Flexible Binary-Coded Quantization for Multi-Precision LLMs**<br>
  Gunho Park, Jeongin Bae, Beomseok Kwon, Byeongwook Kim, Se Jung Kwon, Dongsoo Lee<br>
  *ICLR 2026* · `LLM` `Binary-Coded` `Mixed Precision` `Hardware` · [Paper](https://openreview.net/forum?id=XPIEkFdEDi) · [Code](https://github.com/naver-aics/anybcq) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22AnyBCQ%3A%20Hardware%20Efficient%20Flexible%20Binary-Coded%20Quantization%20for%20Multi-Precision%20LLMs%22) [![GitHub stars](https://img.shields.io/github/stars/naver-aics/anybcq?style=flat&label=stars&color=555)](https://github.com/naver-aics/anybcq)<br>
  Develops flexible binary-coded quantization for hardware-efficient multi-precision LLMs.

- **TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate**<br>
  Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni<br>
  *ICLR 2026* · `Vector Quantization` `Online` `Distortion` · [Paper](https://openreview.net/forum?id=tO3ASKZlok) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22TurboQuant%3A%20Online%20Vector%20Quantization%20with%20Near-optimal%20Distortion%20Rate%22)<br>
  Studies online vector quantization with near-optimal distortion rate.

</details>

<a id="kv-cache-quantization"></a>

<details>
<summary><strong>KV Cache Quantization</strong> · 4 papers</summary>

These methods compress inference-time key and value tensors; their bit widths are separate from model weight precision.

- **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache**<br>
  Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu<br>
  *ICML 2024* · `LLM` `KV Cache` `2-Bit` · [Paper](https://openreview.net/forum?id=L057s2Rq8O) · [Code](https://github.com/jy-yuan/KIVI) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22KIVI%3A%20A%20Tuning-Free%20Asymmetric%202bit%20Quantization%20for%20KV%20Cache%22) [![GitHub stars](https://img.shields.io/github/stars/jy-yuan/KIVI?style=flat&label=stars&color=555)](https://github.com/jy-yuan/KIVI)<br>
  Uses asymmetric, tuning-free 2-bit quantization to compress key and value caches.

- **KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization**<br>
  Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael Mahoney, Sophia Shao, Kurt Keutzer, Amir Gholami<br>
  *NeurIPS 2024* · `LLM` `KV Cache` `Long Context` · [Paper](https://nips.cc/virtual/2024/poster/96936) · [Code](https://github.com/SqueezeAILab/KVQuant) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22KVQuant%3A%20Towards%2010%20Million%20Context%20Length%20LLM%20Inference%20with%20KV%20Cache%20Quantization%22) [![GitHub stars](https://img.shields.io/github/stars/SqueezeAILab/KVQuant?style=flat&label=stars&color=555)](https://github.com/SqueezeAILab/KVQuant)<br>
  Targets long-context inference by reducing the memory occupied by the KV cache.

- **ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification**<br>
  Yefei He, Luoming Zhang, Weijia Wu, Jing Liu, Hong Zhou, Bohan Zhuang<br>
  *NeurIPS 2024* · `LLM` `KV Cache` `Salient Tokens` · [Paper](https://nips.cc/virtual/2024/poster/96563) · [Code](https://github.com/ThisisBillhe/ZipCache) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22ZipCache%3A%20Accurate%20and%20Efficient%20KV%20Cache%20Quantization%20with%20Salient%20Token%20Identification%22) [![GitHub stars](https://img.shields.io/github/stars/ThisisBillhe/ZipCache?style=flat&label=stars&color=555)](https://github.com/ThisisBillhe/ZipCache)<br>
  Uses salient-token identification to guide accurate and efficient cache quantization.

- **PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs**<br>
  Tengxuan Liu, Shiyao Li, Jiayi Yang, Tianchen Zhao, Feng Zhou, Xiaohui Song, Guohao Dai, Shengen Yan, Huazhong Yang, Yu Wang<br>
  *ICLR 2026* · `LLM` `KV Cache` `Mixed Precision` · [Paper](https://arxiv.org/abs/2505.18610) · [Code](https://github.com/thu-nics/PM-KVQ) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22PM-KVQ%3A%20Progressive%20Mixed-precision%20KV%20Cache%20Quantization%20for%20Long-CoT%20LLMs%22) [![GitHub stars](https://img.shields.io/github/stars/thu-nics/PM-KVQ?style=flat&label=stars&color=555)](https://github.com/thu-nics/PM-KVQ)<br>
  Progressively quantizes KV caches with mixed precision for long chain-of-thought inference.

</details>

<a id="diffusion-and-generative-model-quantization"></a>

<details>
<summary><strong>Diffusion and Generative Model Quantization</strong> · 9 papers</summary>

Early diffusion PTQ addresses denoising-step sensitivity; later work extends to diffusion transformers, low-rank outlier handling and video generation.

- **Post-training Quantization on Diffusion Models**<br>
  Yuzhang Shang, Zhihang Yuan, Bin Xie, Bingzhe Wu, Yan Yan<br>
  *CVPR 2023* · `Diffusion` `PTQ` · [Paper](http://openaccess.thecvf.com/content/CVPR2023/html/Shang_Post-Training_Quantization_on_Diffusion_Models_CVPR_2023_paper.html) · [Code](https://github.com/42Shawn/PTQ4DM) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Post-training%20Quantization%20on%20Diffusion%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/42Shawn/PTQ4DM?style=flat&label=stars&color=555)](https://github.com/42Shawn/PTQ4DM)<br>
  Adapts post-training quantization to diffusion model inference.

- **Q-diffusion: Quantizing Diffusion Models**<br>
  Xiuyu Li, Yijiang Liu, Long Lian, Huanrui Yang, Zhen Dong, Daniel Kang, Shanghang Zhang, Kurt Keutzer<br>
  *ICCV 2023* · `Diffusion` `PTQ` · [Paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_Q-Diffusion_Quantizing_Diffusion_Models_ICCV_2023_paper.pdf) · [Code](https://github.com/Xiuyu-Li/q-diffusion) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Q-diffusion%3A%20Quantizing%20Diffusion%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/Xiuyu-Li/q-diffusion?style=flat&label=stars&color=555)](https://github.com/Xiuyu-Li/q-diffusion)<br>
  Quantizes diffusion models to reduce the cost of iterative generation.

- **PTQD: Accurate Post-Training Quantization for Diffusion Models**<br>
  Yefei He, Luping Liu, Jing Liu, Weijia Wu, Hong Zhou, Bohan Zhuang<br>
  *NeurIPS 2023* · `Diffusion` `PTQ` `Error Handling` · [Paper](https://neurips.cc/virtual/2023/poster/71314) · [Code](https://github.com/ziplab/PTQD) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22PTQD%3A%20Accurate%20Post-Training%20Quantization%20for%20Diffusion%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/ziplab/PTQD?style=flat&label=stars&color=555)](https://github.com/ziplab/PTQD)<br>
  Targets accurate diffusion generation through post-training quantization error handling.

- **ViDiT-Q: Efficient and Accurate Quantization of Diffusion Transformers for Image and Video Generation**<br>
  Tianchen Zhao, Tongcheng Fang, Haofeng Huang, Rui Wan, Widyadewi Soedarmadji, Enshu Liu, Shiyao Li, Zinan Lin, Guohao Dai, Shengen Yan, Huazhong Yang, Xuefei Ning, Yu Wang<br>
  *ICLR 2025* · `Diffusion Transformer` `Image + Video` `Low-Bit` · [Paper](https://iclr.cc/virtual/2025/poster/30429) · [Code](https://github.com/thu-nics/ViDiT-Q) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22ViDiT-Q%3A%20Efficient%20and%20Accurate%20Quantization%20of%20Diffusion%20Transformers%20for%20Image%20and%20Video%20Generation%22) [![GitHub stars](https://img.shields.io/github/stars/thu-nics/ViDiT-Q?style=flat&label=stars&color=555)](https://github.com/thu-nics/ViDiT-Q)<br>
  Quantizes diffusion transformers for both image and video generation.

- **SVDQuant: Absorbing Outliers by Low-Rank Component for 4-Bit Diffusion Models**<br>
  Muyang Li, Yujun Lin, Zhekai Zhang, Tianle Cai, Xiuyu Li, Junxian Guo, Enze Xie, Chenlin Meng, Jun-Yan Zhu, Song Han<br>
  *ICLR 2025* · `Diffusion` `4-Bit` `Low-Rank` · [Paper](https://iclr.cc/virtual/2025/poster/27906) · [Code](https://github.com/nunchux-ai/nunchaku) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22SVDQuant%3A%20Absorbing%20Outliers%20by%20Low-Rank%20Component%20for%204-Bit%20Diffusion%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/nunchux-ai/nunchaku?style=flat&label=stars&color=555)](https://github.com/nunchux-ai/nunchaku)<br>
  Absorbs outliers into a low-rank component to support 4-bit diffusion models.

- **BinaryDM: Accurate Weight Binarization for Efficient Diffusion Models**<br>
  Xingyu Zheng, Xianglong Liu, Haotong Qin, Xudong Ma, Mingyuan Zhang, Haojie Hao, Jiakai Wang, Zixiang Zhao, Jinyang Guo, Michele Magno<br>
  *ICLR 2025* · `Diffusion` `Binary Weights` · [Paper](https://openreview.net/forum?id=cCE46s1obO) · [Code](https://github.com/Xingyu-Zheng/BinaryDM) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22BinaryDM%3A%20Accurate%20Weight%20Binarization%20for%20Efficient%20Diffusion%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/Xingyu-Zheng/BinaryDM?style=flat&label=stars&color=555)](https://github.com/Xingyu-Zheng/BinaryDM)<br>
  Binarizes diffusion model weights for efficient generation.

- **Q-VDiT: Towards Accurate Quantization and Distillation of Video-Generation Diffusion Transformers**<br>
  Weilun Feng, Chuanguang Yang, Haotong Qin, Xiangqi Li, Yu Wang, Zhulin An, Libo Huang, Boyu Diao, Zixiang Zhao, Yongjun Xu, Michele Magno<br>
  *ICML 2025* · `Video Diffusion` `Quantization` `Distillation` · [Paper](https://icml.cc/virtual/2025/poster/45429) · [Code](https://github.com/cantbebetter2/Q-VDiT) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Q-VDiT%3A%20Towards%20Accurate%20Quantization%20and%20Distillation%20of%20Video-Generation%20Diffusion%20Transformers%22) [![GitHub stars](https://img.shields.io/github/stars/cantbebetter2/Q-VDiT?style=flat&label=stars&color=555)](https://github.com/cantbebetter2/Q-VDiT)<br>
  Combines quantization and distillation for video-generation diffusion transformers.

- **S²Q-VDiT: Accurate Quantized Video Diffusion Transformer with Salient Data and Sparse Token Distillation**<br>
  Weilun Feng, Haotong Qin, Chuanguang Yang, Xiangqi Li, Han Yang, Yuqi Li, Zhulin An, Libo Huang, Michele Magno, Yongjun Xu<br>
  *NeurIPS 2025* · `Video Diffusion` `Quantization` `Distillation` · [Paper](https://openreview.net/forum?id=e8pm93koQU) · [Code](https://github.com/wlfeng0509/S2Q-VDiT) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22S%C2%B2Q-VDiT%3A%20Accurate%20Quantized%20Video%20Diffusion%20Transformer%20with%20Salient%20Data%20and%20Sparse%20Token%20Distillation%22) [![GitHub stars](https://img.shields.io/github/stars/wlfeng0509/S2Q-VDiT?style=flat&label=stars&color=555)](https://github.com/wlfeng0509/S2Q-VDiT)<br>
  Uses salient data and sparse-token distillation to improve quantized video diffusion transformers.

- **QuantSparse: Comprehensively Compressing Video Diffusion Transformer with Model Quantization and Attention Sparsification**<br>
  Weilun Feng, Chuanguang Yang, Haotong Qin, Mingqiang Wu, Yuqi Li, Xiangqi Li, Zhulin An, Libo Huang, Yulun Zhang, Michele Magno, Yongjun Xu<br>
  *ICLR 2026* · `Video Diffusion` `Quantization` `Attention Sparsity` · [Paper](https://openreview.net/forum?id=4TAG3aQljJ) · [Code](https://github.com/wlfeng0509/QuantSparse) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QuantSparse%3A%20Comprehensively%20Compressing%20Video%20Diffusion%20Transformer%20with%20Model%20Quantization%20and%20Attention%20Sparsification%22) [![GitHub stars](https://img.shields.io/github/stars/wlfeng0509/QuantSparse?style=flat&label=stars&color=555)](https://github.com/wlfeng0509/QuantSparse)<br>
  Combines model quantization and attention sparsification to compress video diffusion transformers.

</details>

<a id="multimodal-and-state-space-models"></a>

<details>
<summary><strong>Multimodal and State Space Models</strong> · 2 papers</summary>

Vision-language models and selective state space models introduce quantization sensitivities beyond those of language-only transformers.

- **Q-VLM: Post-training Quantization for Large Vision-Language Models**<br>
  Changyuan Wang, Ziwei Wang, Xiuwei Xu, Yansong Tang, Jie Zhou, Jiwen Lu<br>
  *NeurIPS 2024* · `VLM` `PTQ` `Cross-Layer Dependency` · [Paper](https://nips.cc/virtual/2024/poster/94107) · [Code](https://github.com/ChangyuanWang17/QVLM) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Q-VLM%3A%20Post-training%20Quantization%20for%20Large%20Vision-Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/ChangyuanWang17/QVLM?style=flat&label=stars&color=555)](https://github.com/ChangyuanWang17/QVLM)<br>
  Uses cross-layer dependencies to guide block partitioning and quantization of vision-language models.

- **Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models**<br>
  Hung-Yueh Chiang, Chi-Chih Chang, Natalia Frumkin, Kai-Chiang Wu, Mohamed S. Abdelfattah, Diana Marculescu<br>
  *ICML 2025* · `Mamba` `State Space Models` `PTQ` `W4A8 / W8A8` · [Paper](https://arxiv.org/abs/2503.22879) · [Code](https://github.com/enyac-group/Quamba) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Quamba2%3A%20A%20Robust%20and%20Scalable%20Post-training%20Quantization%20Framework%20for%20Selective%20State%20Space%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/enyac-group/Quamba?style=flat&label=stars&color=555)](https://github.com/enyac-group/Quamba)<br>
  Uses channel clustering and state-group quantization to accommodate the sensitivity of Mamba’s selective state-space computations.

</details>

<a id="vision-edge-and-hardware"></a>

<details>
<summary><strong>Vision, Edge and Hardware</strong> · 8 papers</summary>

Vision methods and deployment systems connect quantizer design to integer kernels, memory movement and hardware costs.

- **FINN: A Framework for Fast, Scalable Binarized Neural Network Inference**<br>
  Yaman Umuroglu, Nicholas J. Fraser, Giulio Gambardella, Michaela Blott, Philip Leong, Magnus Jahre, Kees Vissers<br>
  *FPGA 2017* · `Binary Networks` `FPGA` `Inference` · [Paper](https://arxiv.org/abs/1612.07119) · [Code](https://github.com/Xilinx/finn) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22FINN%3A%20A%20Framework%20for%20Fast%2C%20Scalable%20Binarized%20Neural%20Network%20Inference%22) [![GitHub stars](https://img.shields.io/github/stars/Xilinx/finn?style=flat&label=stars&color=555)](https://github.com/Xilinx/finn)<br>
  Provides a framework for fast, scalable binarized neural network inference on FPGA hardware.

- **HAQ: Hardware-Aware Automated Quantization with Mixed Precision**<br>
  Kuan Wang, Zhijian Liu, Yujun Lin, Ji Lin, Song Han<br>
  *CVPR 2019* · `CNN` `Mixed Precision` `Hardware-Aware` · [Paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.pdf) · [Code](https://github.com/mit-han-lab/haq) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22HAQ%3A%20Hardware-Aware%20Automated%20Quantization%20with%20Mixed%20Precision%22) [![GitHub stars](https://img.shields.io/github/stars/mit-han-lab/haq?style=flat&label=stars&color=555)](https://github.com/mit-han-lab/haq)<br>
  Automates mixed-precision quantization with hardware deployment costs in view.

- **BiPointNet: Binary Neural Network for Point Clouds**<br>
  Haotong Qin, Zhongang Cai, Mingyuan Zhang, Yifu Ding, Haiyu Zhao, Shuai Yi, Xianglong Liu, Hao Su<br>
  *ICLR 2021* · `Point Clouds` `Binary` `QAT` `1-Bit` · [Paper](https://openreview.net/forum?id=9QLRCVysdlO) · [Code](https://github.com/htqin/BiPointNet) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22BiPointNet%3A%20Binary%20Neural%20Network%20for%20Point%20Clouds%22) [![GitHub stars](https://img.shields.io/github/stars/htqin/BiPointNet?style=flat&label=stars&color=555)](https://github.com/htqin/BiPointNet)<br>
  Uses entropy-maximizing aggregation and layer-wise scale recovery to address feature homogenization and scale distortion in binary point-cloud networks.

- **PTQ4ViT: Post-Training Quantization for Vision Transformers with Twin Uniform Quantization**<br>
  Zhihang Yuan, Chenhao Xue, Yiqi Chen, Qiang Wu, Guangyu Sun<br>
  *ECCV 2022* · `Vision Transformer` `PTQ` · [Paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136720190.pdf) · [Code](https://github.com/hahnyuan/ptq4vit) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22PTQ4ViT%3A%20Post-Training%20Quantization%20for%20Vision%20Transformers%20with%20Twin%20Uniform%20Quantization%22) [![GitHub stars](https://img.shields.io/github/stars/hahnyuan/ptq4vit?style=flat&label=stars&color=555)](https://github.com/hahnyuan/ptq4vit)<br>
  Uses twin uniform quantization to support post-training compression of vision transformers.

- **QuantSR: Accurate Low-bit Quantization for Efficient Image Super-Resolution**<br>
  Haotong Qin, Yulun Zhang, Yifu Ding, Yifan Liu, Xianglong Liu, Martin Danelljan, Fisher Yu<br>
  *NeurIPS 2023* · `Super-Resolution` `QAT` `2–4 Bit` · [Paper](https://neurips.cc/virtual/2023/poster/72890) · [Code](https://github.com/htqin/QuantSR) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QuantSR%3A%20Accurate%20Low-bit%20Quantization%20for%20Efficient%20Image%20Super-Resolution%22) [![GitHub stars](https://img.shields.io/github/stars/htqin/QuantSR?style=flat&label=stars&color=555)](https://github.com/htqin/QuantSR)<br>
  Combines a redistribution-driven learnable quantizer with a depth-dynamic architecture for accurate low-bit image super-resolution.

- **LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models**<br>
  Gunho Park, Baeseong Park, Minsub Kim, Sungjae Lee, Jeonghoon Kim, Beomseok Kwon, Se Jung Kwon, Byeongwook Kim, Youngjoo Lee, Dongsoo Lee<br>
  *ICLR 2024* · `LLM` `Quantized Matrix Multiplication` `Lookup Tables` · [Paper](https://openreview.net/forum?id=gLARhFLE0F) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22LUT-GEMM%3A%20Quantized%20Matrix%20Multiplication%20based%20on%20LUTs%20for%20Efficient%20Inference%20in%20Large-Scale%20Generative%20Language%20Models%22)<br>
  Uses lookup tables for efficient quantized matrix multiplication in generative language models.

- **Quant-LLM: Accelerating the Serving of Large Language Models via FP6-Centric Algorithm-System Co-Design on Modern GPUs**<br>
  Haojun Xia, Zhen Zheng, Xiaoxia Wu, Shiyang Chen, Zhewei Yao, Stephen Youn, Arash Bakhtiari, Michael Wyatt, Donglin Zhuang, Zhongzhu Zhou, Olatunji Ruwase, Yuxiong He, Shuaiwen Leon Song<br>
  *USENIX ATC 2024* · `LLM` `FP6` `GPU Kernels` · [Paper](https://www.usenix.org/conference/atc24/presentation/xia) · [Code](https://github.com/usyd-fsalab/fp6_llm) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Quant-LLM%3A%20Accelerating%20the%20Serving%20of%20Large%20Language%20Models%20via%20FP6-Centric%20Algorithm-System%20Co-Design%20on%20Modern%20GPUs%22) [![GitHub stars](https://img.shields.io/github/stars/usyd-fsalab/fp6_llm?style=flat&label=stars&color=555)](https://github.com/usyd-fsalab/fp6_llm)<br>
  Uses TC-FPx kernels to support non-power-of-two weight formats efficiently on GPUs; the codebase is also known as FP6-LLM.

- **QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving**<br>
  Yujun Lin, Haotian Tang, Shang Yang, Zhekai Zhang, Guangxuan Xiao, Chuang Gan, Song Han<br>
  *MLSys 2025* · `LLM` `W4A8KV4` `GPU Serving` · [Paper](https://proceedings.mlsys.org/paper_files/paper/2025/hash/fbe2b2f74a2ece8070d8fb073717bda6-Abstract-Conference.html) · [Code](https://github.com/mit-han-lab/omniserve) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QServe%3A%20W4A8KV4%20Quantization%20and%20System%20Co-design%20for%20Efficient%20LLM%20Serving%22) [![GitHub stars](https://img.shields.io/github/stars/mit-han-lab/omniserve?style=flat&label=stars&color=555)](https://github.com/mit-han-lab/omniserve)<br>
  Co-designs progressive quantization, attention and GPU kernels to turn reduced precision into serving throughput.

</details>

<a id="floating-point-and-microscaling-formats"></a>

<details>
<summary><strong>Floating-Point and Microscaling Formats</strong> · 3 papers</summary>

Low-bit floating-point and shared-scale formats complement integer quantization. Format design and model calibration are separate choices.

- **FP8 Formats for Deep Learning**<br>
  Paulius Micikevicius, Dusan Stosic, Neil Burgess, Marius Cornea, Pradeep Dubey, Richard Grisenthwaite, Sangwon Ha, Alexander Heinecke, Patrick Judd, John Kamalu, Naveen Mellempudi, Stuart Oberman, Mohammad Shoeybi, Michael Siu, Hao Wu<br>
  *arXiv 2022* · `FP8` `E4M3 / E5M2` `Training + Inference` · [Paper](https://arxiv.org/abs/2209.05433) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22FP8%20Formats%20for%20Deep%20Learning%22)<br>
  Defines complementary FP8 encodings and evaluates their use in neural network training and inference.

- **Microscaling Data Formats for Deep Learning**<br>
  Bita Darvish Rouhani, Ritchie Zhao, Ankit More, Mathew Hall, Alireza Khodamoradi, Summer Deng, Dhruv Choudhary, Marius Cornea, Eric Dellinger, Kristof Denolf, Stosic Dusan, Venmugil Elango, Maximilian Golub, Alexander Heinecke, Phil James-Roxby, Dharmesh Jani, Gaurav Kolhe, Martin Langhammer, Ada Li, Levi Melnick, Maral Mesmakhosroshahi, Andres Rodriguez, Michael Schulte, Rasoul Shafipour, Lei Shao, Michael Siu, Pradeep Dubey, Paulius Micikevicius, Maxim Naumov, Colin Verrilli, Ralph Wittig, Doug Burger, Eric Chung<br>
  *arXiv 2023* · `MX Formats` `Block Scaling` `Training + Inference` · [Paper](https://arxiv.org/abs/2310.10537) · [Code](https://github.com/microsoft/microxcaling) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Microscaling%20Data%20Formats%20for%20Deep%20Learning%22) [![GitHub stars](https://img.shields.io/github/stars/microsoft/microxcaling?style=flat&label=stars&color=555)](https://github.com/microsoft/microxcaling)<br>
  Combines shared block scales with narrow element formats to balance numerical range and hardware efficiency.

- **LLM-FP4: 4-Bit Floating-Point Quantized Transformers**<br>
  Shih-yang Liu, Zechun Liu, Xijie Huang, Pingcheng Dong, Kwang-Ting Cheng<br>
  *EMNLP 2023* · `LLM` `PTQ` `FP4` · [Paper](https://arxiv.org/abs/2310.16836) · [Code](https://github.com/nbasyl/LLM-FP4) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22LLM-FP4%3A%204-Bit%20Floating-Point%20Quantized%20Transformers%22) [![GitHub stars](https://img.shields.io/github/stars/nbasyl/LLM-FP4?style=flat&label=stars&color=555)](https://github.com/nbasyl/LLM-FP4)<br>
  Searches exponent configurations and quantization parameters to handle weight and activation range differences in 4-bit floating point.

</details>

<a id="low-precision-training-and-states"></a>

<details>
<summary><strong>Low-Precision Training and States</strong> · 5 papers</summary>

Quantization can reduce saved activations, optimizer states, gradient communication or training arithmetic; each targets a different part of the training cost.

- **QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding**<br>
  Dan Alistarh, Demjan Grubic, Jerry Li, Ryota Tomioka, Milan Vojnovic<br>
  *NeurIPS 2017* · `Training` `Gradients` `Communication` · [Paper](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6c340f25839e6acdc73414517203f5f0-Abstract.html) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22QSGD%3A%20Communication-Efficient%20SGD%20via%20Gradient%20Quantization%20and%20Encoding%22)<br>
  Uses randomized gradient quantization with convergence guarantees to trade communication bandwidth against estimator variance.

- **ActNN: Reducing Training Memory Footprint via 2-Bit Activation Compressed Training**<br>
  Jianfei Chen, Lianmin Zheng, Zhewei Yao, Dequan Wang, Ion Stoica, Michael Mahoney, Joseph Gonzalez<br>
  *ICML 2021* · `Training` `Activations` `2-Bit` · [Paper](https://proceedings.mlr.press/v139/chen21z.html) · [Code](https://github.com/ucbrise/actnn) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22ActNN%3A%20Reducing%20Training%20Memory%20Footprint%20via%202-Bit%20Activation%20Compressed%20Training%22) [![GitHub stars](https://img.shields.io/github/stars/ucbrise/actnn?style=flat&label=stars&color=555)](https://github.com/ucbrise/actnn)<br>
  Compresses saved activations to reduce the memory footprint of neural network training.

- **8-bit Optimizers via Block-wise Quantization**<br>
  Tim Dettmers, Mike Lewis, Sam Shleifer, Luke Zettlemoyer<br>
  *ICLR 2022* · `Training` `Optimizer States` `8-Bit` · [Paper](https://openreview.net/forum?id=shpkpVXzo3h) · [Code](https://github.com/bitsandbytes-foundation/bitsandbytes) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%228-bit%20Optimizers%20via%20Block-wise%20Quantization%22) [![GitHub stars](https://img.shields.io/github/stars/bitsandbytes-foundation/bitsandbytes?style=flat&label=stars&color=555)](https://github.com/bitsandbytes-foundation/bitsandbytes)<br>
  Uses block-wise quantization to reduce optimizer-state memory.

- **SDP4Bit: Toward 4-bit Communication Quantization in Sharded Data Parallelism for LLM Training**<br>
  Jinda Jia, Cong Xie, Hanlin Lu, Daoce Wang, Hao Feng, Chengming Zhang, Baixi Sun, Haibin Lin, Zhi Zhang, Xin Liu, Dingwen Tao<br>
  *NeurIPS 2024* · `LLM Training` `Communication` `4-Bit` · [Paper](https://arxiv.org/abs/2410.15526) · [Code](https://github.com/ByteDance-Seed/SDP4Bit) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22SDP4Bit%3A%20Toward%204-bit%20Communication%20Quantization%20in%20Sharded%20Data%20Parallelism%20for%20LLM%20Training%22) [![GitHub stars](https://img.shields.io/github/stars/ByteDance-Seed/SDP4Bit?style=flat&label=stars&color=555)](https://github.com/ByteDance-Seed/SDP4Bit)<br>
  Targets 4-bit communication quantization in sharded data-parallel LLM training.

- **Optimizing Large Language Model Training Using FP4 Quantization**<br>
  Ruizhe Wang, Yeyun Gong, Xiao Liu, Guoshuai Zhao, Ziyue Yang, Baining Guo, Zhengjun Zha, Peng Cheng<br>
  *ICML 2025* · `LLM Training` `FP4` `Gradient Estimation` · [Paper](https://arxiv.org/abs/2501.17116) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Optimizing%20Large%20Language%20Model%20Training%20Using%20FP4%20Quantization%22)<br>
  Combines differentiable quantization estimation with outlier handling to stabilize FP4 LLM training.

</details>

## Benchmarks

Choose by evaluation scope: deployment reproducibility, binary networks, LLM capabilities or robustness. Expand a resource below for authors, figures and citation details.

| Resource | What it covers |
| --- | --- |
| **[MQBench: Towards Reproducible and Deployable Model Quantization Benchmark](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/c20ad4d76fe97759aa27a0c99bff6710-Abstract-round1.html)**<br>NeurIPS 2021 Datasets and Benchmarks<br>[Code](https://github.com/ModelTC/MQBench) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22MQBench%3A%20Towards%20Reproducible%20and%20Deployable%20Model%20Quantization%20Benchmark%22) [![GitHub stars](https://img.shields.io/github/stars/ModelTC/MQBench?style=flat&label=stars&color=555)](https://github.com/ModelTC/MQBench) | **QAT + deployment**<br>Compares quantization algorithms under reproducible settings and hardware backend constraints. |
| **[BiBench: Benchmarking and Analyzing Network Binarization](https://proceedings.mlr.press/v202/qin23a.html)**<br>ICML 2023<br>[Code](https://github.com/htqin/BiBench) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22BiBench%3A%20Benchmarking%20and%20Analyzing%20Network%20Binarization%22) [![GitHub stars](https://img.shields.io/github/stars/htqin/BiBench?style=flat&label=stars&color=555)](https://github.com/htqin/BiBench) | **Binary networks**<br>Compares binarization methods across tasks, architectures and deployment settings. |
| **[Evaluating Quantized Large Language Models](https://proceedings.mlr.press/v235/li24bb.html)**<br>ICML 2024<br>[Code](https://github.com/thu-nics/qllm-eval) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22Evaluating%20Quantized%20Large%20Language%20Models%22) [![GitHub stars](https://img.shields.io/github/stars/thu-nics/qllm-eval?style=flat&label=stars&color=555)](https://github.com/thu-nics/qllm-eval) | **Weights, activations + KV cache**<br>Evaluates 11 model families on basic NLP, emergent abilities, trustworthiness, dialogue and long-context tasks. |
| **[LLMC: Benchmarking Large Language Model Quantization with a Versatile Compression Toolkit](https://aclanthology.org/2024.emnlp-industry.12/)**<br>EMNLP 2024 Industry Track<br>[Code](https://github.com/ModelTC/LightCompress) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22LLMC%3A%20Benchmarking%20Large%20Language%20Model%20Quantization%20with%20a%20Versatile%20Compression%20Toolkit%22) [![GitHub stars](https://img.shields.io/github/stars/ModelTC/LightCompress?style=flat&label=stars&color=555)](https://github.com/ModelTC/LightCompress) | **LLM toolkit**<br>Compares calibration data, method pipelines and quantization configurations; the toolkit is now LightCompress. |
| **[An empirical study of LLaMA3 quantization: from LLMs to MLLMs](https://link.springer.com/article/10.1007/s44267-024-00070-x)**<br>Visual Intelligence 2024<br>[Code](https://github.com/Macaronlin/LLaMA3-Quantization) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22An%20empirical%20study%20of%20LLaMA3%20quantization%3A%20from%20LLMs%20to%20MLLMs%22) [![GitHub stars](https://img.shields.io/github/stars/Macaronlin/LLaMA3-Quantization?style=flat&label=stars&color=555)](https://github.com/Macaronlin/LLaMA3-Quantization) | **LLMs + multimodal**<br>Examines low-bit behavior across LLaMA3 language and multimodal models. |
| **[An Empirical Study of Qwen3 Quantization](https://link.springer.com/article/10.1007/s44267-026-00114-4)**<br>Visual Intelligence 2026<br>[Code](https://github.com/Efficient-ML/Qwen3-Quantization) · [Scholar](https://scholar.google.com/scholar?hl=en&q=%22An%20Empirical%20Study%20of%20Qwen3%20Quantization%22) [![GitHub stars](https://img.shields.io/github/stars/Efficient-ML/Qwen3-Quantization?style=flat&label=stars&color=555)](https://github.com/Efficient-ML/Qwen3-Quantization) | **Dense + MoE LLMs**<br>Studies quantization across Qwen3 model sizes, architectures and reasoning settings. |
| **[RobustMQ: Benchmarking Robustness of Quantized Models](https://link.springer.com/article/10.1007/s44267-023-00031-w)**<br>Visual Intelligence 2023<br>[Scholar](https://scholar.google.com/scholar?hl=en&q=%22RobustMQ%3A%20Benchmarking%20Robustness%20of%20Quantized%20Models%22) | **Model robustness**<br>Tests quantized models beyond clean accuracy, including robustness under input perturbations. |
| **[EcoCompute: Measured Energy of Quantized LLM Inference](https://github.com/hongping-zh/ecocompute-mlcube)**<br>Dataset v1.2.0, 2026<br>[Code](https://github.com/hongping-zh/ecocompute-mlcube) &middot; [Dataset](https://doi.org/10.5281/zenodo.24709376) [![GitHub stars](https://img.shields.io/github/stars/hongping-zh/ecocompute-mlcube?style=flat&label=stars&color=555)](https://github.com/hongping-zh/ecocompute-mlcube) | **PTQ + LLM energy**<br>Direct-NVML measurements of INT8/NF4/FP8 vs FP16 inference energy across 4 NVIDIA architectures (360+ configurations, batch size 1), with a validator that recomputes energy totals from per-sample power traces. |

<details>
<summary><strong>MQBench</strong> · Authors and BibTeX</summary>

Yuhang Li, Mingzhu Shen, Jian Ma, Yan Ren, Mingxin Zhao, Qi Zhang, Ruihao Gong, Fengwei Yu, Junjie Yan

```bibtex
@inproceedings{li2021mqbench,
  title={MQBench: Towards Reproducible and Deployable Model Quantization Benchmark},
  author={Li, Yuhang and Shen, Mingzhu and Ma, Jian and Ren, Yan and Zhao, Mingxin and Zhang, Qi and Gong, Ruihao and Yu, Fengwei and Yan, Junjie},
  booktitle={NeurIPS Datasets and Benchmarks},
  year={2021}
}
```

</details>

<details>
<summary><strong>BiBench</strong> · Authors, overview and BibTeX</summary>

Haotong Qin, Mingyuan Zhang, Yifu Ding, Aoyu Li, Zhongang Cai, Ziwei Liu, Fisher Yu, Xianglong Liu

![BiBench: benchmarking binary neural networks](./Imgs/bibench.png)

```bibtex
@inproceedings{qin2023bibench,
  title={BiBench: Benchmarking and Analyzing Network Binarization},
  author={Qin, Haotong and Zhang, Mingyuan and Ding, Yifu and Li, Aoyu and Cai, Zhongang and Liu, Ziwei and Yu, Fisher and Liu, Xianglong},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2023}
}
```

</details>

<details>
<summary><strong>QLLM-Eval</strong> · Authors and BibTeX</summary>

Shiyao Li, Xuefei Ning, Luning Wang, Tengxuan Liu, Xiangsheng Shi, Shengen Yan, Guohao Dai, Huazhong Yang, Yu Wang

```bibtex
@inproceedings{li2024evaluating,
  title={Evaluating Quantized Large Language Models},
  author={Li, Shiyao and Ning, Xuefei and Wang, Luning and Liu, Tengxuan and Shi, Xiangsheng and Yan, Shengen and Dai, Guohao and Yang, Huazhong and Wang, Yu},
  booktitle={International Conference on Machine Learning},
  year={2024},
  url={https://proceedings.mlr.press/v235/li24bb.html}
}
```

</details>

<details>
<summary><strong>LLMC</strong> · Authors, overview and BibTeX</summary>

Ruihao Gong, Yang Yong, Shiqiao Gu, Yushi Huang, Chengtao Lv, Yunchen Zhang, Dacheng Tao, Xianglong Liu

![LLMC quantization benchmark and toolkit](./Imgs/llmc.png)

```bibtex
@inproceedings{gong2024llmc,
  title={Llmc: Benchmarking large language model quantization with a versatile compression toolkit},
  author={Gong, Ruihao and Yong, Yang and Gu, Shiqiao and Huang, Yushi and Lv, Chengtao and Zhang, Yunchen and Tao, Dacheng and Liu, Xianglong},
  booktitle={Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track},
  pages={132--152},
  year={2024}
}
```

</details>

<details>
<summary><strong>LLaMA3 study</strong> · Authors, overview and BibTeX</summary>

Wei Huang, Xingyu Zheng, Xudong Ma, Haotong Qin, Chengtao Lv, Hong Chen, Jie Luo, Xiaojuan Qi, Xianglong Liu, Michele Magno

![LLaMA3 Quantization Benchmark](./Imgs/llama3.png)

```bibtex
@article{huang2024empirical,
  title={An empirical study of llama3 quantization: From llms to mllms},
  author={Huang, Wei and Zheng, Xingyu and Ma, Xudong and Qin, Haotong and Lv, Chengtao and Chen, Hong and Luo, Jie and Qi, Xiaojuan and Liu, Xianglong and Magno, Michele},
  journal={Visual Intelligence},
  volume={2},
  number={1},
  pages={36},
  year={2024},
  publisher={Springer}
}
```

</details>

<details>
<summary><strong>Qwen3 study</strong> · Authors, overview and BibTeX</summary>

Xingyu Zheng, Yuye Li, Haoran Chu, Yue Feng, Xudong Ma, Zining Wang, Jie Luo, Jinyang Guo, Haotong Qin, Michele Magno, Xianglong Liu

[Preprint](https://arxiv.org/abs/2505.02214)

![Qwen3 quantization empirical study](./Imgs/qwen3.png)

```bibtex
@article{zheng2026empirical,
  title={An empirical study of Qwen3 quantization},
  author={Zheng, Xingyu and Li, Yuye and Chu, Haoran and Feng, Yue and Ma, Xudong and Wang, Zining and Luo, Jie and Guo, Jinyang and Qin, Haotong and Magno, Michele and Liu, Xianglong},
  journal={Visual Intelligence},
  volume={4},
  pages={11},
  year={2026},
  doi={10.1007/s44267-026-00114-4}
}
```

</details>

<details>
<summary><strong>RobustMQ</strong> · Authors, overview and BibTeX</summary>

Yisong Xiao, Aishan Liu, Tianyuan Zhang, Haotong Qin, Jinyang Guo, Xianglong Liu

![RobustMQ: robustness of quantized models](./Imgs/robustmq.png)

```bibtex
@article{xiao2023robustmq,
  title={Robustmq: benchmarking robustness of quantized models},
  author={Xiao, Yisong and Liu, Aishan and Zhang, Tianyuan and Qin, Haotong and Guo, Jinyang and Liu, Xianglong},
  journal={Visual Intelligence},
  volume={1},
  number={1},
  pages={30},
  year={2023},
  publisher={Springer}
}
```

</details>

## Survey Papers

Start with the white paper for practical PTQ/QAT, then choose a survey for broader context or a specific model family. Figures and citation details are available below.

| Resource | What it covers |
| --- | --- |
| **[A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295)**<br>arXiv 2021<br>[Scholar](https://scholar.google.com/scholar?hl=en&q=%22A%20White%20Paper%20on%20Neural%20Network%20Quantization%22) | **Practical PTQ + QAT**<br>Explains quantizer design, common failure modes and practical post-training and quantization-aware training workflows. |
| **[A Survey of Quantization Methods for Efficient Neural Network Inference](https://arxiv.org/abs/2103.13630)**<br>arXiv 2021<br>[Scholar](https://scholar.google.com/scholar?hl=en&q=%22A%20Survey%20of%20Quantization%20Methods%20for%20Efficient%20Neural%20Network%20Inference%22) | **Foundations + taxonomy**<br>Reviews quantization design choices, mixed precision and the trade-offs between model accuracy and efficient inference. |
| **[Binary Neural Networks: A Survey](https://www.sciencedirect.com/science/article/abs/pii/S0031320320300856)**<br>Pattern Recognition 2020<br>[Scholar](https://scholar.google.com/scholar?hl=en&q=%22Binary%20Neural%20Networks%3A%20A%20Survey%22) | **Binary networks**<br>Surveys binary network representations, training methods and applications. |
| **[A Survey of Low-bit Large Language Models: Basics, Systems, and Algorithms](https://www.sciencedirect.com/science/article/pii/S0893608025007361)**<br>Neural Networks 2025<br>[Scholar](https://scholar.google.com/scholar?hl=en&q=%22A%20Survey%20of%20Low-bit%20Large%20Language%20Models%3A%20Basics%2C%20Systems%2C%20and%20Algorithms%22) | **LLM algorithms + systems**<br>Connects low-bit LLM algorithms with numerical formats and inference systems. |
| **[Low-bit Model Quantization for Deep Neural Networks: A Survey](https://arxiv.org/abs/2505.05530)**<br>arXiv 2025<br>[Scholar](https://scholar.google.com/scholar?hl=en&q=%22Low-bit%20Model%20Quantization%20for%20Deep%20Neural%20Networks%3A%20A%20Survey%22) | **Broad low-bit methods**<br>Maps low-bit quantization methods across neural network architectures and applications. |

<details>
<summary><strong>Quantization white paper</strong> · Authors and BibTeX</summary>

Markus Nagel, Marios Fournarakis, Rana Ali Amjad, Yelysei Bondarenko, Mart van Baalen, Tijmen Blankevoort

```bibtex
@article{nagel2021white,
  title={A White Paper on Neural Network Quantization},
  author={Nagel, Markus and Fournarakis, Marios and Amjad, Rana Ali and Bondarenko, Yelysei and van Baalen, Mart and Blankevoort, Tijmen},
  journal={arXiv preprint arXiv:2106.08295},
  year={2021}
}
```

</details>

<details>
<summary><strong>Quantization methods survey</strong> · Authors and BibTeX</summary>

Amir Gholami, Sehoon Kim, Zhen Dong, Zhewei Yao, Michael W. Mahoney, Kurt Keutzer

[Chapter](https://doi.org/10.1201/9781003162810-13)

```bibtex
@article{gholami2021survey,
  title={A Survey of Quantization Methods for Efficient Neural Network Inference},
  author={Gholami, Amir and Kim, Sehoon and Dong, Zhen and Yao, Zhewei and Mahoney, Michael W. and Keutzer, Kurt},
  journal={arXiv preprint arXiv:2103.13630},
  year={2021}
}
```

</details>

<details>
<summary><strong>Binary networks survey</strong> · Authors, overview and BibTeX</summary>

Haotong Qin, Ruihao Gong, Xianglong Liu, Xiao Bai, Jingkuan Song, Nicu Sebe

[Blog](https://mp.weixin.qq.com/s/QGva6fow9tad_daZ_G2p0Q)

![Binary Neural Networks survey overview](./Imgs/survey.png)

```bibtex
@article{Qin:pr20_bnn_survey,
    title = "Binary neural networks: A survey",
    author = "Haotong Qin and Ruihao Gong and Xianglong Liu and Xiao Bai and Jingkuan Song and Nicu Sebe",
    journal = "Pattern Recognition",
    volume = "105",
    pages = "107281",
    year = "2020"
}
```

</details>

<details>
<summary><strong>Low-bit LLM survey</strong> · Authors, overview and BibTeX</summary>

Ruihao Gong, Yifu Ding, Zining Wang, Chengtao Lv, Xingyu Zheng, Jinyang Du, Yang Yong, Shiqiao Gu, Haotong Qin, Jinyang Guo, Dahua Lin, Michele Magno, Xianglong Liu

![A Survey of Low-bit Large Language Models](./Imgs/llm-survey.png)

```bibtex
@article{gong2025survey,
  title={A survey of low-bit large language models: Basics, systems, and algorithms},
  author={Gong, Ruihao and Ding, Yifu and Wang, Zining and Lv, Chengtao and Zheng, Xingyu and Du, Jinyang and Yong, Yang and Gu, Shiqiao and Qin, Haotong and Guo, Jinyang and Lin, Dahua and Magno, Michele and Liu, Xianglong},
  journal={Neural Networks},
  pages={107856},
  year={2025}
}
```

</details>

<details>
<summary><strong>Low-bit model survey</strong> · Authors, overview and BibTeX</summary>

Kai Liu, Qian Zheng, Kaiwen Tao, Zhiteng Li, Haotong Qin, Wenbo Li, Yong Guo, Xianglong Liu, Linghe Kong, Guihai Chen, Yulun Zhang, Xiaokang Yang

![Low-bit model quantization survey overview](./Imgs/quant-survey.png)

```bibtex
@article{liu2025low,
  title={Low-bit Model Quantization for Deep Neural Networks: A Survey},
  author={Liu, Kai and Zheng, Qian and Tao, Kaiwen and Li, Zhiteng and Qin, Haotong and Li, Wenbo and Guo, Yong and Liu, Xianglong and Kong, Linghe and Chen, Guihai and Zhang, Yulun and Yang, Xiaokang},
  journal={arXiv preprint arXiv:2505.05530},
  year={2025}
}
```

</details>

<a id="papers"></a>

## Papers by Year

All paper titles and links are kept in this README. Published work is grouped by venue year where verified; otherwise the recorded preprint year is used. Representative works, benchmarks and surveys also appear here for chronological browsing. Within each year, entries are grouped by conference or journal, with preprints at the end.

### 2026

- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/40123)] First-Order Error Matters: Accurate Compensation for Quantized Large Language Models [[code](https://github.com/Xingyu-Zheng/FOEM)] [![GitHub stars](https://img.shields.io/github/stars/Xingyu-Zheng/FOEM?style=social)](https://github.com/Xingyu-Zheng/FOEM)
- [[AAAI](https://arxiv.org/abs/2503.06564)] TR-DQ: Time-Rotation Diffusion Quantization
- [[ICLR](https://openreview.net/forum?id=7QZanjCD6M)] PT²-LLM: Post-Training Ternarization for Large Language Models [[code](https://github.com/XIANGLONGYAN/PT2-LLM)] [![GitHub stars](https://img.shields.io/github/stars/XIANGLONGYAN/PT2-LLM?style=social)](https://github.com/XIANGLONGYAN/PT2-LLM)
- [[ICLR](https://openreview.net/forum?id=HD7tuVakmR)] Quant-dLLM: Post-Training Extreme Low-Bit Quantization for Diffusion Large Language Models [[code](https://github.com/ZTA2785/Quant-dLLM)] [![GitHub stars](https://img.shields.io/github/stars/ZTA2785/Quant-dLLM?style=social)](https://github.com/ZTA2785/Quant-dLLM)
- [[ICLR](https://openreview.net/forum?id=3AnRMvlVDw)] DVD-Quant: Data-free Video Diffusion Transformers Quantization [[code](https://github.com/lhxcs/DVD-Quant)] [![GitHub stars](https://img.shields.io/github/stars/lhxcs/DVD-Quant?style=social)](https://github.com/lhxcs/DVD-Quant)
- [[ICLR](https://openreview.net/forum?id=AH7hbA7Zkk)] Q&C: When Quantization Meets Cache in Efficient Generation
- [[ICLR](https://arxiv.org/abs/2509.21302)] Quantized Visual Geometry Grounded Transformer [[code](https://github.com/wlfeng0509/QuantVGGT)] [![GitHub stars](https://img.shields.io/github/stars/wlfeng0509/QuantVGGT?style=social)](https://github.com/wlfeng0509/QuantVGGT)
- [[ICLR](https://openreview.net/forum?id=XAXT7A8EWh)] Post-Training Quantization for Video Matting [[code](https://github.com/trzhu11/Post-Training-Quantization-for-Video-Matting)] [![GitHub stars](https://img.shields.io/github/stars/trzhu11/Post-Training-Quantization-for-Video-Matting?style=social)](https://github.com/trzhu11/Post-Training-Quantization-for-Video-Matting)
- [[ICLR](https://openreview.net/forum?id=XJXZXuTj11)] QVGen: Pushing the Limit of Quantized Video Generative Models [[code](https://github.com/ModelTC/QVGen)] [![GitHub stars](https://img.shields.io/github/stars/ModelTC/QVGen?style=social)](https://github.com/ModelTC/QVGen)
- [[ICLR](https://openreview.net/forum?id=4TAG3aQljJ)] QuantSparse: Comprehensively Compressing Video Diffusion Transformer with Model Quantization and Attention Sparsification [[project](https://github.com/wlfeng0509/QuantSparse)] [![GitHub stars](https://img.shields.io/github/stars/wlfeng0509/QuantSparse?style=social)](https://github.com/wlfeng0509/QuantSparse)
- [[ICLR](https://openreview.net/forum?id=tO3ASKZlok)] TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate
- [[ICLR](https://openreview.net/forum?id=VQIvBpL5ag)] Optimal Brain Restoration for Joint Quantization and Sparsification of LLMs [[code](https://github.com/csguoh/OBR)] [![GitHub stars](https://img.shields.io/github/stars/csguoh/OBR?style=social)](https://github.com/csguoh/OBR)
- [[ICLR](https://openreview.net/forum?id=XPIEkFdEDi)] AnyBCQ: Hardware Efficient Flexible Binary-Coded Quantization for Multi-Precision LLMs [[code](https://github.com/naver-aics/anybcq)] [![GitHub stars](https://img.shields.io/github/stars/naver-aics/anybcq?style=social)](https://github.com/naver-aics/anybcq)
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5b555804d495321df2e3208cc27f4fbc-Abstract-Conference.html)] Tequila: Trapping-free Ternary Quantization for Large Language Models [[OpenReview](https://openreview.net/forum?id=9CZzD5LWdy)] [[code](https://github.com/Tencent/AngelSlim)] [![GitHub stars](https://img.shields.io/github/stars/Tencent/AngelSlim?style=social)](https://github.com/Tencent/AngelSlim)
- [[ICLR](https://openreview.net/forum?id=V85HbymBLW)] LogART: Pushing the Limit of Efficient Logarithmic Post-Training Quantization [[code](https://github.com/logart-lab/logart)] [![GitHub stars](https://img.shields.io/github/stars/logart-lab/logart?style=social)](https://github.com/logart-lab/logart)
- [[ICLR](https://openreview.net/forum?id=1USeVjsKau)] ParoQuant: Pairwise Rotation Quantization for Efficient Reasoning LLM Inference [[code](https://github.com/z-lab/paroquant)] [![GitHub stars](https://img.shields.io/github/stars/z-lab/paroquant?style=social)](https://github.com/z-lab/paroquant)
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0bb9b8b55b0fd61c7788a8a4ddbd3ddd-Abstract-Conference.html)] Improving Block-Wise LLM Quantization by 4-bit Block-Wise Optimal Float (BOF4): Analysis and Variations [[OpenReview](https://openreview.net/forum?id=VpZ8YYdBmT)] [[arXiv](https://arxiv.org/abs/2505.06653)] [[code](https://github.com/ifnspaml/bof4)] [![GitHub stars](https://img.shields.io/github/stars/ifnspaml/bof4?style=social)](https://github.com/ifnspaml/bof4)
- [[ICLR](https://openreview.net/forum?id=yjr2jX41qO)] Channel-Aware Mixed-Precision Quantization for Efficient Long-Context Inference [[code](https://github.com/cxiliao/ChanMix)] [![GitHub stars](https://img.shields.io/github/stars/cxiliao/ChanMix?style=social)](https://github.com/cxiliao/ChanMix)
- [[ICLR](https://openreview.net/forum?id=ATpchFiBQi)] CodeQuant: Unified Clustering and Quantization for Enhanced Outlier Smoothing in Low-Precision Mixture-of-Experts [[code](https://github.com/SAI-Lab-NYU/CodeQuant)] [![GitHub stars](https://img.shields.io/github/stars/SAI-Lab-NYU/CodeQuant?style=social)](https://github.com/SAI-Lab-NYU/CodeQuant)
- [[ICLR](https://arxiv.org/abs/2510.11696)] QeRL: Beyond Efficiency - Quantization-enhanced Reinforcement Learning for LLMs [[code](https://github.com/NVlabs/QeRL)] [![GitHub stars](https://img.shields.io/github/stars/NVlabs/QeRL?style=social)](https://github.com/NVlabs/QeRL)
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fa064215307efaad75bebc7a2e3194a4-Abstract-Conference.html)] QVLA: Not All Channels Are Equal in Vision-Language-Action Model's Quantization [[arXiv](https://arxiv.org/abs/2602.03782)] [[Paper](https://iclr.cc/virtual/2026/poster/10009282)]
- [[ICLR](https://openreview.net/forum?id=g2l9bg9DWx)] Achieving low-bit Muon through subspace preservation and grid quantization
- [[ICLR](https://openreview.net/forum?id=DAZvMAlZRp)] Shift-and-Sum Quantization for Visual Autoregressive Models [[code](https://github.com/cvlab-yonsei/Shift-and-Sum)] [![GitHub stars](https://img.shields.io/github/stars/cvlab-yonsei/Shift-and-Sum?style=social)](https://github.com/cvlab-yonsei/Shift-and-Sum)
- [[ICLR](https://arxiv.org/abs/2602.03472)] Inlier-Centric Post-Training Quantization for Object Detection Models
- [[ICLR](https://openreview.net/forum?id=yiMlVBAoQi)] Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3106c718fe84b91fc301fe2f5b738448-Abstract-Conference.html)] Boosting Entropy with Bell Box Quantization [[OpenReview](https://openreview.net/forum?id=tY9yPAT3PU)] [[code](https://github.com/1733116199/bbq)] [![GitHub stars](https://img.shields.io/github/stars/1733116199/bbq?style=social)](https://github.com/1733116199/bbq)
- [[ICLR](https://arxiv.org/abs/2510.18259)] Learning under Quantization for High-Dimensional Linear Regression
- [[ICLR](https://arxiv.org/abs/2509.25214)] On-the-Fly Adaptation to Quantization: Configuration-Aware LoRA for Efficient Fine-Tuning of Quantized LLMs
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b87bb4f6346d727b265088235e5bc389-Abstract-Conference.html)] Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization [[arXiv](https://arxiv.org/abs/2509.23202)] [[code](https://github.com/IST-DASLab/FP-Quant)] [![GitHub stars](https://img.shields.io/github/stars/IST-DASLab/FP-Quant?style=social)](https://github.com/IST-DASLab/FP-Quant) [[Paper](https://iclr.cc/virtual/2026/poster/10006478)]
- [[ICLR](https://arxiv.org/abs/2602.11184)] KBVQ-MoE: KLT-guided SVD with Bias-Corrected Vector Quantization for MoE Large Language Models [[code](https://github.com/xuzukang/kbvq_moe)] [![GitHub stars](https://img.shields.io/github/stars/xuzukang/kbvq_moe?style=social)](https://github.com/xuzukang/kbvq_moe)
- [[ICLR](https://arxiv.org/abs/2512.03383)] UniQL: Unified Quantization and Low-rank Compression for Adaptive Edge LLMs [[code](https://github.com/enyac-group/UniQL)] [![GitHub stars](https://img.shields.io/github/stars/enyac-group/UniQL?style=social)](https://github.com/enyac-group/UniQL)
- [[ICLR](https://arxiv.org/abs/2508.01077)] The Lattice Geometry of Neural Network Quantization: A Short Equivalence Proof of GPTQ and Babai's algorithm
- [[ICLR](https://arxiv.org/abs/2509.03472)] DPQuant: Efficient and Private Model Training via Dynamic Quantization Scheduling
- [[ICLR](https://openreview.net/pdf/ee0ea14cd2283b1fee1902a6811796b443849c5c.pdf)] Towards Quantization-Aware Training for Ultra-Low-Bit Reasoning LLMs
- [[ICLR](https://arxiv.org/abs/2510.21314)] A Convergence Analysis of Adaptive Optimizers under Floating-point Quantization
- [[ICLR](https://arxiv.org/abs/2510.06213)] Training Dynamics Impact Post-Training Quantization Robustness [[code](https://github.com/aldakata/TrainingDynamicsQuantizationRobustness)] [![GitHub stars](https://img.shields.io/github/stars/aldakata/TrainingDynamicsQuantizationRobustness?style=social)](https://github.com/aldakata/TrainingDynamicsQuantizationRobustness)
- [[ICLR](https://openreview.net/forum?id=pjMDZJd4rT)] SSDi8: Accurate and Efficient 8-bit Quantization for State Space Duality [[code](https://github.com/cau-hai-lab/SSDi8)] [![GitHub stars](https://img.shields.io/github/stars/cau-hai-lab/SSDi8?style=social)](https://github.com/cau-hai-lab/SSDi8)
- [[ICLR](https://arxiv.org/abs/2507.18553)] The Geometry of LLM Quantization: GPTQ as Babai's Nearest Plane Algorithm
- [[ICLR](https://arxiv.org/abs/2601.21238)] PTQ4ARVG: Post-Training Quantization for AutoRegressive Visual Generation Models [[code](https://github.com/BienLuky/PTQ4ARVG)] [![GitHub stars](https://img.shields.io/github/stars/BienLuky/PTQ4ARVG?style=social)](https://github.com/BienLuky/PTQ4ARVG)
- [[ICLR](https://arxiv.org/abs/2509.17428)] QWHA: Quantization-Aware Walsh-Hadamard Adaptation for Parameter-Efficient Fine-Tuning on Large Language Models [[code](https://github.com/vantaa89/qwha)] [![GitHub stars](https://img.shields.io/github/stars/vantaa89/qwha?style=social)](https://github.com/vantaa89/qwha)
- [[ICLR](https://arxiv.org/abs/2602.01289)] Gradient-Aligned Calibration for Post-Training Quantization of Diffusion Models
- [[ICLR](https://openreview.net/forum?id=nFjj8NEBqv)] SERQ: Saliency-Aware Low-Rank Error Reconstruction for LLM Quantization [[code](https://github.com/acalabys/SERQ)] [![GitHub stars](https://img.shields.io/github/stars/acalabys/SERQ?style=social)](https://github.com/acalabys/SERQ)
- [[ICLR](https://arxiv.org/abs/2509.22935)] Compute-Optimal Quantization-Aware Training
- [[ICLR](https://arxiv.org/abs/2505.18610)] PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs [[code](https://github.com/thu-nics/PM-KVQ)] [![GitHub stars](https://img.shields.io/github/stars/thu-nics/PM-KVQ?style=social)](https://github.com/thu-nics/PM-KVQ)
- [[ICLR](https://arxiv.org/abs/2509.23500)] Beyond Outliers: A Study of Optimizers Under Quantization
- [[ICLR](https://arxiv.org/abs/2505.11695)] Qronos: Correcting the Past by Shaping the Future... in Post-Training Quantization
- [[ICLR](https://arxiv.org/abs/2508.02343)] MicroMix: Efficient Mixed-Precision Quantization with Microscaling Formats for Large Language Models [[code](https://github.com/lwy2020/MicroMix)] [![GitHub stars](https://img.shields.io/github/stars/lwy2020/MicroMix?style=social)](https://github.com/lwy2020/MicroMix)
- [[ICLR](https://arxiv.org/abs/2602.04929)] TurboBoA: Faster and Exact Attention-aware Quantization without Backpropagation [[code](https://github.com/SamsungLabs/TurboBoA)] [![GitHub stars](https://img.shields.io/github/stars/SamsungLabs/TurboBoA?style=social)](https://github.com/SamsungLabs/TurboBoA)
- [[ICLR](https://openreview.net/forum?id=FDdOD3qwS7)] Beyond Uniformity: Sample and Frequency Meta Weighting for Post-Training Quantization of Diffusion Models
- [[ICLR](https://openreview.net/forum?id=LWYZ1nNkJl)] Rethinking Residual Errors in Compensation-based LLM Quantization
- [[ICLR](https://openreview.net/forum?id=8tDIzHFOx6)] SPR²Q: Static Priority-based Rectifier Routing Quantization for Image Super-Resolution [[code](https://github.com/momo5-a11/SPR2Q)] [![GitHub stars](https://img.shields.io/github/stars/momo5-a11/SPR2Q?style=social)](https://github.com/momo5-a11/SPR2Q)
- [[ICLR](https://arxiv.org/abs/2510.26771)] STaMP: Sequence Transformation and Mixed Precision for Low-Precision Activation Quantization
- [[ICLR](https://arxiv.org/abs/2603.25284)] SliderQuant: Accurate Post-Training Quantization for LLMs [[code](https://github.com/deep-optimization/SliderQuant)] [![GitHub stars](https://img.shields.io/github/stars/deep-optimization/SliderQuant?style=social)](https://github.com/deep-optimization/SliderQuant)
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/24e8b46430df965674221665816a4964-Abstract-Conference.html)] Quantized Gradient Projection for Memory-Efficient Continual Learning
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2aab54135bd206ef6d4949ce17528d98-Abstract-Conference.html)] BEP: A Binary Error Propagation Algorithm for Binary Neural Networks Training
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/578447217543a987c3a0d5b8922f3591-Abstract-Conference.html)] Prune-then-Quantize or Quantize-then-Prune? Understanding the Impact of Compression Order in Joint Model Compression
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6b4880ced785077159b340710ceb7681-Abstract-Conference.html)] QuRL: Low-Precision Reinforcement Learning for Efficient Reasoning
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/733209a1f12071a7ec979e8ffaeb1d99-Abstract-Conference.html)] Why Low-Precision Transformer Training Fails: An Analysis on Flash Attention [[code](https://github.com/ucker/why-low-precision-training-fails)] [![GitHub stars](https://img.shields.io/github/stars/ucker/why-low-precision-training-fails?style=social)](https://github.com/ucker/why-low-precision-training-fails)
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7740c0dc79dc282a29384ceb9d3b2408-Abstract-Conference.html)] Metis: Training LLMs with FP4 Quantization [[code](https://github.com/sii-research/Metis)] [![GitHub stars](https://img.shields.io/github/stars/sii-research/Metis?style=social)](https://github.com/sii-research/Metis)
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86e280063b321f3babc606ecc5224cd9-Abstract-Conference.html)] MOSS: Efficient and Accurate FP8 LLM Training with Microscaling and Automatic Scaling
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/97ca7168c2c333df5ea61ece3b3276e1-Abstract-Conference.html)] Is Finer Better? The Limits of Microscaling Formats in Large Language Models
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9e30acdeff572463c1db9b7de59de64c-Abstract-Conference.html)] Zeros can be Informative: Masked Binary U-Net for Image Segmentation on Tensor Cores [[code](https://github.com/ChunshuWu/MBU-Net)] [![GitHub stars](https://img.shields.io/github/stars/ChunshuWu/MBU-Net?style=social)](https://github.com/ChunshuWu/MBU-Net)
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bf1b3f86d67feecdc22c1abea2c6127c-Abstract-Conference.html)] Tractability via Low Dimensionality: The Parameterized Complexity of Training Quantized Neural Networks
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c3ae1bd1ec8a02e1bd3a63a05e14685d-Abstract-Conference.html)] TriQDef: Disrupting Semantic and Gradient Alignment to Prevent Adversarial Patch Transferability in Quantized Neural Networks
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c9f95e9ec39fa5ad3d0a562b993b92aa-Abstract-Conference.html)] GlowQ: Group-Shared LOw-Rank Approximation for Quantized LLMs
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d17ef435b405a25715898c26dab3ed67-Abstract-Conference.html)] Fine-tuning Quantized Neural Networks with Zeroth-order Optimization
- [[ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e79f5871643773a83e41c06d42d81cb8-Abstract-Conference.html)] WSVD: Weighted Low-Rank Approximation for Fast and Efficient Execution of Low-Precision Vision-Language Models [[code](https://github.com/SAI-Lab-NYU/WSVD)] [![GitHub stars](https://img.shields.io/github/stars/SAI-Lab-NYU/WSVD?style=social)](https://github.com/SAI-Lab-NYU/WSVD)
- [[MLSys](https://proceedings.mlsys.org/paper_files/paper/2026/hash/8144a9d62e506af0fcdeac0e456b2710-Abstract-Conference.html)] MorphServe: Efficient and Workload-Aware LLM Serving via Runtime Quantized Layer Swapping and KV Cache Resizing
- [[MLSys](https://proceedings.mlsys.org/paper_files/paper/2026/hash/9cb295d4dce6db99f01e0dd512e46ba0-Abstract-Conference.html)] FP8-Flow-MoE: A Casting-Free FP8 Recipe without Double Quantization Error
- [[MLSys](https://proceedings.mlsys.org/paper_files/paper/2026/hash/a66caa1703fe34705a4368c3014c1966-Abstract-Conference.html)] MixLLM: LLM Quantization with Global Mixed-precision between Output-features and Highly-efficient System Design [[code](https://github.com/microsoft/MixLLM)] [![GitHub stars](https://img.shields.io/github/stars/microsoft/MixLLM?style=social)](https://github.com/microsoft/MixLLM)
- [[MLSys](https://proceedings.mlsys.org/paper_files/paper/2026/hash/c0f1eed3f3ca4b2e19ab639a8426270b-Abstract-Conference.html)] CAGE: Curvature-Aware Gradient Estimation For Accurate Quantization-Aware Training
- [[MLSys](https://proceedings.mlsys.org/paper_files/paper/2026/hash/e4d8d1b5120be349d3fff8878650cf45-Abstract-Conference.html)] Kitty: Accurate and Efficient 2-bit KV Cache Quantization with Dynamic Channel-wise Precision Boost
- [[CVPR Workshops](https://openaccess.thecvf.com/content/CVPR2026W/MAI/html/Vajrala_Quantization_with_Unified_Adaptive_Distillation_to_enable_multi-LoRA_Based_One-For-All_CVPRW_2026_paper.html)] Quantization with Unified Adaptive Distillation to enable multi-LoRA based one-for-all Generative Vision Models on edge [[arXiv](https://arxiv.org/abs/2603.29535)] [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22Quantization%20with%20Unified%20Adaptive%20Distillation%20to%20enable%20multi-LoRA%20based%20one-for-all%20Generative%20Vision%20Models%20on%20edge%22)]
- [[CVPR Findings](https://arxiv.org/abs/2503.21970)] Q-MambaIR: Accurate Quantized Mamba for Efficient Image Restoration
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Jia_Quant_Experts_Token-aware_Adaptive_Error_Reconstruction_with_Mixture_of_Experts_CVPR_2026_paper.html)] Quant Experts: Token-aware Adaptive Error Reconstruction with Mixture of Experts for Large Vision-Language Models Quantization
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Mori_Rethinking_Asymmetric_Quantization_Hidden_Symmetry_in_Vision_Model_Weights_CVPR_2026_paper.html)] Rethinking Asymmetric Quantization: Hidden Symmetry in Vision Model Weights
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Xiang_Fine-Grained_Post-Training_Quantization_for_Large_Vision_Language_Models_with_Quantization-Aware_CVPR_2026_paper.html)] Fine-Grained Post-Training Quantization for Large Vision Language Models with Quantization-Aware Integrated Gradients [[code](https://github.com/ucas-xiang/QIG)] [![GitHub stars](https://img.shields.io/github/stars/ucas-xiang/QIG?style=social)](https://github.com/ucas-xiang/QIG)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Li_DeltaQuant_4-bit_Video_Diffusion_Models_with_Spatiotemporal_Delta_Smoothing_CVPR_2026_paper.html)] DeltaQuant: 4-bit Video Diffusion Models with Spatiotemporal Delta Smoothing
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Xiao_BinaryAttention_One-Bit_QK-Attention_for_Vision_and_Diffusion_Transformers_CVPR_2026_paper.html)] BinaryAttention: One-Bit QK-Attention for Vision and Diffusion Transformers [[code](https://github.com/EdwardChasel/BinaryAttention)] [![GitHub stars](https://img.shields.io/github/stars/EdwardChasel/BinaryAttention?style=social)](https://github.com/EdwardChasel/BinaryAttention)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_Gradient_Knows_Best_Mixed-Precision_Quantization_via_Gradient-Guided_Bit_Allocation_for_CVPR_2026_paper.html)] Gradient Knows Best: Mixed-Precision Quantization via Gradient-Guided Bit Allocation for Super-Resolution
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Hu_MASQuant_Modality-Aware_Smoothing_Quantization_for_Multimodal_Large_Language_Models_CVPR_2026_paper.html)] MASQuant: Modality-Aware Smoothing Quantization for Multimodal Large Language Models
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Deng_VLM-PTQ_Efficient_Post-Training_Quantization_for_Large_Vision-Language_Models_CVPR_2026_paper.html)] VLM-PTQ: Efficient Post-Training Quantization for Large Vision-Language Models
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Wen_CAR-SAM_Cross-Attention_Reconstruction_for_Post-Training_Quantization_of_the_Segment_Anything_CVPR_2026_paper.html)] CAR-SAM: Cross-Attention Reconstruction for Post-Training Quantization of the Segment Anything Model
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_QuantVLA_Scale-Calibrated_Post-Training_Quantization_for_Vision-Language-Action_Models_CVPR_2026_paper.html)] QuantVLA: Scale-Calibrated Post-Training Quantization for Vision-Language-Action Models
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Liang_TWEO_Transformers_Without_Extreme_Outliers_Enables_FP8_Training_And_Quantization_CVPR_2026_paper.html)] TWEO: Transformers Without Extreme Outliers Enables FP8 Training And Quantization For Dummies
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_Sampling-Aware_Quantization_for_Diffusion_Models_CVPR_2026_paper.html)] Sampling-Aware Quantization for Diffusion Models
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_SegQuant_A_Semantics-Aware_and_Generalizable_Quantization_Framework_for_Diffusion_Models_CVPR_2026_paper.html)] SegQuant: A Semantics-Aware and Generalizable Quantization Framework for Diffusion Models
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Hwang_LS-ViT_Least-Squares_Hessian_Based_Block_Reconstruction_for_Low-Bit_Post-Training_Quantization_CVPR_2026_paper.html)] LS-ViT: Least-Squares Hessian Based Block Reconstruction for Low-Bit Post-Training Quantization of Vision Transformers
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Chavan_S2D_Selective_Spectral_Decay_for_Quantization-Friendly_Conditioning_of_Neural_Activations_CVPR_2026_paper.html)] S2D: Selective Spectral Decay for Quantization-Friendly Conditioning of Neural Activations
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Pan_QVGGT_Post-Training_Quantized_Visual_Geometry_Grounded_Transformer_CVPR_2026_paper.html)] QVGGT: Post-Training Quantized Visual Geometry Grounded Transformer
- [[ACL Findings](https://aclanthology.org/2026.findings-acl.2106/)] Unlocking the Edge deployment and ondevice acceleration of multi-LoRA enabled one-for-all foundational LLM [[arXiv](https://arxiv.org/abs/2604.18655)] [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22Unlocking%20the%20Edge%20deployment%20and%20ondevice%20acceleration%20of%20multi-LoRA%20enabled%20one-for-all%20foundational%20LLM%22)]
- [[ACL](https://aclanthology.org/2026.acl-long.513/)] Sherry: Hardware-Efficient 1.25-Bit Ternary Quantization via Fine-grained Sparsification [[arXiv](https://arxiv.org/abs/2601.07892)] [[code](https://github.com/Tencent/AngelSlim)] [![GitHub stars](https://img.shields.io/github/stars/Tencent/AngelSlim?style=social)](https://github.com/Tencent/AngelSlim)
- [[ICML](https://arxiv.org/abs/2509.23582)] RobuQ: Pushing DiTs to W1.58A2 via Robust Activation Quantization
- [[ICML](https://arxiv.org/abs/2602.01273)] Q-DiT4SR: Exploration of Detail-Preserving Diffusion Transformer Quantization for Real-World Image Super-Resolution
- [[ICML](https://proceedings.mlr.press/v306/bouguerra26a.html)] Less Precise Can Be More Reliable: A Systematic Evaluation of Quantization’s Impact on VLMs Beyond Accuracy
- [[ICML](https://proceedings.mlr.press/v306/brosamle26a.html)] The Expressive Power of Low Precision Softmax Transformers with (Summarized) Chain-of-Thought
- [[ICML](https://proceedings.mlr.press/v306/chen26z.html)] WUSH: Near-Optimal Adaptive Transforms for LLM Quantization [[code](https://github.com/IST-DASLab/WUSH)] [![GitHub stars](https://img.shields.io/github/stars/IST-DASLab/WUSH?style=social)](https://github.com/IST-DASLab/WUSH)
- [[ICML](https://proceedings.mlr.press/v306/chen26bt.html)] BPDQ: Bit-Plane Decomposition Quantization on a Variable Grid for Large Language Models [[code](https://github.com/KingdalfGoodman/BPDQ)] [![GitHub stars](https://img.shields.io/github/stars/KingdalfGoodman/BPDQ?style=social)](https://github.com/KingdalfGoodman/BPDQ)
- [[ICML](https://proceedings.mlr.press/v306/chen26cl.html)] TetraJet-v2: Accurate NVFP4 Training for Large Language Models with Oscillation Suppression and Outlier Control [[code](https://github.com/thu-ml/TetraJet-v2-NVFP4Training)] [![GitHub stars](https://img.shields.io/github/stars/thu-ml/TetraJet-v2-NVFP4Training?style=social)](https://github.com/thu-ml/TetraJet-v2-NVFP4Training)
- [[ICML](https://proceedings.mlr.press/v306/chen26fa.html)] INT vs. FP: A Comprehensive Study of Fine-Grained Low-bit Quantization Formats [[code](https://github.com/ChenMnZ/INT_vs_FP)] [![GitHub stars](https://img.shields.io/github/stars/ChenMnZ/INT_vs_FP?style=social)](https://github.com/ChenMnZ/INT_vs_FP)
- [[ICML](https://proceedings.mlr.press/v306/chen26gl.html)] Scaling Law for Quantization-Aware Training
- [[ICML](https://proceedings.mlr.press/v306/chhugani26a.html)] Unveiling the Potential of Quantization with MXFP4: Strategies for Quantization Error Reduction
- [[ICML](https://proceedings.mlr.press/v306/cho26e.html)] Preserve-Then-Quantize: Balancing Rank Budgets for Quantization Error Reconstruction in LLMs [[code](https://github.com/cyoonjun/srr)] [![GitHub stars](https://img.shields.io/github/stars/cyoonjun/srr?style=social)](https://github.com/cyoonjun/srr)
- [[ICML](https://proceedings.mlr.press/v306/chong26a.html)] NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models [[code](https://github.com/SamsungLabs/NanoQuant)] [![GitHub stars](https://img.shields.io/github/stars/SamsungLabs/NanoQuant?style=social)](https://github.com/SamsungLabs/NanoQuant)
- [[ICML](https://proceedings.mlr.press/v306/cottart26a.html)] Active Continual Learning with Metaplastic Binary Bayesian Neural Networks [[code](https://github.com/kellian-cottart/active-continual-learning-bayesianbinn)] [![GitHub stars](https://img.shields.io/github/stars/kellian-cottart/active-continual-learning-bayesianbinn?style=social)](https://github.com/kellian-cottart/active-continual-learning-bayesianbinn)
- [[ICML](https://proceedings.mlr.press/v306/deng26t.html)] GEMQ: Global Expert-Level Mixed-Precision Quantization for MoE LLMs [[code](https://github.com/jndeng/GEMQ)] [![GitHub stars](https://img.shields.io/github/stars/jndeng/GEMQ?style=social)](https://github.com/jndeng/GEMQ)
- [[ICML](https://proceedings.mlr.press/v306/duanmu26a.html)] CoCoQuant: Breaking the Bandwidth Wall via Co-Optimized Communication and Computation Quantization
- [[ICML](https://proceedings.mlr.press/v306/emadi26a.html)] Rank-Aware Spectral Bounds on Attention Logits for Stable Low-Precision Training [[code](https://github.com/SeyedMEmadi/fp8-geometry-aware-scaling)] [![GitHub stars](https://img.shields.io/github/stars/SeyedMEmadi/fp8-geometry-aware-scaling?style=social)](https://github.com/SeyedMEmadi/fp8-geometry-aware-scaling)
- [[ICML](https://proceedings.mlr.press/v306/federici26a.html)] Dissecting Quantization Error: A Concentration-Alignment Perspective
- [[ICML](https://proceedings.mlr.press/v306/frumkin26a.html)] Q-Sched: Pushing the Boundaries of Few-Step Diffusion Models with Quantization-Aware Scheduling [[code](https://github.com/enyac-group/q-sched)] [![GitHub stars](https://img.shields.io/github/stars/enyac-group/q-sched?style=social)](https://github.com/enyac-group/q-sched)
- [[ICML](https://proceedings.mlr.press/v306/gordon26b.html)] LATMiX: Learnable Affine Transformations for Microscaling Quantization of LLMs [[code](https://github.com/arm-research/AAIR-LATMiX)] [![GitHub stars](https://img.shields.io/github/stars/arm-research/AAIR-LATMiX?style=social)](https://github.com/arm-research/AAIR-LATMiX)
- [[ICML](https://proceedings.mlr.press/v306/gu26c.html)] TileQ: Efficient Low-Rank Quantization of Mixture-of-Experts with 2D Tiling
- [[ICML](https://proceedings.mlr.press/v306/gu26j.html)] Precision-Induced Miscalibration: Understanding and Correcting Confidence Distortion in Quantized Neural Networks
- [[ICML](https://proceedings.mlr.press/v306/huang26ah.html)] SURGE: Surrogate Gradient Adaptation in Binary Neural Networks
- [[ICML](https://proceedings.mlr.press/v306/huang26br.html)] FAIR-Calib: Frontier-Aware Instability-Reweighted Calibration for Post-Training Quantization of Diffusion Large Language Models
- [[ICML](https://proceedings.mlr.press/v306/hwang26a.html)] PsumQuant: In-line Post-training Partial Sum Quantizer for Energy Efficient NPU Inference
- [[ICML](https://proceedings.mlr.press/v306/ichikawa26a.html)] High-Dimensional Learning Dynamics of Quantized Models with Straight-Through Estimator
- [[ICML](https://proceedings.mlr.press/v306/ji26m.html)] SALE : Low-bit Estimation for Efficient Sparse Attention in Long-context LLM Prefilling
- [[ICML](https://proceedings.mlr.press/v306/kim26bf.html)] GSRQ: Gain-Shape Residual Quantization for Sub-1-bit KV Cache
- [[ICML](https://proceedings.mlr.press/v306/kim26bv.html)] ReSpinQuant: Efficient Layer-Wise LLM Quantization via Subspace Residual Rotation Approximation
- [[ICML](https://proceedings.mlr.press/v306/lee26y.html)] LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment [[code](https://github.com/SamsungLabs/LittleBit)] [![GitHub stars](https://img.shields.io/github/stars/SamsungLabs/LittleBit?style=social)](https://github.com/SamsungLabs/LittleBit)
- [[ICML](https://proceedings.mlr.press/v306/lee26an.html)] ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training [[code](https://github.com/aiha-lab/ReQAT)] [![GitHub stars](https://img.shields.io/github/stars/aiha-lab/ReQAT?style=social)](https://github.com/aiha-lab/ReQAT)
- [[ICML](https://proceedings.mlr.press/v306/lee26bi.html)] LFQ: Logit-aware Final-block Quantization for Boosting the Generation Quality of Low-Bit Quantized LLMs
- [[ICML](https://proceedings.mlr.press/v306/li26aj.html)] OSAQ: Outlier Self-Absorption for Accurate Low-bit LLM Quantization
- [[ICML](https://proceedings.mlr.press/v306/li26al.html)] RaBitQCache: Rotated Binary Quantization for KVCache in Long Context LLM Inference [[code](https://github.com/Sakuraaa0/RaBitQCache)] [![GitHub stars](https://img.shields.io/github/stars/Sakuraaa0/RaBitQCache?style=social)](https://github.com/Sakuraaa0/RaBitQCache)
- [[ICML](https://proceedings.mlr.press/v306/li26dr.html)] WinQ: Accelerating Quantization-Aware Training of Language Models Around Saddle Points [[code](https://github.com/facebookresearch/WinQ)] [![GitHub stars](https://img.shields.io/github/stars/facebookresearch/WinQ?style=social)](https://github.com/facebookresearch/WinQ)
- [[ICML](https://proceedings.mlr.press/v306/liang26p.html)] M+Adam: Low-Precision Training via Additive–Multiplicative Optimization
- [[ICML](https://proceedings.mlr.press/v306/lifar26a.html)] WaterSIC: Information-Theoretically (Near) Optimal Linear Layer Quantization [[code](https://github.com/egorlifar/watersic)] [![GitHub stars](https://img.shields.io/github/stars/egorlifar/watersic?style=social)](https://github.com/egorlifar/watersic)
- [[ICML](https://proceedings.mlr.press/v306/lin26l.html)] NeUQI: Near-Optimal Uniform Quantization Parameter Initialization for Low-Bit LLMs [[code](https://github.com/efsotr/NeUQI)] [![GitHub stars](https://img.shields.io/github/stars/efsotr/NeUQI?style=social)](https://github.com/efsotr/NeUQI)
- [[ICML](https://proceedings.mlr.press/v306/lin26m.html)] AGoQ: Activation and Gradient Quantization for Memory-Efficient Distributed Training of LLMs
- [[ICML](https://proceedings.mlr.press/v306/liu26eh.html)] Condition Number Based Low-Bit Quantization for Image Super-Resolution [[code](https://github.com/Kai-Liu001/CondiQuant)] [![GitHub stars](https://img.shields.io/github/stars/Kai-Liu001/CondiQuant?style=social)](https://github.com/Kai-Liu001/CondiQuant)
- [[ICML](https://proceedings.mlr.press/v306/liu26fv.html)] Error Propagation Mechanisms and Compensation Strategies for Quantized Diffusion Models
- [[ICML](https://proceedings.mlr.press/v306/lv26j.html)] SHARP-Q: Spectral Hessian Alignment and Rectification for Post-training Quantization
- [[ICML](https://proceedings.mlr.press/v306/ma26ae.html)] No Retraining at Edge: Efficient Resource-Aware Mixed-Precision Quantization via Federated Supernet Learning
- [[ICML](https://proceedings.mlr.press/v306/maskey26a.html)] 1-Bit Wonder: Improving QAT Performance in the Low-Bit Regime through K-Means Quantization [[code](https://github.com/Aleph-Alpha-Research/1-Bit-Wonder)] [![GitHub stars](https://img.shields.io/github/stars/Aleph-Alpha-Research/1-Bit-Wonder?style=social)](https://github.com/Aleph-Alpha-Research/1-Bit-Wonder)
- [[ICML](https://proceedings.mlr.press/v306/muller26a.html)] SINQ: Sinkhorn-Normalized Quantization for Calibration-Free Low-Precision LLM Weights [[code](https://github.com/huawei-csl/SINQ)] [![GitHub stars](https://img.shields.io/github/stars/huawei-csl/SINQ?style=social)](https://github.com/huawei-csl/SINQ)
- [[ICML](https://proceedings.mlr.press/v306/nikdan26a.html)] ECO: Quantized Training without Full-Precision Master Weights
- [[ICML](https://proceedings.mlr.press/v306/nishida26a.html)] Log-Normal Multiplicative Dynamics for Stable Low-Precision Deep Learning
- [[ICML](https://proceedings.mlr.press/v306/noh26a.html)] QTALE: Quantization-Robust Token-Adaptive Layer Execution for LLMs
- [[ICML](https://proceedings.mlr.press/v306/panferov26a.html)] Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation [[code](https://github.com/IST-DASLab/Quartet-II)] [![GitHub stars](https://img.shields.io/github/stars/IST-DASLab/Quartet-II?style=social)](https://github.com/IST-DASLab/Quartet-II)
- [[ICML](https://proceedings.mlr.press/v306/qian26j.html)] Selective Coupling of Decoupled Informative Regions: Masked Attention Alignment for Data-Free Quantization of Vision Transformers [[code](https://github.com/hfutqian/MaskAQ)] [![GitHub stars](https://img.shields.io/github/stars/hfutqian/MaskAQ?style=social)](https://github.com/hfutqian/MaskAQ)
- [[ICML](https://proceedings.mlr.press/v306/qin26d.html)] VEQ: Modality-Adaptive Quantization for MoE Vision-Language Models
- [[ICML](https://proceedings.mlr.press/v306/sanjeet26a.html)] Pushing the Limits of Block Rotations in Post-Training Quantization
- [[ICML](https://proceedings.mlr.press/v306/shao26g.html)] Block Rotation is All You Need for MXFP4 Quantization
- [[ICML](https://proceedings.mlr.press/v306/tu26b.html)] Rethinking 1-bit Optimization Leveraging Pre-trained Large Language Models
- [[ICML](https://proceedings.mlr.press/v306/van-breugel26a.html)] FPTQuant: Function-Preserving Transforms for LLM Quantization [[code](https://github.com/Qualcomm-AI-research/fptquant)] [![GitHub stars](https://img.shields.io/github/stars/Qualcomm-AI-research/fptquant?style=social)](https://github.com/Qualcomm-AI-research/fptquant)
- [[ICML](https://proceedings.mlr.press/v306/wang26dr.html)] CAT-Q: Cost-efficient and Accurate Ternary Quantization for LLMs [[code](https://github.com/IntelChina-AI/BitTern)] [![GitHub stars](https://img.shields.io/github/stars/IntelChina-AI/BitTern?style=social)](https://github.com/IntelChina-AI/BitTern)
- [[ICML](https://proceedings.mlr.press/v306/wang26el.html)] TwinQuant: Learnable Subspace Decomposition for 4-Bit LLM Quantization
- [[ICML](https://proceedings.mlr.press/v306/wang26kc.html)] LC-QAT: Data-Efficient 2-Bit QAT for LLMs via Linear-Constrained Vector Quantization [[code](https://github.com/AI9Stars/UniSVQ)] [![GitHub stars](https://img.shields.io/github/stars/AI9Stars/UniSVQ?style=social)](https://github.com/AI9Stars/UniSVQ)
- [[ICML](https://proceedings.mlr.press/v306/wang26lg.html)] UniSVQ: 2-bit Unified Scalar-Vector Quantization [[code](https://github.com/AI9Stars/UniSVQ)] [![GitHub stars](https://img.shields.io/github/stars/AI9Stars/UniSVQ?style=social)](https://github.com/AI9Stars/UniSVQ)
- [[ICML](https://proceedings.mlr.press/v306/wang26lw.html)] S-Quant: Rethinking Weight Quantization with Seed-Based Generation
- [[ICML](https://proceedings.mlr.press/v306/wu26g.html)] LSGQuant: Layer-Sensitivity Guided Quantization for One-Step Diffusion Real-World Video Super-Resolution [[code](https://github.com/zhengchen1999/LSGQuant)] [![GitHub stars](https://img.shields.io/github/stars/zhengchen1999/LSGQuant?style=social)](https://github.com/zhengchen1999/LSGQuant)
- [[ICML](https://proceedings.mlr.press/v306/xi26f.html)] Quant VideoGen: Auto-Regressive Long Video Generation via 2-Bit KV-Cache Quantization [[code](https://github.com/svg-project/Quant-VideoGen)] [![GitHub stars](https://img.shields.io/github/stars/svg-project/Quant-VideoGen?style=social)](https://github.com/svg-project/Quant-VideoGen)
- [[ICML](https://proceedings.mlr.press/v306/xiong26k.html)] Principled SVD-based Delta Compression via Quantization Error Minimization
- [[ICML](https://proceedings.mlr.press/v306/xu26h.html)] DLLMQuant: A Post-Training Quantization Framework Tailored for Diffusion-Based Large Language Models
- [[ICML](https://proceedings.mlr.press/v306/xue26i.html)] FourTune: Towards Fully 4-Bit Efficient Post-Training for Diffusion Models
- [[ICML](https://proceedings.mlr.press/v306/yang26aa.html)] Absorbing Quantization Error by Deformable Noise Scheduler for Diffusion Models [[code](https://github.com/ZephyrYoung-eYuan/DNS_AQE)] [![GitHub stars](https://img.shields.io/github/stars/ZephyrYoung-eYuan/DNS_AQE?style=social)](https://github.com/ZephyrYoung-eYuan/DNS_AQE)
- [[ICML](https://proceedings.mlr.press/v306/yang26ah.html)] Proteus: Lookup-Free Trellis-Coded Quantization by Lattice-Breaking Compute Codes for 2-Bit LLMs
- [[ICML](https://proceedings.mlr.press/v306/yang26bg.html)] Toward Safe Quantization-Aware Fine-tuning: Understanding and Mitigating Safety Alignment Degradation
- [[ICML](https://proceedings.mlr.press/v306/you26b.html)] RaBiT: Residual Aware Binarization Training for Accurate and Efficient LLMs [[code](https://github.com/SamsungLabs/RaBiT)] [![GitHub stars](https://img.shields.io/github/stars/SamsungLabs/RaBiT?style=social)](https://github.com/SamsungLabs/RaBiT)
- [[ICML](https://proceedings.mlr.press/v306/yu26bl.html)] Training-Free Hashing-Based Attention via Binary Principal Components [[code](https://github.com/yudaohai666/BPC)] [![GitHub stars](https://img.shields.io/github/stars/yudaohai666/BPC?style=social)](https://github.com/yudaohai666/BPC)
- [[ICML](https://proceedings.mlr.press/v306/yu26bs.html)] ProjQ: Project-and-Quantize for Adapter-Aware LLM Compression [[code](https://github.com/yy9301/ProjQ)] [![GitHub stars](https://img.shields.io/github/stars/yy9301/ProjQ?style=social)](https://github.com/yy9301/ProjQ)
- [[ICML](https://proceedings.mlr.press/v306/zhang26ci.html)] PatternKV: Flattening KV Representation Expands Quantization Headroom
- [[ICML](https://proceedings.mlr.press/v306/zhang26eq.html)] Attn-QAT: 4-Bit Attention With Quantization-Aware Training [[code](https://github.com/hao-ai-lab/FastVideo)] [![GitHub stars](https://img.shields.io/github/stars/hao-ai-lab/FastVideo?style=social)](https://github.com/hao-ai-lab/FastVideo)
- [[ICML](https://proceedings.mlr.press/v306/zhang26ew.html)] Towards Sub-Second Molecular Docking as a Structural Primitive: A Quantized Consistency Diffusion Framework [[code](https://github.com/KexinZhangResearch/PhysDock)] [![GitHub stars](https://img.shields.io/github/stars/KexinZhangResearch/PhysDock?style=social)](https://github.com/KexinZhangResearch/PhysDock)
- [[ICML](https://proceedings.mlr.press/v306/zhang26fg.html)] STLA: Spatiotemporal Lookahead Alignment for Post-Training Quantization [[code](https://github.com/AI2C-Lab/STLA)] [![GitHub stars](https://img.shields.io/github/stars/AI2C-Lab/STLA?style=social)](https://github.com/AI2C-Lab/STLA)
- [[ICML](https://proceedings.mlr.press/v306/zhang26ft.html)] Forget by Uncertainty: Orthogonal Entropy Unlearning for Quantized Neural Networks
- [[ICML](https://proceedings.mlr.press/v306/zhao26bi.html)] TWLA: Achieving Ternary Weights and Low-Bit Activations for LLMs via Post-Training Quantization [[code](https://github.com/Kishon-zzx/TWLA)] [![GitHub stars](https://img.shields.io/github/stars/Kishon-zzx/TWLA?style=social)](https://github.com/Kishon-zzx/TWLA)
- [[ICML](https://proceedings.mlr.press/v306/zhou26c.html)] ImpQuant: Fine-Grained Importance-Aware Quantization for Large Vision-Language Models
- [[ICML](https://proceedings.mlr.press/v306/zhou26bm.html)] AutoQRA: Joint Optimization of Mixed-Precision Quantization and Low-rank Adapters for Efficient LLM Fine-Tuning
- [[ICML](https://proceedings.mlr.press/v306/zou26d.html)] MixFP4: Enhancing NVFP4 with Adaptive FP4/INT4 Block Representations
- [[IJCAI](https://ijcai.org/proceedings/2026/176)] Gradient Enhancement Task Aware Post-training Quantization
- [[ECML PKDD](https://doi.org/10.1007/978-3-032-37667-1_15)] Trainable Vector Quantization for Large Language Models [[arXiv](https://arxiv.org/abs/2610.41822)]
- [[NeurIPS](https://arxiv.org/abs/2609.24875)] SPHQuant: Efficient extreme low bit weight quantization for Vision-Language Models [[code](https://github.com/Pushazf/SPHQuant)] [![GitHub stars](https://img.shields.io/github/stars/Pushazf/SPHQuant?style=social)](https://github.com/Pushazf/SPHQuant) [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22SPHQuant%3A%20Efficient%20extreme%20low%20bit%20weight%20quantization%20for%20Vision-Language%20Models%22)] [[Paper](https://neurips.cc/virtual/2026/poster/150740)]
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153382)] Breaking Modality Heterogeneity in Low-Bit Quantization for Large Vision-Language Models [[code](https://github.com/EMVision-NK/SplitQ)] [![GitHub stars](https://img.shields.io/github/stars/EMVision-NK/SplitQ?style=social)](https://github.com/EMVision-NK/SplitQ)
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/150894)] DSAQuant: Denoising-Stage-Aligned Quantization-Aware Training for Video Generation [[code](https://github.com/robbyant-research/DSAQuant)] [![GitHub stars](https://img.shields.io/github/stars/robbyant-research/DSAQuant?style=social)](https://github.com/robbyant-research/DSAQuant)
- [[NeurIPS](https://arxiv.org/abs/2602.02546)] D²Quant: Accurate Low-bit Post-Training Weight Quantization for LLMs [[code](https://github.com/XIANGLONGYAN/D2Quant)] [![GitHub stars](https://img.shields.io/github/stars/XIANGLONGYAN/D2Quant?style=social)](https://github.com/XIANGLONGYAN/D2Quant) [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22D%C2%B2Quant%3A%20Accurate%20Low-bit%20Post-Training%20Weight%20Quantization%20for%20LLMs%22)] [[Paper](https://neurips.cc/virtual/2026/poster/151535)]
- [[NeurIPS](https://arxiv.org/abs/2605.17757)] OSCAR: Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache Quantization [[code](https://github.com/FutureMLS-Lab/OSCAR)] [![GitHub stars](https://img.shields.io/github/stars/FutureMLS-Lab/OSCAR?style=social)](https://github.com/FutureMLS-Lab/OSCAR) [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22OSCAR%3A%20Offline%20Spectral%20Covariance-Aware%20Rotation%20for%202-bit%20KV%20Cache%20Quantization%22)]
- [[NeurIPS](https://arxiv.org/abs/2601.20745)] HESTIA: A Hessian-Guided Differentiable Quantization-Aware Training Framework for Extremely Low-Bit LLMs [[code](https://github.com/hestia2026/Hestia)] [![GitHub stars](https://img.shields.io/github/stars/hestia2026/Hestia?style=social)](https://github.com/hestia2026/Hestia) [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22HESTIA%3A%20A%20Hessian-Guided%20Differentiable%20Quantization-Aware%20Training%20Framework%20for%20Extremely%20Low-Bit%20LLMs%22)] [[Paper](https://neurips.cc/virtual/2026/poster/148592)]
- [[NeurIPS](https://arxiv.org/abs/2607.21446)] KroQuant: Kronecker-Structured Block Transforms for Efficient Post-Training Quantization of Diffusion Transformers [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22KroQuant%3A%20Kronecker-Structured%20Block%20Transforms%20for%20Efficient%20Post-Training%20Quantization%20of%20Diffusion%20Transformers%22)] [[Paper](https://neurips.cc/virtual/2026/poster/149685)]
- [[NeurIPS](https://arxiv.org/abs/2606.04980)] AlphaQ: Calibration-Free Bit Allocation for Mixture-of-Experts Quantization [[code](https://github.com/Superone77/AlphaQ)] [![GitHub stars](https://img.shields.io/github/stars/Superone77/AlphaQ?style=social)](https://github.com/Superone77/AlphaQ) [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22AlphaQ%3A%20Calibration-Free%20Bit%20Allocation%20for%20Mixture-of-Experts%20Quantization%22)] [[Paper](https://neurips.cc/virtual/2026/poster/150665)]
- [[NeurIPS](https://arxiv.org/abs/2602.20191)] MoBiQuant: Mixture-of-Bits Quantization for Token-Adaptive Any-Precision LLM [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22MoBiQuant%3A%20Mixture-of-Bits%20Quantization%20for%20Token-Adaptive%20Any-Precision%20LLM%22)] [[Paper](https://neurips.cc/virtual/2026/poster/152455)]
- [[NeurIPS](https://arxiv.org/abs/2605.06067)] Normalized Architectures are Natively 4-Bit [[code](https://github.com/anonymous452026/ngpt-nvfp4)] [![GitHub stars](https://img.shields.io/github/stars/anonymous452026/ngpt-nvfp4?style=social)](https://github.com/anonymous452026/ngpt-nvfp4) [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22Normalized%20Architectures%20are%20Natively%204-Bit%22)] [[Paper](https://neurips.cc/virtual/2026/poster/151008)]
- [[NeurIPS](https://arxiv.org/abs/2602.05902)] CoreQ: Learning-Free Mismatch Correction and Successive Rounding for Quantization [[code](https://github.com/seohyeon-cha/CoreQ)] [![GitHub stars](https://img.shields.io/github/stars/seohyeon-cha/CoreQ?style=social)](https://github.com/seohyeon-cha/CoreQ) [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22CoreQ%3A%20Learning-Free%20Mismatch%20Correction%20and%20Successive%20Rounding%20for%20Quantization%22)] [[Paper](https://neurips.cc/virtual/2026/poster/155856)]
- [[NeurIPS](https://arxiv.org/abs/2610.21257)] Fractional Power-of-Two Quantization for Efficient and Effective Multiplier-Free LLM Inference [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22Fractional%20Power-of-Two%20Quantization%20for%20Efficient%20and%20Effective%20Multiplier-Free%20LLM%20Inference%22)] [[Paper](https://neurips.cc/virtual/2026/poster/152899)]
- [[NeurIPS](https://arxiv.org/abs/2610.19743)] Discriminative Score Function: Turning Pretrained Models into Functional Generative Priors [[project](https://junhoo.me/dsf)] [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22Discriminative%20Score%20Function%3A%20Turning%20Pretrained%20Models%20into%20Functional%20Generative%20Priors%22)]
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148660)] A Composite Activation Function for Learning Stable Binary Representations
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/154964)] ACQueReLlo: Alignment-Aware Constrained Quantization via Reinforcement Learning for Large Language Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155159)] ActQuant: Sub-4-bit Action-Guided Quantization for Vision-Language-Action Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153261)] AdaKVQ: Adaptive Mixed-Precision KV Cache Quantization For Efficient Reasoning Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/150885)] ADKV: A Low-Overhead Adaptive Delta Quantization for KV Cache in LLM Inference
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/150322)] Alignment Collapse Under KV Cache Quantization: Diagnosis and Mitigation
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148347)] A Method-Class Divide in Sub-4-Bit Quantization: Iterative vs. Single-Pass Sensitivity to Data Composition
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/154315)] Amortized-Precision Quantization for Early-Exit Vision Transformers
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/154802)] Angular Networks: Low-Bit Learning from Randomized Similarity Estimators
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153843)] ASQ: Agent-guided Semantic-aware Quantization for Large Language Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155241)] Benchmark Recovery Does Not Certify a Frozen Tool-Trigger Contract After Quantization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/149418)] BiLoCo: Binary Low-Rank Corrections for LLM FP4 Decode
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/154757)] BitMTP: When Multi-Token Prediction Meets Low-Bit Large Language Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/152314)] Block Sphere Vector Quantization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/152092)] BMAttn: Block-Aligned Mixed-Precision Attention Quantization for LLM Inference
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/149729)] BQ-LoRA: Binary-Quantized Low-Rank Adapters as Implicit Regularizers for Parameter-Efficient Fine-Tuning
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/150618)] BReD: Block Replay Dithering for Stable Low-Bit EMA Optimizer States
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/150265)] ClusQuant: Mitigating Outliers with Clustering-Based Representations for Low-Precision LRMs
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153383)] CMPQ: Compensatory Quantization via Input-Aware Hessian Damping
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153373)] Comp²VLM: A Hybrid Framework Combining Quantization and Lossless Compression for Efficient Vision-Language Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/150194)] Computational Depth Predicts Quantization Sensitivity in Multimodal Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151137)] ConQuR: Corner Aligned Activation Quantization via Optimized Rotations for LLMs
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/154658)] CoQuant: Covariance-Aware Rotation for 2-bit KV Cache Quantization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/154675)] Coverage-Based Calibration for Post-Training Quantization via Weighted Maximum Coverage over Outlier Channels
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/150296)] CPA: Efficient and Stable FP4 RL Training via Cross-Precision Alignment
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/149892)] CSLA: Sparse-Linear Attention with Learnable Routing and Quantization-aware Training
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148173)] DICEQuant: Distortion-Compensated Rounding with Dual-Ended Shrinkage for LLM Quantization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148406)] Differentiable Bit-Widths: Co-optimizing Pruning and Quantization via SVD for Ultra-Efficient LLM Compression
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155781)] DiRotQ: Rotation-Aware Quantization for 4-bit Diffusion Transformers
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151104)] Disentangling the Good From the Bad: Quantization-Induced Flips Are Not Random
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/149899)] Exact Channel Decoupling via Joint Diagonalization and Uniform Splicing for Diffusion Transformer Quantization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/154979)] FTerViT: Fully Ternary Vision Transformer
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155279)] Geometry-Aware Zeroth-Order Optimization for Fine-Tuning Quantized LLMs
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153337)] Grid Games: The Power Of Multiple Grids for Quantizing Large Language Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/154466)] GRINQH: Graded Input-based Quantization Hierarchy for Efficient LLM Generation
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/150726)] Grokking or Glitching? How Low-Precision Drives Slingshot Loss Spikes
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148490)] GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155635)] Hardware-Friendly Token-Group Activation Quantization for Low-Bit Mamba Super-Resolution
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155969)] Improving Quantized Zeroth-Order Optimization through Reconstructed Low-Rank Structures
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155393)] Inner Product Aware Quantization: Provably Fast, Accurate, and Adaptive Algorithms
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155795)] InQuant: In-Place Mixed-Precision KV Cache Quantization via Saliency-Aware Neighbor-Slot Reuse
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151893)] Iterative ILP with Update-Size Control for Reducing Surrogate-Task Mismatch in Bit-Width Selection
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151766)] LAPrune: Logits-Aligned Scoring Proxy for KV Pruning via Vector Quantization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148865)] LAQuant: A Simple Overhead-free Large Reasoning Model Quantization by Layer-wise Lookahead Loss
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/150400)] Layerwise Progressive Freezing: A Training Scaffold for Depth-Scalable Binary Networks
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/149021)] Leech Lattice Vector Quantization for Efficient LLM Compression
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151492)] LITHE: Lattice-Indexed Twin Hadamard Encoding for Diffusion Personalization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155848)] LoRaQ: Optimized Low Rank Approximation for 4-bit Quantization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/150892)] LOTION: Smoothing the Optimization Landscape for Quantized Training
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153335)] LSVD: Loss-Aware Low-Rank Approximation for Efficient Low-Precision Vision-Language Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153190)] MixNLQ: An Effective Post-Training Nonlinear Low-Bit Quantization Method for Large Language Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148188)] MPQ: A Message-Passing View of Post-Training Quantization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151378)] Not All Tasks Quantize Equally: Fisher-Guided Quantization for Visual Geometry Transformer
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/152912)] OCTOPUS: Optimized KV Cache for Transformers via Octahedral Parametrization Under optimal Squared error quantization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/149731)] PACZero: PAC-Private Fine-Tuning of Language Models via Sign Quantization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151313)] PermuQuant: Lowering Per-Group Quantization Error by Reordering Channels for Diffusion Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151584)] Post-Training Quantization with Gradient-Projected Fisher Approximation for Vision Transformers
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155380)] Precision As You Need: Stochastic Computing Is a Dense Adaptive Quantizer
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153413)] Predicting Quantization Price for Selecting PTQ Configurations Before Deployment
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148767)] ProQuant: Progressive Quantization-aware Training for Edge MLLMs
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148522)] Provable Quantization with Randomized Hadamard Transform
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/152660)] Q-ARVD: Quantizing Autoregressive Video Diffusion Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148476)] QuantDemoire: Quantization with Outlier Aware for Image Demoiréing
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151668)] Quantized Reasoning Models Think They Need to Think Longer, but They Do Not
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/149294)] Quantizing With Randomized Hadamard Transforms: Efficient Heuristic Now Proven
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148642)] RankVQ: Low-Rank Parameterized Commutative Vector Quantization for KV Cache Compression
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/149486)] RaZeR: Pushing the Limits of NVFP4 Quantization with Redundant Zero Remapping
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151005)] ReSET: Accurate Latency-Critical NVFP4 Reasoning via Step-Aware Temperature Scaling
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/156080)] Rethinking Gradient Approximation in Quantization: A Zeroth-Order Expectation Perspective
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/149368)] Route-Consistent Adaptation for Stable Quantization of Mixture-of-Experts Models with Theoretical Guarantees
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151887)] RPFQ-ViT: Rotated Phase-Frame Quantization for Extremely Low-Bit Weights in Vision Transformers
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/156792)] RSQ: Learning from Important Tokens Leads to Better Quantized LLMs
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153036)] SemanticDialect: Semantic-Aware Mixed-Format Quantization for Video Diffusion Transformers
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/152299)] SignRot: LLM Quantization with Massive Outlier-Aware Sign-Adjusted Rotation
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148693)] SnapMLA: Efficient Long-Context MLA Decoding via Hardware-Aware FP8 Quantized Pipelining
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/155959)] SPA-Q: Structure-Preserving Adaptive Post-Training Quantization for Monocular Depth Estimation
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/152193)] Structured Transforms for Low-Overhead Quantization of Language Models
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/153046)] Structure, Subspace and System: Push the Real Limit of Extremely Low-Bit Quantization for MoE-LLMs
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/156016)] The Quantization Benefits of Residual-Free Transformers
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/156097)] TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/152166)] TriSpec: Ternary Speculative Decoding via Lightweight Proxy Verification
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151050)] Unifying Sparsity and Discreteness: One-Shot Pruning for Quantized LLMs via Discrete Optimization
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/151186)] VAR-Q: Tuning-free KV Cache Quantization for Visual Autoregressive Image and Video Generation
- [[NeurIPS](https://neurips.cc/virtual/2026/poster/148572)] Zero-Shot Quantization via Weight-Space Arithmetic
- [[EMNLP](https://arxiv.org/abs/2609.06161)] All for 1-Bit: Towards Genuine 1-Bit Post-Training Quantization for LLMs [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22All%20for%201-Bit%3A%20Towards%20Genuine%201-Bit%20Post-Training%20Quantization%20for%20LLMs%22)] [[Paper](https://aclanthology.org/2026.emnlp-main.590/)]
- [[EMNLP](https://arxiv.org/abs/2609.18131)] Colla-Q: Toward Collaborative Experts in MoE Quantization via Minimax Precision Balancing [[code](https://github.com/MMAI-Laboratory/Colla_Q)] [![GitHub stars](https://img.shields.io/github/stars/MMAI-Laboratory/Colla_Q?style=social)](https://github.com/MMAI-Laboratory/Colla_Q) [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22Colla-Q%3A%20Toward%20Collaborative%20Experts%20in%20MoE%20Quantization%20via%20Minimax%20Precision%20Balancing%22)] [[Paper](https://aclanthology.org/2026.emnlp-main.1337/)]
- [[EMNLP](https://arxiv.org/abs/2610.19605)] PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22PN-Mix%3A%20Pair-Norm%20Guided%20Mixed-Precision%20Key%20Cache%20Quantization%20for%20Efficient%20Long-Output%20LLM%20Inference%22)] [[Paper](https://aclanthology.org/2026.emnlp-main.1265/)]
- [[EMNLP](https://arxiv.org/abs/2610.25675)] LIRQuant: An Efficient Locally Isolated Rotation Quantization Method for Large Language Models [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22LIRQuant%3A%20An%20Efficient%20Locally%20Isolated%20Rotation%20Quantization%20Method%20for%20Large%20Language%20Models%22)] [[Paper](https://aclanthology.org/2026.findings-emnlp.1589/)]
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.142/)] Scaling Laws for Mixed Quantization
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.288/)] Frequency Matters: Fast Model-Agnostic Data Curation for Pruning and Quantization [[code](https://github.com/FrancescoMonaco/ZipCal)] [![GitHub stars](https://img.shields.io/github/stars/FrancescoMonaco/ZipCal?style=social)](https://github.com/FrancescoMonaco/ZipCal)
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.326/)] HEAL: Latent Head Alignment for Post-Training Quantization of Large Language Models
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.472/)] OCGQuant: Outlier-Companion Grouping for NVFP4 Quantization [[code](https://github.com/Eshamont/OCGQuant)] [![GitHub stars](https://img.shields.io/github/stars/Eshamont/OCGQuant?style=social)](https://github.com/Eshamont/OCGQuant)
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.526/)] Beyond: Better-than-Full-Precision KV Caches via Learnable Non-Uniform Quantization as Implicit Regularization
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.856/)] KernelQuant: Post-Training Quantization via Representation Kernel Preservation
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.910/)] MODE: Modality-Decomposed Expert-Level Mixed-Precision Quantization for MoE Multimodal LLMs
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.1004/)] InfoQuant: Shaping Activation Distributions for Low-Bit LLM Quantization
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.1106/)] Beyond Outliers: A Data-Free Layer-wise Mixed-Precision Quantization Approach Driven by Numerical and Structural Dual-Sensitivity
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.1401/)] A Target-Centric Survey of Quantization-Aware Training
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.1434/)] MOAQ: A Multi-Scale Outlier-Aware Framework for Extreme Quantization of Large Language Models
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.1524/)] FAMPWQ: Fisher Information-based Adaptive Mixed Precision Weight Quantization for Effective LLM Inference
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.1705/)] HyQuant: Hybrid-Precision Quantization for LLM Attention
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.1773/)] HARP: Hadamard-Preconditioned Adaptive Rotation Processor for Extreme LLM Quantization
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.1828/)] When Quantization Preserves Accuracy but Not Evidence: Explanation-Aware Post-Training Quantization for Medical LLMs
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.1997/)] MCTQ: Modality-Coordinated Transformation Quantization for Multimodal Large Language Models
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.2041/)] Boundary-Aware Expert Ordering Preservation with Next-Router Supervision for MoE Quantization
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.2059/)] Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.2180/)] UniComp: A Unified Evaluation of Large Language Model Compression via Pruning, Quantization, and Distillation
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.2414/)] Q-Strata: Hierarchical Bit Allocation for Mixed-Precision Quantization of Mixture-of-Experts LLMs
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.2432/)] Breaking Causality in LLM Training with Sparsity and Quantization
- [[EMNLP](https://aclanthology.org/2026.emnlp-main.2526/)] Understanding Quantization of Optimizer States in LLM Pre-training: Dynamics of State Staleness and Effectiveness of State Resets
- [[EMNLP Industry](https://aclanthology.org/2026.emnlp-industry.37/)] Quantization Breaks the Format: How Weight Compression Undermines Chat Format Safety in On-Device LLM
- [[EMNLP Industry](https://aclanthology.org/2026.emnlp-industry.48/)] MixEmb: Importance-Aware Quantization and Caching Co-Design for Industrial Decentralized Embedding Training
- [[EMNLP Industry](https://aclanthology.org/2026.emnlp-industry.161/)] UltraQuant: 4-bit KV Caching for Context-Heavy Agents
- [[EMNLP Industry](https://aclanthology.org/2026.emnlp-industry.178/)] Displacement Is Not Direction: Evaluating Fidelity Metrics for Quantized LLM Deployment
- [[EMNLP Industry](https://aclanthology.org/2026.emnlp-industry.241/)] Quantizing Masked Diffusion Language Models: Storage-Quality Trade-offs and Runtime Diagnostics
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.28/)] End-to-End On-Device Quantization-Aware Training for LLMs at Inference Cost
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.39/)] Can Large Language Models Still Explain Themselves? Investigating the Impact of Quantization on Self-Explanations
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.63/)] Q-realign: Piggybacking Realignment on Quantization for Safe and Efficient LLM Deployment
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.135/)] A Survey of Quantized Graph Representation Learning: Connecting Graph Structures with Large Language Models
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.158/)] Complementary Lattice Correction for Post-Training Quantization
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.664/)] TARQ: Tail-Aware Reconstruction Quantization for Rare-Word Robust Automatic Speech Recognition
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.670/)] Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.799/)] KV Cache Quantization for Diffusion Language Models
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.1382/)] Massive Spikes in LLMs are Bias Vectors: Mechanistic Uncovering and Spike-Free Quantization
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.1556/)] FServe: FP8-Native W4A8KV4 Quantization and Attention Kernel Optimization for Efficient LLM Serving
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.1810/)] GNMR: Runtime Stability Control for Low-Precision Large Language Model Training
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.1947/)] Pivot Gradient Scaling: Reducing Dwell Time to Stabilize Extreme Low-Bit Quantization-aware Training
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.2116/)] Structural Collapse of Safety-Critical Weight Protection Scorers Under Group-Wise Post-Training Quantization
- [[EMNLP Findings](https://aclanthology.org/2026.findings-emnlp.2201/)] OPERA-MoE: Output-aware Routing Perturbation Alignment via Observable Discrepancy for MoE Quantization
- [[ICCAD](https://arxiv.org/abs/2609.05764)] Interface-Aware KV Cache Quantization for Dense On-Chip NVM in Long-Context LLM Decoding [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22Interface-Aware%20KV%20Cache%20Quantization%20for%20Dense%20On-Chip%20NVM%20in%20Long-Context%20LLM%20Decoding%22)]
- [[Visual Intelligence](https://link.springer.com/article/10.1007/s44267-026-00114-4)] An Empirical Study of Qwen3 Quantization [[code](https://github.com/Efficient-ML/Qwen3-Quantization)] [![GitHub stars](https://img.shields.io/github/stars/Efficient-ML/Qwen3-Quantization?style=social)](https://github.com/Efficient-ML/Qwen3-Quantization) [[arXiv](https://arxiv.org/abs/2505.02214)] [[DOI](https://doi.org/10.1007/s44267-026-00114-4)]
- [[TPAMI](https://doi.org/10.1109/TPAMI.2026.3722360)] S²Q-VDiT+: Accurate Quantized Video Diffusion Transformer With Multi-Resolution Sampling and Structural Distillation
- [[TPAMI](https://doi.org/10.1109/TPAMI.2026.3697683)] QuantSR+: Pushing the Limit of Quantized Image Super-Resolution Networks
- [[TPAMI](https://doi.org/10.1109/TPAMI.2026.3700583)] MPQ-DMv2: Flexible Residual Mixed Precision Quantization for Low-Bit Diffusion Models With Temporal Distillation
- [[TCSVT](https://doi.org/10.1109/tcsvt.2026.3652275)] TaQ-DiT: Time-Aware Quantization for Diffusion Transformers
- [[TVLSI](https://doi.org/10.1109/tvlsi.2026.3746418)] An Energy-Efficient Sparsity-Aware Accelerator With Entropy-Constrained Quantization for LLM Inference
- [[arXiv](https://arxiv.org/pdf/2610.14934)] FidelityQ: Preserving Predictive Fidelity in Ultra-Low-Bit Language Model Quantization [[code](https://github.com/AI-Efficiency/FidelityQ)] [![GitHub stars](https://img.shields.io/github/stars/AI-Efficiency/FidelityQ?style=social)](https://github.com/AI-Efficiency/FidelityQ) [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22FidelityQ%3A%20Preserving%20Predictive%20Fidelity%20in%20Ultra-Low-Bit%20Language%20Model%20Quantization%22)]
- [[arXiv](https://arxiv.org/pdf/2610.15259)] RECAP: Calibrating Low-Bit Reasoning Models on the History They Read [[code](https://github.com/AI-Efficiency/RECAP)] [![GitHub stars](https://img.shields.io/github/stars/AI-Efficiency/RECAP?style=social)](https://github.com/AI-Efficiency/RECAP) [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22RECAP%3A%20Calibrating%20Low-Bit%20Reasoning%20Models%20on%20the%20History%20They%20Read%22)]
- [[arXiv](https://arxiv.org/abs/2605.04062)] EdgeRazor: A Lightweight Framework for Large Language Models via Mixed-Precision Quantization-Aware Distillation [[code](https://github.com/zhangsq-nju/EdgeRazor)] [![GitHub stars](https://img.shields.io/github/stars/zhangsq-nju/EdgeRazor?style=social)](https://github.com/zhangsq-nju/EdgeRazor)
- [[arXiv](https://arxiv.org/abs/2602.02581)] QuantLRM: Quantization of Large Reasoning Models via Fine-Tuning Signals [[code](https://github.com/psunlpgroup/QuantLRM)] [![GitHub stars](https://img.shields.io/github/stars/psunlpgroup/QuantLRM?style=social)](https://github.com/psunlpgroup/QuantLRM)
- [[arXiv](https://arxiv.org/abs/2601.14888)] What Makes Low-Bit Quantization-Aware Training Work for Reasoning LLMs? A Systematic Study
- [[arXiv](https://arxiv.org/abs/2603.28845)] OneComp: One-Line Revolution for Generative AI Model Compression [[Code](https://github.com/FujitsuResearch/OneCompression)] [![GitHub stars](https://img.shields.io/github/stars/FujitsuResearch/OneCompression?style=social)](https://github.com/FujitsuResearch/OneCompression)
- [[arXiv](https://arxiv.org/abs/2611.10649)] MACaQ: Fast, Model Agnostic Calibrated Quantization for Low-Precision Weights and Activations [[code](https://github.com/huawei-csl/MACaQ)] [![GitHub stars](https://img.shields.io/github/stars/huawei-csl/MACaQ?style=social)](https://github.com/huawei-csl/MACaQ)

### 2025

- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/33823)] MPQ-DM: Mixed Precision Quantization for Extremely Low Bit Diffusion Models
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/35415)] JAQ: Joint Efficient Architecture Design and Low-Bit Quantization
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/33807/35962)] OAC: Output-adaptive Calibration for Accurate Post-Training Quantization of LLMs
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/34039)] Optimizing Quantized Diffusion Models via Distillation with Decay Timestep-Aware Loss
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/32658/40071)] Quantifiable Quantization Sensitivity of Diffusion Models
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/33913/36068)] TCAQ-DM: Timestep-Channel Adaptive Quantization for Diffusion Models
- [[AAAI](https://arxiv.org/abs/2409.14330)] Thinking in Granularity: Dynamic Quantization for Image Super-Resolution by Intriguing Multi-Granularity Clues [[code](https://github.com/MmmingS/Granular-DQ)] [![GitHub stars](https://img.shields.io/github/stars/MmmingS/Granular-DQ?style=social)](https://github.com/MmmingS/Granular-DQ)
- [[AAAI](https://arxiv.org/abs/2501.08180)] D2-DPM: Dual Denoising for Quantized Diffusion Probabilistic Models [[code](https://github.com/TaylorJocelyn/D2-DPM)] [![GitHub stars](https://img.shields.io/github/stars/TaylorJocelyn/D2-DPM?style=social)](https://github.com/TaylorJocelyn/D2-DPM)
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/33782)] VQ4DiT: Efficient Post-Training Vector Quantization for Diffusion Transformers [[code](https://github.com/dengjuncan/VQ4DiT)] [![GitHub stars](https://img.shields.io/github/stars/dengjuncan/VQ4DiT?style=social)](https://github.com/dengjuncan/VQ4DiT)
- [[ICLR](https://openreview.net/forum?id=ZU8OdDLTts)] ARB-LLM: Alternating Refined Binarizations for Large Language Models [[code](https://github.com/ZHITENGLI/ARB-LLM)] [![GitHub stars](https://img.shields.io/github/stars/ZHITENGLI/ARB-LLM?style=social)](https://github.com/ZHITENGLI/ARB-LLM)
- [[ICLR](https://openreview.net/forum?id=cCE46s1obO)] BinaryDM: Accurate Weight Binarization for Efficient Diffusion Models [[code](https://github.com/Xingyu-Zheng/BinaryDM)] [![GitHub stars](https://img.shields.io/github/stars/Xingyu-Zheng/BinaryDM?style=social)](https://github.com/Xingyu-Zheng/BinaryDM)
- [[ICLR](https://iclr.cc/virtual/2025/poster/28924)] CBQ: Cross-Block Quantization for Large Language Models
- [[ICLR](https://iclr.cc/virtual/2025/poster/29192)] DGQ: Distribution-Aware Group Quantization for Text-to-Image Diffusion Models
- [[ICLR](https://iclr.cc/virtual/2025/poster/30168)] LeanQuant: Accurate and Scalable Large Language Model Quantization with Loss-error-aware Grid
- [[ICLR](https://openreview.net/forum?id=rAcgDBdKnP)] OSTQuant: Refining Large Language Model Quantization with Orthogonal and Scaling Transformations for Better Distribution Fitting [[code](https://github.com/BrotherHappy/OSTQuant)] [![GitHub stars](https://img.shields.io/github/stars/BrotherHappy/OSTQuant?style=social)](https://github.com/BrotherHappy/OSTQuant)
- [[ICLR](https://openreview.net/forum?id=LB5cKhgOTu)] QERA: an Analytical Framework for Quantization Error Reconstruction [[code](https://github.com/ChengZhang-98/QERA)] [![GitHub stars](https://img.shields.io/github/stars/ChengZhang-98/QERA?style=social)](https://github.com/ChengZhang-98/QERA)
- [[ICLR](https://iclr.cc/virtual/2025/poster/28338)] SpinQuant: LLM Quantization with Learned Rotations [[code](https://github.com/facebookresearch/SpinQuant)] [![GitHub stars](https://img.shields.io/github/stars/facebookresearch/SpinQuant?style=social)](https://github.com/facebookresearch/SpinQuant)
- [[ICLR](https://iclr.cc/virtual/2025/poster/27906)] SVDQuant: Absorbing Outliers by Low-Rank Component for 4-Bit Diffusion Models [[code](https://github.com/nunchux-ai/nunchaku)] [![GitHub stars](https://img.shields.io/github/stars/nunchux-ai/nunchaku?style=social)](https://github.com/nunchux-ai/nunchaku)
- [[ICLR](https://iclr.cc/virtual/2025/poster/30429)] ViDiT-Q: Efficient and Accurate Quantization of Diffusion Transformers for Image and Video Generation [[code](https://github.com/thu-nics/ViDiT-Q)] [![GitHub stars](https://img.shields.io/github/stars/thu-nics/ViDiT-Q?style=social)](https://github.com/thu-nics/ViDiT-Q)
- [[ICLR](https://openreview.net/forum?id=2rnOgyFQgb)] SynQ: Accurate Zero-shot Quantization by Synthesis-aware Fine-tuning [[code](https://github.com/snudm-starlab/SynQ)] [![GitHub stars](https://img.shields.io/github/stars/snudm-starlab/SynQ?style=social)](https://github.com/snudm-starlab/SynQ)
- [[MLSys](https://proceedings.mlsys.org/paper_files/paper/2025/hash/fbe2b2f74a2ece8070d8fb073717bda6-Abstract-Conference.html)] QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving [[code](https://github.com/mit-han-lab/omniserve)] [![GitHub stars](https://img.shields.io/github/stars/mit-han-lab/omniserve?style=social)](https://github.com/mit-han-lab/omniserve)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_PassionSR_Post-Training_Quantization_with_Adaptive_Scale_in_One-Step_Diffusion_based_CVPR_2025_paper.pdf)] PassionSR: Post-Training Quantization with Adaptive Scale in One-Step Diffusion based Image Super-Resolution [[code](https://github.com/libozhu03/PassionSR)] [![GitHub stars](https://img.shields.io/github/stars/libozhu03/PassionSR?style=social)](https://github.com/libozhu03/PassionSR)
- [[CVPR](https://arxiv.org/abs/2411.13918)] Quantization without Tears
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_APHQ-ViT_Post-Training_Quantization_with_Average_Perturbation_Hessian_Based_Reconstruction_for_CVPR_2025_paper.html)] APHQ-ViT: Post-Training Quantization with Average Perturbation Hessian Based Reconstruction for Vision Transformers [[arXiv](https://arxiv.org/abs/2504.02508)] [[code](https://github.com/GoatWu/APHQ-ViT)] [![GitHub stars](https://img.shields.io/github/stars/GoatWu/APHQ-ViT?style=social)](https://github.com/GoatWu/APHQ-ViT)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_Binarized_Mamba-Transformer_for_Lightweight_Quad_Bayer_HybridEVS_Demosaicing_CVPR_2025_paper.html)] Binarized Mamba-Transformer for Lightweight Quad Bayer HybridEVS Demosaicing [[code](https://github.com/Clausy9/BMTNet)] [![GitHub stars](https://img.shields.io/github/stars/Clausy9/BMTNet?style=social)](https://github.com/Clausy9/BMTNet)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_PillarHist_A_Quantization-aware_Pillar_Feature_Encoder_based_on_Height-aware_Histogram_CVPR_2025_paper.html)] PillarHist: A Quantization-aware Pillar Feature Encoder based on Height-aware Histogram
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_FIMA-Q_Post-Training_Quantization_for_Vision_Transformers_by_Fisher_Information_Matrix_CVPR_2025_paper.html)] FIMA-Q: Post-Training Quantization for Vision Transformers by Fisher Information Matrix Approximation [[code](https://github.com/ShiheWang/FIMA-Q)] [![GitHub stars](https://img.shields.io/github/stars/ShiheWang/FIMA-Q?style=social)](https://github.com/ShiheWang/FIMA-Q)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Li_MBQ_Modality-Balanced_Quantization_for_Large_Vision-Language_Models_CVPR_2025_paper.html)] MBQ: Modality-Balanced Quantization for Large Vision-Language Models
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Zhao_Pioneering_4-Bit_FP_Quantization_for_Diffusion_Models_Mixup-Sign_Quantization_and_CVPR_2025_paper.html)] Pioneering 4-Bit FP Quantization for Diffusion Models: Mixup-Sign Quantization and Timestep-Aware Fine-Tuning
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Hou_Binarized_Neural_Network_for_Multi-spectral_Image_Fusion_CVPR_2025_paper.html)] Binarized Neural Network for Multi-spectral Image Fusion
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Q-DiT_Accurate_Post-Training_Quantization_for_Diffusion_Transformers_CVPR_2025_paper.html)] Q-DiT: Accurate Post-Training Quantization for Diffusion Transformers
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Shen_QuartDepth_Post-Training_Quantization_for_Real-Time_Depth_Estimation_on_the_Edge_CVPR_2025_paper.html)] QuartDepth: Post-Training Quantization for Real-Time Depth Estimation on the Edge
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Gao_BHViT_Binarized_Hybrid_Vision_Transformer_CVPR_2025_paper.html)] BHViT: Binarized Hybrid Vision Transformer [[code](https://github.com/IMRL/BHViT)] [![GitHub stars](https://img.shields.io/github/stars/IMRL/BHViT?style=social)](https://github.com/IMRL/BHViT)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Pan_Data-Free_Group-Wise_Fully_Quantized_Winograd_Convolution_via_Learnable_Scales_CVPR_2025_paper.html)] Data-Free Group-Wise Fully Quantized Winograd Convolution via Learnable Scales
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Qu_Automatic_Joint_Structured_Pruning_and_Quantization_for_Efficient_Neural_Network_CVPR_2025_paper.html)] Automatic Joint Structured Pruning and Quantization for Efficient Neural Network Training and Compression
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Zhao_Enhancing_Diversity_for_Data-free_Quantization_CVPR_2025_paper.html)] Enhancing Diversity for Data-free Quantization
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Seo_Efficient_Personalization_of_Quantized_Diffusion_Model_without_Backpropagation_CVPR_2025_paper.html)] Efficient Personalization of Quantized Diffusion Model without Backpropagation
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Qi_Less_is_More_Efficient_Model_Merging_with_Binary_Task_Switch_CVPR_2025_paper.html)] Less is More: Efficient Model Merging with Binary Task Switch
- [[SIGMOD](https://dl.acm.org/doi/10.1145/3725413)] Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search [[code](https://github.com/VectorDB-NTU/Extended-RaBitQ)] [![GitHub stars](https://img.shields.io/github/stars/VectorDB-NTU/Extended-RaBitQ?style=social)](https://github.com/VectorDB-NTU/Extended-RaBitQ)
- [[ICML](https://icml.cc/virtual/2025/poster/45429)] Q-VDiT: Towards Accurate Quantization and Distillation of Video-Generation Diffusion Transformers [[code](https://github.com/cantbebetter2/Q-VDiT)] [![GitHub stars](https://img.shields.io/github/stars/cantbebetter2/Q-VDiT?style=social)](https://github.com/cantbebetter2/Q-VDiT)
- [[ICML](https://icml.cc/virtual/2025/poster/45388)] SliM-LLM: Salience-Driven Mixed-Precision Quantization for Large Language Models [[code](https://github.com/Aaronhuang-778/SliM-LLM)] [![GitHub stars](https://img.shields.io/github/stars/Aaronhuang-778/SliM-LLM?style=social)](https://github.com/Aaronhuang-778/SliM-LLM)
- [[ICML](https://proceedings.mlr.press/v267/sun25l.html)] FlatQuant: Flatness Matters for LLM Quantization [[code](https://github.com/ruikangliu/FlatQuant)] [![GitHub stars](https://img.shields.io/github/stars/ruikangliu/FlatQuant?style=social)](https://github.com/ruikangliu/FlatQuant)
- [[ICML](https://icml.cc/virtual/2025/poster/44438)] RoSTE: An Efficient Quantization-Aware Supervised Fine-Tuning Approach for Large Language Models [[code](https://github.com/OptimAI-Lab/RoSTE)] [![GitHub stars](https://img.shields.io/github/stars/OptimAI-Lab/RoSTE?style=social)](https://github.com/OptimAI-Lab/RoSTE)
- [[ICML](https://icml.cc/virtual/2025/poster/43984)] GANQ: GPU-Adaptive Non-Uniform Quantization for Large Language Models
- [[ICML](https://icml.cc/virtual/2025/poster/43551)] Modulated Diffusion: Accelerating Generative Modeling with Modulated Quantization [[code](https://github.com/WeizhiGao/MoDiff)] [![GitHub stars](https://img.shields.io/github/stars/WeizhiGao/MoDiff?style=social)](https://github.com/WeizhiGao/MoDiff)
- [[ICML](https://openreview.net/forum?id=ZawsPjlIGu&noteId=x0z6YCJM6S)] GuidedQuant: Large Language Model Quantization via Exploiting End Loss Guidance [[code](https://github.com/snu-mllab/GuidedQuant)] [![GitHub stars](https://img.shields.io/github/stars/snu-mllab/GuidedQuant?style=social)](https://github.com/snu-mllab/GuidedQuant)
- [[ICML](https://openreview.net/forum?id=4qIP1sXcR1)] ResQ: Mixed-Precision Quantization of Large Language Models with Low-Rank Residuals [[code](https://github.com/utkarsh-dmx/project-resq)] [![GitHub stars](https://img.shields.io/github/stars/utkarsh-dmx/project-resq?style=social)](https://github.com/utkarsh-dmx/project-resq)
- [[ICML](https://arxiv.org/abs/2505.05799)] MxMoE: Mixed-precision Quantization for MoE with Accuracy and Performance Co-Design [[code](https://github.com/cat538/MxMoE)] [![GitHub stars](https://img.shields.io/github/stars/cat538/MxMoE?style=social)](https://github.com/cat538/MxMoE)
- [[ICML](https://arxiv.org/abs/2505.04877)] Learning from Loss Landscape: Generalizable Mixed-Precision Quantization via Adaptive Sharpness-Aware Gradient Aligning
- [[ICML](https://arxiv.org/abs/2503.15748)] PARQ: Piecewise-Affine Regularized Quantization [[code](https://github.com/facebookresearch/parq)] [![GitHub stars](https://img.shields.io/github/stars/facebookresearch/parq?style=social)](https://github.com/facebookresearch/parq)
- [[ICML](https://arxiv.org/abs/2503.22879)] Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models [[code](https://github.com/enyac-group/Quamba)] [![GitHub stars](https://img.shields.io/github/stars/enyac-group/Quamba?style=social)](https://github.com/enyac-group/Quamba)
- [[ICML](https://openreview.net/forum?id=G6DmP9wxeB)] LRA-QViT: Integrating Low-Rank Approximation and Quantization for Robust and Efficient Vision Transformers
- [[ICML](https://arxiv.org/abs/2406.13474)] BoA: Attention-aware Post-training Quantization without Backpropagation
- [[ICML](https://arxiv.org/abs/2505.03804)] MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance [[code](https://github.com/chenzx921020/MoEQuant)] [![GitHub stars](https://img.shields.io/github/stars/chenzx921020/MoEQuant?style=social)](https://github.com/chenzx921020/MoEQuant)
- [[ICML](https://arxiv.org/abs/2502.09720)] NestQuant: nested lattice quantization for matrix products and LLMs [[code](https://github.com/cookiedoth/nestquant)] [![GitHub stars](https://img.shields.io/github/stars/cookiedoth/nestquant?style=social)](https://github.com/cookiedoth/nestquant)
- [[ICML](https://arxiv.org/abs/2506.20251)] Q-resafe: Assessing Safety Risks and Quantization-aware Safety Patching for Quantized Large Language Models [[code](https://github.com/Thecommonirin/Qresafe)] [![GitHub stars](https://img.shields.io/github/stars/Thecommonirin/Qresafe?style=social)](https://github.com/Thecommonirin/Qresafe)
- [[ICML](https://arxiv.org/abs/2410.09615)] SLiM: One-shot Quantization and Sparsity with Low-rank Approximation for LLM Weight Compression [[code](https://github.com/Paramathic/slim)] [![GitHub stars](https://img.shields.io/github/stars/Paramathic/slim?style=social)](https://github.com/Paramathic/slim)
- [[ICML](https://arxiv.org/abs/2410.06020)] QT-DoG: Quantization-Aware Training for Domain Generalization [[code](https://github.com/saqibjaved1/QT-DoG)] [![GitHub stars](https://img.shields.io/github/stars/saqibjaved1/QT-DoG?style=social)](https://github.com/saqibjaved1/QT-DoG)
- [[ICML](https://arxiv.org/abs/2502.06786)] Matryoshka Quantization
- [[ICML](https://arxiv.org/abs/2505.23651)] Merge-Friendly Post-Training Quantization for Multi-Target Domain Adaptation [[code](https://github.com/ewsn1593/HDRQ)] [![GitHub stars](https://img.shields.io/github/stars/ewsn1593/HDRQ?style=social)](https://github.com/ewsn1593/HDRQ)
- [[ICML](https://arxiv.org/abs/2505.14371)] Layer-wise Quantization for Quantized Optimistic Dual Averaging
- [[ICML](https://openreview.net/forum?id=w5fONAEwra)] Outlier-Aware Post-Training Quantization for Discrete Graph Diffusion Models
- [[ICML](https://arxiv.org/abs/2501.01144)] BlockDialect: Block-wise Fine-grained Mixed Format Quantization for Energy-Efficient LLM Inference
- [[ICML](https://arxiv.org/abs/2504.02692)] GPTAQ: Efficient Finetuning-Free Quantization with Asymmetric Calibration [[code](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ)] [![GitHub stars](https://img.shields.io/github/stars/Intelligent-Computing-Lab-Panda/GPTAQ?style=social)](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ)
- [[ICML](https://arxiv.org/abs/2501.17116)] Optimizing Large Language Model Training Using FP4 Quantization
- [[ICML](https://arxiv.org/abs/2412.04180)] SKIM: Any-bit Quantization Pushing The Limits of Post-Training Quantization
- [[ICML](https://arxiv.org/abs/2411.10958)] SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization [[code](https://github.com/thu-ml/SageAttention)] [![GitHub stars](https://img.shields.io/github/stars/thu-ml/SageAttention?style=social)](https://github.com/thu-ml/SageAttention)
- [[ACL](https://aclanthology.org/2025.acl-long.498/)] EfficientQAT: Efficient Quantization-Aware Training for Large Language Models [[code](https://github.com/OpenGVLab/EfficientQAT)] [![GitHub stars](https://img.shields.io/github/stars/OpenGVLab/EfficientQAT?style=social)](https://github.com/OpenGVLab/EfficientQAT)
- [[ACL](https://aclanthology.org/2025.acl-long.99/)] L4Q: Parameter Efficient Quantization-Aware Fine-Tuning on Large Language Models
- [[ACL](https://aclanthology.org/2025.acl-long.531/)] MoQAE: Mixed-Precision Quantization for Long-Context LLM Inference via Mixture of Quantization-Aware Experts
- [[ACL](https://aclanthology.org/2025.acl-long.618/)] Outlier-Safe Pre-Training for Robust 4-Bit Quantization of Large Language Models
- [[ACL](https://aclanthology.org/2025.acl-long.225/)] PTQ1.61: Push the Real Limit of Extremely Low-Bit Post-Training Quantization Methods for Large Language Models [[code](https://github.com/zjq0455/PTQ1.61)] [![GitHub stars](https://img.shields.io/github/stars/zjq0455/PTQ1.61?style=social)](https://github.com/zjq0455/PTQ1.61)
- [[ACL](https://aclanthology.org/2025.acl-long.1382/)] Unifying Uniform and Binary-coding Quantization for Accurate Compression of Large Language Models
- [[ACL](https://aclanthology.org/2025.acl-long.1304/)] “Give Me BF16 or Give Me Death”? Accuracy-Performance Trade-Offs in LLM Quantization
- [[ACL Findings](https://aclanthology.org/2025.findings-acl.459/)] Achieving Binary Weight and Activation for LLMs using Post-Training Quantization
- [[ICCV](https://arxiv.org/abs/2404.19248)] Scheduling Weight Transitions for Quantization-Aware Training [[code](https://github.com/cvlab-yonsei/TRS)] [![GitHub stars](https://img.shields.io/github/stars/cvlab-yonsei/TRS?style=social)](https://github.com/cvlab-yonsei/TRS)
- [[ICCV](https://arxiv.org/abs/2507.16782)] Task-Specific Zero-shot Quantization-Aware Training for Object Detection [[code](https://github.com/DFQ-Dojo/dfq-toolkit)] [![GitHub stars](https://img.shields.io/github/stars/DFQ-Dojo/dfq-toolkit?style=social)](https://github.com/DFQ-Dojo/dfq-toolkit)
- [[ICCV](https://arxiv.org/abs/2503.10959)] OuroMamba: A Data-Free Quantization Framework for Vision Mamba
- [[ICCV](https://arxiv.org/abs/2506.23516)] FedWSQ: Efficient Federated Learning with Weight Standardization and Distribution-Aware Non-Uniform Quantization [[code](https://github.com/Seongyeol-kim/FedWSQ)] [![GitHub stars](https://img.shields.io/github/stars/Seongyeol-kim/FedWSQ?style=social)](https://github.com/Seongyeol-kim/FedWSQ)
- [[ICCV](https://arxiv.org/abs/2412.16553)] Semantic Alignment and Reinforcement for Data-Free Quantization of Vision Transformers [[code](https://github.com/zysxmu/SARDFQ)] [![GitHub stars](https://img.shields.io/github/stars/zysxmu/SARDFQ?style=social)](https://github.com/zysxmu/SARDFQ)
- [[ICCV](https://arxiv.org/abs/2503.06545)] QuantCache: Adaptive Importance-Guided Quantization with Hierarchical Latent and Layer Caching for Video Generation [[code](https://github.com/JunyiWuCode/QuantCache)] [![GitHub stars](https://img.shields.io/github/stars/JunyiWuCode/QuantCache?style=social)](https://github.com/JunyiWuCode/QuantCache)
- [[ICCV](https://arxiv.org/abs/2507.19131)] MixA-Q: Revisiting Activation Sparsity for Vision Transformers from a Mixed-Precision Quantization Perspective
- [[ICCV](https://arxiv.org/abs/2507.12933)] DMQ: Dissecting Outliers of Diffusion Models for Post-Training Quantization [[code](https://github.com/LeeDongYeun/dmq)] [![GitHub stars](https://img.shields.io/github/stars/LeeDongYeun/dmq?style=social)](https://github.com/LeeDongYeun/dmq)
- [[ICCV](https://arxiv.org/abs/2503.03088)] AHCPTQ: Accurate and Hardware-Compatible Post-Training Quantization for Segment Anything Model
- [[ICCV](https://arxiv.org/abs/2507.22349)] MSQ: Memory-Efficient Bit Sparsification Quantization
- [[ICCV](https://arxiv.org/abs/2402.03666)] QuEST: Low-bit Diffusion Model Quantization via Efficient Selective Finetuning [[code](https://github.com/hatchetProject/QuEST)] [![GitHub stars](https://img.shields.io/github/stars/hatchetProject/QuEST?style=social)](https://github.com/hatchetProject/QuEST)
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Yin_Information-Bottleneck_Driven_Binary_Neural_Network_for_Change_Detection_ICCV_2025_paper.html)] Information-Bottleneck Driven Binary Neural Network for Change Detection
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Outlier-Aware_Post-Training_Quantization_for_Image_Super-Resolution_ICCV_2025_paper.html)] Outlier-Aware Post-Training Quantization for Image Super-Resolution
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Li_Memory-Efficient_4-bit_Preconditioned_Stochastic_Optimization_ICCV_2025_paper.html)] Memory-Efficient 4-bit Preconditioned Stochastic Optimization
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Tong_Robust_Machine_Unlearning_for_Quantized_Neural_Networks_via_Adaptive_Gradient_ICCV_2025_paper.html)] Robust Machine Unlearning for Quantized Neural Networks via Adaptive Gradient Reweighting with Similar Labels
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Kim_Task_Vector_Quantization_for_Memory-Efficient_Model_Merging_ICCV_2025_paper.html)] Task Vector Quantization for Memory-Efficient Model Merging
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Park_Saliency-Aware_Quantized_Imitation_Learning_for_Efficient_Robotic_Control_ICCV_2025_paper.html)] Saliency-Aware Quantized Imitation Learning for Efficient Robotic Control
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Shao_Memory-Efficient_Generative_Models_via_Product_Quantization_ICCV_2025_paper.html)] Memory-Efficient Generative Models via Product Quantization
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Li_SSVQ_Unleashing_the_Potential_of_Vector_Quantization_with_Sign-Splitting_ICCV_2025_paper.html)] SSVQ: Unleashing the Potential of Vector Quantization with Sign-Splitting [[code](https://github.com/list0830/SSVQ)] [![GitHub stars](https://img.shields.io/github/stars/list0830/SSVQ?style=social)](https://github.com/list0830/SSVQ)
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Lee_Text_Embedding_Knows_How_to_Quantize_Text-Guided_Diffusion_Models_ICCV_2025_paper.html)] Text Embedding Knows How to Quantize Text-Guided Diffusion Models
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Deng_ViM-VQ_Efficient_Post-Training_Vector_Quantization_for_Visual_Mamba_ICCV_2025_paper.html)] ViM-VQ: Efficient Post-Training Vector Quantization for Visual Mamba
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Xie_Allowing_Oscillation_Quantization_Overcoming_Solution_Space_Limitation_in_Low_Bit-Width_ICCV_2025_paper.html)] Allowing Oscillation Quantization: Overcoming Solution Space Limitation in Low Bit-Width Quantization [[code](https://github.com/muzenc/AOQ)] [![GitHub stars](https://img.shields.io/github/stars/muzenc/AOQ?style=social)](https://github.com/muzenc/AOQ)
- [[ACM MM](https://arxiv.org/abs/2409.14307)] DilateQuant: Accurate and Efficient Quantization-Aware Training for Diffusion Models via Weight Dilation [[DOI](https://doi.org/10.1145/3746027.3755472)]
- [[ACM MM](https://dl.acm.org/doi/10.1145/3744239)] Learning Binarized Representations with Pseudo-positive Distillation
- [[ACM MM](https://dl.acm.org/doi/10.1145/3746027.3755433)] MQuant: Unleashing the Inference Potential of Multimodal Large Language Models with Post-Training Quantization
- [[ACM MM](https://dl.acm.org/doi/10.1145/3746027.3755213)] Pushing the Limit of Binarized Neural Network for Image Super Resolution with Smooth Information Transmission
- [[ACM MM](https://arxiv.org/abs/2509.00859)] Quantization Meets OOD: Generalizable Quantization-aware Training from a Flatness Perspective [[DOI](https://doi.org/10.1145/3746027.3755856)]
- [[EMNLP](https://aclanthology.org/2025.emnlp-main.1799/)] AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models
- [[EMNLP](https://aclanthology.org/2025.emnlp-main.479/)] Does quantization affect models' performance on long-input and long-output tasks?
- [[EMNLP Findings](https://aclanthology.org/2025.findings-emnlp.943/)] KurTail: Kurtosis-based LLM Quantization
- [[NeurIPS](https://openreview.net/forum?id=e8pm93koQU)] S²Q-VDiT: Accurate Quantized Video Diffusion Transformer with Salient Data and Sparse Token Distillation [[code](https://github.com/wlfeng0509/S2Q-VDiT)] [![GitHub stars](https://img.shields.io/github/stars/wlfeng0509/S2Q-VDiT?style=social)](https://github.com/wlfeng0509/S2Q-VDiT)
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/118539)] DartQuant: Efficient Rotational Distribution Calibration for LLM Quantization [[code](https://github.com/CAS-CLab/DartQuant)] [![GitHub stars](https://img.shields.io/github/stars/CAS-CLab/DartQuant?style=social)](https://github.com/CAS-CLab/DartQuant)
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/117148)] A Double Normalization Approach for Calibration-Free Low-Bit KV Cache Quantization
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/119877)] Binary Quadratic Quantization: Beyond First-Order Quantization for Real-Valued Matrix Compression
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/117396)] Learning Grouped Lattice Vector Quantizers for Low-Bit Large Language Models [[code](https://github.com/xzhang9308/GLVQ)] [![GitHub stars](https://img.shields.io/github/stars/xzhang9308/GLVQ?style=social)](https://github.com/xzhang9308/GLVQ)
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/115061)] LittleBit: Ultra Low-Bit Quantization via Latent Factorization [[code](https://github.com/SamsungLabs/LittleBit)] [![GitHub stars](https://img.shields.io/github/stars/SamsungLabs/LittleBit?style=social)](https://github.com/SamsungLabs/LittleBit)
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/118224)] ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/116315)] Q-Palette: Fractional-Bit Quantizers Toward Optimal Weight-Only Post-Training Quantization
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/120052)] Wavelet-Enhanced High-Fidelity 1-Bit Quantization for LLMs
- [[NeurIPS](https://openreview.net/forum?id=a3l3K9khbL)] Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization [[Code](https://github.com/FujitsuResearch/OneCompression)] [![GitHub stars](https://img.shields.io/github/stars/FujitsuResearch/OneCompression?style=social)](https://github.com/FujitsuResearch/OneCompression) [[arXiv](https://arxiv.org/abs/2504.09629)]
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/119764)] QBasicVSR: Temporal Awareness Adaptation Quantization for Video Super-Resolution
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/115665)] Point4Bit: Post Training 4-bit Quantization for Point Cloud 3D Detection
- [[NeurIPS](https://arxiv.org/abs/2505.12266)] PMQ-VE: Progressive Multi-Frame Quantization for Video Enhancement [[code](https://github.com/xiaoBIGfeng/PMQ-VE)] [![GitHub stars](https://img.shields.io/github/stars/xiaoBIGfeng/PMQ-VE?style=social)](https://github.com/xiaoBIGfeng/PMQ-VE)
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/115090)] VETA-DiT: Variance-Equalized and Temporally Adaptive Quantization for Efficient 4-bit Diffusion Transformers
- [[NeurIPS](https://arxiv.org/abs/2505.18724)] LoTA-QAF: Lossless Ternary Adaptation for Quantization-Aware Fine-Tuning [[code](https://github.com/KingdalfGoodman/LoTA-QAF/blob/main/README.md)] [![GitHub stars](https://img.shields.io/github/stars/KingdalfGoodman/LoTA-QAF?style=social)](https://github.com/KingdalfGoodman/LoTA-QAF)
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/117708)] Efficient Multi-bit Quantization Network Training via Weight Bias Correction and Bit-wise Coreset Sampling
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/119554)] Efficient and Generalizable Mixed-Precision Quantization via Topological Entropy
- [[NeurIPS](https://neurips.cc/virtual/2025/poster/119301)] QSCA: Quantization with Self-Compensating Auxiliary for Monocular Depth Estimation
- [[NeurIPS](https://papers.neurips.cc/paper_files/paper/2025/hash/0a79ecda13603817de4cdfc68b417e89-Abstract-Conference.html)] GPLQ: A General, Practical, and Lightning QAT Method for Vision Transformers [[code](https://github.com/wujx2001/GPLQ)] [![GitHub stars](https://img.shields.io/github/stars/wujx2001/GPLQ?style=social)](https://github.com/wujx2001/GPLQ) [[arXiv](https://arxiv.org/abs/2506.11784)] [[Scholar](https://scholar.google.com/scholar?hl=en&q=%22GPLQ%3A%20A%20General%2C%20Practical%2C%20and%20Lightning%20QAT%20Method%20for%20Vision%20Transformers%22)]
- [[Neural Networks](https://www.sciencedirect.com/science/article/pii/S0893608025007361)] A Survey of Low-bit Large Language Models: Basics, Systems, and Algorithms
- [[TPAMI](https://www.computer.org/csdl/journal/tp/2025/10/11060852/281Hxm5TK2Q)] BiVM: Accurate Binarized Neural Network for Efficient Video Matting
- [[TPAMI](https://doi.org/10.1109/tpami.2025.3585692)] Temporal Feature Matters: A Framework for Diffusion Model Quantization [[code](https://github.com/ModelTC/TFMQ-DM)] [![GitHub stars](https://img.shields.io/github/stars/ModelTC/TFMQ-DM?style=social)](https://github.com/ModelTC/TFMQ-DM)
- [[arXiv](https://arxiv.org/abs/2504.12285)] BitNet b1.58 2B4T Technical Report [[code](https://github.com/microsoft/BitNet)] [![GitHub stars](https://img.shields.io/github/stars/microsoft/BitNet?style=social)](https://github.com/microsoft/BitNet) [[Models](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)]
- [[arXiv](https://arxiv.org/abs/2505.05530)] Low-bit Model Quantization for Deep Neural Networks: A Survey

### 2024

- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29860)] Agile-Quant: Activation-Guided Quantization for Faster Inference of LLMs on the Edge
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29487)] AQ-DETR: Low-Bit Quantized Detection Transformer with Auxiliary Queries
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/28109)] Bi-ViT: Pushing the Limit of Vision Transformer Quantization
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29908)] Exploring Post-training Quantization in LLMs from Comprehensive Study to Low Rank Compensation
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29045)] Make RepVGG Greater Again: A Quantization-Aware Approach
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29212)] MetaMix: Meta-State Precision Searcher for Mixed-Precision Activation Quantization
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29815)] Norm Tweaking: High-Performance Low-Bit Quantization of Large Language Models
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29237)] OWQ: Outlier-Aware Weight Quantization for Efficient Fine-Tuning and Inference of Large Language Models
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29553)] PTMQ: Post-training Multi-Bit Quantization of Neural Networks
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/28972)] Robustness-Guided Image Synthesis for Data-Free Quantization
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29765)] What Makes Quantization for Large Language Model Hard? An Empirical Study from the Lens of Perturbation
- [[AAAI](https://arxiv.org/abs/2401.16760)] One-Step Forward and Backtrack: Overcoming Zig-Zagging in Loss-Aware Quantization Training
- [[ICLR](https://openreview.net/forum?id=of2rhALq8l)] AffineQuant: Affine Transformation Quantization for Large Language Models [[code](https://github.com/bytedance/AffineQuant)] [![GitHub stars](https://img.shields.io/github/stars/bytedance/AffineQuant?style=social)](https://github.com/bytedance/AffineQuant)
- [[ICLR](https://openreview.net/forum?id=UmMa3UNDAz)] EfficientDM: Efficient Quantization-Aware Fine-Tuning of Low-Bit Diffusion Models
- [[ICLR](https://openreview.net/forum?id=0d1gQI114C)] LiDAR-PTQ: Post-Training Quantization for Point Cloud 3D Object Detection
- [[ICLR](https://openreview.net/forum?id=LzPWWPAdY4)] LoftQ: LoRA-Fine-Tuning-aware Quantization for Large Language Models [[code](https://github.com/yxli2123/LoftQ)] [![GitHub stars](https://img.shields.io/github/stars/yxli2123/LoftQ?style=social)](https://github.com/yxli2123/LoftQ)
- [[ICLR](https://openreview.net/forum?id=gLARhFLE0F)] LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models
- [[ICLR](https://openreview.net/forum?id=8Wuvhh0LYW)] OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models [[code](https://github.com/OpenGVLab/OmniQuant)] [![GitHub stars](https://img.shields.io/github/stars/OpenGVLab/OmniQuant?style=social)](https://github.com/OpenGVLab/OmniQuant)
- [[ICLR](https://openreview.net/forum?id=BifeBRhikU)] PB-LLM: Partially Binarized Large Language Models [[code](https://github.com/hahnyuan/PB-LLM)] [![GitHub stars](https://img.shields.io/github/stars/hahnyuan/PB-LLM?style=social)](https://github.com/hahnyuan/PB-LLM)
- [[ICLR](https://openreview.net/forum?id=WvFoJccpo8)] QA-LoRA: Quantization-Aware Low-Rank Adaptation of Large Language Models [[code](https://github.com/yuhuixu1993/qa-lora)] [![GitHub stars](https://img.shields.io/github/stars/yuhuixu1993/qa-lora?style=social)](https://github.com/yuhuixu1993/qa-lora)
- [[ICLR](https://openreview.net/forum?id=FIplmUWdm3)] QLLM: Accurate and Efficient Low-Bitwidth Quantization for Large Language Models
- [[ICLR](https://openreview.net/forum?id=JzG7kSpjJk)] Rethinking Channel Dimensions to Isolate Outliers for Low-bit Weight Quantization of Large Language Models
- [[ICLR](https://openreview.net/forum?id=Q1u25ahSuy)] SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression [[code](https://github.com/Vahe1994/SpQR)] [![GitHub stars](https://img.shields.io/github/stars/Vahe1994/SpQR?style=social)](https://github.com/Vahe1994/SpQR)
- [[MLSys](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html)] AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration [[code](https://github.com/mit-han-lab/llm-awq)] [![GitHub stars](https://img.shields.io/github/stars/mit-han-lab/llm-awq?style=social)](https://github.com/mit-han-lab/llm-awq)
- [[MLSys](https://proceedings.mlsys.org/paper_files/paper/2024/hash/5edb57c05c81d04beb716ef1d542fe9e-Abstract-Conference.html)] Atom: Low-Bit Quantization for Efficient and Accurate LLM Serving [[code](https://github.com/efeslab/Atom)] [![GitHub stars](https://img.shields.io/github/stars/efeslab/Atom?style=social)](https://github.com/efeslab/Atom) [[arXiv](https://arxiv.org/abs/2310.19102)]
- [[SIGMOD](https://dl.acm.org/doi/10.1145/3654970)] RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search [[code](https://github.com/gaoj0017/RaBitQ)] [![GitHub stars](https://img.shields.io/github/stars/gaoj0017/RaBitQ?style=social)](https://github.com/gaoj0017/RaBitQ)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Fan_Data-Free_Quantization_via_Pseudo-label_Filtering_CVPR_2024_paper.html)] Data-Free Quantization via Pseudo-label Filtering
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Shang_Enhancing_Post-training_Quantization_Calibration_through_Contrastive_Learning_CVPR_2024_paper.html)] Enhancing Post-training Quantization Calibration through Contrastive Learning
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Moon_Instance-Aware_Group_Quantization_for_Vision_Transformers_CVPR_2024_paper.html)] Instance-Aware Group Quantization for Vision Transformers
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_Mixed-Precision_Quantization_for_Federated_Learning_on_Resource-Constrained_Heterogeneous_Devices_CVPR_2024_paper.html)] Mixed-Precision Quantization for Federated Learning on Resource-Constrained Heterogeneous Devices
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Lv_PTQ4SAM_Post-Training_Quantization_for_Segment_Anything_CVPR_2024_paper.html)] PTQ4SAM: Post-Training Quantization for Segment Anything
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Ding_Reg-PTQ_Regression-specialized_Post-training_Quantization_for_Fully_Quantized_Object_Detector_CVPR_2024_paper.html)] Reg-PTQ: Regression-specialized Post-training Quantization for Fully Quantized Object Detector
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Tang_Retraining-Free_Model_Quantization_via_One-Shot_Weight-Coupling_Learning_CVPR_2024_paper.html)] Retraining-Free Model Quantization via One-Shot Weight-Coupling Learning
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Huang_TFMQ-DM_Temporal_Feature_Maintenance_Quantization_for_Diffusion_Models_CVPR_2024_paper.html)] TFMQ-DM: Temporal Feature Maintenance Quantization for Diffusion Models
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_Towards_Accurate_Post-training_Quantization_for_Diffusion_Models_CVPR_2024_paper.html)] Towards Accurate Post-training Quantization for Diffusion Models
- [[USENIX ATC](https://www.usenix.org/conference/atc24/presentation/xia)] Quant-LLM: Accelerating the Serving of Large Language Models via FP6-Centric Algorithm-System Co-Design on Modern GPUs [[code](https://github.com/usyd-fsalab/fp6_llm)] [![GitHub stars](https://img.shields.io/github/stars/usyd-fsalab/fp6_llm?style=social)](https://github.com/usyd-fsalab/fp6_llm)
- [[ICML](https://openreview.net/forum?id=qOl2WWOqFg)] BiLLM: Pushing the Limit of Post-Training Quantization for LLMs [[code](https://github.com/Aaronhuang-778/BiLLM)] [![GitHub stars](https://img.shields.io/github/stars/Aaronhuang-778/BiLLM?style=social)](https://github.com/Aaronhuang-778/BiLLM)
- [[ICML](https://openreview.net/forum?id=sCGRhnuMUJ)] Compressing Large Language Models by Joint Sparsification and Quantization
- [[ICML](https://proceedings.mlr.press/v235/qin24b.html)] Accurate LoRA-Finetuning Quantization of LLMs via Information Retention [[code](https://github.com/htqin/IR-QLoRA)] [![GitHub stars](https://img.shields.io/github/stars/htqin/IR-QLoRA?style=social)](https://github.com/htqin/IR-QLoRA)
- [[ICML](https://proceedings.mlr.press/v235/zhang24bb.html)] Flexible Residual Binarization for Image Super-Resolution
- [[ICML](https://openreview.net/forum?id=mbx2pLK5Eq)] A2Q+: Improving Accumulator-Aware Weight Quantization
- [[ICML](https://openreview.net/forum?id=DbyHDYslM7)] BiE: Bi-Exponent Block Floating-Point for Large Language Models Quantization
- [[ICML](https://openreview.net/forum?id=jKUWlgra9b)] ERQ: Error Reduction for Post-Training Quantization of Vision Transformers
- [[ICML](https://openreview.net/forum?id=DKKg5EFAFr)] Evaluating Quantized Large Language Models [[code](https://github.com/thu-nics/qllm-eval)] [![GitHub stars](https://img.shields.io/github/stars/thu-nics/qllm-eval?style=social)](https://github.com/thu-nics/qllm-eval)
- [[ICML](https://openreview.net/forum?id=5mCaITRTmO)] Extreme Compression of Large Language Models via Additive Quantization [[code](https://github.com/Vahe1994/AQLM)] [![GitHub stars](https://img.shields.io/github/stars/Vahe1994/AQLM?style=social)](https://github.com/Vahe1994/AQLM)
- [[ICML](https://openreview.net/forum?id=xPypr0kufs)] FrameQuant: Flexible Low-Bit Quantization for Transformers
- [[ICML](https://openreview.net/forum?id=L057s2Rq8O)] KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache [[code](https://github.com/jy-yuan/KIVI)] [![GitHub stars](https://img.shields.io/github/stars/jy-yuan/KIVI?style=social)](https://github.com/jy-yuan/KIVI)
- [[ICML](https://openreview.net/forum?id=dh8k41g775)] LQER: Low-Rank Quantization Error Reconstruction for LLMs
- [[ICML](https://openreview.net/forum?id=Uh5XN9d2J4)] Outlier-aware Slicing for Post-Training Quantization in Vision Transformer
- [[ICML](https://openreview.net/forum?id=8mKXMnhnFW)] Sharpness-Aware Data Generation for Zero-shot Quantization
- [[ICML](https://openreview.net/forum?id=0jpbpFia8m)] SqueezeLLM: Dense-and-Sparse Quantization [[code](https://github.com/SqueezeAILab/SqueezeLLM)] [![GitHub stars](https://img.shields.io/github/stars/SqueezeAILab/SqueezeLLM?style=social)](https://github.com/SqueezeAILab/SqueezeLLM)
- [[ICML](https://arxiv.org/abs/2405.03103)] Learning from students: Applying t-distributions to explore accurate and efficient formats for llms [[code](https://github.com/cornell-zhang/llm-datatypes)] [![GitHub stars](https://img.shields.io/github/stars/cornell-zhang/llm-datatypes?style=social)](https://github.com/cornell-zhang/llm-datatypes)
- [[ICML](https://arxiv.org/abs/2403.12422)] Jetfire: Efficient and Accurate Transformer Pretraining with INT8 Data Flow and Per-Block Quantization
- [[ICML](https://openreview.net/forum?id=fM9xTkpAdu)] Reshape and Adapt for Output Quantization (RAOQ): Quantization-aware Training for In-memory Computing Systems
- [[ICML](https://arxiv.org/abs/2402.04396)] QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks [[code](https://github.com/Cornell-RelaxML/quip-sharp)] [![GitHub stars](https://img.shields.io/github/stars/Cornell-RelaxML/quip-sharp?style=social)](https://github.com/Cornell-RelaxML/quip-sharp)
- [[ACL](https://aclanthology.org/2024.acl-long.612/)] Improving Conversational Abilities of Quantized Large Language Models via Direct Preference Alignment
- [[ACL Findings](https://aclanthology.org/2024.findings-acl.516/)] DB-LLM: Accurate Dual-Binarization for Efficient LLMs [[code](https://github.com/Hon-Chen/DB-LLM)] [![GitHub stars](https://img.shields.io/github/stars/Hon-Chen/DB-LLM?style=social)](https://github.com/Hon-Chen/DB-LLM)
- [[ACL Findings](https://aclanthology.org/2024.findings-acl.726/)] A Comprehensive Evaluation of Quantization Strategies for Large Language Models
- [[ACL Findings](https://aclanthology.org/2024.findings-acl.3/)] AFPQ: Asymmetric Floating Point Quantization for LLMs [[code](https://github.com/zhangsichengsjtu/AFPQ)] [![GitHub stars](https://img.shields.io/github/stars/zhangsichengsjtu/AFPQ?style=social)](https://github.com/zhangsichengsjtu/AFPQ)
- [[ACL Findings](https://aclanthology.org/2024.findings-acl.26/)] LLM-QAT: Data-Free Quantization Aware Training for Large Language Models [[code](https://github.com/facebookresearch/LLM-QAT)] [![GitHub stars](https://img.shields.io/github/stars/facebookresearch/LLM-QAT?style=social)](https://github.com/facebookresearch/LLM-QAT)
- [[ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3969_ECCV_2024_paper.php)] AdaLog: Post-Training Quantization for Vision Transformers with Adaptive Logarithm Quantizer
- [[ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8434_ECCV_2024_paper.php)] CLAMP-ViT: Contrastive Data-Free Learning for Adaptive Post-Training Quantization of ViTs
- [[ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2494_ECCV_2024_paper.php)] Memory-Efficient Fine-Tuning for Quantized Diffusion Model
- [[ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3914_ECCV_2024_paper.php)] MetaAug: Meta-Data Augmentation for Post-Training Quantization
- [[ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2212_ECCV_2024_paper.php)] MixDQ: Memory-Efficient Few-Step Text-to-Image Diffusion Models with Metric-Decoupled Mixed Precision Quantization
- [[ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2121_ECCV_2024_paper.php)] Overcoming Distribution Mismatch in Quantizing Image Super-Resolution Networks
- [[ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/7353_ECCV_2024_paper.php)] Post-training Quantization with Progressive Calibration and Activation Relaxing for Text-to-Image Diffusion Models
- [[ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1627_ECCV_2024_paper.php)] PQ-SAM: Post-training Quantization for Segment Anything Model
- [[ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8312_ECCV_2024_paper.php)] Timestep-Aware Correction for Quantized Diffusion Models
- [[ECCV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/9567_ECCV_2024_paper.php)] Towards Robust Full Low-bit Quantization of Super Resolution Networks
- [[ACM MM](https://dl.acm.org/doi/abs/10.1145/3664647.3680838)] Advancing Multimodal Large Language Models with Quantization-Aware Scale Learning Based on Warmup
- [[EMNLP](https://aclanthology.org/2024.emnlp-main.1168/)] ApiQ: Finetuning of 2-Bit Quantized Large Language Model
- [[EMNLP](https://aclanthology.org/2024.emnlp-main.134/)] Prefixing Attention Sinks can Mitigate Activation Outliers for Large Language Model Quantization
- [[EMNLP](https://aclanthology.org/2024.emnlp-main.467/)] VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models [[code](https://github.com/microsoft/VPTQ)] [![GitHub stars](https://img.shields.io/github/stars/microsoft/VPTQ?style=social)](https://github.com/microsoft/VPTQ)
- [[EMNLP Findings](https://aclanthology.org/2024.findings-emnlp.1001/)] ATQ: Activation Transformation for Weight-Activation Quantization of LLMs
- [[EMNLP Findings](https://aclanthology.org/2024.findings-emnlp.444/)] Fine-tuning Rotated Outlier-free LLMs for Effective Weight-Activation Quantization
- [[EMNLP Findings](https://aclanthology.org/2024.findings-emnlp.935/)] How Does Quantization Affect Multilingual LLMs?
- [[EMNLP Findings](https://aclanthology.org/2024.findings-emnlp.570/)] MobileQuant: Mobile-friendly Quantization for On-device Language Models
- [[EMNLP Findings](https://aclanthology.org/2024.findings-emnlp.811/)] QEFT: Quantization for Efficient Fine-Tuning of LLMs
- [[EMNLP Industry](https://aclanthology.org/2024.emnlp-industry.12/)] LLMC: Benchmarking Large Language Model Quantization with a Versatile Compression Toolkit [[code](https://github.com/ModelTC/LightCompress)] [![GitHub stars](https://img.shields.io/github/stars/ModelTC/LightCompress?style=social)](https://github.com/ModelTC/LightCompress)
- [[NeurIPS](https://nips.cc/virtual/2024/poster/93620)] BiDM: Pushing the Limit of Quantization for Diffusion Models
- [[NeurIPS](https://neurips.cc/virtual/2024/poster/93008)] Binarized Diffusion Model for Image Super-Resolution [[code](https://github.com/zhengchen1999/BI-DiffSR)] [![GitHub stars](https://img.shields.io/github/stars/zhengchen1999/BI-DiffSR?style=social)](https://github.com/zhengchen1999/BI-DiffSR)
- [[NeurIPS](https://openreview.net/forum?id=ADJASE9uQ2)] 2DQuant: Low-bit Post-Training Quantization for Image Super-Resolution [[code](https://github.com/Kai-Liu001/2DQuant)] [![GitHub stars](https://img.shields.io/github/stars/Kai-Liu001/2DQuant?style=social)](https://github.com/Kai-Liu001/2DQuant)
- [[NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9f4cc62d0632911c63163ea3d9ec19bd-Abstract-Datasets_and_Benchmarks_Track.html)] LLMCBench: Benchmarking Large Language Model Compression for Efficient Deployment [[code](https://github.com/AboveParadise/LLMCBench)] [![GitHub stars](https://img.shields.io/github/stars/AboveParadise/LLMCBench?style=social)](https://github.com/AboveParadise/LLMCBench)
- [[NeurIPS](https://nips.cc/virtual/2024/poster/96909)] BitsFusion: 1.99 bits Weight Quantization of Diffusion Model
- [[NeurIPS](https://nips.cc/virtual/2024/poster/93727)] DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs
- [[NeurIPS](https://nips.cc/virtual/2024/poster/93558)] KV Cache is 1 Bit Per Channel: Efficient Large Language Model Inference with Coupled Quantization
- [[NeurIPS](https://nips.cc/virtual/2024/poster/96936)] KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization [[code](https://github.com/SqueezeAILab/KVQuant)] [![GitHub stars](https://img.shields.io/github/stars/SqueezeAILab/KVQuant?style=social)](https://github.com/SqueezeAILab/KVQuant)
- [[NeurIPS](https://nips.cc/virtual/2024/poster/95445)] PTQ4DiT: Post-training Quantization for Diffusion Transformers
- [[NeurIPS](https://nips.cc/virtual/2024/poster/94107)] Q-VLM: Post-training Quantization for Large Vision-Language Models [[code](https://github.com/ChangyuanWang17/QVLM)] [![GitHub stars](https://img.shields.io/github/stars/ChangyuanWang17/QVLM?style=social)](https://github.com/ChangyuanWang17/QVLM)
- [[NeurIPS](https://nips.cc/virtual/2024/poster/95634)] QBB: Quantization with Binary Bases for LLMs
- [[NeurIPS](https://nips.cc/virtual/2024/poster/96563)] ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification [[code](https://github.com/ThisisBillhe/ZipCache)] [![GitHub stars](https://img.shields.io/github/stars/ThisisBillhe/ZipCache?style=social)](https://github.com/ThisisBillhe/ZipCache)
- [[NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b5b939436789f76f08b9d0da5e81af7c-Abstract-Conference.html)] QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs [[arXiv](https://arxiv.org/abs/2404.00456)] [[code](https://github.com/spcl/QuaRot)] [![GitHub stars](https://img.shields.io/github/stars/spcl/QuaRot?style=social)](https://github.com/spcl/QuaRot)
- [[NeurIPS](https://arxiv.org/abs/2402.08958)] Towards Next-Level Post-Training Quantization of Hyper-Scale Transformers [[code](https://github.com/SamsungLabs/aespa)] [![GitHub stars](https://img.shields.io/github/stars/SamsungLabs/aespa?style=social)](https://github.com/SamsungLabs/aespa)
- [[NeurIPS](https://arxiv.org/abs/2406.00800)] MagR: Weight Magnitude Reduction for Enhancing Post-Training Quantization [[code](https://github.com/aozhongzhang/magr)] [![GitHub stars](https://img.shields.io/github/stars/aozhongzhang/magr?style=social)](https://github.com/aozhongzhang/magr)
- [[NeurIPS](https://arxiv.org/abs/2405.18137)] Exploiting LLM Quantization
- [[NeurIPS](https://openreview.net/forum?id=HfpV6u0kbX)] Efficient Multi-task LLM Quantization and Serving for Multiple LoRA Adapters
- [[NeurIPS](https://arxiv.org/abs/2406.11235)] QTIP: Quantization with Trellises and Incoherence Processing [[code](https://github.com/Cornell-RelaxML/qtip)] [![GitHub stars](https://img.shields.io/github/stars/Cornell-RelaxML/qtip?style=social)](https://github.com/Cornell-RelaxML/qtip)
- [[NeurIPS](https://openreview.net/forum?id=dYIqAZXQNV)] Generalizing CNNs to graphs with learnable neighborhood quantization [[code](https://github.com/Grosenick-Lab-Cornell/QuantNets)] [![GitHub stars](https://img.shields.io/github/stars/Grosenick-Lab-Cornell/QuantNets?style=social)](https://github.com/Grosenick-Lab-Cornell/QuantNets)
- [[NeurIPS](https://arxiv.org/abs/2410.15526)] SDP4Bit: Toward 4-bit Communication Quantization in Sharded Data Parallelism for LLM Training [[code](https://github.com/ByteDance-Seed/SDP4Bit)] [![GitHub stars](https://img.shields.io/github/stars/ByteDance-Seed/SDP4Bit?style=social)](https://github.com/ByteDance-Seed/SDP4Bit)
- [[NeurIPS](https://papers.nips.cc/paper_files/paper/2024/file/ab6a2c6ee757afe43882121281f6065c-Paper-Conference.pdf)] Optimal and Approximate Adaptive Stochastic Quantization [[code](https://github.com/ranbenbasat/QUIVER)] [![GitHub stars](https://img.shields.io/github/stars/ranbenbasat/QUIVER?style=social)](https://github.com/ranbenbasat/QUIVER)
- [[NeurIPS](https://arxiv.org/abs/2404.02837)] Cherry on Top: Parameter Heterogeneity and Quantization in Large Language Models
- [[NeurIPS](https://openreview.net/forum?id=cEtExbAKYV)] StepbaQ: Stepping backward as Correction for Quantized Diffusion Models
- [[NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/091166620a04a289c555f411d8899049-Abstract-Conference.html)] PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression [[code](https://github.com/Vahe1994/AQLM)] [![GitHub stars](https://img.shields.io/github/stars/Vahe1994/AQLM?style=social)](https://github.com/Vahe1994/AQLM)
- [[Visual Intelligence](https://link.springer.com/article/10.1007/s44267-024-00070-x)] An empirical study of LLaMA3 quantization: from LLMs to MLLMs [[code](https://github.com/Macaronlin/LLaMA3-Quantization)] [![GitHub stars](https://img.shields.io/github/stars/Macaronlin/LLaMA3-Quantization?style=social)](https://github.com/Macaronlin/LLaMA3-Quantization) [[DOI](https://doi.org/10.1007/s44267-024-00070-x)]
- [[arXiv](https://arxiv.org/abs/2402.14866)] APTQ: Attention-aware Post-Training Mixed-Precision Quantization for Large Language Models
- [[arXiv](https://arxiv.org/abs/2403.02775)] EasyQuant: An Efficient Data-free Quantization Algorithm for LLMs
- [[arXiv](https://arxiv.org/abs/2402.10787)] EdgeQAT: Entropy and Distribution Guided Quantization-Aware Training for the Acceleration of Lightweight LLMs on the Edge [[code](https://github.com/shawnricecake/EdgeQAT)] [![GitHub stars](https://img.shields.io/github/stars/shawnricecake/EdgeQAT?style=social)](https://github.com/shawnricecake/EdgeQAT)
- [[arXiv](https://arxiv.org/abs/2402.17985)] FlattenQuant: Breaking Through the Inference Compute-bound for Large Language Models with Per-tensor Quantization
- [[arXiv](https://arxiv.org/abs/2402.15319)] GPTVQ: The Blessing of Dimensionality for LLM Quantization [[code](https://github.com/qualcomm-ai-research/gptvq)] [![GitHub stars](https://img.shields.io/github/stars/qualcomm-ai-research/gptvq?style=social)](https://github.com/qualcomm-ai-research/gptvq)
- [[arXiv](https://arxiv.org/abs/2403.01241)] IntactKV: Improving Large Language Model Quantization by Keeping Pivot Tokens Intact
- [[arXiv](https://arxiv.org/abs/2402.11295)] OneBit: Towards Extremely Low-bit Large Language Models
- [[arXiv](https://arxiv.org/abs/2402.05628)] RepQuant: Towards Accurate Post-Training Quantization of Large Transformer Models via Scale Reparameterization
- [[arXiv](https://arxiv.org/abs/2402.17764)] The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits [[code](https://github.com/microsoft/BitNet)] [![GitHub stars](https://img.shields.io/github/stars/microsoft/BitNet?style=social)](https://github.com/microsoft/BitNet)

### 2023

- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26268)] Fast and Accurate Binary Neural Networks Based on Depth-Width Reshaping
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26084)] OMPQ: Orthogonal Mixed Precision Quantization
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26354)] Quantized Feature Distillation for Network Quantization
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26261)] Resilient Binary Neural Network
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26136)] Rethinking Data-Free Quantization as a Zero-Sum Game
- [[AAAI](https://arxiv.org/abs/2211.16187)] Quantization-Aware Interval Bound Propagation for Training Certifiably Robust Quantized Neural Networks [[code](https://github.com/mlech26l/quantization_aware_ibp)] [![GitHub stars](https://img.shields.io/github/stars/mlech26l/quantization_aware_ibp?style=social)](https://github.com/mlech26l/quantization_aware_ibp)
- [[ICLR](https://openreview.net/forum?id=3itjR9QxFw)] Analog Bits: Generating Discrete Data using Diffusion Models with Self-Conditioning
- [[ICLR](https://arxiv.org/abs/2210.17323)] GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers [[code](https://github.com/IST-DASLab/gptq)] [![GitHub stars](https://img.shields.io/github/stars/IST-DASLab/gptq?style=social)](https://github.com/IST-DASLab/gptq)
- [[ICLR](https://openreview.net/forum?id=s1KljJpAukm)] PowerQuant: Automorphism Search For Non-Uniform Quantization
- [[ICLR](https://openreview.net/forum?id=VWm4o4l3V9e)] Block and Subword-Scaling Floating-Point (BSFP) : An Efficient Non-Uniform Quantization For Low Precision Inference
- [[ICLR](https://openreview.net/forum?id=7L2mgi0TNEP)] A^2Q: Aggregation-Aware Quantization for Graph Neural Networks
- [[CVPR](https://ipl.dgist.ac.kr/ABCD_cvpr23.pdf)] ABCD : Arbitrary Bitwise Coefficient for De-quantization
- [[CVPR](https://arxiv.org/abs/2303.06869)] Adaptive Data-Free Quantization
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2023/papers/Lin_Bit-Shrinking_Limiting_Instantaneous_Sharpness_for_Improving_Post-Training_Quantization_CVPR_2023_paper.pdf)] Bit-shrinking: Limiting Instantaneous Sharpness for Improving Post-training Quantization
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2023/papers/Yu_Boost_Vision_Transformer_With_GPU-Friendly_Sparsity_and_Quantization_CVPR_2023_paper.pdf)] Boost Vision Transformer with GPU-Friendly Sparsity and Quantization
- [[CVPR](https://arxiv.org/abs/2212.04780)] GENIE: Show Me the Data for Quantization [[code](https://github.com/SamsungLabs/Genie)] [![GitHub stars](https://img.shields.io/github/stars/SamsungLabs/Genie?style=social)](https://github.com/SamsungLabs/Genie)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2023/html/Li_Hard_Sample_Matters_a_Lot_in_Zero-Shot_Quantization_CVPR_2023_paper.html)] Hard Sample Matters a Lot in Zero-Shot Quantization
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2023/papers/Shin_NIPQ_Noise_Proxy-Based_Integrated_Pseudo-Quantization_CVPR_2023_paper.pdf)] NIPQ: Noise proxy-based Integrated Pseudo-Quantization
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_NoisyQuant_Noisy_Bias-Enhanced_Post-Training_Activation_Quantization_for_Vision_Transformers_CVPR_2023_paper.pdf)] NoisyQuant: Noisy Bias-Enhanced Post-Training Activation Quantization for Vision Transformers
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2023/papers/Koryakovskiy_One-Shot_Model_for_Mixed-Precision_Quantization_CVPR_2023_paper.pdf)] One-Shot Model for Mixed-Precision Quantization
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_PD-Quant_Post-Training_Quantization_Based_on_Prediction_Difference_Metric_CVPR_2023_paper.html)] PD-Quant: Post-Training Quantization Based on Prediction Difference Metric [[code](https://github.com/hustvl/PD-Quant)] [![GitHub stars](https://img.shields.io/github/stars/hustvl/PD-Quant?style=social)](https://github.com/hustvl/PD-Quant)
- [[CVPR](http://openaccess.thecvf.com/content/CVPR2023/html/Shang_Post-Training_Quantization_on_Diffusion_Models_CVPR_2023_paper.html)] Post-training Quantization on Diffusion Models [[code](https://github.com/42Shawn/PTQ4DM)] [![GitHub stars](https://img.shields.io/github/stars/42Shawn/PTQ4DM?style=social)](https://github.com/42Shawn/PTQ4DM) [[code](https://https//github.com/42Shawn/PTQ4DM)]
- [[CVPR](http://openaccess.thecvf.com/content/CVPR2023/html/Xu_Q-DETR_An_Efficient_Low-Bit_Quantized_Detection_Transformer_CVPR_2023_paper.html)] Q-DETR: An Efficient Low-Bit Quantized Detection Transformer [[code](https://github.com/SteveTsui/Q-DETR)] [![GitHub stars](https://img.shields.io/github/stars/SteveTsui/Q-DETR?style=social)](https://github.com/SteveTsui/Q-DETR)
- [[CVPR](https://arxiv.org/abs/2303.06424)] Regularized Vector Quantization for Tokenized Image Synthesis
- [[CVPR](https://arxiv.org/pdf/2303.11906.pdf)] Solving Oscillation Problem in Post-Training Quantization Through a Theoretical Perspective [[code](https://github.com/bytedance/mrecg)] [![GitHub stars](https://img.shields.io/github/stars/bytedance/mrecg?style=social)](https://github.com/bytedance/mrecg)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2023/papers/Tu_Toward_Accurate_Post-Training_Quantization_for_Image_Super_Resolution_CVPR_2023_paper.pdf)] Toward Accurate Post-Training Quantization for Image Super Resolution
- [[ACL Findings](https://aclanthology.org/2023.findings-acl.15/)] Boost Transformer-based Language Models with GPU-Friendly Sparsity and Quantization
- [[ACL](https://arxiv.org/abs/2306.00014)] PreQuant: A Task-agnostic Quantization Approach for Pre-trained Language Models
- [[ICML](https://proceedings.mlr.press/v202/qin23a.html)] BiBench: Benchmarking and Analyzing Network Binarization [[code](https://github.com/htqin/BiBench)] [![GitHub stars](https://img.shields.io/github/stars/htqin/BiBench?style=social)](https://github.com/htqin/BiBench)
- [[ICML](https://openreview.net/forum?id=m2S96Qf2R3)] Few-bit Backward: Quantized Gradients of Activation Functions for Memory Footprint Reduction [[code](https://github.com/SkoltechAI/fewbit)] [![GitHub stars](https://img.shields.io/github/stars/SkoltechAI/fewbit?style=social)](https://github.com/SkoltechAI/fewbit)
- [[ICML](https://openreview.net/forum?id=EPnzNJTYsb)] FlexRound: Learnable Rounding based on Element-wise Division for Post-Training Quantization [[code](https://openreview.net/attachment?id=-tYCaP0phY_&name=supplementary_material)]
- [[ICML](https://icml.cc/virtual/2023/28295)] GPT-Zip: Deep Compression of Finetuned Large Language Models
- [[ICML](https://openreview.net/forum?id=DihXH24AdY)] Oscillation-free Quantization for Low-bit Vision Transformers [[code](https://github.com/nbasyl/OFQ)] [![GitHub stars](https://img.shields.io/github/stars/nbasyl/OFQ?style=social)](https://github.com/nbasyl/OFQ)
- [[ICML](https://arxiv.org/abs/2307.03738)] QIGen: Generating Efficient Kernels for Quantized Inference on Large Language Models [[code](https://github.com/IST-DASLab/QIGen)] [![GitHub stars](https://img.shields.io/github/stars/IST-DASLab/QIGen?style=social)](https://github.com/IST-DASLab/QIGen)
- [[ICML](https://openreview.net/forum?id=Nqp8A5IDzq)] Quantized Distributed Training of Large Models with Convergence Guarantees
- [[ICML](https://arxiv.org/abs/2211.10438)] SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models [[code](https://github.com/mit-han-lab/smoothquant)] [![GitHub stars](https://img.shields.io/github/stars/mit-han-lab/smoothquant?style=social)](https://github.com/mit-han-lab/smoothquant)
- [[ICML](https://openreview.net/forum?id=i8tGb1ab1j)] The case for 4-bit precision: k-bit Inference Scaling Laws
- [[ICML](https://proceedings.mlr.press/v202/wu23k.html)] Understanding Int4 Quantization for Language Models: Latency Speedup, Composability, and Failure Cases [[OpenReview](https://openreview.net/forum?id=q1WGm3hItW)] [[arXiv](https://arxiv.org/abs/2301.12017)] [[code](https://github.com/microsoft/DeepSpeed)] [![GitHub stars](https://img.shields.io/github/stars/microsoft/DeepSpeed?style=social)](https://github.com/microsoft/DeepSpeed)
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Colbert_A2Q_Accumulator-Aware_Quantization_with_Guaranteed_Overflow_Avoidance_ICCV_2023_paper.pdf)] A2Q: Accumulator-Aware Quantization with Guaranteed Overflow Avoidance
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/He_BiViT_Extremely_Compressed_Binary_Vision_Transformers_ICCV_2023_paper.pdf)] BiViT: Extremely Compressed Binary Vision Transformers
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Shang_Causal-DFQ_Causality_Guided_Data-Free_Network_Quantization_ICCV_2023_paper.pdf)] Causal-DFQ: Causality Guided Data-Free Network Quantization [[code](https://github.com/42Shawn/Causal-DFQ)] [![GitHub stars](https://img.shields.io/github/stars/42Shawn/Causal-DFQ?style=social)](https://github.com/42Shawn/Causal-DFQ)
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_DenseShift_Towards_Accurate_and_Efficient_Low-Bit_Power-of-Two_Quantization_ICCV_2023_paper.pdf)] DenseShift: Towards Accurate and Efficient Low-Bit Power-of-Two Quantization
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Dong_EMQ_Evolving_Training-free_Proxies_for_Automated_Mixed_Precision_Quantization_ICCV_2023_paper.pdf)] EMQ: Evolving Training-free Proxies for Automated Mixed Precision Quantization
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Xu_EQ-Net_Elastic_Quantization_Neural_Networks_ICCV_2023_paper.pdf)] EQ-Net: Elastic Quantization Neural Networks [[code](https://github.com/xuke225/EQ-Net)] [![GitHub stars](https://img.shields.io/github/stars/xuke225/EQ-Net?style=social)](https://github.com/xuke225/EQ-Net)
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/html/Wu_Estimator_Meets_Equilibrium_Perspective_A_Rectified_Straight_Through_Estimator_for_ICCV_2023_paper.html)] Estimator Meets Equilibrium Perspective: A Rectified Straight Through Estimator for Binary Neural Networks Training [[code](https://github.com/DravenALG/ReSTE)] [![GitHub stars](https://img.shields.io/github/stars/DravenALG/ReSTE?style=social)](https://github.com/DravenALG/ReSTE)
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_I-ViT_Integer-only_Quantization_for_Efficient_Vision_Transformer_Inference_ICCV_2023_paper.pdf)] I-ViT: Integer-only Quantization for Efficient Vision Transformer Inference [[code](https://github.com/zkkli/I-ViT)] [![GitHub stars](https://img.shields.io/github/stars/zkkli/I-ViT?style=social)](https://github.com/zkkli/I-ViT)
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Frumkin_Jumping_through_Local_Minima_Quantization_in_the_Loss_Landscape_of_ICCV_2023_paper.pdf)] Jumping through Local Minima: Quantization in the Loss Landscape of Vision Transformers
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Chen_Overcoming_Forgetting_Catastrophe_in_Quantization-Aware_Training_ICCV_2023_paper.pdf)] Overcoming Forgetting Catastrophe in Quantization-Aware Training
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_Q-Diffusion_Quantizing_Diffusion_Models_ICCV_2023_paper.pdf)] Q-diffusion: Quantizing Diffusion Models [[code](https://github.com/Xiuyu-Li/q-diffusion)] [![GitHub stars](https://img.shields.io/github/stars/Xiuyu-Li/q-diffusion?style=social)](https://github.com/Xiuyu-Li/q-diffusion)
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhang_QD-BEV__Quantization-aware_View-guided_Distillation_for_Multi-view_3D_Object_Detection_ICCV_2023_paper.pdf)] QD-BEV: Quantization-aware View-guided Distillation for Multi-view 3D Object Detection
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_RepQ-ViT_Scale_Reparameterization_for_Post-Training_Quantization_of_Vision_Transformers_ICCV_2023_paper.pdf)] RepQ-ViT: Scale Reparameterization for Post-Training Quantization of Vision Transformers [[code](https://github.com/zkkli/RepQ-ViT)] [![GitHub stars](https://img.shields.io/github/stars/zkkli/RepQ-ViT?style=social)](https://github.com/zkkli/RepQ-ViT)
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Bai_Unified_Data-Free_Compression_Pruning_and_Quantization_without_Fine-Tuning_ICCV_2023_paper.pdf)] Unified Data-Free Compression: Pruning and Quantization without Fine-Tuning
- [[EMNLP](https://arxiv.org/abs/2310.16836)] LLM-FP4: 4-Bit Floating-Point Quantized Transformers [[code](https://github.com/nbasyl/LLM-FP4)] [![GitHub stars](https://img.shields.io/github/stars/nbasyl/LLM-FP4?style=social)](https://github.com/nbasyl/LLM-FP4)
- [[EMNLP](https://arxiv.org/abs/2304.09145)] Outlier Suppression+: Accurate quantization of large language models by equivalent and optimal shifting and scaling
- [[EMNLP](https://arxiv.org/abs/2310.05079)] Revisiting Block-based Quantisation: What is Important for Sub-8-bit LLM Inference?
- [[EMNLP](https://arxiv.org/abs/2310.11237)] Watermarking LLMs with Weight Quantization [[code](https://github.com/Twilight92z/Quantize-Watermark)] [![GitHub stars](https://img.shields.io/github/stars/Twilight92z/Quantize-Watermark?style=social)](https://github.com/Twilight92z/Quantize-Watermark)
- [[EMNLP](https://arxiv.org/abs/2310.13315)] Zero-Shot Sharpness-Aware Quantization for Pre-trained Language Models
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/71287)] BiMatting: Efficient Video Matting via Binarization [[code](https://github.com/htqin/BiMatting)] [![GitHub stars](https://img.shields.io/github/stars/htqin/BiMatting?style=social)](https://github.com/htqin/BiMatting)
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/72890)] QuantSR: Accurate Low-bit Quantization for Efficient Image Super-Resolution [[code](https://github.com/htqin/QuantSR)] [![GitHub stars](https://img.shields.io/github/stars/htqin/QuantSR?style=social)](https://github.com/htqin/QuantSR)
- [[NeurIPS](https://arxiv.org/abs/2305.10299)] Binarized Spectral Compressive Imaging [[code](https://github.com/caiyuanhao1998/BiSCI)] [![GitHub stars](https://img.shields.io/github/stars/caiyuanhao1998/BiSCI?style=social)](https://github.com/caiyuanhao1998/BiSCI)
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/72931)] Memory-Efficient Fine-Tuning of Compressed Large Language Models via sub-4-bit Integer Quantization
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/71880)] PackQViT: Faster Sub-8-bit Vision Transformers via Full and Packed Quantization on the Mobile
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/71314)] PTQD: Accurate Post-Training Quantization for Diffusion Models [[code](https://github.com/ziplab/PTQD)] [![GitHub stars](https://img.shields.io/github/stars/ziplab/PTQD?style=social)](https://github.com/ziplab/PTQD)
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/70279)] Q-DM: An Efficient Low-bit Quantized Diffusion Model
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/71815)] QLoRA: Efficient Finetuning of Quantized LLMs [[code](https://github.com/artidoro/qlora)] [![GitHub stars](https://img.shields.io/github/stars/artidoro/qlora?style=social)](https://github.com/artidoro/qlora)
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/69982)] QuIP: 2-Bit Quantization of Large Language Models With Guarantees [[code](https://github.com/jerry-chee/QuIP)] [![GitHub stars](https://img.shields.io/github/stars/jerry-chee/QuIP?style=social)](https://github.com/jerry-chee/QuIP)
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/72396)] Temporal Dynamic Quantization for Diffusion Models
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/70325)] TexQ: Zero-shot Network Quantization with Texture Feature Distribution Calibration
- [[NeurIPS](https://neurips.cc/virtual/2023/poster/71526)] Understanding Neural Network Binarization with Forward and Backward Proximal Quantizers
- [[NeurIPS](https://arxiv.org/abs/2203.14645)] REx: Data-Free Residual Quantization Error Expansion
- [[NeurIPS](https://arxiv.org/abs/2305.19268)] Intriguing Properties of Quantization at Scale
- [[NeurIPS](https://arxiv.org/abs/2306.11987)] Training Transformers with 4-bit Integers [[code](https://github.com/xijiu9/Train_Transformers_with_INT4)] [![GitHub stars](https://img.shields.io/github/stars/xijiu9/Train_Transformers_with_INT4?style=social)](https://github.com/xijiu9/Train_Transformers_with_INT4)
- [[NeurIPS](https://papers.nips.cc/paper_files/paper/2023/file/400a2e6a82520b690810b97fd67fcc4e-Paper-Conference.pdf)] Towards Efficient and Accurate Winograd Convolution via Full Quantization
- [[NeurIPS](https://papers.nips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf)] Pruning vs Quantization: Which is Better? [[code](https://github.com/Qualcomm-AI-research/pruning-vs-quantization)] [![GitHub stars](https://img.shields.io/github/stars/Qualcomm-AI-research/pruning-vs-quantization?style=social)](https://github.com/Qualcomm-AI-research/pruning-vs-quantization)
- [[IJCV](https://arxiv.org/abs/2109.12338)] Distribution-sensitive Information Retention for Accurate Binary Neural Network [[DOI](https://doi.org/10.1007/s11263-022-01687-5)]
- [[TIP](https://ieeexplore.ieee.org/abstract/document/10107717)] MBFQuant: A Multiplier-Bitwidth-Fixed, Mixed-Precision Quantization Method for Mobile CNN-Based Applications
- [[TNNLS](https://ieeexplore.ieee.org/document/10049753)] BiFSMNv2: Pushing Binary Neural Networks for Keyword Spotting to Real-Network Performance [[code](https://github.com/htqin/BiFSMNv2)] [![GitHub stars](https://img.shields.io/github/stars/htqin/BiFSMNv2?style=social)](https://github.com/htqin/BiFSMNv2)
- [[TPAMI](https://doi.org/10.1109/TPAMI.2023.3272925)] Diverse Sample Generation: Pushing the Limit of Generative Data-Free Quantization [[code](https://github.com/htqin/DSG)] [![GitHub stars](https://img.shields.io/github/stars/htqin/DSG?style=social)](https://github.com/htqin/DSG) [[Paper](https://ieeexplore.ieee.org/document/10146917)]
- [[TPAMI](https://ieeexplore.ieee.org/abstract/document/9735379)] Optimization-Based Post-Training Quantization With Bit-Split and Stitching
- [[TPAMI](https://ieeexplore.ieee.org/abstract/document/10122994)] Single-path Bit Sharing for Automatic Loss-aware Model Compression
- [[Visual Intelligence](https://link.springer.com/article/10.1007/s44267-023-00031-w)] RobustMQ: Benchmarking Robustness of Quantized Models [[DOI](https://doi.org/10.1007/s44267-023-00031-w)]
- [[TODAES](https://doi.org/10.1145/3549535)] Structured Dynamic Precision for Deep Neural Networks Quantization [[Paper](https://web.archive.org/web/20220722092230id_/https://dl.acm.org/doi/pdf/10.1145/3549535)]
- [[arXiv](https://arxiv.org/abs/2309.14592)] Efficient Post-training Quantization with FP8 Formats [[code](https://github.com/intel/neural-compressor)] [![GitHub stars](https://img.shields.io/github/stars/intel/neural-compressor?style=social)](https://github.com/intel/neural-compressor)
- [[arXiv](https://arxiv.org/abs/2310.07147)] QFT: Quantized Full-parameter Tuning of LLMs with Affordable Resources
- [[arXiv](https://arxiv.org/abs/2310.16795)] QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models
- [[arXiv](https://arxiv.org/abs/2304.01089)] RPTQ: Reorder-based Post-training Quantization for Large Language Models [[code](https://github.com/hahnyuan/RPTQ4LLM)] [![GitHub stars](https://img.shields.io/github/stars/hahnyuan/RPTQ4LLM?style=social)](https://github.com/hahnyuan/RPTQ4LLM)
- [[arXiv](https://arxiv.org/abs/2310.17723)] ZeroQuant-HERO: Hardware-Enhanced Robust Optimized Post-Training Quantization Framework for W8A8 Transformers
- [[arXiv](https://arxiv.org/abs/2310.11453)] BitNet: Scaling 1-bit Transformers for Large Language Models
- [[arXiv](https://arxiv.org/abs/2310.10537)] Microscaling Data Formats for Deep Learning [[code](https://github.com/microsoft/microxcaling)] [![GitHub stars](https://img.shields.io/github/stars/microsoft/microxcaling?style=social)](https://github.com/microsoft/microxcaling)

### 2022

- [[ICCRD](https://ieeexplore.ieee.org/abstract/document/9730411/authors)] Post Training Quantization after Neural Network
- [[FPGA](https://dl.acm.org/doi/abs/10.1145/3490422.3502364)] FILM-QNN: Efficient FPGA Acceleration of Deep Neural Networks with Intra-Layer, Mixed-Precision Quantization
- [[tinyML Research Symposium](https://arxiv.org/pdf/2203.05025.pdf)] Power-of-Two Quantization for Low Bitwidth and Hardware Compliant Neural Networks
- [[PPoPP](https://dl.acm.org/doi/abs/10.1145/3503221.3508408)] QGTC: accelerating quantized graph neural networks via GPU tensor core
- [[ICLR](https://openreview.net/forum?id=5xEgrl_5FAJ)] BiBERT: Accurate Fully Binarized BERT. [[code](https://github.com/htqin/BiBERT)] [![GitHub stars](https://img.shields.io/github/stars/htqin/BiBERT?style=social)](https://github.com/htqin/BiBERT)
- [[ICLR](https://openreview.net/forum?id=shpkpVXzo3h)] 8-bit Optimizers via Block-wise Quantization [[code](https://github.com/bitsandbytes-foundation/bitsandbytes)] [![GitHub stars](https://img.shields.io/github/stars/bitsandbytes-foundation/bitsandbytes?style=social)](https://github.com/bitsandbytes-foundation/bitsandbytes) [[code](https://github.com/facebookresearch/bitsandbytes)] [![GitHub stars](https://img.shields.io/github/stars/facebookresearch/bitsandbytes?style=social)](https://github.com/facebookresearch/bitsandbytes)
- [[ICLR](https://openreview.net/forum?id=_CfpJazzXT2)] F8Net: Fixed-Point 8-bit Only Multiplication for Network Quantization
- [[ICLR](https://openreview.net/forum?id=kF9DZQQrU0w)] Information Bottleneck: Exact Analysis of (Quantized) Neural Networks [[code](https://github.com/StephanLorenzen/ExactIBAnalysisInQNNs)] [![GitHub stars](https://img.shields.io/github/stars/StephanLorenzen/ExactIBAnalysisInQNNs?style=social)](https://github.com/StephanLorenzen/ExactIBAnalysisInQNNs)
- [[ICLR](https://iclr.cc/virtual/2022/poster/5899)] Optimal ANN-SNN Conversion for High-accuracy and Ultra-low-latency Spiking Neural Networks [[arXiv](https://arxiv.org/abs/2303.04347)]
- [[ICLR](https://openreview.net/forum?id=ySQH0oDyp7)] QDrop: Randomly Dropping Quantization for Extremely Low-bit Post-Training Quantization [[code](https://github.com/wimh966/QDrop)] [![GitHub stars](https://img.shields.io/github/stars/wimh966/QDrop?style=social)](https://github.com/wimh966/QDrop)
- [[ICLR](https://openreview.net/forum?id=JXhROKNZzOc)] SQuant: On-the-Fly Data-Free Quantization via Diagonal Hessian Approximation. [[code](https://github.com/clevercool/SQuant)] [![GitHub stars](https://img.shields.io/github/stars/clevercool/SQuant?style=social)](https://github.com/clevercool/SQuant)
- [[ICLR](https://openreview.net/forum?id=3HJOA-1hb0e)] Toward Efficient Low-Precision Training: Data Format Optimization and Hysteresis Quantization
- [[ICLR](https://openreview.net/forum?id=7udZAsEzd60)] VC dimension of partially quantized neural networks in the overparametrized regime
- [[ACL](https://aclanthology.org/2022.acl-long.331)] Compression of Generative Pre-trained Language Models via Quantization
- [[EANN](https://link.springer.com/chapter/10.1007/978-3-031-08223-8_35)] A Robust, Quantization-Aware Training Method for Photonic Neural Networks
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhang_PokeBNN_A_Binary_Pursuit_of_Lightweight_Accuracy_CVPR_2022_paper.pdf)] PokeBNN: A Binary Pursuit of Lightweight Accuracy [[code](https://github.com/google/aqt)] [![GitHub stars](https://img.shields.io/github/stars/google/aqt?style=social)](https://github.com/google/aqt)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2022/papers/Chikin_Data-Free_Network_Compression_via_Parametric_Non-Uniform_Mixed_Precision_Quantization_CVPR_2022_paper.pdf)] Data-Free Network Compression via Parametric Non-uniform Mixed Precision Quantization
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_Instance-Aware_Dynamic_Neural_Network_Quantization_CVPR_2022_paper.pdf)] Instance-Aware Dynamic Neural Network Quantization
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2022/html/Zhong_IntraQ_Learning_Synthetic_Images_With_Intra-Class_Heterogeneity_for_Zero-Shot_Network_CVPR_2022_paper.html)] IntraQ: Learning Synthetic Images With Intra-Class Heterogeneity for Zero-Shot Network Quantization [[code](https://github.com/zysxmu/IntraQ)] [![GitHub stars](https://img.shields.io/github/stars/zysxmu/IntraQ?style=social)](https://github.com/zysxmu/IntraQ)
- [[CVPR](https://arxiv.org/abs/2203.17008)] It's All In the Teacher: Zero-Shot Quantization Brought Closer to the Teacher [[code](https://github.com/iamkanghyunchoi/ait)] [![GitHub stars](https://img.shields.io/github/stars/iamkanghyunchoi/ait?style=social)](https://github.com/iamkanghyunchoi/ait)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2022/papers/Wang_Learnable_Lookup_Table_for_Neural_Network_Quantization_CVPR_2022_paper.pdf)] Learnable Lookup Table for Neural Network Quantization [[code](https://github.com/The-Learning-And-Vision-Atelier-LAVA/LLT)] [![GitHub stars](https://img.shields.io/github/stars/The-Learning-And-Vision-Atelier-LAVA/LLT?style=social)](https://github.com/The-Learning-And-Vision-Atelier-LAVA/LLT)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2022/papers/Jeon_Mr.BiQ_Post-Training_Non-Uniform_Quantization_Based_on_Minimizing_the_Reconstruction_Error_CVPR_2022_paper.pdf)] Mr.BiQ: Post-Training Non-Uniform Quantization based on Minimizing the Reconstruction Error
- [[CVPR](https://arxiv.org/abs/2111.14826)] Nonuniform-to-Uniform Quantization: Towards Accurate Quantization via Generalized Straight-Through Estimation [[code](https://github.com/liuzechun/Nonuniform-to-Uniform-Quantization)] [![GitHub stars](https://img.shields.io/github/stars/liuzechun/Nonuniform-to-Uniform-Quantization?style=social)](https://github.com/liuzechun/Nonuniform-to-Uniform-Quantization)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2022/html/Guo_RecDis-SNN_Rectifying_Membrane_Potential_Distribution_for_Directly_Training_Spiking_Neural_CVPR_2022_paper.html)] RecDis-SNN: Rectifying Membrane Potential Distribution for Directly Training Spiking Neural Networks
- [[CVPR Workshops](https://openaccess.thecvf.com/content/CVPR2022W/ECV/papers/Jiang_A_Low_Memory_Footprint_Quantized_Neural_Network_for_Depth_Completion_CVPRW_2022_paper.pdf)] A Low Memory Footprint Quantized Neural Network for Depth Completion of Very Sparse Time-of-Flight Depth Maps
- [[CVPR Workshops](https://openaccess.thecvf.com/content/CVPR2022W/ECV/papers/van_Baalen_Simulated_Quantization_Real_Power_Savings_CVPRW_2022_paper.pdf)] Simulated Quantization, Real Power Savings
- [[ICML](https://proceedings.mlr.press/v162/dong22a.html)] Finding the Task-Optimal Low-Bit Sub-Distribution in Deep Neural Networks [[code](https://github.com/RunpeiDong/DGMS)] [![GitHub stars](https://img.shields.io/github/stars/RunpeiDong/DGMS?style=social)](https://github.com/RunpeiDong/DGMS)
- [[ICML](https://proceedings.mlr.press/v162/liu22v.html)] GACT: Activation Compressed Training for Generic Network Architectures [[code](https://github.com/LiuXiaoxuanPKU/GACT-ICML)] [![GitHub stars](https://img.shields.io/github/stars/LiuXiaoxuanPKU/GACT-ICML?style=social)](https://github.com/LiuXiaoxuanPKU/GACT-ICML)
- [[ICML](https://proceedings.mlr.press/v162/nagel22a/nagel22a.pdf)] Overcoming Oscillations in Quantization-Aware Training [[code](https://github.com/qualcomm-ai-research/oscillations-qat)] [![GitHub stars](https://img.shields.io/github/stars/qualcomm-ai-research/oscillations-qat?style=social)](https://github.com/qualcomm-ai-research/oscillations-qat)
- [[ICML](https://proceedings.mlr.press/v162/huang22h.html)] SDQ: Stochastic Differentiable Quantization with Mixed Precision
- [[ICML](https://arxiv.org/abs/2206.06501)] Optimal Clipping and Magnitude-aware Differentiation for Improved Quantization-aware Training
- [[IJCNN](https://ieeexplore.ieee.org/abstract/document/9892671)] Accuracy Evaluation of Transposed Convolution-Based Quantized Neural Networks
- [[IJCAI](https://arxiv.org/abs/2202.06483)] BiFSMN: Binary Neural Network for Keyword Spotting [[code](https://github.com/htqin/BiFSMN)] [![GitHub stars](https://img.shields.io/github/stars/htqin/BiFSMN?style=social)](https://github.com/htqin/BiFSMN)
- [[IJCAI](https://arxiv.org/abs/2111.13824)] FQ-ViT: Post-Training Quantization for Fully Quantized Vision Transformer [[code](https://github.com/megvii-research/FQ-ViT)] [![GitHub stars](https://img.shields.io/github/stars/megvii-research/FQ-ViT?style=social)](https://github.com/megvii-research/FQ-ViT)
- [[IJCAI](https://www.ijcai.org/proceedings/2022/504)] MultiQuant: Training Once for Multi-bit Quantization of Neural Networks
- [[IJCAI](https://www.ijcai.org/proceedings/2022/219)] RAPQ: Rescuing Accuracy for Power-of-Two Low-bit Post-training Quantization [[code](https://github.com/billamihom/rapq)] [![GitHub stars](https://img.shields.io/github/stars/billamihom/rapq?style=social)](https://github.com/billamihom/rapq)
- [[ICPR](https://ieeexplore.ieee.org/abstract/document/9956237)] Layer-Wise Data-Free CNN Compression
- [[MICRO](https://ieeexplore.ieee.org/abstract/document/9923832)] ANT: Exploiting Adaptive Numerical Data Type for Low-bit Deep Neural Network Quantization
- [[ACM MM](https://arxiv.org/abs/2303.14341)] Towards Accurate Post-Training Quantization for Vision Transformer
- [[ASE](https://dl.acm.org/doi/abs/10.1145/3551349.3556916)] QVIP: An ILP-based Formal Verification Approach for Quantized Neural Networks
- [[ECCV](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136720017.pdf)] BASQ: Branch-wise Activation-clipping Search Quantization for Sub-4-bit Neural Networks [[code](https://github.com/HanByulKim/BASQ)] [![GitHub stars](https://img.shields.io/github/stars/HanByulKim/BASQ?style=social)](https://github.com/HanByulKim/BASQ)
- [[ECCV](https://arxiv.org/abs/2203.08368)] Mixed-Precision Neural Network Quantization via Learned Layer-Wise Importance [[code](https://github.com/1hunters/LIMPQ)] [![GitHub stars](https://img.shields.io/github/stars/1hunters/LIMPQ?style=social)](https://github.com/1hunters/LIMPQ)
- [[ECCV](https://link.springer.com/chapter/10.1007/978-3-031-20071-7_37)] Neuromorphic Data Augmentation for Training Spiking Neural Networks. [[code](https://github.com/Intelligent-Computing-Lab-Yale/NDA_SNN)] [![GitHub stars](https://img.shields.io/github/stars/Intelligent-Computing-Lab-Yale/NDA_SNN?style=social)](https://github.com/Intelligent-Computing-Lab-Yale/NDA_SNN)
- [[ECCV](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136710657.pdf)] Non-Uniform Step Size Quantization for Accurate Post-Training Quantization
- [[ECCV](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136710154.pdf)] Patch Similarity Aware Data-Free Quantization for Vision Transformers [[code](https://github.com/zkkli/psaq-vit)] [![GitHub stars](https://img.shields.io/github/stars/zkkli/psaq-vit?style=social)](https://github.com/zkkli/psaq-vit)
- [[ECCV](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136720190.pdf)] PTQ4ViT: Post-Training Quantization for Vision Transformers with Twin Uniform Quantization [[code](https://github.com/hahnyuan/ptq4vit)] [![GitHub stars](https://img.shields.io/github/stars/hahnyuan/ptq4vit?style=social)](https://github.com/hahnyuan/ptq4vit)
- [[ECCV](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136720156.pdf)] RDO-Q: Extremely Fine-Grained Channel-Wise Quantization via Rate-Distortion Optimization
- [[ECCV](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136710207.pdf)] Symmetry Regularization and Saturating Nonlinearity for Robust Quantization
- [[ECCV](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136710726.pdf)] Towards Accurate Network Quantization with Equivalent Smooth Regularizer
- [[ECCV](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136710416.pdf)] Weight Fixing Networks. [[code](https://github.com/subiawaud/Weight_Fix_Networks)] [![GitHub stars](https://img.shields.io/github/stars/subiawaud/Weight_Fix_Networks?style=social)](https://github.com/subiawaud/Weight_Fix_Networks)
- [[ECCV](https://arxiv.org/abs/2207.10345)] CADyQ: Content-Aware Dynamic Quantization for Image Super-Resolution
- [[ECCV](https://arxiv.org/abs/2207.10188)] Bitwidth-Adaptive Quantization-Aware Neural Network Training: A Meta-Learning Approach [[code](https://github.com/jsjs0369/MEBQAT)] [![GitHub stars](https://img.shields.io/github/stars/jsjs0369/MEBQAT?style=social)](https://github.com/jsjs0369/MEBQAT)
- [[ECCV](https://arxiv.org/abs/2007.07743)] Fine-grained Data Distribution Alignment for Post-Training Quantization [[code](https://github.com/zysxmu/FDDA)] [![GitHub stars](https://img.shields.io/github/stars/zysxmu/FDDA?style=social)](https://github.com/zysxmu/FDDA)
- [[NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/20f94998511f25bb6378cae0e098bc46-Abstract-Conference.html)] BiMLP: Compact Binary Architectures for Vision Multi-Layer Perceptrons [[code](https://gitee.com/mindspore/models/tree/master/research/cv/BiMLP)]
- [[NeurIPS](https://nips.cc/Conferences/2022/Schedule?showEvent=55032)] BiT: Robustly Binarized Multi-distilled Transformer [[code](https://github.com/facebookresearch/bit)] [![GitHub stars](https://img.shields.io/github/stars/facebookresearch/bit?style=social)](https://github.com/facebookresearch/bit)
- [[NeurIPS](https://nips.cc/Conferences/2022/Schedule?showEvent=55162)] ClimbQ: Class Imbalanced Quantization Enabling Robustness on Efficient Inferences
- [[NeurIPS](https://nips.cc/Conferences/2022/Schedule?showEvent=54104)] Entropy-Driven Mixed-Precision Quantization for Deep Network Design
- [[NeurIPS](https://nips.cc/Conferences/2022/Schedule?showEvent=53073)] FP8 Quantization: The Power of the Exponent [[code](https://github.com/qualcomm-ai-research/fp8-quantization)] [![GitHub stars](https://img.shields.io/github/stars/qualcomm-ai-research/fp8-quantization?style=social)](https://github.com/qualcomm-ai-research/fp8-quantization)
- [[NeurIPS](https://nips.cc/Conferences/2022/Schedule?showEvent=54389)] Leveraging Inter-Layer Dependency for Post-Training Quantization
- [[NeurIPS](https://arxiv.org/abs/2208.07339)] LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale [[code](https://github.com/bitsandbytes-foundation/bitsandbytes)] [![GitHub stars](https://img.shields.io/github/stars/bitsandbytes-foundation/bitsandbytes?style=social)](https://github.com/bitsandbytes-foundation/bitsandbytes) [[code](https://github.com/timdettmers/bitsandbytes)] [![GitHub stars](https://img.shields.io/github/stars/timdettmers/bitsandbytes?style=social)](https://github.com/timdettmers/bitsandbytes)
- [[NeurIPS](https://nips.cc/Conferences/2022/Schedule?showEvent=53412)] Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning [[code](https://github.com/ist-daslab/obc)] [![GitHub stars](https://img.shields.io/github/stars/ist-daslab/obc?style=social)](https://github.com/ist-daslab/obc)
- [[NeurIPS](https://openreview.net/forum?id=fU-m9kQe0ke)] Q-ViT: Accurate and Fully Quantized Low-bit Vision Transformer [[code](https://github.com/yanjingli0202/q-vit)] [![GitHub stars](https://img.shields.io/github/stars/yanjingli0202/q-vit?style=social)](https://github.com/yanjingli0202/q-vit)
- [[NeurIPS](https://nips.cc/Conferences/2022/Schedule?showEvent=54812)] Redistribution of Weights and Activations for AdderNet Quantization
- [[NeurIPS](https://nips.cc/Conferences/2022/Schedule?showEvent=53476)] Theoretically Better and Numerically Faster Distributed Optimization with Smoothness-Aware Quantization Techniques
- [[NeurIPS](https://nips.cc/Conferences/2022/Schedule?showEvent=53407)] Towards Efficient Post-training Quantization of Pre-trained Language Models
- [[NeurIPS](https://nips.cc/Conferences/2022/Schedule?showEvent=54407)] ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers [[code](https://github.com/microsoft/DeepSpeed)] [![GitHub stars](https://img.shields.io/github/stars/microsoft/DeepSpeed?style=social)](https://github.com/microsoft/DeepSpeed)
- [[Applied Soft Computing](https://www.sciencedirect.com/science/article/pii/S1568494622005038)] A neural network compression method based on knowledge-distillation and parameter quantization for the bearing fault diagnosis
- [[CCF Transactions on High Performance Computing](https://link.springer.com/article/10.1007/s42514-022-00121-z)] An efficient segmented quantization for graph neural networks
- [[Electronics](https://www.mdpi.com/2079-9292/11/6/945)] A Survey on Efficient Convolutional Neural Networks and Hardware Acceleration
- [[ESE](https://link.springer.com/article/10.1007/s10664-022-10202-w)] DiverGet: a Search-Based Software Testing approach for Deep Neural Network Quantization assessment
- [[IEEE Internet of Things Journal](https://ieeexplore.ieee.org/abstract/document/9915794)] FedQNN: A Computation–Communication-Efficient Federated Learning Framework for IoT With Low-Bitwidth Neural Network Quantization
- [[IJNS](https://arxiv.org/pdf/2209.15317.pdf)] Convolutional Neural Networks Quantization with Attention
- [[Intelligent Automation & Soft Computing](https://web.p.ebscohost.com/abstract?direct=true&profile=ehost&scope=site&authtype=crawler&jrnl=10798587&AN=155230773&h=buFz%2f8gWWhfyGU%2btyHURhybWlmqZvGCIyITNuefG%2bIwBHoSqNwo4CVrCT7hsuZbtZ%2brDTVnLfGgNR6EX8e6%2fGg%3d%3d&crl=c&resultNs=AdminWebAuth&resultLocal=ErrCrlNotAuth&crlhashurl=login.aspx%3fdirect%3dtrue%26profile%3dehost%26scope%3dsite%26authtype%3dcrawler%26jrnl%3d10798587%26AN%3d155230773)] A Resource-Efficient Convolutional Neural Network Accelerator Using Fine-Grained Logarithmic Quantization
- [[ITSM](https://ieeexplore.ieee.org/abstract/document/9827546)] Edge–Artificial Intelligence-Powered Parking Surveillance With Quantized Neural Networks
- [[LNCS](https://link.springer.com/chapter/10.1007/978-3-031-04083-2_14)] ECQ$^x$: Explainability-Driven Quantization for Low-Bit and Sparse DNNs
- [[Neural Networks](https://www.sciencedirect.com/science/article/pii/S0893608022003598)] Quantization-aware training for low precision photonic neural networks
- [[Neurocomputing](https://www.sciencedirect.com/science/article/pii/S0925231222008293)] EPQuant: A Graph Neural Network compression approach based on product quantization
- [[TCCN](https://ieeexplore.ieee.org/abstract/document/9703679)] Low-Bitwidth Convolutional Neural Networks for Wireless Interference Identification
- [[TCSVT](https://ieeexplore.ieee.org/abstract/document/9849674)] An Efficient Implementation of Convolutional Neural Network With CLIP-Q Quantization on FPGA
- [[TGRS](https://ieeexplore.ieee.org/abstract/document/9362309)] Accelerating Convolutional Neural Network-Based Hyperspectral Image Classification by Step Activation Quantization
- [[TODAES](https://dl.acm.org/doi/10.1145/3498328)] Dynamic Quantization Range Control for Analog-in-Memory Neural Networks Acceleration
- [[arXiv](https://arxiv.org/pdf/2206.07741.pdf)] Edge Inference with Fully Differentiable Quantized Mixed Precision Neural Networks
- [[arXiv](https://arxiv.org/pdf/2201.08442)] Neural network quantization with ai model efficiency toolkit (aimet)
- [[arXiv](https://arxiv.org/pdf/2201.07703.pdf)] Q-ViT: Fully Differentiable Quantization for Vision Transformer
- [[arXiv](https://arxiv.org/pdf/2206.07527.pdf)] QONNX: Representing Arbitrary-Precision Quantized Neural Networks
- [[arXiv](https://arxiv.org/pdf/2202.05048.pdf)] Quantune: Post-training Quantization of Convolutional Neural Networks using Extreme Gradient Boosting for Fast Deployment
- [[arXiv](http://arxiv.org/abs/2206.15408)] Sub-8-Bit Quantization Aware Training for 8-Bit Neural Network Accelerator with On-Device Speech Recognition
- [[arXiv](https://arxiv.org/abs/2209.05433)] FP8 Formats for Deep Learning

### 2021

- [[AAAI](https://arxiv.org/pdf/2010.02778)] Compressing Deep Convolutional Neural Networks by Stacking Low-­Dimensional Binary Convolution Filters
- [[AAAI](https://www.google.com/url?sa=t&rct=j&q=&esrc=s&source=web&cd=&cad=rja&uact=8&ved=2ahUKEwj4-rjuq7nvAhUVPH0KHXlYCUQQFjAFegQIChAD&url=https%3A%2F%2Fwww.aaai.org%2FAAAI21Papers%2FAAAI-7144.ZhaoK.pdf&usg=AOvVaw3dnOXfzKkLIw_qWXj7p7Yc)] Distribution Adaptive INT8 Quantization for Training CNNs
- [[AAAI](https://www.semanticscholar.org/paper/FracBits%3A-Mixed-Precision-Quantization-via-Yang-Jin/cb219432863778fa173925d51fbf02af1d17ad98)] FracBits: Mixed Precision Quantization via Fractional Bit-Widths
- [[AAAI](https://arxiv.org/pdf/2010.02577)] Memory and Computation-Efficient Kernel SVM via Binary Embedding and Ternary Coefficients
- [[AAAI](https://www.google.com/url?sa=t&rct=j&q=&esrc=s&source=web&cd=&cad=rja&uact=8&ved=2ahUKEwjD6aPrqbnvAhXeIDQIHWNdDCUQFjADegQIAxAD&url=https%3A%2F%2Fwww.aaai.org%2FAAAI21Papers%2FAAAI-1054.HuP.pdf&usg=AOvVaw2R_BcDlKyuuAPHMeO0Q-1c)] OPQ: Compressing Deep Neural Networks with One-shot Pruning-Quantization
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/16474/16281)] Optimizing Information Theory Based Bitwise Bottlenecks for Efficient Mixed-Precision Activation Quantization
- [[AAAI](https://arxiv.org/pdf/2002.09049)] Post-­‐training Quantization with Multiple Points: Mixed Precision without Mixed Precision
- [[AAAI](https://arxiv.org/pdf/2012.08185)] Scalable Verification of Quantized Neural Networks [[code](https://github.com/mlech26l/qnn_robustness_benchmarks)] [![GitHub stars](https://img.shields.io/github/stars/mlech26l/qnn_robustness_benchmarks?style=social)](https://github.com/mlech26l/qnn_robustness_benchmarks)
- [[AAAI](https://arxiv.org/abs/2009.14502)] Stochastic Precision Ensemble: Self‐Knowledge Distillation for Quantized Deep Neural Networks
- [[AAAI](https://www.aaai.org/AAAI21Papers/AAAI-4473.LiY.pdf)] TRQ: Ternary Neural Networks with Residual Quantization
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/17434/17241)] Uncertainty Quantification in CNN through the Bootstrap of Convex Neural Networks
- [[AAAI](https://arxiv.org/pdf/1907.05911)] Vector Quantized Bayesian Neural Network Inference for Data Streams
- [[AAAI](https://cdn.aaai.org/ojs/16263/16263-13-19757-1-2-20210518.pdf)] Training Binary Neural Network without Batch Normalization for Image Super-Resolution
- [[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/16306)] SA-BNN: State-­Aware Binary Neural Network
- [[ICLR](https://openreview.net/forum?id=9QLRCVysdlO)] BiPointNet: Binary Neural Network for Point Clouds [[code](https://github.com/htqin/BiPointNet)] [![GitHub stars](https://img.shields.io/github/stars/htqin/BiPointNet?style=social)](https://github.com/htqin/BiPointNet)
- [[ICLR](https://openreview.net/forum?id=POWv6hDd9XH)] BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction [[code](https://github.com/yhhhli/BRECQ)] [![GitHub stars](https://img.shields.io/github/stars/yhhhli/BRECQ?style=social)](https://github.com/yhhhli/BRECQ)
- [[ICLR](https://openreview.net/forum?id=TiXl51SCNw8)] BSQ: Exploring Bit-Level Sparsity for Mixed-Precision Neural Network Quantization [[code](https://github.com/yanghr/BSQ)] [![GitHub stars](https://img.shields.io/github/stars/yanghr/BSQ?style=social)](https://github.com/yanghr/BSQ)
- [[ICLR](https://openreview.net/forum?id=NSBrFgJAHg)] Degree-Quant: Quantization-Aware Training for Graph Neural Networks
- [[ICLR](https://openreview.net/forum?id=MxaY4FzOTa)] High-Capacity Expert Binary Networks [[code](https://github.com/1adrianb/expert-binary-networks)] [![GitHub stars](https://img.shields.io/github/stars/1adrianb/expert-binary-networks?style=social)](https://github.com/1adrianb/expert-binary-networks)
- [[ICLR](https://openreview.net/forum?id=3SV-ZePhnZM)] Incremental few-shot learning via vector quantization in deep embedded space
- [[ICLR](https://openreview.net/forum?id=U_mat0b9iv)] Multi-Prize Lottery Ticket Hypothesis: Finding Accurate Binary Neural Networks by Pruning A Randomly Weighted Network [[code](https://github.com/chrundle/biprop)] [![GitHub stars](https://img.shields.io/github/stars/chrundle/biprop?style=social)](https://github.com/chrundle/biprop)
- [[ICLR](https://openreview.net/forum?id=EoFNy62JGd)] Neural gradients are near-lognormal: improved quantized and sparse training
- [[ICLR](https://openreview.net/forum?id=sTeoJiB4uR)] Reducing the Computational Cost of Deep Generative Models with Binary Neural Networks
- [[ICLR](https://openreview.net/forum?id=Qr0aRliE_Hb)] Simple Augmentation Goes a Long Way: ADRL for DNN Quantization
- [[ICLR](https://openreview.net/forum?id=dV19Yyi1fS3)] Training with Quantization Noise for Extreme Model Compression [[code](https://github.com/pytorch/fairseq/tree/master/examples/quant_noise)] [![GitHub stars](https://img.shields.io/github/stars/pytorch/fairseq?style=social)](https://github.com/pytorch/fairseq) [[arXiv](https://arxiv.org/abs/2004.07320)]
- [[ICLR](https://arxiv.org/pdf/2007.13242.pdf)] WrapNet: Neural Net Inference with Ultra-Low-Resolution Arithmetic
- [[ICLR](https://arxiv.org/abs/2006.10518)] Improving Post Training Neural Quantization: Layer-wise Calibration and Integer Programming [[code](https://github.com/itayhubara/CalibTIP)] [![GitHub stars](https://img.shields.io/github/stars/itayhubara/CalibTIP?style=social)](https://github.com/itayhubara/CalibTIP)
- [[CVPR](https://arxiv.org/abs/2103.01049)] Diversifying Sample Generation for Accurate Data-Free Quantization
- [[CVPR](https://arxiv.org/abs/2012.15823)] Binary Graph Neural Networks [[code](https://github.com/mbahri/binary_gnn)] [![GitHub stars](https://img.shields.io/github/stars/mbahri/binary_gnn?style=social)](https://github.com/mbahri/binary_gnn)
- [[CVPR](https://arxiv.org/abs/2103.07156)] Learnable Companding Quantization for Accurate Low-bit Neural Networks
- [[CVPR](https://arxiv.org/abs/2104.00903)] Network Quantization with Element-wise Gradient Scaling [[code](https://github.com/cvlab-yonsei/EWGS)] [![GitHub stars](https://img.shields.io/github/stars/cvlab-yonsei/EWGS?style=social)](https://github.com/cvlab-yonsei/EWGS)
- [[CVPR](https://arxiv.org/abs/2010.15703)] Permute, Quantize, and Fine-tune: Efficient Compression of Neural Networks [[code](https://github.com/uber-research/permute-quantize-finetune)] [![GitHub stars](https://img.shields.io/github/stars/uber-research/permute-quantize-finetune?style=social)](https://github.com/uber-research/permute-quantize-finetune)
- [[CVPR](http://openaccess.thecvf.com/content/CVPR2021/html/Shen_S2-BNN_Bridging_the_Gap_Between_Self-Supervised_Real_and_1-Bit_Neural_CVPR_2021_paper.html)] S2-bnn: Bridging the gap between self-supervised real and 1-bit neural networks via guided distribution calibration [[code](https://github.com/szq0214/S2-BNN)] [![GitHub stars](https://img.shields.io/github/stars/szq0214/S2-BNN?style=social)](https://github.com/szq0214/S2-BNN)
- [[CVPR](https://arxiv.org/abs/2103.15263)] Zero-shot Adversarial Quantization [[code](https://github.com/FLHonker/ZAQ-code)] [![GitHub stars](https://img.shields.io/github/stars/FLHonker/ZAQ-code?style=social)](https://github.com/FLHonker/ZAQ-code)
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2021/papers/Oh_Automated_Log-Scale_Quantization_for_Low-Cost_Deep_Neural_Networks_CVPR_2021_paper.pdf)] Automated Log-Scale Quantization for Low-Cost Deep Neural Networks
- [[CVPR](https://openaccess.thecvf.com/content/CVPR2021/papers/Kryzhanovskiy_QPP_Real-Time_Quantization_Parameter_Prediction_for_Deep_Neural_Networks_CVPR_2021_paper.pdf)] QPP: Real-Time Quantization Parameter Prediction for Deep Neural Networks
- [[ICML](http://proceedings.mlr.press/v139/liu21t/liu21t.pdf)] How Do Adam and Training Strategies Help BNNs Optimization? [[code](https://github.com/liuzechun/AdamBNN)] [![GitHub stars](https://img.shields.io/github/stars/liuzechun/AdamBNN?style=social)](https://github.com/liuzechun/AdamBNN)
- [[ICML](https://proceedings.mlr.press/v139/chen21z.html)] ActNN: Reducing Training Memory Footprint via 2-Bit Activation Compressed Training [[code](https://github.com/ucbrise/actnn)] [![GitHub stars](https://img.shields.io/github/stars/ucbrise/actnn?style=social)](https://github.com/ucbrise/actnn)
- [[ICML](https://proceedings.mlr.press/v139/fu21d.html)] Auto-NBA: Efficient and Effective Search Over the Joint Space of Networks, Bitwidths, and Accelerators [[code](https://github.com/RICE-EIC/Auto-NBA)] [![GitHub stars](https://img.shields.io/github/stars/RICE-EIC/Auto-NBA?style=social)](https://github.com/RICE-EIC/Auto-NBA)
- [[ICML](https://proceedings.mlr.press/v139/zhang21r.html)] Differentiable Dynamic Quantization with Mixed Precision and Adaptive Resolution
- [[ICML](https://proceedings.mlr.press/v139/yao21a.html)] HAWQ-V3: Dyadic Neural Network Quantization [[code](https://github.com/Zhen-Dong/HAWQ)] [![GitHub stars](https://img.shields.io/github/stars/Zhen-Dong/HAWQ?style=social)](https://github.com/Zhen-Dong/HAWQ)
- [[ICML](https://proceedings.mlr.press/v139/kim21d.html)] I-BERT: Integer-only BERT Quantization [[code](https://github.com/kssteven418/I-BERT)] [![GitHub stars](https://img.shields.io/github/stars/kssteven418/I-BERT?style=social)](https://github.com/kssteven418/I-BERT)
- [[ICML](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf)] Accurate Post Training Quantization With Small Calibration Sets
- [[ACL Findings](https://aclanthology.org/2021.findings-acl.363)] On the Distribution, Sparsity, and Inference-time Quantization of Attention Values in Transformers
- [[ICCV](https://openaccess.thecvf.com/content/ICCV2021/html/Li_MixMix_All_You_Need_for_Data-Free_Compression_Are_Feature_and_ICCV_2021_paper.html)] MixMix: All You Need for Data-Free Compression Are Feature and Data Mixing
- [[ACM MM](https://arxiv.org/abs/2011.14265)] Fully Quantized Image Super-Resolution Networks [[code](https://github.com/billhhh/FQSR)] [![GitHub stars](https://img.shields.io/github/stars/billhhh/FQSR?style=social)](https://github.com/billhhh/FQSR)
- [[ACM MM](https://dl.acm.org/doi/10.1145/3474085.3475224)] VQMG: Hierarchical Vector Quantised and Multi-hops Graph Reasoning for Explicit Representation Learning
- [[NeurIPS](https://openreview.net/forum?id=YygA0yppTR)] A Winning Hand: Compressing Deep Networks Can Improve Out-of-Distribution Robustness [[code](https://github.com/chrundle/biprop)] [![GitHub stars](https://img.shields.io/github/stars/chrundle/biprop?style=social)](https://github.com/chrundle/biprop)
- [[NeurIPS](https://openreview.net/forum?id=Z_J5bCb4Rra)] Divergence Frontiers for Generative Models: Sample Complexity, Quantization Effects, and Frontier Integrals
- [[NeurIPS](https://openreview.net/forum?id=9TX5OsKJvm)] Post-Training Quantization for Vision Transformer
- [[NeurIPS](https://openreview.net/forum?id=qe9z54E_cqE)] Post-Training Sparsity-Aware Quantization [[code](https://github.com/gilshm/sparq)] [![GitHub stars](https://img.shields.io/github/stars/gilshm/sparq?style=social)](https://github.com/gilshm/sparq)
- [[NeurIPS](https://openreview.net/forum?id=ejo1_Weiart)] Qimera: Data-free Quantization with Synthetic Boundary Supporting Samples [[code](https://github.com/iamkanghyunchoi/qimera)] [![GitHub stars](https://img.shields.io/github/stars/iamkanghyunchoi/qimera?style=social)](https://github.com/iamkanghyunchoi/qimera)
- [[NeurIPS](https://openreview.net/forum?id=0kCxbBQknN)] Qu-ANTI-zation: Exploiting Quantization Artifacts for Achieving Adversarial Outcomes
- [[NeurIPS](https://openreview.net/forum?id=EO-CQzgcIxd)] VQ-GNN: A Universal Framework to Scale up Graph Neural Networks using Vector Quantization
- [[NeurIPS](https://arxiv.org/abs/2105.08952)] BatchQuant: Quantized-for-all Architecture Search with Robust Quantizer
- [[NeurIPS Datasets and Benchmarks](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/c20ad4d76fe97759aa27a0c99bff6710-Abstract-round1.html)] MQBench: Towards Reproducible and Deployable Model Quantization Benchmark [[code](https://github.com/ModelTC/MQBench)] [![GitHub stars](https://img.shields.io/github/stars/ModelTC/MQBench?style=social)](https://github.com/ModelTC/MQBench)
- [[arXiv](http://arxiv.org/abs/2103.13630)] A Survey of Quantization Methods for Efficient Neural Network Inference
- [[arXiv](https://arxiv.org/pdf/2106.08295.pdf)] A White Paper on Neural Network Quantization
- [[arXiv](https://arxiv.org/abs/1911.07346)] Any-Precision Deep Neural Networks [[code](https://github.com/SHI-Labs/Any-Precision-DNNs)] [![GitHub stars](https://img.shields.io/github/stars/SHI-Labs/Any-Precision-DNNs?style=social)](https://github.com/SHI-Labs/Any-Precision-DNNs)
- [[arXiv](http://arxiv.org/abs/2103.12369)] ReCU: Reviving the Dead Weights in Binary Neural Networks [[code](https://github.com/z-hXu/ReCU)] [![GitHub stars](https://img.shields.io/github/stars/z-hXu/ReCU?style=social)](https://github.com/z-hXu/ReCU)

### 2020

- [[AAAI](https://aaai.org/ojs/index.php/AAAI/article/view/6035)] HLHLp: Quantized Neural Networks Training for Reaching Flat Minima in Loss Surface
- [[AAAI](https://arxiv.org/abs/1909.05840)] Q-BERT: Hessian Based Ultra Low Precision Quantization of BERT
- [[AAAI](https://aaai.org/ojs/index.php/AAAI/article/view/6900)] Sparsity-Inducing Binarized Neural Networks
- [[AAAI](https://aaai.org/ojs/index.php/AAAI/article/view/6134)] Towards Accurate Low Bit-Width Quantization with Multiple Phase Adaptations
- [[MLSys](https://proceedings.mlsys.org/paper_files/paper/2020/hash/521437c574a2bb7fcc20b222700b4181-Abstract.html)] Riptide: Fast End-to-End Binarized Neural Networks [[Paper](https://ubicomplab.cs.washington.edu/pdfs/riptide.pdf)] [[code](https://github.com/jwfromm/Riptide)] [![GitHub stars](https://img.shields.io/github/stars/jwfromm/Riptide?style=social)](https://github.com/jwfromm/Riptide)
- [[WACV](https://openaccess.thecvf.com/content_WACV_2020/papers/Phan_MoBiNet_A_Mobile_Binary_Network_for_Image_Classification_WACV_2020_paper.pdf)] MoBiNet: A Mobile Binary Network for Image Classification
- [[ISQED](https://ieeexplore.ieee.org/document/9136977)] BNN Pruning: Pruning Binary Neural Network Guided by Weight Flipping Frequency [[code](https://github.com/PSCLab-ASU/BNNPruning)] [![GitHub stars](https://img.shields.io/github/stars/PSCLab-ASU/BNNPruning?style=social)](https://github.com/PSCLab-ASU/BNNPruning)
- [[COOL CHIPS](https://ieeexplore.ieee.org/document/9097642/)] A Novel In-DRAM Accelerator Architecture for Binary Neural Network
- [[DATE](https://ieeexplore.ieee.org/document/9116220)] BNNsplit: Binarized Neural Networks for embedded distributed FPGA-based computing systems
- [[DATE](https://ieeexplore.ieee.org/abstract/document/9116308)] OrthrusPE: Runtime Reconfigurable Processing Elements for Binary Neural Networks
- [[DATE](https://arxiv.org/abs/1912.04050)] PhoneBit: Efficient GPU-Accelerated Binary Neural Network Inference Engine for Mobile Phones
- [[ICLR](https://arxiv.org/abs/2002.06517)] BinaryDuo: Reducing Gradient Mismatch in Binary Activation Network by Coupling Binary Activations [[code](https://github.com/Hyungjun-K1m/BinaryDuo)] [![GitHub stars](https://img.shields.io/github/stars/Hyungjun-K1m/BinaryDuo?style=social)](https://github.com/Hyungjun-K1m/BinaryDuo)
- [[ICLR](https://openreview.net/pdf?id=XKeyCSUWusK)] DMS: Differentiable Dimension Search for Binary Neural Networks
- [[ICLR](https://arxiv.org/abs/1902.08153)] Learned Step Size Quantization
- [[ICLR](https://openreview.net/forum?id=Hyx0slrFvH)] Mixed Precision DNNs: All You Need is a Good Parametrization [[code](https://github.com/sony/ai-research-code/tree/master/mixed-precision-dnns)] [![GitHub stars](https://img.shields.io/github/stars/sony/ai-research-code?style=social)](https://github.com/sony/ai-research-code)
- [[ICLR](https://openreview.net/pdf?id=BJg4NgBKvH)] Training Binary Neural Networks with Real-to-Binary Convolutions
- [[ICASSP](https://ieeexplore.ieee.org/document/9054599)] Balanced Binary Neural Networks with Gated Residual
- [[ICET](https://ieeexplore.ieee.org/document/9119704)] An Energy-Efficient Bagged Binary Neural Network Accelerator
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2020/papers/Qin_Forward_and_Backward_Information_Retention_for_Accurate_Binary_Neural_Networks_CVPR_2020_paper.pdf)] Forward and Backward Information Retention for Accurate Binary Neural Networks [[code](https://github.com/htqin/IR-Net)] [![GitHub stars](https://img.shields.io/github/stars/htqin/IR-Net?style=social)](https://github.com/htqin/IR-Net)
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_APQ_Joint_Search_for_Network_Architecture_Pruning_and_Quantization_Policy_CVPR_2020_paper.pdf)] APQ: Joint Search for Network Architecture, Pruning and Quantization Policy [[code](https://github.com/mit-han-lab/apq)] [![GitHub stars](https://img.shields.io/github/stars/mit-han-lab/apq?style=social)](https://github.com/mit-han-lab/apq)
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_BiDet_An_Efficient_Binarized_Object_Detector_CVPR_2020_paper.pdf)] BiDet: An Efficient Binarized Object Detector. [[code](https://github.com/ZiweiWangTHU/BiDet)] [![GitHub stars](https://img.shields.io/github/stars/ZiweiWangTHU/BiDet?style=social)](https://github.com/ZiweiWangTHU/BiDet)
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhang_Fixed-Point_Back-Propagation_Training_CVPR_2020_paper.pdf)] Fixed-Point Back-Propagation Training
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wu_Rotation_Consistent_Margin_Loss_for_Efficient_Low-Bit_Face_Recognition_CVPR_2020_paper.pdf)] Rotation Consistent Margin Loss for Efficient Low-Bit Face Recognition
- [[CVPR](https://arxiv.org/abs/2001.00281)] ZeroQ: A Novel Zero Shot Quantization Framework [[code](https://github.com/amirgholami/ZeroQ)] [![GitHub stars](https://img.shields.io/github/stars/amirgholami/ZeroQ?style=social)](https://github.com/amirgholami/ZeroQ)
- [[CVPR](https://arxiv.org/abs/1912.09666)] AdaBits: Neural Network Quantization With Adaptive Bit-Widths [[code](https://github.com/deJQK/AdaBits)] [![GitHub stars](https://img.shields.io/github/stars/deJQK/AdaBits?style=social)](https://github.com/deJQK/AdaBits)
- [[CVPR](https://arxiv.org/abs/1912.08883)] Adaptive Loss-aware Quantization for Multi-bit Networks [[code](https://github.com/zqu1992/ALQ)] [![GitHub stars](https://img.shields.io/github/stars/zqu1992/ALQ?style=social)](https://github.com/zqu1992/ALQ)
- [[CVPR Workshops](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w40/Yu_Low-Bit_Quantization_Needs_Good_Distribution_CVPRW_2020_paper.pdf)] Low-Bit Quantization Needs Good Distribution
- [[ACL](https://www.aclweb.org/anthology/2020.sustainlp-1.4.pdf)] End to End Binarized Neural Networks for Text Classification
- [[ICML](https://arxiv.org/abs/1908.10396)] Accelerating Large-Scale Inference with Anisotropic Vector Quantization
- [[ICML](https://arxiv.org/abs/2004.09576)] LSQ+: Improving low-bit quantization through learnable offsets and better initialization
- [[ICML](https://proceedings.icml.cc/static/paper_files/icml/2020/181-Paper.pdf)] Training Binary Neural Networks through Learning with Noisy Supervision
- [[ICML](https://arxiv.org/abs/2004.10568)] Up or Down? Adaptive Rounding for Post-Training Quantization
- [[ECCV](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123700562.pdf)] PAMS: Quantized Super-Resolution via Parameterized Max Scale [[code](https://github.com/colorjam/PAMS)] [![GitHub stars](https://img.shields.io/github/stars/colorjam/PAMS?style=social)](https://github.com/colorjam/PAMS)
- [[ECCV](http://arxiv.org/abs/2003.01711)] BATS: Binary ArchitecTure Search
- [[ECCV](https://arxiv.org/abs/2007.10463)] Differentiable Joint Pruning and Quantization for Hardware Efficiency
- [[ECCV](https://arxiv.org/abs/2003.03603)] Generative Low-bitwidth Data Free Quantization [[code](https://github.com/xushoukai/GDFQ)] [![GitHub stars](https://img.shields.io/github/stars/xushoukai/GDFQ?style=social)](https://github.com/xushoukai/GDFQ)
- [[ECCV](https://arxiv.org/abs/2002.06963)] Learning Architectures for Binary Networks [[code](https://github.com/gistvision/bnas)] [![GitHub stars](https://img.shields.io/github/stars/gistvision/bnas?style=social)](https://github.com/gistvision/bnas)
- [[ECCV](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123510426.pdf)] PROFIT: A Novel Training Method for sub-4-bit MobileNet Models
- [[ECCV](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480222.pdf)] ProxyBNN: Learning Binarized Neural Networks via Proxy Matrices
- [[ECCV](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123590137.pdf)] ReActNet: Towards Precise Binary Neural Network with Generalized Activation Functions [[code](https://github.com/liuzechun/ReActNet)] [![GitHub stars](https://img.shields.io/github/stars/liuzechun/ReActNet?style=social)](https://github.com/liuzechun/ReActNet)
- [[ECCV](https://arxiv.org/abs/2007.09952)] HMQ: Hardware Friendly Mixed Precision Quantization Block for CNNs [[code](https://github.com/sony-si/ai-research)] [![GitHub stars](https://img.shields.io/github/stars/sony-si/ai-research?style=social)](https://github.com/sony-si/ai-research)
- [[ECAI](https://doi.org/10.3233/FAIA200286)] Towards Lossless Binary Convolutional Neural Networks Using Piecewise Approximation [[Paper](https://www.researchgate.net/publication/343568789_Towards_Lossless_Binary_Convolutional_Neural_Networks_Using_Piecewise_Approximation)]
- [[ISCAS](https://arxiv.org/pdf/2004.08914.pdf)] MuBiNN: Multi-Level Binarized Recurrent Neural Network for EEG Signal Classification
- [[MICRO](http://arxiv.org/abs/2005.03842)] GOBO: Quantizing Attention-Based NLP Models for Low Latency and Energy Efficient Inference
- [[EMNLP](https://arxiv.org/abs/1910.10485)] Fully Quantized Transformer for Machine Translation
- [[EMNLP](https://arxiv.org/abs/2009.12812)] TernaryBERT: Distillation-aware Ultra-low Bit BERT [[code](https://github.com/huawei-noah/Pretrained-Language-Model)] [![GitHub stars](https://img.shields.io/github/stars/huawei-noah/Pretrained-Language-Model?style=social)](https://github.com/huawei-noah/Pretrained-Language-Model)
- [[NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/20b5e1cf8694af7a3c1ba4a87f073021-Abstract.html)] Adaptive Gradient Quantization for Data-Parallel SGD [[code](https://github.com/tabrizian/learning-to-quantize)] [![GitHub stars](https://img.shields.io/github/stars/tabrizian/learning-to-quantize?style=social)](https://github.com/tabrizian/learning-to-quantize)
- [[NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/3f13cf4ddf6fc50c0d39a1d5aeb57dd8-Abstract.html)] Bayesian Bits: Unifying Quantization and Pruning
- [[NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/1385974ed5904a438616ff7bdb3f7439-Abstract.html)] Efficient Exact Verification of Binarized Neural Networks [[code](https://github.com/jia-kai/eevbnn)] [![GitHub stars](https://img.shields.io/github/stars/jia-kai/eevbnn?style=social)](https://github.com/jia-kai/eevbnn)
- [[NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/0e230b1a582d76526b7ad7fc62ae937d-Abstract.html)] FleXOR: Trainable Fractional Quantization
- [[NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/d77c703536718b95308130ff2e5cf9ee-Abstract.html)] HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks [[code](https://github.com/Zhen-Dong/HAWQ)] [![GitHub stars](https://img.shields.io/github/stars/Zhen-Dong/HAWQ?style=social)](https://github.com/Zhen-Dong/HAWQ)
- [[NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/96fca94df72984fc97ee5095410d4dec-Abstract.html)] Path Sample-Analytic Gradient Estimators for Stochastic Binary Networks [[code](https://github.com/shekhovt/PSA-Neurips2020)] [![GitHub stars](https://img.shields.io/github/stars/shekhovt/PSA-Neurips2020?style=social)](https://github.com/shekhovt/PSA-Neurips2020)
- [[NeurIPS](http://arxiv.org/abs/2005.11035)] Position-based Scaled Gradient for Model Quantization and Pruning [[code](https://github.com/Jangho-Kim/PSG-pytorch)] [![GitHub stars](https://img.shields.io/github/stars/Jangho-Kim/PSG-pytorch?style=social)](https://github.com/Jangho-Kim/PSG-pytorch)
- [[NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/3948ead63a9f2944218de038d8934305-Abstract.html)] Robust Quantization: One Model to Rule Them All
- [[NeurIPS](https://papers.nips.cc/paper/2020/file/53c5b2affa12eed84dfec9bfd83550b1-Paper.pdf)] Rotated Binary Neural Network [[code](https://github.com/lmbxmu/RBNN)] [![GitHub stars](https://img.shields.io/github/stars/lmbxmu/RBNN?style=social)](https://github.com/lmbxmu/RBNN)
- [[NeurIPS](https://proceedings.neurips.cc/paper/2020/file/2a084e55c87b1ebcdaad1f62fdbbac8e-Paper.pdf)] Searching for Low-Bit Weights in Quantized Neural Networks [[code](https://github.com/zhaohui-yang/Binary-Neural-Networks/tree/main/SLB)] [![GitHub stars](https://img.shields.io/github/stars/zhaohui-yang/Binary-Neural-Networks?style=social)](https://github.com/zhaohui-yang/Binary-Neural-Networks)
- [[NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/92049debbe566ca5782a3045cf300a3c-Abstract.html)] Universally Quantized Neural Compression
- [[IJCAI](https://arxiv.org/pdf/2005.00057.pdf)] CP-NAS: Child-Parent Neural Architecture Search for Binary Neural Networks
- [[IJCAI](https://www.ijcai.org/proceedings/2020/292)] Direct Quantization for Training Highly Accurate Low Bit-width Deep Neural Networks
- [[IJCAI](https://www.ijcai.org/proceedings/2020/288)] Fully Nested Neural Network for Adaptive Compression and Quantization
- [[IJCAI](https://www.ijcai.org/proceedings/2020/121)] Overflow Aware Quantization: Accelerating Neural Network Inference by Low-bit Multiply-Accumulate Operations
- [[IJCAI](https://www.ijcai.org/proceedings/2020/318)] Soft Threshold Ternary Networks
- [[IJCAI](https://www.ijcai.org/Proceedings/2020/0520.pdf)] Towards Fully 8-bit Integer Inference for the Transformer Model
- [[IEEE Access](https://ieeexplore.ieee.org/document/9091590/)] An Energy-Efficient and High Throughput in-Memory Computing Bit-Cell With Excellent Robustness Under Process Variations for Binary Neural Network
- [[IEEE TCS.I](https://arxiv.org/pdf/2003.12558.pdf)] IMAC: In-Memory Multi-Bit Multiplication and ACcumulation in 6T SRAM Array
- [[IEEE TCS.II](https://ieeexplore.ieee.org/document/9144282/)] A Resource-Efficient Inference Accelerator for Binary Convolutional Neural Networks
- [[IEEE Trans. Electron Devices](https://ieeexplore.ieee.org/document/9112690)] Design of High Robustness BNN Inference Accelerator Based on Binary Memristors
- [[IEEE Trans. Magn](https://arxiv.org/abs/2003.05132)] SIMBA: A Skyrmionic In-Memory Binary Neural Network Accelerator
- [[IJCV](https://arxiv.org/abs/2009.04247)] Binarized Neural Architecture Search for Efficient Object Recognition
- [[MLST](https://arxiv.org/abs/2003.06308)] Compressing deep neural networks on FPGAs to binary and ternary precision with HLS4ML
- [[NN](https://www.sciencedirect.com/science/article/abs/pii/S0893608019304290?via%3Dihub)] Training high-performance and large-scale deep neural networks with full 8-bit integers
- [[Neurocomputing](https://www.sciencedirect.com/science/article/abs/pii/S0925231219314274)] Eye localization based on weight binarization cascade convolution neural network
- [[PR](https://arxiv.org/abs/2004.03333)] Binary neural networks: A survey
- [[PR Letters](https://arxiv.org/abs/2008.01438)] Controlling information capacity of binary neural network
- [[TPAMI](https://ieeexplore.ieee.org/document/8573867/)] Deep Neural Network Compression by In-Parallel Pruning-Quantization
- [[TPAMI](https://ieeexplore.ieee.org/document/8444745/)] Hierarchical Binary CNNs for Landmark Localization with Limited Resources [[code](https://www.adrianbulat.com/binary-cnn-landmarks)]
- [[TPAMI](https://ieeexplore.ieee.org/document/8674614/)] Towards Efficient U-Nets: A Coupled and Quantized Approach
- [[TVLSI](https://arxiv.org/pdf/2003.02628.pdf)] Phoenix: A Low-Precision Floating-Point Quantization Oriented Architecture for Convolutional Neural Networks
- [[arXiv](https://arxiv.org/pdf/2002.10778.pdf)] Training Binary Neural Networks using the Bayesian Learning Rule
- [[arXiv](https://arxiv.org/abs/2006.16578)] Accelerating Binarized Neural Networks via Bit-Tensor-Cores in Turing GPUs [[code](https://github.com/pnnl/TCBNN)] [![GitHub stars](https://img.shields.io/github/stars/pnnl/TCBNN?style=social)](https://github.com/pnnl/TCBNN)
- [[arXiv](https://arxiv.org/pdf/2004.11147.pdf)] Binarized Graph Neural Network
- [[arXiv](https://arxiv.org/abs/2012.15701)] BinaryBERT: Pushing the Limit of BERT Quantization [[code](https://github.com/huawei-noah/Pretrained-Language-Model)] [![GitHub stars](https://img.shields.io/github/stars/huawei-noah/Pretrained-Language-Model?style=social)](https://github.com/huawei-noah/Pretrained-Language-Model)
- [[arXiv](https://arxiv.org/pdf/2007.05223.pdf)] Distillation Guided Residual Learning for Binary Convolutional Neural Networks
- [[arXiv](https://arxiv.org/pdf/1909.09139.pdf)] How Does Batch Normalization Help Binary Training?
- [[arXiv](https://arxiv.org/abs/2001.05936)] MeliusNet: Can Binary Neural Networks Achieve MobileNet-level Accuracy? [[code](https://github.com/hpi-xnor/BMXNet-v2)] [![GitHub stars](https://img.shields.io/github/stars/hpi-xnor/BMXNet-v2?style=social)](https://github.com/hpi-xnor/BMXNet-v2)
- [[arXiv](https://arxiv.org/pdf/2001.01091.pdf)] RPR: Random Partition Relaxation for Training; Binary and Ternary Weight Neural Networks
- [[arXiv](https://arxiv.org/abs/2006.07522)] Understanding Learning Dynamics of Binary Neural Networks via Information Bottleneck

### 2019

- [[AAAI](https://www.aaai.org/ojs/index.php/AAAI/article/view/4273/4151)] Efficient Quantization for Neural Networks with Binary Weights and Low Bitwidth Activations
- [[AAAI](https://www.aaai.org/ojs/index.php/AAAI/article/view/4848/4721)] Projection Convolutional Neural Networks for 1-bit CNNs via Discrete Back Propagation
- [[FPGA](https://arxiv.org/abs/1810.02068)] Towards Fast and Energy-Efficient Binarized Neural Network Inference on FPGA
- [[ICLR](https://openreview.net/pdf?id=rJfUCoR5KX)] An Empirical study of Binary Neural Networks' Optimisation
- [[ICLR](https://openreview.net/pdf?id=HyzMyhCcK7)] ProxQuant: Quantized Neural Networks via Proximal Operators [[code](https://github.com/allenbai01/ProxQuant)] [![GitHub stars](https://img.shields.io/github/stars/allenbai01/ProxQuant?style=social)](https://github.com/allenbai01/ProxQuant)
- [[GLSVLSI](https://dl.acm.org/doi/pdf/10.1145/3299874.3318034)] Binarized Depthwise Separable Neural Network for Object Tracking in FPGA
- [[ICML](https://arxiv.org/abs/1906.00532v2)] Efficient 8-Bit Quantization of Transformer Neural Machine Language Translation Model
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2019/papers/Xu_A_MainSubsidiary_Network_Framework_for_Simplifying_Binary_Neural_Networks_CVPR_2019_paper.pdf)] A Main/Subsidiary Network Framework for Simplifying Binary Neural Network
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2019/papers/Zhu_Binary_Ensemble_Neural_Network_More_Bits_per_Network_or_More_CVPR_2019_paper.pdf)] Binary Ensemble Neural Network: More Bits per Network or More Networks per Bit?
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2019/papers/Liu_Circulant_Binary_Convolutional_Networks_Enhancing_the_Performance_of_1-Bit_DCNNs_CVPR_2019_paper.pdf)] Circulant Binary Convolutional Networks: Enhancing the Performance of 1-bit DCNNs with Circulant Back Propagation
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2019/papers/Li_Fully_Quantized_Network_for_Object_Detection_CVPR_2019_paper.pdf)] Fully Quantized Network for Object Detection
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.pdf)] HAQ: Hardware-Aware Automated Quantization with Mixed Precision [[code](https://github.com/mit-han-lab/haq)] [![GitHub stars](https://img.shields.io/github/stars/mit-han-lab/haq?style=social)](https://github.com/mit-han-lab/haq)
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wang_Learning_Channel-Wise_Interactions_for_Binary_Convolutional_Neural_Networks_CVPR_2019_paper.pdf)] Learning Channel-Wise Interactions for Binary Convolutional Neural Networks
- [[CVPR](https://arxiv.org/abs/1808.05779)] Learning to Quantize Deep Networks by Optimizing Quantization Intervals with Task Loss
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2019/papers/Yang_Quantization_Networks_CVPR_2019_paper.pdf)] Quantization Networks [[code](https://github.com/aliyun/alibabacloud-quantization-networks)] [![GitHub stars](https://img.shields.io/github/stars/aliyun/alibabacloud-quantization-networks?style=social)](https://github.com/aliyun/alibabacloud-quantization-networks)
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2019/papers/Ding_Regularizing_Activation_Distribution_for_Training_Binarized_Deep_Networks_CVPR_2019_paper.pdf)] Regularizing Activation Distribution for Training Binarized Deep Networks
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cao_SeerNet_Predicting_Convolutional_Neural_Network_Feature-Map_Sparsity_Through_Low-Bit_Quantization_CVPR_2019_paper.pdf)] SeerNet: Predicting Convolutional Neural Network Feature-Map Sparsity Through Low-Bit Quantization
- [[CVPR](https://openaccess.thecvf.com/content_CVPR_2019/papers/Zhuang_Structured_Binary_Neural_Networks_for_Accurate_Image_Classification_and_Semantic_CVPR_2019_paper.pdf)] Structured Binary Neural Networks for Accurate Image Classification and Semantic Segmentation
- [[IJCAI](https://www.ijcai.org/Proceedings/2019/0667.pdf)] Binarized Collaborative Filtering with Distilling Graph Convolutional Network
- [[IJCAI](https://see.xidian.edu.cn/faculty/chdeng/Welcome%20to%20Cheng%20Deng's%20Homepage_files/Papers/Conference/IJCAI2019_Feng.pdf)] Binarized Neural Networks for Resource-Efficient Hashing with Minimizing Quantization Loss
- [[BMVC](https://arxiv.org/abs/1909.11366)] Accurate and Compact Convolutional Neural Networks with Trained Binarization
- [[BMVC](https://arxiv.org/abs/1909.13863)] XNOR-Net++: Improved Binary Neural Networks
- [[ICIP](https://ieeexplore.ieee.org/document/8802610)] Training Accurate Binary Neural Networks from Scratch [[code](https://github.com/hpi-xnor/BMXNet-v2)] [![GitHub stars](https://img.shields.io/github/stars/hpi-xnor/BMXNet-v2?style=social)](https://github.com/hpi-xnor/BMXNet-v2)
- [[ISOCC](https://ieeexplore.ieee.org/document/9027649)] Dual Path Binary Neural Network
- [[VLSI-SoC](https://ieeexplore.ieee.org/document/8920343/)] A Product Engine for Energy-Efficient Execution of Binary Neural Networks Using Resistive Memories
- [[RoEduNet](https://ieeexplore.ieee.org/document/8909493/)] PXNOR: Perturbative Binary Neural Network [[code](https://github.com/Apfelin/PXNOR)] [![GitHub stars](https://img.shields.io/github/stars/Apfelin/PXNOR?style=social)](https://github.com/Apfelin/PXNOR)
- [[ICUS](https://ieeexplore.ieee.org/document/8996039/)] Balanced Circulant Binary Convolutional Networks
- [[SiPS](https://arxiv.org/abs/1909.01688)] Knowledge distillation for optimization of quantized deep neural networks
- [[ICCV](https://arxiv.org/pdf/1908.06314.pdf)] Bayesian optimized 1-bit cnns
- [[ICCV](https://openaccess.thecvf.com/content_ICCV_2019/html/Nagel_Data-Free_Quantization_Through_Weight_Equalization_and_Bias_Correction_ICCV_2019_paper.html)] Data-Free Quantization Through Weight Equalization and Bias Correction [[code](https://github.com/jakc4103/DFQ)] [![GitHub stars](https://img.shields.io/github/stars/jakc4103/DFQ?style=social)](https://github.com/jakc4103/DFQ)
- [[ICCV](https://arxiv.org/abs/1908.05033)] Differentiable Soft Quantization: Bridging Full-Precision and Low-Bit Neural Networks
- [[ICCV](https://arxiv.org/abs/1901.01928)] DSConv: Efficient Convolution Operator
- [[ICCV](https://openaccess.thecvf.com/content_ICCV_2019/html/Dong_HAWQ_Hessian_AWare_Quantization_of_Neural_Networks_With_Mixed-Precision_ICCV_2019_paper.html)] HAWQ: Hessian AWare Quantization of Neural Networks With Mixed-Precision [[code](https://github.com/Zhen-Dong/HAWQ)] [![GitHub stars](https://img.shields.io/github/stars/Zhen-Dong/HAWQ?style=social)](https://github.com/Zhen-Dong/HAWQ)
- [[ICCV Workshops](https://openaccess.thecvf.com/content_ICCVW_2019/papers/NeurArch/Shen_Searching_for_Accurate_Binary_Neural_Architectures_ICCVW_2019_paper.pdf)] Searching for Accurate Binary Neural Architectures
- [[APCCAS](https://ieeexplore.ieee.org/document/8953134/)] Using Neuroevolved Binary Neural Networks to solve reinforcement learning environments [[code](https://github.com/rval735/BiSUNA)] [![GitHub stars](https://img.shields.io/github/stars/rval735/BiSUNA?style=social)](https://github.com/rval735/BiSUNA)
- [[NeurIPS](https://papers.nips.cc/paper/2019/file/9ca8c9b0996bbf05ae7753d34667a6fd-Paper.pdf)] Latent Weights Do Not Exist: Rethinking Binarized Neural Network Optimization [[code](https://github.com/plumerai/rethinking-bnn-optimization)] [![GitHub stars](https://img.shields.io/github/stars/plumerai/rethinking-bnn-optimization?style=social)](https://github.com/plumerai/rethinking-bnn-optimization)
- [[NeurIPS](https://csyhhu.github.io/data/MetaQuant.pdf)] MetaQuant: Learning to Quantize by Learning to Penetrate Non-differentiable Quantization [[code](https://github.com/csyhhu/MetaQuant)] [![GitHub stars](https://img.shields.io/github/stars/csyhhu/MetaQuant?style=social)](https://github.com/csyhhu/MetaQuant)
- [[NeurIPS](https://arxiv.org/abs/1902.03538)] Model Compression with Adversarial Robustness: A Unified Optimization Framework
- [[NeurIPS](https://openreview.net/pdf?id=rJgB34rx8r)] Normalization Helps Training of Quantized LSTM
- [[NeurIPS Workshops](https://www.emc2-ai.org/assets/docs/neurips-19/emc2-neurips19-paper-36.pdf)] Fully Quantized Transformer for Improved Translation
- [[NeurIPS Workshops](https://www.emc2-ai.org/assets/docs/neurips-19/emc2-neurips19-paper-31.pdf)] Q8BERT: Quantized 8Bit BERT
- [[NeurIPS Workshops](https://arxiv.org/abs/1812.11800)] Regularized Binary Network Training
- [[MDPI Electronics](https://doi.org/10.3390/electronics8060661)] A Review of Binarized Neural Networks
- [[IEEE J. Emerg. Sel. Topics Circuits Syst.](https://ieeexplore.ieee.org/document/8668446/)] Hyperdrive: A Multi-Chip Systolically Scalable Binary-Weight CNN Inference Engine
- [[IEEE J. Solid-State Circuits](https://ieeexplore.ieee.org/document/8581485)] An Energy-Efficient Reconfigurable Processor for Binary-and Ternary-Weight Neural Networks With Flexible Data Bit Width
- [[IEEE JETC](https://arxiv.org/pdf/1807.07928.pdf)] Eyeriss v2: A Flexible Accelerator for Emerging Deep Neural Networks on Mobile Devices
- [[IEEE TCS.I](https://ieeexplore.ieee.org/abstract/document/8643565)] Recursive Binary Neural Network Training Model for Efficient Usage of On-Chip Memory
- [[IEEE TCS.I](https://arxiv.org/pdf/1807.00343.pdf)] Xcel-RAM: Accelerating Binary Neural Networks in High-Throughput SRAM Compute Arrays
- [[TMM](https://arxiv.org/pdf/1712.02956.pdf)] Compact Hash Code Learning With Binary Deep Neural Network
- [[TMM](https://arxiv.org/abs/1708.05127)] Deep Binary Reconstruction for Cross-Modal Hashing
- [[paper](https://openreview.net/pdf?id=SJfHg2A5tQ)] BNN+: Improved Binary Network Training
- [[arXiv](https://arxiv.org/pdf/1906.08637.pdf)] Back to Simplicity: How to Train Accurate BNNs from Scratch? [[code](https://github.com/hpi-xnor/BMXNet-v2)] [![GitHub stars](https://img.shields.io/github/stars/hpi-xnor/BMXNet-v2?style=social)](https://github.com/hpi-xnor/BMXNet-v2)
- [[arXiv](https://arxiv.org/abs/1911.10862)] Binarized Neural Architecture Search
- [[arXiv](http://arxiv.org/abs/1904.05868)] Improved training of binary networks for human pose estimation and image recognition
- [[arXiv](https://arxiv.org/pdf/1904.07852.pdf)] Matrix and tensor decompositions for training binary neural networks
- [[arXiv](https://arxiv.org/abs/1908.07748)] RBCN: Rectified Binary Convolutional Networks for Enhancing the Performance of 1-bit DCNNs
- [[arXiv](https://arxiv.org/abs/1912.10103)] TentacleNet: A Pseudo-Ensemble Template for Accurate Binary Convolutional Neural Networks
- [[arXiv](http://arxiv.org/abs/1908.05858)] daBNN: A Super Fast Inference Framework for Binary Neural Networks on ARM devices [[code](https://github.com/JDAI-CV/dabnn)] [![GitHub stars](https://img.shields.io/github/stars/JDAI-CV/dabnn?style=social)](https://github.com/JDAI-CV/dabnn)
- [[arXiv](https://arxiv.org/abs/1812.00090)] Mixed Precision Quantization of ConvNets via Differentiable Neural Architecture Search
- [[arXiv](https://arxiv.org/abs/1911.12491)] QKD: Quantization-aware Knowledge Distillation
- [[arXiv](http://arxiv.org/abs/1902.00730)] Self-Binarizing Networks
- [[arXiv](https://arxiv.org/abs/1912.12607)] Towards Unified INT8 Training for Convolutional Neural Network

### 2018

- [[AAAI](https://aaai.org/ocs/index.php/AAAI/AAAI18/paper/viewPDFInterstitial/16767/16728)] Extremely Low Bit Neural Network: Squeeze the Last Bit Out with ADMM [[code](https://web.stanford.edu/~boyd/admm.html)]
- [[AAAI](https://arxiv.org/abs/1802.02733)] From Hashing to CNNs: Training BinaryWeight Networks via Hashing
- [[FCCM](http://aceslab.org/sites/default/files/FCCM_2018_resbinnet.pdf)] ReBNet: Residual Binarized Neural Network [[code](https://github.com/mohaghasemzadeh/ReBNet)] [![GitHub stars](https://img.shields.io/github/stars/mohaghasemzadeh/ReBNet?style=social)](https://github.com/mohaghasemzadeh/ReBNet)
- [[ICLR](https://openreview.net/pdf?id=ryM_IoAqYX)] Analysis of Quantized Models
- [[ICLR](https://openreview.net/pdf?id=B1ae1lZRb)] Apprentice: Using Knowledge Distillation Techniques To Improve Low-Precision Network Accuracy
- [[ICLR](https://arxiv.org/abs/1802.08635)] Loss-aware Weight Quantization of Deep Networks [[code](https://github.com/houlu369/Loss-aware-weight-quantization)] [![GitHub stars](https://img.shields.io/github/stars/houlu369/Loss-aware-weight-quantization?style=social)](https://github.com/houlu369/Loss-aware-weight-quantization)
- [[ICLR](https://research-explorer.app.ist.ac.at/download/7812/7894/2018_ICLR_Polino.pdf)] Model compression via distillation and quantization [[code](https://github.com/antspy/quantized_distillation)] [![GitHub stars](https://img.shields.io/github/stars/antspy/quantized_distillation?style=social)](https://github.com/antspy/quantized_distillation)
- [[ICLR](https://openreview.net/pdf?id=By5ugjyCb)] PACT: Parameterized Clipping Activation for Quantized Neural Networks
- [[ICLR](https://openreview.net/pdf?id=B1ZvaaeAZ)] WRPN: Wide Reduced-Precision Networks
- [[IPDPS](https://ieeexplore.ieee.org/document/8425178)] BitFlow: Exploiting Vector Parallelism for Binary Neural Networks on CPU
- [[CVPR](https://arxiv.org/abs/1908.04680)] Effective Training of Convolutional Neural Networks with Low-bitwidth Weights and Activations
- [[CVPR](https://openaccess.thecvf.com/content_cvpr_2018/html/Zhou_Explicit_Loss-Error-Aware_Quantization_CVPR_2018_paper.html)] Explicit loss-error-aware quantization for low-bit deep neural networks
- [[CVPR](https://openaccess.thecvf.com/content_cvpr_2018/papers/Wang_Modulated_Convolutional_Networks_CVPR_2018_paper.pdf)] Modulated convolutional networks
- [[CVPR](https://openaccess.thecvf.com/content_cvpr_2018/papers/Jacob_Quantization_and_Training_CVPR_2018_paper.pdf)] Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference
- [[CVPR](https://openaccess.thecvf.com/content_cvpr_2018/papers/Faraone_SYQ_Learning_Symmetric_CVPR_2018_paper.pdf)] SYQ: Learning Symmetric Quantization For Efficient Deep Neural Networks [[code](https://www.github.com/julianfaraone/SYQ)] [![GitHub stars](https://img.shields.io/github/stars/julianfaraone/SYQ?style=social)](https://github.com/julianfaraone/SYQ)
- [[CVPR](https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhuang_Towards_Effective_Low-Bitwidth_CVPR_2018_paper.pdf)] Towards Effective Low-bitwidth Convolutional Neural Networks
- [[CVPR](https://openaccess.thecvf.com/content_cvpr_2018/papers/Wang_Two-Step_Quantization_for_CVPR_2018_paper.pdf)] Two-Step Quantization for Low-bit Neural Networks
- [[IJCNN](https://ieeexplore.ieee.org/document/8489259)] Analysis and Implementation of Simple Dynamic Binary Neural Networks
- [[IJCAI](https://www.ijcai.org/Proceedings/2018/0380.pdf)] Deterministic Binary Filters for Convolutional Neural Networks
- [[IJCAI](https://www.ijcai.org/Proceedings/2018/0669.pdf)] Planning in Factored State and Action Spaces with Learned Binarized Neural Network Transition Models
- [[FPL](https://ieeexplore.ieee.org/document/8532584/)] FBNA: A Fully Binarized Neural Network Accelerator
- [[ECCV](https://openaccess.thecvf.com/content_ECCV_2018/papers/zechun_liu_Bi-Real_Net_Enhancing_ECCV_2018_paper.pdf)] Bi-Real Net: Enhancing the Performance of 1-bit CNNs With Improved Representational Capability and Advanced Training Algorithm [[code](https://github.com/liuzechun/Bi-Real-net)] [![GitHub stars](https://img.shields.io/github/stars/liuzechun/Bi-Real-net?style=social)](https://github.com/liuzechun/Bi-Real-net)
- [[ECCV](https://openaccess.thecvf.com/content_ECCV_2018/papers/Dongqing_Zhang_Optimized_Quantization_for_ECCV_2018_paper.pdf)] LQ-Nets: Learned Quantization for Highly Accurate and Compact Deep Neural Networks [[code](https://github.com/microsoft/LQ-Nets)] [![GitHub stars](https://img.shields.io/github/stars/microsoft/LQ-Nets?style=social)](https://github.com/microsoft/LQ-Nets)
- [[ECCV](https://yan-junjie.github.io/publication/dblp-confeccv-wei-pqoy-18/dblp-confeccv-wei-pqoy-18.pdf)] Quantization Mimic: Towards Very Tiny CNN for Object Detection
- [[ECCV](https://openaccess.thecvf.com/content_ECCV_2018/papers/Diwen_Wan_TBN_Convolutional_Neural_ECCV_2018_paper.pdf)] TBN: Convolutional Neural Network with Ternary Inputs and Binary Weights [[code](https://github.com/dnvtmf/TBN)] [![GitHub stars](https://img.shields.io/github/stars/dnvtmf/TBN?style=social)](https://github.com/dnvtmf/TBN)
- [[ECCV](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Qinghao_Hu_Training_Binary_Weight_ECCV_2018_paper.pdf)] Training Binary Weight Networks via Semi-Binary Decomposition
- [[MM](https://dl.acm.org/doi/10.1145/3240508.3240673)] BitStream: Efficient Computing Architecture for Real-Time Low-Power Inference of Binary Neural Networks on CPUs
- [[NeurIPS](https://papers.nips.cc/paper/2018/file/e82c4b19b8151ddc25d4d93baf7b908f-Paper.pdf)] Scalable methods for 8-bit training of neural networks [[code](https://github.com/eladhoffer/quantized.pytorch)] [![GitHub stars](https://img.shields.io/github/stars/eladhoffer/quantized.pytorch?style=social)](https://github.com/eladhoffer/quantized.pytorch)
- [[NeurIPS](https://papers.nips.cc/paper/2018/file/335d3d1cd7ef05ec77714a215134914c-Paper.pdf)] Training Deep Neural Networks with 8-bit Floating Point Numbers
- [[CAAI](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=8603080)] Fast object detection based on binary deep convolution neural networks
- [[IEEE J. Solid-State Circuits](http://ieeexplore.ieee.org/document/8226999/)] BRein Memory: A Single-Chip Binary/Ternary Reconfigurable in-Memory Deep Neural Network Accelerator Achieving 1.4 TOPS at 0.6 W
- [[NCA](https://arxiv.org/pdf/1712.08934.pdf)] A survey of FPGA-based accelerators for convolutional neural networks
- [[Res Math Sci](https://arxiv.org/abs/1808.05240)] Blended coarse gradient descent for full quantization of deep neural networks
- [[TCAD](https://ieeexplore.ieee.org/document/8412533/)] XNOR Neural Engine: A Hardware Accelerator IP for 21.6-fJ/op Binary Neural Network Inference
- [[TRETS](http://arxiv.org/abs/1809.04570)] FINN-R: An End-to-End Deep-Learning Framework for Fast Exploration of Quantized Neural Networks
- [[TVLSI](http://ieeexplore.ieee.org/document/8103902/)] An Energy-Efficient Architecture for Binary Weight Convolutional Neural Networks
- [[arXiv](https://arxiv.org/pdf/1801.06313.pdf)] BinaryRelax: A Relaxation Approach For Training Deep Neural Networks With Quantized Weights
- [[arXiv](https://arxiv.org/abs/1802.02178)] LightNN: Filling the Gap between Conventional Deep Neural Networks and Binarized Networks
- [[arXiv](https://arxiv.org/abs/1811.09426)] Joint Neural Architecture Search and Quantization [[code](https://github.com/yukang2017/NAS-quantization)] [![GitHub stars](https://img.shields.io/github/stars/yukang2017/NAS-quantization?style=social)](https://github.com/yukang2017/NAS-quantization)
- [[arXiv](https://arxiv.org/abs/1812.01965)] Training Competitive Binary Neural Networks from Scratch [[code](https://github.com/hpi-xnor/BMXNet-v2)] [![GitHub stars](https://img.shields.io/github/stars/hpi-xnor/BMXNet-v2?style=social)](https://github.com/hpi-xnor/BMXNet-v2)

### 2017

- [[FPGA](https://arxiv.org/abs/1612.07119)] FINN: A Framework for Fast, Scalable Binarized Neural Network Inference [[code](https://github.com/Xilinx/finn)] [![GitHub stars](https://img.shields.io/github/stars/Xilinx/finn?style=social)](https://github.com/Xilinx/finn)
- [[ICASSP](https://arxiv.org/abs/1702.08171)] Fixed-point optimization of deep neural networks with adaptive step size retraining
- [[ICLR](https://openreview.net/pdf?id=HyQJ-mclg)] Incremental Network Quantization: Towards Lossless CNNs with Low-Precision Weights [[code](https://github.com/Mxbonn/INQ-pytorch)] [![GitHub stars](https://img.shields.io/github/stars/Mxbonn/INQ-pytorch?style=social)](https://github.com/Mxbonn/INQ-pytorch)
- [[ICLR](https://openreview.net/pdf?id=S1oWlN9ll)] Loss-aware Binarization of Deep Networks [[code](https://github.com/houlu369/Loss-aware-Binarization)] [![GitHub stars](https://img.shields.io/github/stars/houlu369/Loss-aware-Binarization?style=social)](https://github.com/houlu369/Loss-aware-Binarization)
- [[ICLR](https://openreview.net/pdf?id=HJGwcKclx)] Soft Weight-Sharing for Neural Network Compression
- [[ICLR](https://openreview.net/pdf?id=S1_pAu9xl)] Trained Ternary Quantization [[code](https://github.com/TropComplique/trained-ternary-quantization)] [![GitHub stars](https://img.shields.io/github/stars/TropComplique/trained-ternary-quantization?style=social)](https://github.com/TropComplique/trained-ternary-quantization)
- [[IPDPSW](https://ieeexplore.ieee.org/document/7965031)] On-Chip Memory Based Binarized Convolutional Deep Neural Network Applying Batch Normalization Free Technique on an FPGA
- [[CVPR](https://openaccess.thecvf.com/content_cvpr_2017/papers/Cai_Deep_Learning_With_CVPR_2017_paper.pdf)] Deep Learning with Low Precision by Half-wave Gaussian Quantization [[code](https://github.com/zhaoweicai/hwgq)] [![GitHub stars](https://img.shields.io/github/stars/zhaoweicai/hwgq?style=social)](https://github.com/zhaoweicai/hwgq)
- [[CVPR](https://openaccess.thecvf.com/content_cvpr_2017/papers/Juefei-Xu_Local_Binary_Convolutional_CVPR_2017_paper.pdf)] Local Binary Convolutional Neural Networks [[code](https://github.com/juefeix/lbcnn.torch)] [![GitHub stars](https://img.shields.io/github/stars/juefeix/lbcnn.torch?style=social)](https://github.com/juefeix/lbcnn.torch)
- [[MWSCAS](http://ieeexplore.ieee.org/document/8052915/)] Deep learning binary neural network on an FPGA
- [[InterSpeech](https://www.isca-speech.org/archive/Interspeech_2017/pdfs/1343.PDF)] Binary Deep Neural Networks for Speech Recognition
- [[ICCV](https://openaccess.thecvf.com/content_ICCV_2017/papers/Bulat_Binarized_Convolutional_Landmark_ICCV_2017_paper.pdf)] Binarized Convolutional Landmark Localizers for Human Pose Estimation and Face Alignment with Limited Resources [[code](https://www.adrianbulat.com/binary-cnn-landmarks)]
- [[ICCV](https://openaccess.thecvf.com/content_ICCV_2017/papers/Li_Performance_Guaranteed_Network_ICCV_2017_paper.pdf)] Performance Guaranteed Network Acceleration via High-Order Residual Quantization
- [[ACM MM](https://doi.org/10.1145/3123266.3129393)] BMXNet: An Open-Source Binary Neural Network Implementation Based on MXNet [[arXiv](https://arxiv.org/pdf/1705.09864.pdf)] [[code](https://github.com/hpi-xnor/BMXNet)] [![GitHub stars](https://img.shields.io/github/stars/hpi-xnor/BMXNet?style=social)](https://github.com/hpi-xnor/BMXNet)
- [[NeurIPS](https://arxiv.org/abs/1711.11294)] Towards Accurate Binary Convolutional Neural Network [[code](https://github.com/layog/Accurate-Binary-Convolution-Network)] [![GitHub stars](https://img.shields.io/github/stars/layog/Accurate-Binary-Convolution-Network?style=social)](https://github.com/layog/Accurate-Binary-Convolution-Network)
- [[NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6c340f25839e6acdc73414517203f5f0-Abstract.html)] QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding
- [[JETC](https://arxiv.org/abs/1702.06392)] A GPU-Outperforming FPGA Accelerator Architecture for Binary Convolutional Neural Networks
- [[Neurocomputing](http://www.doc.ic.ac.uk/~wl/papers/17/neuro17sl0.pdf)] FP-BNN: Binarized neural network on FPGA
- [[arXiv](https://arxiv.org/abs/1706.02393)] ShiftCNN: Generalized Low-Precision Architecture for Inference of Convolutional Neural Networks [[code](https://github.com/gudovskiy/ShiftCNN)] [![GitHub stars](https://img.shields.io/github/stars/gudovskiy/ShiftCNN?style=social)](https://github.com/gudovskiy/ShiftCNN)
- [[arXiv](https://arxiv.org/pdf/1705.01462.pdf)] Ternary Neural Networks with Fine-Grained Quantization

### 2016

- [[ICASSP](https://arxiv.org/abs/1512.01322)] Fixed-point Performance Analysis of Recurrent Neural Networks
- [[ICLR](https://arxiv.org/abs/1510.00149)] Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding
- [[CVPR](https://openaccess.thecvf.com/content_cvpr_2016/html/Wu_Quantized_Convolutional_Neural_CVPR_2016_paper.html)] Quantized Convolutional Neural Networks for Mobile Devices [code](https://github.com/jiaxiang-wu/quantized-cnn) [![GitHub stars](https://img.shields.io/github/stars/jiaxiang-wu/quantized-cnn?style=social)](https://github.com/jiaxiang-wu/quantized-cnn)
- [[ECCV](https://arxiv.org/abs/1603.05279)] XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks [[code](https://github.com/allenai/XNOR-Net)] [![GitHub stars](https://img.shields.io/github/stars/allenai/XNOR-Net?style=social)](https://github.com/allenai/XNOR-Net)
- [[NeurIPS](https://papers.nips.cc/paper_files/paper/2016/hash/d8330f857a17c53d217014ee776bfd50-Abstract.html)] Binarized Neural Networks [[arXiv](https://arxiv.org/pdf/1602.02830)] [[code](https://github.com/itayhubara/BinaryNet)] [![GitHub stars](https://img.shields.io/github/stars/itayhubara/BinaryNet?style=social)](https://github.com/itayhubara/BinaryNet)
- [[NeurIPS Workshops](https://arxiv.org/abs/1605.04711)] Ternary Weight Networks [[code](https://github.com/fengfu-chris/caffe-twns)] [![GitHub stars](https://img.shields.io/github/stars/fengfu-chris/caffe-twns?style=social)](https://github.com/fengfu-chris/caffe-twns)
- [[arXiv](http://arxiv.org/abs/1606.06160)] DoReFa-Net: Training Low Bitwidth Convolutional Neural Networks with Low Bitwidth Gradients [[code](https://github.com/tensorpack/tensorpack/tree/master/examples/DoReFa-Net)] [![GitHub stars](https://img.shields.io/github/stars/tensorpack/tensorpack?style=social)](https://github.com/tensorpack/tensorpack)

### 2015

- [[ICML Workshops](https://arxiv.org/abs/1601.06071)] Bitwise Neural Networks
- [[NeurIPS](https://arxiv.org/abs/1511.00363)] BinaryConnect: Training Deep Neural Networks with binary weights during propagations [[code](https://github.com/MatthieuCourbariaux/BinaryConnect)] [![GitHub stars](https://img.shields.io/github/stars/MatthieuCourbariaux/BinaryConnect?style=social)](https://github.com/MatthieuCourbariaux/BinaryConnect)
- [[arXiv](https://arxiv.org/abs/1511.06488)] Resiliency of Deep Neural Networks under quantizations

### 2014

- [[arXiv](https://arxiv.org/abs/1412.6115)] Compressing Deep Convolutional Networks using Vector Quantization

## Books

| Book | Authors / edition | Useful for |
| --- | --- | --- |
| [Quantization and Fast Inference: A practitioner’s guide to efficient AI](https://www.manning.com/books/quantization-and-fast-inference) | Vivek Kalyanarangan<br>Manning, early access (MEAP) | Practical quantization workflows, calibration and deployment. The book is still in early access. |
| [Efficient Processing of Deep Neural Networks](https://link.springer.com/book/10.1007/978-3-031-01766-7) | Vivienne Sze, Yu-Hsin Chen, Tien-Ju Yang, Joel S. Emer<br>2020 | Reduced precision in the wider context of data movement, accelerators and hardware–algorithm co-design. |
| [Vector Quantization and Signal Compression](https://link.springer.com/book/10.1007/978-1-4615-3626-0) | Allen Gersho, Robert M. Gray<br>1992 | Foundations of vector quantization, codebook design and rate–distortion theory. |
| [Machine Learning Systems](https://mlsysbook.ai/) | Vijay Janapa Reddi and contributors<br>Open-access online textbook | Model compression and numerical precision within end-to-end ML systems engineering. |

## Related Repositories

Tools are grouped by role. Supported formats and hardware vary by version; see each project’s documentation. Stars refer to the whole repository.

### Quantization and training toolkits

| Project | Purpose | Stars |
| --- | --- | --- |
| [TorchAO](https://github.com/pytorch/ao) | PyTorch-native quantization for training and inference. | [![GitHub stars](https://img.shields.io/github/stars/pytorch/ao?style=flat&label=stars&color=555)](https://github.com/pytorch/ao) |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | Low-bit linear layers and quantized optimizers, including implementations used by LLM.int8() and QLoRA. | [![GitHub stars](https://img.shields.io/github/stars/bitsandbytes-foundation/bitsandbytes?style=flat&label=stars&color=555)](https://github.com/bitsandbytes-foundation/bitsandbytes) |
| [LLM Compressor](https://github.com/vllm-project/llm-compressor) | Model compression and quantization workflows for deployment with vLLM. | [![GitHub stars](https://img.shields.io/github/stars/vllm-project/llm-compressor?style=flat&label=stars&color=555)](https://github.com/vllm-project/llm-compressor) |
| [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) | Quantization and model optimization with export to supported inference runtimes. | [![GitHub stars](https://img.shields.io/github/stars/NVIDIA/Model-Optimizer?style=flat&label=stars&color=555)](https://github.com/NVIDIA/Model-Optimizer) |
| [LightCompress (formerly LLMC)](https://github.com/ModelTC/LightCompress) | Research and deployment toolkit spanning LLMs, vision-language and generative models. | [![GitHub stars](https://img.shields.io/github/stars/ModelTC/LightCompress?style=flat&label=stars&color=555)](https://github.com/ModelTC/LightCompress) |
| [HQQ](https://github.com/dropbox/hqq) | Half-quadratic weight quantization without calibration data. | [![GitHub stars](https://img.shields.io/github/stars/dropbox/hqq?style=flat&label=stars&color=555)](https://github.com/dropbox/hqq) |
| [AIMET](https://github.com/qualcomm/aimet) | Post-training and quantization-aware model optimization. | [![GitHub stars](https://img.shields.io/github/stars/qualcomm/aimet?style=flat&label=stars&color=555)](https://github.com/qualcomm/aimet) |
| [Brevitas](https://github.com/Xilinx/brevitas) | PyTorch quantization-aware training with configurable quantizers and hardware export. | [![GitHub stars](https://img.shields.io/github/stars/Xilinx/brevitas?style=flat&label=stars&color=555)](https://github.com/Xilinx/brevitas) |

### Inference and hardware

| Project | Purpose | Stars |
| --- | --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Local LLM inference with GGUF models and multiple quantization formats. | [![GitHub stars](https://img.shields.io/github/stars/ggml-org/llama.cpp?style=flat&label=stars&color=555)](https://github.com/ggml-org/llama.cpp) |
| [vLLM](https://github.com/vllm-project/vllm) | LLM serving with supported low-bit kernels and quantized KV caches. | [![GitHub stars](https://img.shields.io/github/stars/vllm-project/vllm?style=flat&label=stars&color=555)](https://github.com/vllm-project/vllm) |
| [TensorRT LLM](https://github.com/NVIDIA/TensorRT-LLM) | NVIDIA GPU inference with supported low-precision formats and optimized kernels. | [![GitHub stars](https://img.shields.io/github/stars/NVIDIA/TensorRT-LLM?style=flat&label=stars&color=555)](https://github.com/NVIDIA/TensorRT-LLM) |
| [Transformer Engine](https://github.com/NVIDIA/TransformerEngine) | Low-precision transformer computation, including FP8 and FP4 on supported NVIDIA GPUs. | [![GitHub stars](https://img.shields.io/github/stars/NVIDIA/TransformerEngine?style=flat&label=stars&color=555)](https://github.com/NVIDIA/TransformerEngine) |
| [Nunchaku](https://github.com/nunchux-ai/nunchaku) | Low-bit diffusion inference, including SVDQuant kernels. | [![GitHub stars](https://img.shields.io/github/stars/nunchux-ai/nunchaku?style=flat&label=stars&color=555)](https://github.com/nunchux-ai/nunchaku) |
| [BitNet](https://github.com/microsoft/BitNet) | Inference framework for supported native low-bit BitNet models. | [![GitHub stars](https://img.shields.io/github/stars/microsoft/BitNet?style=flat&label=stars&color=555)](https://github.com/microsoft/BitNet) |
| [FINN](https://github.com/Xilinx/finn) | Dataflow compilation for quantized neural networks on FPGAs. | [![GitHub stars](https://img.shields.io/github/stars/Xilinx/finn?style=flat&label=stars&color=555)](https://github.com/Xilinx/finn) |
| [ncnn](https://github.com/Tencent/ncnn) | Mobile neural network inference, including INT8 deployment. | [![GitHub stars](https://img.shields.io/github/stars/Tencent/ncnn?style=flat&label=stars&color=555)](https://github.com/Tencent/ncnn) |

### Paper collections

| Project | Purpose | Stars |
| --- | --- | --- |
| [Awesome Efficient AIGC](https://github.com/Efficient-ML/Awesome-Efficient-AIGC) | Efficient language and generative models; formerly Awesome Efficient LLM & Diffusion. | [![GitHub stars](https://img.shields.io/github/stars/Efficient-ML/Awesome-Efficient-AIGC?style=flat&label=stars&color=555)](https://github.com/Efficient-ML/Awesome-Efficient-AIGC) |
| [Awesome Quantization Papers](https://github.com/Zhen-Dong/Awesome-Quantization-Papers) | A complementary collection of neural network quantization papers. | [![GitHub stars](https://img.shields.io/github/stars/Zhen-Dong/Awesome-Quantization-Papers?style=flat&label=stars&color=555)](https://github.com/Zhen-Dong/Awesome-Quantization-Papers) |

## Researcher Homepages

A few researchers working on model quantization, listed **alphabetically by given name**. This is a starting point, not a complete list or a ranking. Additions and corrections are welcome.

Institutions and positions are based on the linked profiles, last checked in September 2026.

| Name | Institution | Position | Homepage |
| --- | --- | --- | --- |
| Christopher De Sa | Cornell University | Associate Professor | [Homepage](https://www.cs.cornell.edu/~cdesa/) |
| Dan Alistarh | Institute of Science and Technology Austria (ISTA) | Professor | [Homepage](https://daslab.ista.ac.at/) |
| Guangxuan Xiao | Thinking Machines Lab | Member of Technical Staff | [Homepage](https://guangxuanx.com/) |
| Haotong Qin | Hong Kong Polytechnic University | Assistant Professor | [Homepage](https://htqin.github.io/) |
| Itay Hubara | Stealth startup | Director of AI | [Homepage](https://itayhubara.github.io/) |
| Jae-Joon Kim | Seoul National University | Professor | [Homepage](https://sites.google.com/site/kimjaejoon) |
| Kurt Keutzer | University of California, Berkeley | Professor | [Homepage](https://people.eecs.berkeley.edu/~keutzer/Main.htm) |
| Ruihao Gong | Beihang University | Assistant Professor | [Homepage](https://xhplus.github.io/) |
| Song Han | Massachusetts Institute of Technology | Associate Professor | [Homepage](https://hanlab.mit.edu/songhan) |
| Tim Dettmers | Carnegie Mellon University | Assistant Professor | [Homepage](https://timdettmers.com/) |
| Torsten Hoefler | ETH Zürich | Professor | [Homepage](https://htor.inf.ethz.ch/) |
| Wenqi Shao | Shanghai AI Laboratory | Research Scientist | [Homepage](https://wqshao126.github.io/) |
| Yu Wang | Tsinghua University | Professor | [Homepage](https://web.ee.tsinghua.edu.cn/wangyu/en/index/2145/list/index.htm) |
| Yulhwa Kim | Sungkyunkwan University | Assistant Professor | [Homepage](https://eic.skku.edu/yulhwa-kim) |
| Zechun Liu | Meta | Staff Research Scientist | [Homepage](https://zechunliu.com/) |
| Zhen Dong | University of California, Santa Barbara | Assistant Professor | [Homepage](https://dong-zhen.com/) |

## Contributing / Scope

Contributions are welcome through pull requests. Include the full paper title, venue/year, paper URL, and an implementation link when available; explain the quantization contribution briefly. Use the venue year for published work and the preprint year otherwise. Consolidate duplicate versions under one yearly entry while retaining useful alternate links. Update representative descriptions only when supported by the paper, and keep the selection academically balanced.

**In scope:** model and neural network quantization; binary/ternary networks; low-bit inference; PTQ, QAT, and data-free quantization; quantized fine-tuning; weights, activations, KV caches, training/optimizer states, and gradient/communication quantization; mixed precision; low-precision training; and quantization-aware hardware/software systems. Vector, codebook, product/grouped vector, lattice, and binary-coded quantization are important parts of this collection. Methodologically relevant vector-search work such as RaBitQ is included even when the immediate application is not neural network weight compression.

**Generally out of scope:** image quantization used only as an attack mechanism; control/input signal quantization unrelated to model compression; generic dequantization in generative modeling; unrelated clustering or spectral quantization; discrete representation learning without a relevant compression or quantization method; and architecture-only papers without a substantive quantization contribution. Assess borderline work individually and preserve it when methodological relevance is plausible, including older hardware work.

For new papers, prefer archival conference or journal publications, or preprints with substantial methodological influence or public adoption. Link the official implementation when available, label third-party implementations explicitly, and use the repository root for star badges. Scholar links should search the paper title; do not hard-code citation counts without a source and retrieval date.

The README is the primary paper index. Keep paper titles and links here, use in-page navigation, and distinguish a method's training regime, quantized tensors, coding structure, and precision when describing it. Binary codes used to represent vectors or sums of bases do not necessarily imply a fully 1-bit network.

## Star History

<a href="https://www.star-history.com/?repos=AI-Efficiency%2FAwesome-Model-Quantization&amp;type=date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=AI-Efficiency/Awesome-Model-Quantization&amp;type=Date&amp;theme=dark" />
    <img alt="GitHub star history of Awesome Model Quantization" src="https://api.star-history.com/svg?repos=AI-Efficiency/Awesome-Model-Quantization&amp;type=Date" width="800" />
  </picture>
</a>

Updated automatically by Star History; cached data may take up to 24 hours to refresh. Click the chart to explore.
