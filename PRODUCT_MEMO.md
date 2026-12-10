
This memo aims to summarize the key decisions made regarding at each step of the project, the results obtained, and the answers to the questions posed in the README_instructions.md file (which is the file given to the participants of the challenge).


## Key Decisions & Why

### Model Selection

* **Baseline:** The off-the-shelf baseline model was selected based on the most recent literature about face detection. Although YOLO models are the most used ones when dealing with image data and therefore, some of the common names found in the literature I reviewed, they are not the best option when it comes to mobile devices. The main reason is that they are too big and heavy for a mobile device. Therefore, I decided to use a model that was specifically designed for mobile devices. Among the proposed models, the one that appeared most times and that seemed to aligns in terms of characteristic (size, purpose, architecture) swith what I was looking was [YuNet](https://doi.org/10.1007/s11633-023-1423-y). It is a lightweight, face detector built from a compact depthwise-separable convolutional backbone, and a decoupled detection head designed to prioritize small faces. It was trained from scratch on the WIDER FACE dataset without pretraining. The model was downloaed from [HuggingFace](https://huggingface.co/opencv/face_detection_yunet/tree/main).
* **Custom Model:** Regarding the custom model, and again, after reviewing the overall architecture of the SOTA models, the custom model designed for this project used a ShuffleNetV2 backbone, which is a lightweight convolutional neural network architecture designed for mobile and embedded devices. The backbone used pretrained weights ftom ImageNet and its output is later sent to alightweight 3×3 + 1×1 conv head predicting 5 channels: a rawlogit score and the 4 bounding box parameters. The model is trained using the WIDER FACE dataset and a customized loss funcion that combines 3 different loss functions: 
    * `Weighted binary cross-entropy loss`: evaluates the probability (score) of a face being present.
    * `L1 loss`: applied only to positive samples, evaluates bounding box coordinates by coordinate difference between predicted and ground truth boxes.
    * `1 - IoU loss (Intersection over Union Loss)`: applied only to positive samples, evaluates bounding box overlap between predicted and ground truth boxes.

For the custom model, I introduced a positive weight parameter (pos_weight, ranging from 1 to 5.5) in the binary cross-entropy loss to penalize missed faces more heavily. This decision was made after an analysis of the initial model, which exhibited a high false negative rate due to severe class imbalance. This class imbalance is expected because even though the number of positivie/negative samples is equal, face regions occur far less frequently than background ones, causing background gradients to dominate training.

After reviewing the first model results, the final models weretrained for 15 epochs, which was found to be sufficient, since later epochs did not significantly improve performance.

### Evaluation Set
The evaluation set used for this task consists of 64 positive images and 69 negative samples. All of them were collected from my own smartphone, and they are screenshots of different apps, including social media, messaging, and video streaming platforms. The positive samples contain faces in various orientations, lighting conditions, and occlusions, while the negative samples include images without faces (people turned back, non-human objects). The evaluation set was designed to be representative of the real-world scenarios where the face detector would be deployed. 

All the persons in the positive samples have given their consent to use their images for this project.

## Mobile latency estimation
To evaluate how the models would run real time on smartphone we profiled the models operations and memory and applied the Roofline performance estimate. Specifically I used the characteristics of the Samsung Galaxy A37 5G phone (powered by the Exynos 1480 processor and assuming it used only one core), since is one of the ones used in Balance Phone. We made the computations for the baseline model but the same conclusions can be applied ot the custom one.

To run in **under `30 ms`** on a **Samsung Galaxy A37 5G** (Exynos 1480, Cortex-A78 cores), your **1-thread latency** on my laptop needs to be **under `12 ms`**.

The Roofline formula takes whichever is slower (**compute** or **memory**) and multiplies by a constant **k** to account for layer-to-layer delays, cache misses, and non-math ops:

$$\text{CPU Time (ms)} = k \times \max\left(\frac{\text{FLOPs}}{\text{Compute Speed}},\; \frac{\text{Memory Bytes}}{\text{Memory Bandwidth}}\right)$$

Based on the model stats (`45.74M` MACs / `91.49M` FLOPs, `13.19 MB` memory), and since we know that the baseline model has latency_ms ~8ms, we know tat the constant value **k = 1.75**.

### 1. Your Laptop (1 Thread, FP32)
* **Compute:** $\frac{91,488,096}{20,000,000} = 4.57\text{ ms}$
* **Memory:** $\frac{13,188,040}{15,000,000} = 0.88\text{ ms}$
* **Result:** 1.75 = $\frac{8}{4.57}$

Therefore, on the smartphone:
### 2. Galaxy A37 CPU (1 Cortex-A78 Core, FP32)
* **Compute:** $\frac{91,488,096}{8,000,000} = 11.44\text{ ms}$
* **Memory:** $\frac{13,188,040}{15,000,000} = 0.88\text{ ms}$
* **Result:** $1.75 \times 11.44 = \mathbf{20.02\text{ ms}}$



Comparing your laptop (`8 ms`) against the Galaxy A37 (`20.02 ms`) gives one final multiplier:

  * $\text{Phone (ms)} \approx = \text{Laptop (ms)} \times 2.5$

which means converts $< \mathbf{30\text{ ms}}$ on a smartphon to $< \mathbf{12\text{ ms}}$ max on 1 laptop thread

## Results

The results of evaluating both models on the custom screenshot dataset show that the baseline model (YuNet) outperforms the best custom model (custom_pw_2_5) across detection accuracy and reliability metrics. Both models stay well within the 2 MB size limit (0.22 MB and 0.25 MB), but they behave very differently in speed and face-gating quality—especially when resolution is reduced to meet the 30 ms latency budget on a 1-thread CPU.

We had to keep the latency of the model below 30 ms on a smartphone, which means <12 ms on my laptop.

To keep detection latency below this threshold, the input image resolution was reduced from roughly 2500 px on the long side (2532x1170) down to 480 px (480x222). For YuNet, downscaling to 480x222 cuts detection latency from 542 ms to 7.59 ms, but causes performance metrics to drop because faces in these screenshots are very small (Mean Area goes from around 0.001 to 0.0013). By contrast, custom_pw_2_5 achieved a lower detection latency of 19.75 ms (down from 52 ms) with no drop in performance metrics though its overall performance remains weaker than YuNet.

| Model | Resolution | File Size (`< 2 MB`) | Laptop 1-Thread CPU (`< 30 ms`) | Recall | FNR | FPR | Precision | F1 Score | Accuracy | Mean Area | Boxes/Positive |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline (`YuNet`) | `2532x1170` | `0.22 MB` | `542`| `1` | `0`| `0.1`| `0.91`| `0.95`| `0.95`| `0.001`| `6.5`| 
| Baseline (`YuNet`) | `480x222`| `0.22 MB` | `7.59` |`0.7` | `0.3`| `0.2`| `0.78`| `0.74`| `0.75`| `0.0013`| `11.1`| 
| Custom (`custom_pw_2_5`) | `2532x1170` | `0.25 MB` |`52`| `0.6` | `0.4`| `0.6`| `0.5`| `0.55`| `0.5`| `0.0048`| `4.9`|
| Custom (`custom_pw_2_5`) | `480x222` | `0.25 MB` |`19.17`| `0.6` | `0.4`| `0.6`| `0.5`| `0.55`| `0.5`| `0.0048`| `4.9`|

Both models meet the 2 MB size requirement easily and both can run under the 30 ms single-thread CPU latency target—but they show a clear trade-off between speed and face-gating reliability on high-resolution mobile screenshots.

Because this detector acts as a gate ahead of a heavier explicit-content classifier, high Recall (low FNR) is prioritized over low FPR so fewer positive samples are missed, accepting false alerts when necessary.

Therefore, YuNet at 480x222 is the stronger detector for this gate and, taking into account the time invested in building the custom model (custom_pw_2_5), this outcome was expected. However, while the custom model does not match YuNet's peak accuracy at full resolution, the gap is not massive and exploring other architectures or alternatives could help close it or even surpass the baseline within the 30 ms and 2 MB constraints. Moreover, training with larger datasets and testing more parameters would probably also help to get a better model.


## Answers

* **Is a face detector the right gate?** 
Not really. Using a face detector as a gate for explicit content assumes that face presence correlates strongly with explicit content. However, this breaks down on real-world and creates structural blind spots because many explicit images do not show a clear, visible face (cropped framing, people seen from behind or with obscured faces, or non-person explicit content). Therefore, while face detection can be convenient when faces are present, a gate aligned more directly with contextual cues is better suited to avoid missing explicit samples that lack faces. For instance, one idea could be a model that detects bodies, body parts, or general human/explicit cues.

* **Where else could the product use it?** 
If we look outside just filtering explicit content, face detection could fit into several everyday digital-wellbeing ideas. For example, pairing it with a head-pose and expression cues model to help see where your time goes and whether it actually felt meaningful, which connects to the digital-minimalism feature you mentioned in my last interview that's already in use or in the works.

    On the kids' side of the product, we could pair the face detector with a lightweight pose-estimation model to spot awkward ways kids hold or look at their phone (like lying sideways, tilting their head a lot, or holding it too close) and give them a gentle suggestion to adjust, either right away or in a weekly summary. Since kids' eyes and habits are still developing, and higher screen exposure or awkward viewing angles have been linked with astigmatism risk, this could help build more comfortable viewing habits alongside healthy screen limits and regular eye check-ups.