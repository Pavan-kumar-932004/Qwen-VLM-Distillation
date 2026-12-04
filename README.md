# **ISL 2026 — Offline VLM Distillation for Autonomous Driving**

## **1. Project Overview**

Implemented feature-based offline knowledge distillation using BDD100K to transfer scene-understanding capabilities from a larger Vision-Language Model (VLM) to a compact student model.

## **2. Model Configuration**

| Component                 | Configuration          |
| ------------------------- | ---------------------- |
| Teacher                   | Qwen2.5-VL-7B-Instruct |
| Student                   | Qwen3-VL-2B-Instruct   |
| Quantization              | 4-bit NF4              |
| Fine-tuning               | LoRA (rank 8)          |
| Teacher hidden dimension  | 3584                   |
| Student hidden dimension  | 2048                   |
| Teacher layers            | 7, 14, 21, 28          |
| Feature projector         | 2048 → 3584            |
| Student parameters        | 1.23B                  |
| Trainable LoRA parameters | 8.72M                  |

## **3. Implementation**

1. **Teacher extraction:** Generated and cached hidden representations from four teacher layers. Validated 500/500 cache samples.
2. **Student initialization:** Loaded Qwen3-VL-2B using 4-bit NF4 quantization.
3. **Feature alignment:** Used a shared linear projector to map student representations into the teacher's hidden dimension.
4. **Distillation:** Combined feature-alignment MSE loss and language-model loss.
5. **Fine-tuning:** Trained LoRA adapters on 450 samples, with 50 validation samples, for two epochs.

## **4. Training Results**

| Metric                | Result    |
| --------------------- | --------- |
| Epochs                | 2         |
| Optimizer steps       | 226       |
| Training duration     | 67.98 min |
| Final training loss   | 0.3993    |
| Final validation loss | 0.3841    |
| Adapter size          | 33.31 MiB |
| Projector size        | 28.00 MiB |

## **5. Generation Evaluation**

Evaluation on 50 samples:

| Metric           | Score      |
| ---------------- | ---------- |
| BLEU-1           | 62.78%     |
| BLEU-2           | 50.73%     |
| BLEU-3           | 41.91%     |
| BLEU-4           | 35.26%     |
| **Average BLEU** | **47.67%** |
| ROUGE-L F1       | 0.5483     |

Inference statistics:

- Mean inference time: 7.13 seconds/sample.
- Throughput: 0.14 samples/second.
- Empty predictions: 0.

## **6. Object Detection**

Separate evaluation using COCO-pretrained YOLO11n on 150 BDD100K validation images.

| Metric         | Result |
| -------------- | ------ |
| mAP\@0.50      | 21.25% |
| mAP\@0.50:0.95 | 11.88% |

Classes: person, bike, car, motor, bus, truck and traffic light.

**Note:** These are YOLO11n detector results, not the distilled VLM's detection performance.

## **7. Indicative Project Score**

Assignment formula:

\\[ S=\frac{\text{Teacher Size}}{\text{Student Size}} (0.6mAP+0.4BLEU) \\]

Using parameter counts as a proxy for model-size ratio:

\\[ R=\frac{7}{1.230278656}=5.689 \\]

\\[ S=5.689[0.6(0.212542)+0.4(0.476695)] \\]

# **1.810**

Indicative score, not an officially verified score.

## **8. Limitations**

- Only 500 samples used for teacher feature extraction.
- Generation evaluation used 50 validation samples.
- Detection evaluation used validation images, not official test ground truths.
- YOLO11n mAP is separate from student VLM performance.
- ByteTrack was not executed.
- BLEU/ROUGE measure similarity to teacher descriptions, not factual correctness.
- Official offline `eval.py` evaluation and actual model memory measurements remain unverified.

## **9. Conclusion**

The implementation demonstrates offline teacher-feature extraction, quantized student initialization, LoRA fine-tuning and intermediate feature alignment.

The student achieved 47.67% average BLEU and 0.5483 ROUGE-L F1 on the latest recorded evaluation. The separate YOLO11n detector achieved 21.25% mAP\@0.50.

The indicative project score is **1.810**, subject to the stated evaluation and model-size limitations.
