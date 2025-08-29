# Priority on High-Quality: Selecting Instruction Data via Consistency Verification of Noise Injection

Large Language Models (LLMs) have demonstrated a remarkable understanding of language nuances through instruction tuning, enabling them to effectively tackle various natural language processing tasks. Recent research has focused on the quality of instruction data rather than the quantity of instructions. However, existing high-quality instruction selection methods rely on external models or rules, overlooking the intrinsic association between pre-trained model and instruction data, making it difficult to select data that align with the preferences of pre-trained model. To address this challenge, we propose a strategy that utilizes noise injection to identify the quality of instruction data, without relying on external model. We also implement the strategy of combining inter-class diversity and intra-class diversity to improve model performance. The experimental results demonstrate that our method significantly outperforms the model trained on the entire dataset and established baselines. Our study provides a new perspective on noise injection in the field of instruction tuning, and also illustrates that the pre-trained model itself should be considered in defining high-quality.



![figure.jpg](figure.jpg)


## 📑 Filtering Overview

### 🔍 Filtering Models
- **LLaMA2-7B**  
- **LLaMA3-8B**  
- **Qwen2-7B**

### 📂 Resulting Subsets
| Subset Name         | Filtering Model | Number of Samples | Format |
|---------------------|-----------------|-------------------|--------|
| `llama2_7b.json`   | LLaMA2-7B       | ~7K               | Alpaca JSON |
| `llama3_8b.json`   | LLaMA3-8B       | ~7K               | Alpaca JSON |
| `qwen2_7b.json`    | Qwen2-7B        | ~7K               | Alpaca JSON |


### 📂 Data Structure
Each file is in **Alpaca JSON format**:
```json
{
    "instruction": "Develop an original story with the topic \"home\".",
    "input": "",
    "output": "Ivan was always told to appreciate the home that he was fortunate to have..."
}
```