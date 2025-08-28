# Small Language Model Performance Study

A comprehensive scientific experiment repository for evaluating small language models (SLMs) on multi-turn conversational tasks using the MT-Bench-101 dataset. This study measures performance across multiple dimensions: accuracy, energy efficiency, memory usage, and computational requirements.

## 🎯 Research Objectives

This repository implements a systematic evaluation framework to:

- **Assess conversational capabilities** of small language models across 13 distinct task types
- **Measure energy consumption** and computational efficiency during inference
- **Analyze memory usage patterns** for resource-constrained deployment scenarios
- **Compare performance** across multiple SLM architectures ranging from 360M to 2B parameters

## 📊 Dataset: MT-Bench-101

The experiment uses the MT-Bench-101 dataset, which contains **1,388 multi-turn conversational examples** across 13 task categories:

| Task Code | Description | Focus Area |
|-----------|-------------|------------|
| **CM** | Conversation Memory | Recalling and utilizing previous conversation context |
| **SI** | Separate Input | Handling task requirements and content in different turns |
| **AR** | Anaphora Resolution | Understanding pronouns and referential expressions |
| **TS** | Topic Shift | Adapting to conversation topic changes |
| **CC** | Confounding Conversations | Distinguishing similar but different queries |
| **CR** | Content Rephrasing | Maintaining meaning while changing expression |
| **FR** | Format Rephrasing | Changing presentation format while preserving content |
| **SC** | Self-Correction | Correcting errors when pointed out |
| **SA** | Self-Affirmation | Maintaining correct responses when challenged |
| **MR** | Mathematical Reasoning | Multi-turn mathematical problem solving |
| **GR** | General Reasoning | Multi-turn logical reasoning tasks |
| **IC** | Insufficient Clarification | Asking clarifying questions for ambiguous inputs |
| **PI** | Proactive Interaction | Engaging proactively in conversations |

## 🏗️ Architecture & Implementation

### Core Components

1. **`main.py`** - Primary inference engine with comprehensive monitoring
2. **`evaluation_script.py`** - Automated evaluation using Gemini 2.5 Flash Lite
3. **`mtbench101.jsonl`** - MT-Bench-101 dataset
4. **`results/`** - Model performance data and evaluations

### Measurement Framework

The study implements multi-dimensional performance monitoring:

#### ⚡ Energy Monitoring
- **pyRAPL integration** for Intel RAPL (Running Average Power Limit) measurements
- **Microsecond-precision** energy consumption tracking
- **Package-level power measurement** during inference

#### 🧠 Memory Profiling
- **Baseline memory establishment** before inference
- **Peak memory tracking** during model execution
- **Memory cleanup protocols** for accurate measurements

#### ⏱️ Performance Metrics
- **Inference time measurement** with microsecond precision
- **Token generation rate** analysis
- **Model loading and initialization overhead**

## 🔬 Experimental Setup

### Hardware Requirements

- **Intel CPU** with RAPL support for energy measurements
- **Linux environment** (for `/sys/class/powercap/intel-rapl/` access)
- **Sufficient RAM** for model loading (varies by model size)

### Software Dependencies

```bash
pip install -r requirements.txt
```

Key dependencies:
- `ollama` - Local LLM inference
- `pyRAPL` - Energy measurement
- `psutil` - System resource monitoring
- `google-generativeai` - Automated evaluation

### Model Configuration

Current study includes 9 small language models:

| Model | Parameters |
|-------|------------|
| SmolLM2 | 360M |
| Qwen2 | 0.5B |
| TinyLlama | 1.1B |
| Gemma3 | 1B |
| Llama3.2 | 1B |
| Qwen2 | 1.5B |
| DeepSeek-R1 | 1.5B |
| StableLM2 | 1.6B |
| Gemma2 | 2B |

## 🚀 Usage

### Running Inference Experiments

1. **Configure model in `main.py`:**
```python
MODEL_NAME = "gemma3:1b"  # Adjust for target model
OUTPUT_FILE = os.path.join("results", "gemma3-1b.jsonl")
```

2. **Execute inference with monitoring:**
```bash
python main.py
```

3. **Monitor real-time progress:**
- Task-by-task processing updates
- Energy consumption tracking
- Memory usage monitoring
- Response generation streaming

### Automated Evaluation

Run comprehensive evaluation using Gemini 2.5 Flash Lite:

```bash
python evaluation_script.py
```

The evaluation script:
- Processes all result files in `results/`
- Applies task-specific evaluation criteria
- Generates detailed performance scores (1-10 scale)
- Provides qualitative analysis with strengths/weaknesses

### Environment Setup

1. **Install Ollama and pull models:**
```bash
ollama pull gemma3:1b
ollama pull qwen2:0.5b
# ... additional models
```

2. **Configure energy monitoring permissions:**
```bash
sudo chmod o+r /sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj
```

3. **Set up Gemini API for evaluation:**
```bash
export GEMINI_API_KEY="your_api_key_here"
```

## 📈 Results Structure

Each experiment generates comprehensive performance data:

```json
{
  "id": 1,
  "task": "GR",
  "response": "Model generated response...",
  "inference_time_seconds": 4.2642,
  "energy_joules": 28.700855,
  "peak_memory_mb": 96.71,
  "baseline_memory_mb": 96.31,
  "model_name": "gemma3:1b",
  "score": 9.0,
  "explanation": "Detailed evaluation...",
  "strengths": "Accuracy, integration...",
  "weaknesses": "Minor reasoning gaps...",
  "evaluation_status": "success"
}
```

## 🔍 Task-Specific Prompting

The framework implements specialized prompting strategies for each task type:

```python
TASK_PROMPTS = {
    "CM": "Use information from conversation history to answer accurately...",
    "MR": "Work through mathematical problems step by step...",
    "IC": "Ask clarifying questions for ambiguous inputs...",
    # ... 13 total task-specific prompts
}
```

## 📊 Analysis Capabilities

The repository enables multi-dimensional analysis:

- **Performance vs. Model Size**: Scaling laws for small models
- **Energy Efficiency Rankings**: Joules per token metrics
- **Memory Usage Patterns**: Peak memory requirements
- **Task-Specific Strengths**: Per-category performance analysis
- **Multi-Turn Capability Assessment**: Conversation coherence metrics

## 🤝 Contributing

This is a scientific research repository. For contributions:

1. Maintain experimental reproducibility
2. Document methodology changes
3. Validate measurements across hardware configurations
4. Follow established evaluation protocols

## 📄 License

This repository is designed for academic and research purposes. Please cite appropriately if used in publications.

## 📞 Contact

For questions about experimental methodology or results interpretation, please open an issue in this repository.
