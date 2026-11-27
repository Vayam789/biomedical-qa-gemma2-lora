"""Gradio web interface: paste a medical abstract and get a yes/no/maybe prediction."""

import re
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ── Configuration ──────────────────────────────────────────────────
MODEL_ID = "google/gemma-2-2b-it"
ADAPTER_REPO = "VayamG/gemma-2-2b-pubmedqa-lora"  # Update to v2 once pushed
LABELS = ["yes", "no", "maybe"]

# ── Model Loading (runs once at startup) ───────────────────────────
print("Loading model (this takes ~30 seconds on first launch)...")

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_REPO)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    dtype=torch.float16,
    attn_implementation="eager",
    device_map="auto",
)

model = PeftModel.from_pretrained(base_model, ADAPTER_REPO)
model.config.use_cache = True
model.eval()

id_yes = tokenizer.encode("yes", add_special_tokens=False)[0]
id_no = tokenizer.encode("no", add_special_tokens=False)[0]
id_maybe = tokenizer.encode("maybe", add_special_tokens=False)[0]

print("✓ Model loaded successfully!")


# ── Prediction Function ───────────────────────────────────────────
def predict(question: str, context: str) -> dict:
    """Run the fine-tuned Gemma model and return class probabilities."""
    prompt = (
        "<start_of_turn>user\n"
        "You are a biomedical expert. Based on the following medical research context, "
        "answer the question with strictly one word: 'yes', 'no', or 'maybe'.\n\n"
        f"Context: {context}\n\n"
        f"Question: {question}\n\n"
        "Answer (yes/no/maybe):<end_of_turn>\n"
        "<start_of_turn>model\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to("cuda")

    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, [id_yes, id_no, id_maybe]].float()
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    return {label: float(prob) for label, prob in zip(LABELS, probs)}


# ── Gradio UI ─────────────────────────────────────────────────────
EXAMPLE_CASES = [
    [
        "Does green tea consumption reduce the risk of cardiovascular disease?",
        "A meta-analysis of 13 randomized controlled trials involving 1,367 participants "
        "found that green tea significantly reduced total cholesterol by 7.2 mg/dL and LDL "
        "cholesterol by 2.19 mg/dL compared to placebo. However, the effect on cardiovascular "
        "events was not directly measured in these trials.",
    ],
    [
        "Is aspirin effective for primary prevention of heart attacks in diabetic patients?",
        "The ASCEND trial randomized 15,480 diabetic patients to aspirin 100 mg daily vs "
        "placebo. After 7.4 years, aspirin reduced serious vascular events by 12% (rate ratio "
        "0.88, p=0.01) but increased major bleeding by 29% (rate ratio 1.29, p=0.003). The "
        "absolute benefit was largely offset by the bleeding hazard.",
    ],
    [
        "Can machine learning models predict sepsis onset in ICU patients?",
        "We developed a gradient-boosted decision tree model using 6 hours of vital signs "
        "and laboratory data from 31,000 ICU admissions. The model achieved an AUROC of 0.85 "
        "for predicting sepsis 4 hours before clinical recognition, outperforming the SOFA "
        "score (AUROC 0.68). External validation on a separate hospital cohort showed similar "
        "performance (AUROC 0.83).",
    ],
]

with gr.Blocks(title="BioMedQA: Gemma-2-2B + QLoRA", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🧬 BioMedQA: Clinical Question Answering\n"
        "Fine-tuned **Google Gemma-2-2B** with **QLoRA** on PubMedQA for biomedical evidence assessment.\n\n"
        "Paste a medical research abstract and question below to get a **yes / no / maybe** prediction "
        "with calibrated confidence scores."
    )
    with gr.Row():
        with gr.Column(scale=3):
            question_input = gr.Textbox(label="Clinical Question", lines=2, placeholder="e.g., Does Drug X reduce mortality?")
            context_input = gr.Textbox(label="Medical Research Context / Abstract", lines=8, placeholder="Paste the study abstract or key findings here...")
            submit_btn = gr.Button("Analyze", variant="primary")
        with gr.Column(scale=2):
            output_label = gr.Label(label="Prediction & Confidence", num_top_classes=3)

    gr.Examples(examples=EXAMPLE_CASES, inputs=[question_input, context_input])
    submit_btn.click(fn=predict, inputs=[question_input, context_input], outputs=output_label)

if __name__ == "__main__":
    demo.launch()
