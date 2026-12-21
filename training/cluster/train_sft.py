"""Supervised Fine-Tuning (SFT) script for Quant-Auditor v7.

Trains a LoRA adapter on Qwen/Qwen3-4B-Instruct-2507 using the traj-v7 dataset
(including both standard episodes and new negative episodes).

Usage:
    python train_sft.py --data ./data --model Qwen/Qwen3-4B-Instruct-2507 --out ./auditor-lora
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import shutil
import sys
import time

import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Train SFT adapter for Quant-Auditor v7")
    parser.add_argument("--data", type=str, default="./data",
                        help="Path to folder containing train.jsonl, val.jsonl, tools.json, card.json, and multiturn.py")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Instruct-2507",
                        help="Hugging Face model ID or path to local base model directory")
    parser.add_argument("--out", type=str, default="./auditor-lora",
                        help="Output directory for trained LoRA adapter")
    parser.add_argument("--ckpt", type=str, default="./ckpt",
                        help="Directory for training checkpoints")
    parser.add_argument("--report", type=str, default="./sft_report.json",
                        help="Path to output summary JSON report")
    parser.add_argument("--device", type=str, default="0",
                        help="CUDA device index (e.g. '0' for single GPU)")
    parser.add_argument("--max-len", type=int, default=8192,
                        help="Maximum sequence length")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--warmup", type=float, default=0.03, help="Warmup ratio")
    parser.add_argument("--max-steps", type=int, default=-1, help="Max optimizer steps (-1 for full epochs)")
    parser.add_argument("--eval-steps", type=int, default=25, help="Evaluation and checkpoint save frequency")
    parser.add_argument("--seed", type=int, default=3407, help="Random seed")
    parser.add_argument("--use-unsloth", action="store_true", default=None,
                        help="Explicitly enable unsloth (defaults to auto-detection)")
    parser.add_argument("--no-unsloth", dest="use_unsloth", action="store_false",
                        help="Disable unsloth and use standard HF/PEFT/bitsandbytes")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    t0 = time.time()
    data_dir = pathlib.Path(args.data).resolve()
    out_dir = pathlib.Path(args.out).resolve()
    ckpt_dir = pathlib.Path(args.ckpt).resolve()
    report_file = pathlib.Path(args.report).resolve()

    print("=================================================================")
    print("Quant-Auditor v7 SFT Cluster Training")
    print("=================================================================")
    print(f"Base model:       {args.model}")
    print(f"Dataset path:     {data_dir}")
    print(f"Output adapter:   {out_dir}")
    print(f"Max seq length:   {args.max_len}")
    print(f"LoRA config:      r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}")
    print(f"Training params:  epochs={args.epochs}, lr={args.lr}, grad_accum={args.grad_accum}, seed={args.seed}")
    print(f"CUDA available:   {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU device:       {torch.cuda.get_device_name(0)}")

    # Add data directory to sys.path to import multiturn.py
    sys.path.append(str(data_dir))
    try:
        from multiturn import IGNORE, load_split, tokenize_split
    except ImportError as e:
        raise SystemExit(f"Could not import multiturn from {data_dir}: {e}\n"
                         f"Make sure multiturn.py is present in the data folder.") from e

    # Check unsloth availability
    if args.use_unsloth is None:
        try:
            import unsloth  # noqa: F401 - only checks that it is installed
            use_unsloth = True
            print("Auto-detected Unsloth: True")
        except ImportError:
            use_unsloth = False
            print("Auto-detected Unsloth: False (using HF PEFT + bitsandbytes fallback)")
    else:
        use_unsloth = args.use_unsloth
        print(f"Unsloth enabled by flag: {use_unsloth}")

    from transformers import AutoTokenizer

    print("\nLoading tokenizer...")
    chat_tok = AutoTokenizer.from_pretrained(args.model)

    print("\nLoading and tokenizing dataset splits...")
    train_eps, tools = load_split(data_dir, "train")
    val_eps, _ = load_split(data_dir, "val")

    train_rows, train_report = tokenize_split(chat_tok, train_eps, tools, max_len=args.max_len)
    val_rows, val_report = tokenize_split(chat_tok, val_eps, tools, max_len=args.max_len)

    print(f"Train split tokens: {json.dumps(train_report)}")
    print(f"Val split tokens:   {json.dumps(val_report)}")
    assert train_report["kept"] >= 0.98 * train_report["episodes"], "Many episodes over max_len!"

    # Shuffle train rows with fixed seed
    random.Random(args.seed).shuffle(train_rows)

    # Inspect one tokenized sample
    sample_row = next(x for x in train_rows if sum(t != IGNORE for t in x["labels"]) > 0)
    trained = [t if lab != IGNORE else None for t, lab in zip(sample_row["input_ids"], sample_row["labels"])]
    spans, cur = [], []
    for t in trained + [None]:
        if t is None and cur:
            spans.append(chat_tok.decode(cur))
            cur = []
        elif t is not None:
            cur.append(t)
    print(f"\nSample tokenized span check (id: {sample_row['id']}, {len(sample_row['input_ids'])} tokens):")
    for s in spans[:2]:
        print("  >>>", s[:200].replace("\n", "\\n"))

    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    print("\nLoading base model with 4-bit quantization and LoRA...")
    if use_unsloth:
        from unsloth import FastLanguageModel

        model, tok = FastLanguageModel.from_pretrained(
            model_name=args.model, max_seq_length=args.max_len, load_in_4bit=True, dtype=torch.float16
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
        )
    else:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        tok = chat_tok
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            device_map={"": 0},
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=targets,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model.print_trainable_parameters()
    if torch.cuda.is_available():
        print(f"GPU memory allocated after model load: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    cols = ("input_ids", "labels", "attention_mask")
    train_ds = Dataset.from_list([{k: r[k] for k in cols} for r in train_rows])
    val_ds = Dataset.from_list([{k: r[k] for k in cols} for r in val_rows])

    total_steps = args.max_steps if args.max_steps > 0 else -(-len(train_rows) // args.grad_accum) * args.epochs
    warmup_steps = max(1, round(args.warmup * total_steps))
    print(f"\n{len(train_rows)} episodes, {total_steps} optimizer steps, {warmup_steps} warmup steps")

    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        weight_decay=0.0,
        optim="adamw_8bit",
        fp16=True,
        bf16=False,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
        **({} if use_unsloth else {
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False}
        }),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=IGNORE),
    )

    resume_ckpt = any(ckpt_dir.glob("checkpoint-*")) if ckpt_dir.exists() else False
    if resume_ckpt:
        print(f"Resuming training from checkpoint in {ckpt_dir}...")

    print("\nStarting SFT training loop...")
    t_train = time.time()
    train_result = trainer.train(resume_from_checkpoint=True if resume_ckpt else None)
    train_duration = (time.time() - t_train) / 60.0
    print(f"\nTraining completed in {train_duration:.1f} minutes.")
    print(train_result)

    print("\nRunning final validation evaluation...")
    final_eval = trainer.evaluate()
    print("Final evaluation:", final_eval)

    # Save final LoRA adapter
    print(f"\nSaving adapter to {out_dir}...")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    chat_tok.save_pretrained(str(out_dir))

    # Ensure adapter_config has the right base model path for serving/inference
    cfg_path = out_dir / "adapter_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["base_model_name_or_path"] = args.model
        cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    # Sample generation verification on a validation turn
    print("\nVerifying inference on a validation sample...")
    if use_unsloth:
        FastLanguageModel.for_inference(model)
    model.eval()

    sample_ep = val_eps[0]
    enc = chat_tok.apply_chat_template(
        sample_ep["messages"][:2],
        tools=tools,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    with torch.no_grad():
        gen_out = model.generate(
            input_ids=enc["input_ids"].to(model.device),
            attention_mask=enc["attention_mask"].to(model.device),
            max_new_tokens=200,
            do_sample=False
        )
    sample_text = chat_tok.decode(gen_out[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
    print(f"Prompt ID: {sample_ep['id']}")
    print("Model response:", sample_text)

    # Save summary report
    logs = trainer.state.log_history
    report = {
        "model": args.model,
        "max_len": args.max_len,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "targets": targets},
        "train": {
            "epochs": args.epochs, "lr": args.lr, "grad_accum": args.grad_accum,
            "warmup": args.warmup, "max_steps": args.max_steps, "seed": args.seed, "unsloth": use_unsloth
        },
        "data": {"train": train_report, "val": val_report},
        "train_loss": [(x["step"], x["loss"]) for x in logs if "loss" in x],
        "eval_loss": [(x["step"], x["eval_loss"]) for x in logs if "eval_loss" in x],
        "final_eval": final_eval,
        "sample_first_turn": {"id": sample_ep["id"], "model": sample_text},
        "minutes": round((time.time() - t0) / 60.0, 1),
    }

    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"\nSaved report to {report_file}")

    # Remove temporary checkpoints and create zip archive of adapter
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    zip_out = out_dir.parent / "auditor-lora"
    shutil.make_archive(str(zip_out), "zip", str(out_dir))
    print(f"Created adapter archive: {zip_out}.zip")
    print("\nTraining workflow completed successfully!")


if __name__ == "__main__":
    main()
