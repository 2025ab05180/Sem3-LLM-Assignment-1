import json
from statistics import mean

import nbformat
from docx import Document
from docx.shared import Inches, Pt

from src.corpus import RESULTS, ROOT
from src.training import CPT_LR, GENERAL, MAX_NEW_TOKENS


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def publish(notebook):
    base, cpt, sft = (read(name) for name in ("baseline.json", "cpt_eval.json", "sft.json"))
    sources, packing, loss = (read(name) for name in ("sources.json", "packing.json", "cpt_loss.json"))
    quality = read("instructions.json")
    docs = sources["documents"].values()
    q = max(1, len(loss) // 4)
    groups = [mean(v for _, v in loss[i:i + q]) for i in range(0, len(loss), q)][:4]
    bp, cp = base["eval"]["ppl"], cpt["eval"]["ppl"]
    delta = (1 - cp / bp) * 100
    in_range = "within" if 10 <= delta <= 40 else ("above" if delta > 40 else "below")
    cpt_note = (f"CPT ran {len(loss)} optimizer steps, one full pass over the training windows. Mean training loss "
                f"by quarter of the run was {', '.join(f'{v:.3f}' for v in groups)}. Individual steps are noisy "
                "because each window differs in difficulty (tables versus dense exceptions), so the moving mean "
                "is the better guide to the trend. The decisive comparison is on the held-out publication: "
                f"{base['eval']['mean_nll']:.4f} nats per token before CPT versus {cpt['eval']['mean_nll']:.4f} after.")
    ppl_note = (f"Publication 550 supplied {cpt['eval']['targets']:,} next-token targets. Base perplexity was "
                f"{bp:.4f}; after CPT it was {cp:.4f}, a {delta:.2f}% reduction, {in_range} the brief's "
                "illustrative 10–40% range. The held-out publication was never used for training or tuning. "
                "Lower perplexity shows familiarity with tax prose; it is not by itself evidence that generated "
                "answers state the correct rule.")
    general = []
    for q, first, second, target in zip(GENERAL, base["general"], cpt["general"], ["paris", "100°c", "mars"]):
        verdict = ("Retained" if target in second.casefold() else "Degraded") if target in first.casefold() else "Base miss"
        general.append((q, first, second, verdict))
    cases = [
        ("Filing and payment", "Pub. 17, pp. 13–14: extra filing time does not extend the payment deadline.",
         "Base, CPT and Adapter A wrongly say yes. Adapter B gives the correct rule: the filing extension does not extend the time to pay. Correct."),
        ("Dependent care", "Pub. 503, p. 7: day camp may qualify; an overnight camp does not.",
         "Earlier models describe camp activities. Adapter B gives a concise day-versus-night contrast but never says that only day camp qualifies for the credit. Partially correct."),
        ("Selling a home", "Pub. 523, p. 15: subtract eligible selling expenses from price to obtain amount realized.",
         "Adapter B correctly frames gain as sale price minus cost, but omits the role of selling expenses, and its 'gain is zero' for a sale below cost ignores that this is a loss. Incorrect on the key point."),
    ]
    off = read("adapter_off.json")["domain"]
    control_note = (
        "Switching the adapter off on the same NF4 checkpoint holds quantization, tokenizer, prompts and greedy "
        "decoding fixed, so differences come from the adapter alone. With it off, the model repeats the filing "
        "error and drifts into long, unfocused lists about camps and home gains. With Adapter B on, answers become "
        "short and direct in the style of the training data, and the filing rule is corrected. Overall the "
        "selected adapter fully answers 1 of 3 probes and partially answers a second, versus 0 of 3 with the "
        "adapter off. The general-knowledge probes (Paris, 100°C, Mars) are still answered correctly with Adapter B."
    )
    exposure_note = ("The 40 training pairs include paraphrases of all three probes: the original payment "
                     "deadline, overnight camp and advertising on a home sale. These are checks of transfer "
                     "to different wording for familiar rules, not a held-out accuracy estimate. "
                     "The ten reserved questions were used separately for completion loss.")
    runs = sft["adapters"]
    adapter_rows = [(n, r["config"], f"{r['trainable']:,}", r["steps"], f"{r['eval_loss_before']:.4f}",
                     f"{r['eval_loss_after']:.4f}", f"{100 * (1 - r['eval_loss_after'] / r['eval_loss_before']):.1f}%")
                    for n, r in runs.items()]
    sft_note = (f"Both adapters were trained for {sft['epochs']} epochs ({sft['steps']} updates) on the same 40 pairs. "
                + " ".join(f"Adapter {n} changed held-out completion loss from {r['eval_loss_before']:.4f} to "
                           f"{r['eval_loss_after']:.4f}." for n, r in runs.items())
                + f" Adapter {sft['best']} had the lower held-out loss and is used in B3. The loss is teacher-forced: "
                "it measures how well reference answer tokens are predicted, not whether a freely generated "
                "answer reaches the right conclusion.")
    clean_note = (f"All ten documents survived every filter, so no document-level filter removed more than "
                  f"another. Cleaning still changed the input: {sum(d['raw_words'] for d in docs):,} "
                  f"whitespace-delimited words became {sum(d['clean_words'] for d in docs):,}. Removing "
                  "print marks and dot leaders and rejoining line-break hyphenation changes the count "
                  "without necessarily removing substantive text.")
    check_note = ("A seeded 12-pair review compared the answer with its cited PDF pages. Two useful checks were "
                  "Pub. 503 p. 7 (preschool care is not the same as kindergarten tuition) and Pub. 550 p. 83 "
                  "(reinvested shares start a new holding period). The source table retains page references "
                  "even though the training JSONL intentionally has only instruction and response keys.")
    repeat_note = ("All corpus, split, packing and audit files are regenerated deterministically from the pinned "
                   "sources and seed. GPU training is seeded, but weights and generated wording are not guaranteed "
                   "to be bit-identical across hardware.")
    md = ["## Interpretation of the submitted run", clean_note, cpt_note, ppl_note, repeat_note,
          "**General knowledge: side-by-side verdicts.** The full continuations are in A5. "
          "Retention means that the target fact survived; it does not endorse every detail. In particular, "
          "the CPT water answer gives 100°C but adds an irrelevant 15°C and a wrong altitude claim.",
          "| Probe | Base opening | CPT opening | Verdict |\n|---|---|---|---|\n" +
          "\n".join(f"| {q} | {a.split('.')[0]}. | {b.split('.')[0]}. | {v} |" for q,a,b,v in general),
          check_note, sft_note,
          "| Adapter | Configuration | Trainable | Updates | Held-out loss before | After | Change |\n|---|---|---|---|---|---|---|\n" +
          "\n".join("| " + " | ".join(map(str, r)) + " |" for r in adapter_rows), exposure_note,
          "| Domain probe | Source-based expectation | Reading of the generated answers |\n|---|---|---|\n" +
          "\n".join(f"| {p} | {expected} | {note} |" for p, expected, note in cases),
          "**B3 control: the same 4-bit checkpoint, adapter switched off and on.**",
          f"| Probe | Adapter off | Adapter {sft['best']} on |\n|---|---|---|\n" +
          "\n".join(f"| {p} | {' '.join(a.split())} | {' '.join(b.split())} |"
                    for (p, _, _), a, b in zip(cases, off, sft["domain"], strict=True)),
          control_note, f"These judgments apply to greedy continuations of up to {MAX_NEW_TOKENS} new tokens. "
          "This model is not reliable for tax advice."]
    notebook.cells = [c for c in notebook.cells if c.id != "discussion"]
    cell = nbformat.v4.new_markdown_cell("\n\n".join(md))
    cell.id = "discussion"
    notebook.cells.append(cell)

    doc = Document()
    doc.core_properties.title = "Domain adaptation for US individual tax questions"
    doc.core_properties.author = "Group 153"
    sect = doc.sections[0]
    sect.top_margin = sect.bottom_margin = Inches(.7)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    sect.header.paragraphs[0].text = "AIMLCZG536   /   LARGE LANGUAGE MODELS FOR GENERATIVE AI"
    sect.footer.paragraphs[0].text = "Group 153   ·   Assignment 1A   ·   Tax year 2024"

    def table(headers, rows):
        t = doc.add_table(rows=1, cols=len(headers))
        t.style = "Light Shading Accent 1"
        for cell, value in zip(t.rows[0].cells, headers):
            cell.text = value
        for row in rows:
            for cell, value in zip(t.add_row().cells, row):
                cell.text = str(value)

    doc.add_heading("Can a small language model learn the language of tax?", 0)
    doc.add_paragraph("Assignment 1A   |   Variant 1: Financial Q&A   |   Group 153")
    table(("Group member", "BITS Pilani WILP email"), [
        ("ASWATHY H", "2025ab05203@wilp.bits-pilani.ac.in"), ("ARTHIKA G", "2025ab05180@wilp.bits-pilani.ac.in"),
        ("ARUL KUMARI A", "2025aa05603@wilp.bits-pilani.ac.in"), ("SRINEVEDA R S", "2025ab05206@wilp.bits-pilani.ac.in")])
    doc.add_heading("Study design", 1)
    doc.add_paragraph("The experiment separates two goals: predicting the next token in an IRS publication and answering a user's question about a tax rule. All ten publications come from the IRS archive for the same tax year. The notebook lists every URL; the source manifest records the file digests.")
    table(("Corpus measure", "Observed"), [
        ("PDF pages / documents", f"{sum(d['pages'] for d in docs)} / {len(docs)}"),
        ("After length / deduplication / English filters", " / ".join(str(sources["counts"][k]) for k in ("length","deduplication","English"))),
        ("Total tokens / mean per publication (with boundaries)", f"{packing['total_tokens']:,} / {packing['mean_tokens']:,.1f}"),
        ("Packed windows, training / evaluation", f"{packing['packed']['train']['windows']} / {packing['packed']['eval']['windows']} at {packing['context']:,} tokens")])
    doc.add_paragraph(clean_note)
    doc.add_heading("Where the split matters", 2)
    doc.add_paragraph("One whole publication was held out before packing. This prevents its windows from entering the CPT training set. By document count that is 10%; by token count it is larger because Publication 550 is long. Related publications can still describe the same tax rule.")
    doc.add_page_break()
    doc.add_heading("Continual pre-training", 0)
    arch = base["architecture"]
    doc.add_paragraph(f"SmolLM-360M-Instruct has {arch['trainable']:,} trainable parameters, {arch['layers']} decoder layers and {arch['heads']} attention heads ({arch['kv_heads']} key/value heads). Hidden size {arch['hidden']} divided by {arch['heads']} gives {arch['head_dim']} dimensions per head. The output head and configured vocabulary both have {arch['vocab']:,} entries.")
    doc.add_paragraph(f"On a 4 GB RTX A500 Laptop GPU, full-weight CPT used bfloat16, activation checkpointing and Adafactor. Each step used a single full context window, for one complete pass over all {len(loss)} training windows. A 5% warmup preceded cosine decay from a peak learning rate of {CPT_LR:g}.")
    doc.add_picture(str(RESULTS / "cpt_loss.png"), width=Inches(5.5))
    doc.add_paragraph(cpt_note)
    doc.add_paragraph(ppl_note)
    table(("General probe", "Base → CPT target fact", "Verdict"), [
        (q, f"{fact} → {fact}" if v=="Retained" else "See notebook outputs", v)
        for (q, _, _, v), fact in zip(general, ["Paris", "100°C", "Mars"])])
    doc.add_paragraph("No new failure appears on these probes. The boiling-point response is awkward in both versions; retaining an answer does not make all of its wording accurate.")
    doc.add_page_break()
    doc.add_heading("Instruction tuning and answer quality", 0)
    doc.add_paragraph(f"Five pairs per publication give {quality['pairs']} examples: 17 procedural, 19 comparative and 14 factual. One pair per source is held out, leaving {quality['train']} for training and {quality['evaluation']} for evaluation. The shortest answer is {quality['minimum_words']} words; the most common three-word opening accounts for {quality['maximum_opening_share']:.0%} of questions.")
    doc.add_paragraph(check_note)
    doc.add_heading("Two QLoRA adapter settings", 2)
    doc.add_paragraph("The saved CPT checkpoint was reloaded in NF4 with double quantization and bfloat16 compute. Two LoRA settings were trained under identical data, seed and schedule. The chat template delimits the user prompt and assistant answer; prompt tokens do not contribute to the supervised loss.")
    table(("Adapter", "Configuration", "Trainable", "Updates", "Loss before", "Loss after", "Change"), adapter_rows)
    doc.add_paragraph(sft_note)
    doc.add_paragraph(exposure_note)
    table(("Probe and expected rule", "What changed after training"), [(p + "\n" + e, n) for p,e,n in cases])
    doc.add_heading("Conclusion", 2)
    doc.add_paragraph(control_note)
    doc.add_paragraph(f"CPT lowered held-out perplexity by {delta:.1f}% while keeping the three general facts. Of the two adapters, the larger Adapter B (attention plus MLP) reduced held-out completion loss more and produced the only correct filing-deadline answer, so extra adapter capacity helped on this small dataset. Even so, two of three probes remain incomplete or wrong, and three general prompts cannot rule out forgetting elsewhere.")
    doc.add_paragraph(repeat_note)
    doc.add_paragraph("AI assistance was used for implementation and question drafting. Source references, the seeded review sample and model outputs are retained for independent review.")
    doc.save(ROOT / "Group153_Report.docx")
