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
    cpt_note = (f"We ran CPT for {len(loss)} optimizer steps, which is exactly one pass over the training windows. "
                f"Averaging the loss over each quarter of the run gives {', '.join(f'{v:.3f}' for v in groups)}. "
                "Step-to-step values jump around because some windows are easy tables and others are dense lists "
                "of exceptions, so we read the trend from the quarterly means rather than from single steps. "
                "The number that actually matters comes from the held-out publication: mean negative log-likelihood "
                f"went from {base['eval']['mean_nll']:.4f} nats per token before CPT to {cpt['eval']['mean_nll']:.4f} after.")
    ppl_note = (f"Perplexity was measured on Publication 550, which gave {cpt['eval']['targets']:,} next-token targets. "
                f"The base model scored {bp:.4f} and the CPT model scored {cp:.4f}, a drop of {delta:.2f}%. "
                f"That is {in_range} the 10–40% range the brief gives as a guide. This publication was kept out of "
                "both training and tuning. We should be careful about what this shows, though: a lower perplexity "
                "means the model is more at home with the style of tax writing, not that its answers get the rule right.")
    general = []
    for q, first, second, target in zip(GENERAL, base["general"], cpt["general"], ["paris", "100°c", "mars"]):
        verdict = ("Retained" if target in second.casefold() else "Degraded") if target in first.casefold() else "Base miss"
        general.append((q, first, second, verdict))
    cases = [
        ("Filing and payment", "Pub. 17, pp. 13–14: extra filing time does not extend the payment deadline.",
         "The base model, the CPT model and Adapter A all wrongly answer yes. Only Adapter B states the rule properly: an extension to file is not an extension to pay. Correct."),
        ("Dependent care", "Pub. 503, p. 7: day camp may qualify; an overnight camp does not.",
         "The earlier models just talk about what happens at camp. Adapter B does contrast day and overnight camp in a few words, but it stops short of saying that only the day camp counts toward the credit. Partially correct."),
        ("Selling a home", "Pub. 523, p. 15: subtract eligible selling expenses from price to obtain amount realized.",
         "Adapter B sets up gain as sale price minus cost, which is the right starting point, but it leaves out selling expenses entirely, and calling the gain 'zero' when the house sells below cost misses that this is a loss. Incorrect on the key point."),
    ]
    off = read("adapter_off.json")["domain"]
    control_note = (
        "To isolate the effect of the adapter, we ran the same NF4 checkpoint twice, once with the adapter off and "
        "once with it on, keeping quantization, tokenizer, prompts and greedy decoding the same. Any difference "
        "can therefore be put down to the adapter. Without it, the model makes the same filing mistake again and "
        "wanders into long, loosely related lists about camps and home gains. With Adapter B switched on, the "
        "answers are short and to the point, much like the training responses, and the filing rule comes out "
        "right. Counting it up, the chosen adapter gets 1 of 3 probes fully right and a second partly right, "
        "compared with 0 of 3 when it is off. It also still answers the general-knowledge probes (Paris, 100°C, Mars) correctly."
    )
    exposure_note = ("One caveat on the probes: the 40 training pairs contain reworded versions of all three of them, "
                     "covering the payment deadline, overnight camp and advertising costs on a home sale. So the "
                     "probes test whether the model can handle new wording of rules it has already seen; they "
                     "should not be read as a held-out accuracy figure. Completion loss was computed separately "
                     "on the ten reserved questions.")
    runs = sft["adapters"]
    adapter_rows = [(n, r["config"], f"{r['trainable']:,}", r["steps"], f"{r['eval_loss_before']:.4f}",
                     f"{r['eval_loss_after']:.4f}", f"{100 * (1 - r['eval_loss_after'] / r['eval_loss_before']):.1f}%")
                    for n, r in runs.items()]
    sft_note = (f"We trained both adapters on the same 40 pairs for {sft['epochs']} epochs, or {sft['steps']} updates each. "
                + " ".join(f"For Adapter {n}, held-out completion loss moved from {r['eval_loss_before']:.4f} to "
                           f"{r['eval_loss_after']:.4f}." for n, r in runs.items())
                + f" Since Adapter {sft['best']} ended with the lower held-out loss, it is the one carried forward to B3. "
                "It is worth noting that this loss is computed with teacher forcing, so it tells us how well the "
                "model predicts the reference answer token by token, not whether an answer it generates on its own "
                "arrives at the correct conclusion.")
    clean_note = (f"None of the ten documents was dropped by any filter, so the filters cannot be ranked by how much "
                  f"they removed. The cleaning step did change the text, however. The word count (split on whitespace) "
                  f"went from {sum(d['raw_words'] for d in docs):,} to {sum(d['clean_words'] for d in docs):,}. "
                  "Most of this comes from stripping print marks and dot leaders and from joining words that were "
                  "hyphenated across line breaks, so a lower count does not mean real content was lost.")
    check_note = ("For the spot-check, we drew a seeded sample of 12 pairs and compared each answer with the PDF pages "
                  "it cites. Two of these were especially useful: Pub. 503 p. 7, which separates preschool care from "
                  "kindergarten tuition, and Pub. 550 p. 83, which says reinvested shares begin a new holding period. "
                  "The page references are kept in the source table, even though the training JSONL deliberately "
                  "contains only the instruction and response fields.")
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
    doc.add_paragraph(f"Putting the results together, CPT cut held-out perplexity by {delta:.1f}% and the model still knew all three general facts afterwards. Between the two adapters, the larger Adapter B (attention plus MLP) brought held-out completion loss down further and was the only model to get the filing-deadline question right, which suggests the extra adapter capacity was useful even with this little data. The gains are limited, though: two of the three probes are still incomplete or wrong, and passing three general prompts is not enough to rule out forgetting in other areas.")
    doc.add_paragraph(repeat_note)
    doc.add_paragraph("AI assistance was used for implementation and question drafting. Source references, the seeded review sample and model outputs are retained for independent review.")
    doc.save(ROOT / "Group153_Report.docx")
 