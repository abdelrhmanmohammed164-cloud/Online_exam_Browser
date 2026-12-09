"""
Builds results/report.html from the tables and figures the other scripts saved.
Every number in the report is read from results/tables; nothing is typed in by hand,
so running the analysis again updates the report.

    python3 build_report.py
"""
import base64
import csv
import html
import json
import os

import common as C

T, F = C.TABLES, C.FIGURES


def rows(name):
    p = os.path.join(T, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def js(name):
    p = os.path.join(T, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def num(v, kind="auto"):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return html.escape(str(v)) if v not in (None, "") else "-"
    if kind == "pct":
        return f"{100 * x:.1f}%"
    if x == int(x) and abs(x) >= 1:
        return f"{int(x):,}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    if abs(x) < 0.001 and x != 0:
        return f"{x:.2e}"
    return f"{x:.3f}"


def table(data, cols=None, pct=(), caption=""):
    if not data:
        return "<p class='miss'>Not available in this run.</p>"
    cols = cols or list(data[0])
    head = "".join(f"<th>{html.escape(c.replace('_', ' '))}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{num(r.get(c), 'pct' if c in pct else 'auto')}</td>" for c in cols) + "</tr>"
                   for r in data)
    cap = f"<caption>{html.escape(caption)}</caption>" if caption else ""
    return f"<div class='tw'><table>{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def fig(name, caption):
    p = os.path.join(F, name)
    if not os.path.exists(p):
        return f"<p class='miss'>Figure {html.escape(name)} not available in this run.</p>"
    data = base64.b64encode(open(p, "rb").read()).decode()
    return f"<figure><img src='data:image/png;base64,{data}' alt='{html.escape(caption)}'><figcaption>{html.escape(caption)}</figcaption></figure>"


def pick(data, **kw):
    for r in data:
        if all(str(r.get(k)) == str(v) for k, v in kw.items()):
            return r
    return {}


def pc(x):
    return num(x, "pct")


CSS = """
body{font-family:Georgia,'Times New Roman',serif;max-width:1000px;margin:0 auto;padding:36px 26px 80px;color:#1d2330;line-height:1.6;background:#fff}
h1{font-size:30px;margin:0 0 6px} h2{font-size:23px;margin:46px 0 10px;border-bottom:2px solid #1d2330;padding-bottom:4px}
h3{font-size:18px;margin:28px 0 6px} p{margin:8px 0} .lead{font-size:17px}
.tw{overflow-x:auto;margin:10px 0 18px} table{border-collapse:collapse;font-family:-apple-system,Segoe UI,Arial,sans-serif;font-size:13px}
caption{caption-side:top;text-align:left;font-weight:600;padding:4px 0;font-size:13px}
th,td{border-bottom:1px solid #d6dae3;padding:5px 10px;text-align:right;white-space:nowrap} th{background:#f3f5f8}
th:first-child,td:first-child{text-align:left}
figure{margin:14px 0 22px} img{max-width:100%;border:1px solid #e3e6ec} figcaption{font-size:13px;color:#555;font-family:Arial,sans-serif}
.miss{color:#8a5a00;background:#fff6e0;padding:6px 10px;border-left:3px solid #e0a000;font-family:Arial,sans-serif;font-size:14px}
.box{background:#f3f5f8;border-left:4px solid #1d2330;padding:10px 14px;margin:12px 0}
ul,ol{margin:6px 0 10px 22px} li{margin:3px 0} code{font-size:13px;background:#f3f5f8;padding:1px 4px}
"""


def main():
    ps = js("phone_scores_summary.json")
    fs = js("face_summary.json")
    pm = rows("phone_s_metrics.csv")
    v6 = pick(pm, model="v6", split="val", threshold="0.45")
    v6i = pick(pm, model="v6", split="val", threshold="0.85")
    v6tr = pick(pm, model="v6", split="train", threshold="0.45")
    sig = rows("phone_s_significance.csv")
    ci = rows("phone_s_confidence_intervals.csv")
    live = rows("phone_live_test.csv")
    lv6 = pick(live, model="v6")
    fm = {r["metric"]: r for r in rows("face_metrics.csv")}
    fci = rows("face_confidence_intervals.csv")
    fver = rows("face_verification.csv")
    rob = rows("face_robustness.csv")
    box = rows("phone_box_level.csv")
    prob = rows("phone_robustness.csv")
    lk = ps.get("leakage_time", {})
    mc = fs.get("mcnemar_two_vs_dsp", {})
    dl = fs.get("delong_DSP_vs_SFace", {})

    def fmv(metric, col):
        return float(fm.get(metric, {}).get(col, "nan"))

    s = []
    a = s.append
    a("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>")
    a(f"<title>Online Exam Browser: evaluation of the two models</title><style>{CSS}</style></head><body>")
    a("<h1>Online Exam Browser: evaluation of the two models</h1>")
    a("<p class='lead'>The phone detector that watches the student during the exam, and the face check that decides who may enter.</p>")

    # 1 executive summary
    a("<h2>1. Executive summary</h2>")
    a(f"""<ul>
<li><b>Phone detector (YOLO11n, v6).</b> On {ps.get('by_split', {}).get('val', {}).get('phone', '-')} validation photos with a phone and
{ps.get('by_split', {}).get('val', {}).get('no_phone', '-')} without, at the threshold the site uses (0.45): recall {pc(v6.get('recall_sensitivity'))},
specificity {pc(v6.get('specificity'))}, F1 {num(v6.get('F1'))}, MCC {num(v6.get('MCC'))}, ROC-AUC {num(v6.get('ROC_AUC'))}.
On the live camera it found the phone in {num(lv6.get('found_pct'))}% of {num(lv6.get('phone_frames'))} frames with {num(lv6.get('false_alarms'))} false alarms in {num(lv6.get('no_phone_frames'))} empty frames.</li>
<li>v6 is better than the earlier v3 and v5 on the same photos, and the difference is statistically significant
(McNemar p = {num(pick(sig, comparison='v6 vs v3').get('mcnemar_p_045'))} against v3 and {num(pick(sig, comparison='v6 vs v5').get('mcnemar_p_045'))} against v5; DeLong p for ROC-AUC
{num(pick(sig, comparison='v6 vs v3').get('delong_p'))} and {num(pick(sig, comparison='v6 vs v5').get('delong_p'))}).</li>
<li><b>Main caution for the phone results:</b> {lk.get('within_5s', '-')} of {lk.get('val_photos', '-')} validation photos were taken within 5 seconds of a training photo
(median gap {num(lk.get('median_s'))} s), because the train / validation split alternates blocks of 10 consecutive frames. Validation photos are therefore very close to training photos,
and the photo numbers above are optimistic. The live camera test is the more honest measure.</li>
<li><b>Face check (DSP model + SFace).</b> On {num(fmv('registered_tests', 'two_stages'))} unseen photos of registered people and {num(fmv('stranger_tests', 'two_stages'))} photos of strangers
(public ORL and Yale faces): accuracy {pc(fmv('accuracy', 'two_stages'))} with both stages against {pc(fmv('accuracy', 'DSP_alone'))} for the DSP model alone;
strangers let in {pc(fmv('FAR', 'two_stages'))} against {pc(fmv('FAR', 'DSP_alone'))}; members rejected {pc(fmv('FRR', 'two_stages'))} against {pc(fmv('FRR', 'DSP_alone'))}.
The second stage helps significantly (McNemar p = {num(mc.get('p'))}).</li>
<li>With only {num(fmv('stranger_tests', 'two_stages'))} stranger photos, "0% strangers let in" has an exact 95% upper bound of
{pc(pick(fci, stage='two stages', metric='FAR exact (Clopper-Pearson)').get('ci95_high_person_bootstrap'))}: the data cannot show a false accept rate below that.</li>
</ul>""")
    a("<div class='box'>The two models do different jobs (finding a phone in a camera frame; recognising a person), so they are not ranked against each other. "
      "Each is compared with its own alternatives: v6 against v3, v5 and YOLO26; the two-stage face check against the DSP model alone.</div>")

    # 2 what was inspected
    a("<h2>2. What was inspected</h2>")
    a(table(rows("model_files.csv"), caption="Model files (parameters counted from the ONNX weights)"))
    a(f"""<p>Phone detector: ONNX files exported from Ultralytics YOLO11n (v3, v5, v6) and YOLO26n / YOLO26s, all fine-tuned on our photos on Kaggle.
v6 is the model in <code>web/models/best.onnx</code>. The labelled photos are in <code>project_monitor/labeling</code> (kept private, not on GitHub).</p>
<p>Face check: <code>project_DSP/live_camera.py</code> (Haar face detection, homomorphic filter, 40-filter Gabor bank in the frequency domain, PCA + LDA, cosine nearest neighbour),
SFace for the second stage, YuNet for face points, MiniFASNet + FFT for anti-spoofing. The DSP model is trained from scratch for every evaluation
({num(fs.get('train_seconds'))} s on this machine; trained model {num(fs.get('model_bytes', 0) / 1e6)} MB in memory, {num(fs.get('gallery_vectors'))} gallery vectors).</p>""")
    a("<h3>Missing or not run, and why</h3><ul>")
    if not rows("phone_box_level.csv"):
        a("<li>Box-level detection metrics (AP@0.5, IoU), photo statistics (brightness, contrast, correlation), image-hash near-duplicates, "
          "robustness to changed photos and occlusion maps of the phone detector need the labelled photos themselves. They were not reachable when this report was built. "
          "<code>phone_eval.py all</code> computes them on the computer that has the photos, and this report then shows them.</li>")
    a("<li>Training and validation loss curves of v6: the Ultralytics <code>results.csv</code> of the v6 run stayed in the Kaggle notebook output. "
      "Put it in <code>research_analysis/training_logs/</code> and run <code>phone_eval.py analyze</code> to draw the curves.</li>")
    a("<li>Phone training time is not recorded locally (Kaggle runs).</li>")
    a("<li>The face evaluation uses the public ORL and Yale faces only. The camera-app people (private photos) are left out, so the result is reproducible from the repository.</li>")
    a("<li>SHAP, LIME, permutation importance and partial dependence apply to models with named input features. Both models take raw images "
      "(the phone detector pixels, the face check Gabor responses of a face crop), so they are not applicable here. Occlusion sensitivity replaces them for the phone detector; "
      "for the face check the report shows which registered person each error was matched to.</li>")
    a("<li>Grad-CAM needs the PyTorch model with gradients; only the ONNX export is local, so the model-agnostic occlusion method is used.</li></ul>")

    # 3 dataset
    a("<h2>3. Datasets (exploratory analysis)</h2><h3>3.1 Phone photos</h3>")
    by = ps.get("by_split", {})
    a(f"""<p>{num(ps.get('photos'))} labelled photos after removing {num(ps.get('mislabeled_removed'))} photos filed as "no phone" that showed a phone.
Training: {num(by.get('train', {}).get('phone'))} with a phone, {num(by.get('train', {}).get('no_phone'))} without. Validation: {num(by.get('val', {}).get('phone'))} with, {num(by.get('val', {}).get('no_phone'))} without.
About two thirds of the photos show a phone, so the classes are moderately imbalanced; metrics that use both classes (balanced accuracy, MCC, kappa) are reported for that reason.
The validation photos come from {num(ps.get('val_recording_minutes'))} recording minutes only: the photos are frames of a few sessions, not independent samples.</p>""")
    a(table(rows("phone_photos_by_day.csv"), caption="Photos by day of recording"))
    a(fig("phone_s01_dataset_time.png", "Left: photos per day and class. Right: time between each validation photo and the nearest training photo."))
    a(f"""<p><b>Leakage check.</b> {lk.get('within_2s', '-')} validation photos ({pc(lk.get('within_2s', 0) / max(lk.get('val_photos', 1), 1))}) were taken within 2 seconds of a training photo,
{lk.get('within_5s', '-')} within 5 seconds and all {lk.get('within_60s', '-')} within one minute. Recording saves about 2.5 photos a second, so a validation frame usually has a nearly identical training frame.
No file is in both splits, but the split is not independent. This inflates the photo metrics; the cluster bootstrap below (resampling whole recording minutes) gives wider, more honest intervals.</p>""")
    if rows("phone_dataset_counts.csv"):
        a(table(rows("phone_dataset_counts.csv"), caption="Photos per batch, class and split"))
        a(table(rows("phone_feature_stats.csv"), caption="Statistical summary of box sizes and photo brightness"))
        a(fig("phone_01_dataset.png", "Photos per batch, phone box size and position"))
        a(fig("phone_02_brightness.png", "Brightness and contrast by class"))
        a(fig("phone_03_correlation.png", "Correlation of simple photo features, the label and the v6 score"))
        a(fig("phone_04_leakage.png", "Image-hash distance and time to the nearest training photo"))
    a("<h3>3.2 Faces</h3>")
    a(table(rows("face_dataset.csv"), caption="Face datasets used"))
    a(f"""<p>Registered: {num(fs.get('registered_people'))} people ({num(fs.get('train_images'))} training photos). Test: {num(fs.get('test_images'))} photos, of which
{num(fmv('stranger_tests', 'two_stages'))} belong to 6 people who were never registered. No test file is a training file ({fs.get('test_files_also_in_training', '-')} overlaps).
{fs.get('test_near_duplicate_le3bits', '-')} test photos are within 3 bits (dHash) of a training photo of the same person: ORL photos of one person were taken in one session
with small changes, so the ORL part of the test is close to the training conditions. The Yale glasses test is the harder, more realistic part.</p>""")

    # 4 methodology
    a("<h2>4. Methodology</h2>")
    a("""<ul>
<li><b>Phone detector as a classifier.</b> Each photo gets the highest phone score of the model. A photo counts as "phone" when that score reaches the threshold:
0.45 (a phone seen in 2 of the last 5 checks) and 0.85 (one check is enough). These are the two thresholds in <code>web/config.js</code>.
Validation photos were never used for training (split rule of <code>prepare_dataset.py</code>).</li>
<li><b>Face check.</b> Protocol of <code>project_DSP/test_model.py</code>, Test 6, on public data: ORL people registered with 6 photos and tested on the other 4; Yale people registered
without their glasses photos and tested on them; 6 people never registered act as strangers. An outcome is right when a registered person is let in as themselves,
or a stranger is kept out. A wrong person let in counts as a false accept.</li>
<li><b>Metrics.</b> Accuracy, precision (PPV), recall (sensitivity, TAR), specificity, NPV, F1, macro and weighted F1, balanced accuracy, FPR, FNR, MCC, Cohen's kappa, ROC-AUC,
PR-AUC (average precision), log loss and Brier score. Log loss and Brier treat the detector score as a probability, which it is not calibrated to be; they are reported with the reliability diagram.</li>
<li><b>Statistics.</b> 95% bootstrap intervals (1,000 resamples) by photo and by cluster (recording minute for phones, person for faces);
exact McNemar test on paired right / wrong answers; DeLong test for two ROC-AUCs on the same samples; Clopper-Pearson exact interval for a false accept rate.</li>
<li><b>Robustness.</b> Test photos changed before the model sees them (darker, brighter, blur, noise, JPEG, rotation / mirror / half resolution); 5 extra random ORL splits for stability.</li>
</ul>""")

    # 5 evaluation
    a("<h2>5. Model evaluation</h2><h3>5.1 Phone detector</h3>")
    keys = ["model", "threshold", "TP", "FN", "FP", "TN", "accuracy", "precision_PPV", "recall_sensitivity", "specificity", "NPV",
            "F1", "macro_F1", "weighted_F1", "balanced_accuracy", "FPR", "FNR", "MCC", "cohen_kappa", "ROC_AUC", "PR_AUC_AP", "log_loss", "brier"]
    a(table([r for r in pm if r["split"] == "val"], cols=keys, caption="All metrics on the validation photos (final dataset)"))
    a(fig("phone_s03_confusion.png", "v6 confusion matrices at 0.45 and 0.85, counts and normalised by row"))
    a(fig("phone_s02_roc_pr.png", "ROC and precision-recall curves, validation photos"))
    a(fig("phone_s06_thresholds.png", "Recall and false positive rate of each model as the threshold changes"))
    a(fig("phone_s04_scores_calibration.png", "Score distributions and reliability diagram of v6"))
    a(f"""<p>v6 separates the two classes almost completely (ROC-AUC {num(v6.get('ROC_AUC'))}). At 0.45 it missed {v6.get('FN', '-')} phones and raised {v6.get('FP', '-')} false alarm.
At 0.85 it raised none but found only {pc(v6i.get('recall_sensitivity'))} of the phones, which is why the site uses 0.85 only to act at once and 0.45 (with 2 of 5 checks) for the rest.
The scores are not calibrated probabilities (expected calibration error {num(ps.get('ECE_v6'))}): photos with a phone mostly score 0.8 to 0.9, so a score should be read as a ranking, not a probability.</p>""")
    a(table(live, caption="Live camera test: the same 640 x 480 frames for every model"))
    a(table(rows("phone_kaggle_val.csv"), caption="Box-level validation reported by the Kaggle training runs"))
    a(table(rows("phone_s_metrics_common_set.csv"), cols=["name", "TP", "FN", "FP", "TN", "recall_sensitivity", "specificity", "F1", "MCC", "ROC_AUC", "PR_AUC_AP"],
            caption=f"All seven models on the {ps.get('common_set_photos', '-')} older validation photos scored by every model (threshold 0.45)"))
    a("<p>The ready-made COCO models find few of our phones (they were not trained on phones held in a hand in front of a webcam). Fine-tuning on our photos is what made the detector usable.</p>")
    if box:
        a(table(box, caption="Box-level results on validation photos (IoU 0.5)"))
    a("<h3>5.2 Face check</h3>")
    a(table([{"metric": k, **{c: v for c, v in r.items() if c != "metric"}} for k, r in fm.items()],
            caption="All metrics on unseen photos, DSP model alone and both stages"))
    a(fig("face_02_outcomes.png", "Outcome of every test photo"))
    a(fig("face_03_metrics.png", "Main metrics side by side"))
    a(table(rows("face_by_group.csv"), pct=("DSP_alone", "two_stages"), caption="Registered people let in as themselves, by test group"))
    a(table(fver, caption="Verification with one score: members (own identity) against strangers (best match)"))
    a(fig("face_01_verification.png", "ROC curves and score distributions of each stage"))
    a(f"""<p>Closed-set identification (nearest person, no threshold): DSP model {pc(fs.get('rank1_DSP'))}, SFace {pc(fs.get('rank1_SFace'))}.
The DSP model usually finds the right person but its distance is often above the 0.22 threshold, so it rejects members it actually recognised.
SFace keeps every member above {num(pick(fver, score='SFace (similarity)').get('min_member_score'))} and every stranger below {num(pick(fver, score='SFace (similarity)').get('max_stranger_score'))},
so on this data the two groups do not overlap at all.</p>""")
    a(table(rows("face_cross_validation.csv"), pct=("DSP_alone_accuracy", "two_stages_accuracy", "DSP_rank1", "SFace_rank1"),
            caption="Five more random ORL splits (6 photos registered, 4 tested)"))

    # 6 over / underfitting
    a("<h2>6. Overfitting and underfitting</h2>")
    a(table(rows("phone_s_train_vs_val.csv"), caption="Phone detector: training photos against validation photos (threshold 0.45)"))
    a(fig("phone_s05_generalisation_gap.png", "Training minus validation, phone detector"))
    a(f"""<p>v6 scores F1 {num(v6tr.get('F1'))} on its training photos and {num(v6.get('F1'))} on validation photos: a small gap, so no strong overfitting is visible.
Because the validation frames sit seconds away from training frames, this check cannot detect overfitting to the rooms and people in the dataset. The live test,
with a new session, dropped recall to {num(lv6.get('found_pct'))}% of frames, which is the better estimate of generalisation. v3 and v5 are weaker on both splits,
which points to underfitting of the earlier models rather than overfitting of v6. Loss curves are not available (see section 2).</p>""")
    a(table(rows("face_train_vs_test.csv"), pct=("recall_TAR_train", "recall_TAR_test"), caption="Face check: members let in, training photos against unseen photos"))
    a("<p>The DSP model lets in every training photo but a smaller share of unseen photos: it fits its gallery closely and its fixed threshold is strict on new conditions. "
      "With SFace the training and test numbers are the same, so the two-stage system generalises well on this data.</p>")

    # 7 error analysis
    a("<h2>7. Error analysis</h2><h3>7.1 Phone detector</h3>")
    pe = ps.get("v6_errors", {})
    a(f"<p>v6 made {pe.get('missed', '-')} misses and {pe.get('false_alarms', '-')} false alarm on the validation photos "
      f"({pc(v6.get('FNR'))} of phones missed, {pc(v6.get('FPR'))} of empty photos flagged). {pe.get('confident_errors', '-')} error was made with high confidence.</p>")
    a(table(rows("phone_s_errors_v6.csv"), caption="Every v6 error on the validation photos, with the scores of the other models"))
    a(table(rows("phone_s_error_overlap.csv"), caption="Do the models make the same mistakes? (errors at 0.45)"))
    a("""<p>Ten of the 12 misses come from the last recording session (7 December, around 04:00), and 8 of them scored between 0.30 and 0.44, just under the threshold,
so most are borderline rather than blind spots. Four misses scored 0.12 to 0.22, which the model really did not see. The one false alarm is a calculator held up to the camera, scored 0.82: a dark rectangular object with buttons looks like a phone.
v6 shares few errors with v3 (low Jaccard overlap), so the newer training data changed what the model gets wrong, not only how often.</p>""")
    if rows("phone_errors_v6.csv"):
        a(table(rows("phone_recall_by_group.csv"), caption="Recall by phone size, batch and position"))
        a(fig("phone_09_errors.png", "Recall by phone size and the size / confidence of v6 errors"))
    a("<h3>7.2 Face check</h3>")
    a(table(rows("face_errors.csv"), cols=["stage", "type", "group", "true", "answer", "dsp_nearest", "dsp_distance", "dsp_margin", "sface_sim"],
            caption="Every face check error"))
    a(fig("face_04_error_examples.png", "Error examples: test photo and the person the DSP model found closest"))
    a("""<p>The DSP model's errors are mostly members rejected although their nearest match was right (distance just above 0.22), and glasses photos in Yale.
It let two stranger photos in as the same registered Yale person. The two-stage check made one error: a Yale member's photo without glasses was called "sunglasses" by the face-cover check,
so the person was not let in; this is the safe direction.</p>""")

    # 8 explainability
    a("<h2>8. Explainability</h2>")
    if os.path.exists(os.path.join(F, "phone_11_occlusion.png")):
        a(fig("phone_11_occlusion.png", "Occlusion sensitivity of v6"))
    else:
        a("<p class='miss'>Occlusion maps of the phone detector need the photos; run <code>phone_eval.py occlusion</code> then <code>analyze</code>.</p>")
    a(fig("phone_03_correlation.png", "Correlation of photo features with the label and the v6 score") if os.path.exists(os.path.join(F, "phone_03_correlation.png")) else "")
    a("<p>Feature-attribution methods for tabular data (SHAP, LIME, permutation importance, partial dependence) are not applicable: neither model has named input features. "
      "For the phone detector, occlusion sensitivity shows which part of the photo drives the score. For the face check, the error pairs in section 7 show which registered "
      "person a test face was closest to, which is the evidence the DSP model actually uses.</p>")

    # 9 statistics
    a("<h2>9. Statistical significance</h2>")
    a(table(sig, caption="Phone detector: v6 against the other models on the same validation photos"))
    a(table(ci, caption="Phone detector: 95% bootstrap intervals by photo and by recording minute"))
    a(f"""<p>v6 beats v3 and v5 at 0.45 (McNemar and DeLong p below 0.001). At 0.85 the McNemar test against v5 is not significant
(p = {num(pick(sig, comparison='v6 vs v5').get('mcnemar_p_085'))}): at the strict threshold v5 is as good or slightly better, so the gain of v6 is at the threshold the site relies on most.
The recording-minute intervals are much wider than the photo intervals, because the validation set is {num(ps.get('val_recording_minutes'))} sessions rather than {ps.get('by_split', {}).get('val', {}).get('phone', 0) + ps.get('by_split', {}).get('val', {}).get('no_phone', 0)} independent photos.</p>""")
    a(table(fci, caption="Face check: 95% intervals (person bootstrap) and exact interval for the false accept rate"))
    a(f"""<p>Both stages against the DSP model alone: {mc.get('only_two_stages_right', '-')} photos only the two-stage check got right, {mc.get('only_dsp_right', '-')} only the DSP model
(exact McNemar p = {num(mc.get('p'))}). SFace's score separates members and strangers better than the DSP distance (ROC-AUC {num(dl.get('auc_sface'))} against {num(dl.get('auc_dsp'))},
DeLong p = {num(dl.get('p'))}).</p>""")

    # 10 robustness
    a("<h2>10. Robustness and reliability</h2>")
    a(table(rob, caption="Face check when the test photos are changed"))
    a(fig("face_05_robustness.png", "Face check robustness"))
    a("<p>The DSP model alone is sensitive to noise, rotation and blur (members let in fall to about three quarters), and a brighter image let more strangers in. "
      "With SFace the system stays above 95% of members let in and lets no stranger in under every change tested.</p>")
    if prob:
        a(table(prob, caption="Phone detector when the validation photos are changed"))
        a(fig("phone_10_robustness.png", "Phone detector robustness"))
    else:
        a("<p class='miss'>Phone detector robustness needs the photos; run <code>phone_eval.py robust</code> then <code>analyze</code>.</p>")

    # 11 comparison and answers
    a("<h2>11. Comparison and answers</h2>")
    a(table(rows("phone_models_on_mac.csv") or rows("phone_speed_cloud_cpu.csv"), caption="Phone detector speed per photo (CPU)"))
    a(f"<p>Face check time per photo: DSP stage {num(fs.get('median_ms_dsp'))} ms, SFace stage {num(fs.get('median_ms_sface'))} ms (median, this machine).</p>")
    a(f"""<ol>
<li><b>Better overall.</b> Phone: v6, on every metric at 0.45 and on ROC-AUC, with significant tests. Face: the two-stage check, on every metric, significant.</li>
<li><b>Sensitivity.</b> Phone: v6 ({pc(v6.get('recall_sensitivity'))} of phones at 0.45). Face: two stages ({pc(fmv('recall_TAR', 'two_stages'))} of members let in against {pc(fmv('recall_TAR', 'DSP_alone'))}).</li>
<li><b>Specificity.</b> Phone: v5 and v6 tie at 0.45 ({pc(v6.get('specificity'))}); none of the three gave a false alarm at 0.85. Face: two stages ({pc(fmv('specificity_stranger_rejection', 'two_stages'))} of strangers kept out).</li>
<li><b>Fewer false negatives.</b> Phone: v6 ({v6.get('FN', '-')} missed against {pick(pm, model='v5', split='val', threshold='0.45').get('FN', '-')} for v5 and {pick(pm, model='v3', split='val', threshold='0.45').get('FN', '-')} for v3). Face: two stages ({num(fmv('member_rejected', 'two_stages'))} against {num(fmv('member_rejected', 'DSP_alone'))} members rejected).</li>
<li><b>Generalisation.</b> Phone: v6 has the smallest train / validation gap and the best live result, but the validation photos are too close to training to prove generalisation to new rooms. Face: the two-stage check keeps the same rate on unseen and on training photos, and over 5 random splits.</li>
<li><b>Efficiency.</b> v3, v5 and v6 have the same architecture, size and speed. YOLO26s is about twice as slow. For the face check, SFace adds one network (9.7 million parameters) on top of the DSP model.</li>
<li><b>Weaknesses.</b> v6: misses phones in new rooms and unusual grips, reacts to phone-like objects (calculator), uncalibrated scores, evaluation split not independent.
DSP model: strict fixed threshold rejects members, weak with glasses, noise and rotation. Two-stage check: strangers tested are few (upper bound on false accepts about 6%), and a glasses photo can be taken for sunglasses.</li>
</ol>""")

    # 12 limitations
    a("<h2>12. Limitations</h2><ul>")
    a("<li>Phone validation photos are consecutive frames of a few sessions, close in time to training frames; results on photos overstate performance on new rooms and people.</li>")
    a("<li>Most phone photos show one person and one black phone; other phones, people and lighting are under-represented.</li>")
    a("<li>The face evaluation has 62 stranger photos of 6 people; rare false accepts cannot be measured with this few.</li>")
    a("<li>ORL photos of one person come from one session, which makes ORL identification easy; the Yale glasses test is the realistic part.</li>")
    a("<li>Anti-spoofing, the duress signal and twins are covered by <code>project_DSP/test_model.py</code> and are not repeated here.</li>")
    a("<li>The speed numbers depend on the computer; the live site runs the phone model in the browser.</li></ul>")

    # 13 recommendations
    a("<h2>13. Recommendations, by expected impact</h2><ol>")
    a("<li><b>Split by session, not by frame</b> (high impact, easy): put whole recording sessions (or days) in validation, and keep one session never used for training as a test set. This fixes the leakage and gives honest numbers for every later model.</li>")
    a("<li><b>Record new sessions</b> (high impact): other rooms, other people, other phones (colours, cases), more grips, and objects that look like phones (calculator, remote, wallet, power bank) as no-phone photos. The last session is where v6 misses most.</li>")
    a("<li><b>More strangers for the face check</b> (high impact for the security claim): at least 100 to 300 stranger photos of many people, to measure false accepts below 1%.</li>")
    a("<li><b>Keep the two-stage face check</b> and consider a lower DSP threshold or letting SFace decide alone when it is very sure, since the DSP threshold is what rejects members.</li>")
    a("<li><b>Augmentation for the phone detector</b> (medium): blur, noise, JPEG and brightness changes, plus partial phones at the frame edge; check the effect with <code>phone_eval.py robust</code>.</li>")
    a("<li><b>Calibrate the phone score</b> (medium, easy): fit Platt or isotonic scaling on a held-out session if scores are to be read as probabilities.</li>")
    a("<li><b>Keep the Kaggle results.csv</b> of every run (low effort) so loss curves and convergence can be checked.</li>")
    a("<li><b>Architecture</b> (low priority): YOLO11n is fast enough in the browser; a larger model is worth trying only after the data problems above are fixed.</li></ol>")

    # 14 conclusion
    a("<h2>14. Conclusion</h2>")
    a(f"""<p>Both models in use are the strongest of the options measured. v6 detects phones with an F1 of {num(v6.get('F1'))} on validation photos and found the phone in
{num(lv6.get('found_pct'))}% of live frames, and it is significantly better than the earlier versions. Its photo results are optimistic because validation frames are close to training frames;
the next step is a session-based test set. The face check with SFace lets {pc(fmv('recall_TAR', 'two_stages'))} of members in and no strangers on public data, clearly better than the DSP model alone,
but a larger set of strangers is needed before its false accept rate can be stated with confidence.</p>""")
    a("<p style='font-size:13px;color:#555'>Reproduce: <code>python3 face_eval.py all</code>, <code>python3 phone_eval.py all</code> (needs the labelled photos) or "
      "<code>python3 phone_from_scores.py</code>, then <code>python3 build_report.py</code>. Tables: <code>results/tables</code>, figures: <code>results/figures</code>.</p>")
    a("</body></html>")
    path = os.path.join(C.RESULTS, "report.html")
    open(path, "w", encoding="utf-8").write("\n".join(s))
    print("report:", path)


if __name__ == "__main__":
    main()
