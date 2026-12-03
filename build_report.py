"""Build the standalone research report from completed model outputs."""
from pathlib import Path
import json
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
M=pd.read_csv(OUT/'tables/holdout_metrics.csv').set_index('cohort')
P=pd.read_csv(OUT/'tables/referral_curves.csv')
C=pd.read_csv(OUT/'tables/model_selection.csv')
META=json.loads((OUT/'run_metadata.json').read_text())
assert META.get('status')=='complete', 'Run must finish before report generation'
RUN_DATE=datetime.fromisoformat(META['completed_utc']).astimezone(ZoneInfo('Asia/Kolkata')).strftime('%d %B %Y')
NAMES=['BrEaST','BUS-BRA','UCI Mass']
# Stop before writing if a new machine/run changes findings used by the prose.
assert (M.selected_model=='LogReg').all(), 'Model selection changed; review narrative before rebuilding the report.'
for name in NAMES:
    rr=P[(P.cohort==name)&(P.capacity==.2)].set_index('policy')
    aa=rr.loc['Asymmetric priority'];gg=rr.loc['Learned gate']
    if name=='BrEaST':
        assert aa.FN==0 and gg.FN==1 and all(w*aa.FN+aa.FP<w*gg.FN+gg.FP for w in [5,10,20]), 'BrEaST referral findings changed; update prose.'
    elif name=='BUS-BRA':
        assert gg.FN==aa.FN-1 and gg.FP==aa.FP+1, 'BUS-BRA referral tradeoff changed; update prose.'
    else:
        assert (aa.FN,aa.FP)==(gg.FN,gg.FP), 'UCI referral findings changed; update prose.'
ip=pd.read_csv(OUT/'tables/permutation_importance.csv')
for name,feature in [('BrEaST','margin_binary'),('BUS-BRA','rad_aspect_ratio'),('UCI Mass','Age')]:
    assert ip[ip.cohort==name].sort_values('AP_decrease_mean',ascending=False).iloc[0].feature==feature, 'Leading feature changed; update interpretation.'
DOC=Document()
s=DOC.sections[0];s.page_width=Inches(8.27);s.page_height=Inches(11.69)
s.top_margin=Inches(.55);s.bottom_margin=Inches(.55);s.left_margin=Inches(.6);s.right_margin=Inches(.6)
W=7.07
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
    st=DOC.styles[name];st.font.name='Calibri';st.font.color.rgb=RGBColor(0,0,0)
    st.font.underline=False
    for border in st.element.xpath('./w:pPr/w:pBdr'):
        border.getparent().remove(border)
DOC.styles['Normal'].font.size=Pt(10.5)
DOC.styles['Normal'].paragraph_format.space_after=Pt(6)
DOC.styles['Normal'].paragraph_format.line_spacing=1.06
DOC.styles['Title'].font.size=Pt(22)
DOC.styles['Title'].paragraph_format.space_after=Pt(6)
DOC.styles['Heading 1'].font.size=Pt(13)
DOC.styles['Heading 1'].paragraph_format.space_before=Pt(9)
DOC.styles['Heading 1'].paragraph_format.space_after=Pt(6)
DOC.styles['Caption'].font.size=Pt(9)
DOC.styles['Caption'].font.italic=False
DOC.styles['Caption'].font.bold=False
DOC.styles['Caption'].paragraph_format.space_after=Pt(7)
footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=footer.add_run();fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');r._r.addnext(fld)

def para(text,style=None): return DOC.add_paragraph(text,style)
def linked_paragraph(label, url):
    p=DOC.add_paragraph(label)
    h=OxmlElement('w:hyperlink')
    h.set(qn('r:id'), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    r=OxmlElement('w:r'); props=OxmlElement('w:rPr')
    color=OxmlElement('w:color'); color.set(qn('w:val'),'156082'); props.append(color)
    underline=OxmlElement('w:u'); underline.set(qn('w:val'),'single'); props.append(underline)
    r.append(props); t=OxmlElement('w:t'); t.text=url; r.append(t); h.append(r); p._p.append(h)
    return p
PAGE_PENDING=False
def heading(text):
    global PAGE_PENDING
    p=DOC.add_heading(text,level=1)
    if PAGE_PENDING: p.paragraph_format.page_break_before=True
    PAGE_PENDING=False
def page():
    global PAGE_PENDING
    PAGE_PENDING=True
def fig(file,caption,width=W):
    p=DOC.add_paragraph();p.paragraph_format.space_after=Pt(2);p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(OUT/'figures'/file),width=Inches(width))
    para(caption,'Caption')
def table(headers,rows,widths=None):
    t=DOC.add_table(rows=1, cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    if widths is None: widths=[W/len(headers)]*len(headers)
    for cell,text in zip(t.rows[0].cells,headers): cell.text=str(text)
    for row in rows:
        for cell,text in zip(t.add_row().cells,row): cell.text=str(text)
    repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for i,row in enumerate(t.rows):
        for j,cell in enumerate(row.cells):
            cell.width=Inches(widths[j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr=cell._tc.get_or_add_tcPr()
            b=OxmlElement('w:tcBorders')
            for edge in ['top','left','bottom','right']:
                e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');b.append(e)
            tcpr.append(b)
            sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'DDEAF2' if i==0 else ('F5F7F9' if i%2==0 else 'FFFFFF'));tcpr.append(sh)
            marg=OxmlElement('w:tcMar')
            for edge in ['top','left','bottom','right']:
                e=OxmlElement('w:'+edge);e.set(qn('w:w'),'70');e.set(qn('w:type'),'dxa');marg.append(e)
            tcpr.append(marg)
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.0
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs: r.font.size=Pt(9);r.bold=i==0
    DOC.add_paragraph().paragraph_format.space_after=Pt(0)
    return t

para('Breast Cancer Detection Model','Title')
p=para('Prioritising Lesions for Specialist Review','Subtitle');p.paragraph_format.space_after=Pt(5)
para('AMLBT Project Report | Team 04, Section A | '+RUN_DATE)
p=para('Kavneer Singh Mann (B2026020), Divyank Singh (B2026014), Shreya Singhal (B2026044)\nGoa Institute of Management | PGDM Big Data Analytics 2026–28')
for r in p.runs:r.font.size=Pt(9)
heading('Abstract')
auc=', '.join(f'{M.loc[n,"AUC"]:.3f}' for n in NAMES)
para(f'This study evaluates breast lesion classification and referral to specialist review under limited capacity. Five model families were trained separately on BrEaST, BUS-BRA and UCI Mammographic Mass feature tables and evaluated on fixed historical holdouts. Logistic regression had the highest development cross-validation average precision in every cohort. Holdout ROC AUCs were {auc}, respectively. At approximately 20% referral, asymmetric priority had lower retained weighted error on BrEaST, the learned gate had lower error on BUS-BRA, and the two rules tied on UCI Mass. Preprocessing and patient grouping were contained within calibration folds. The findings quantify classifier errors before specialist review; no clinician outcomes were measured.')
heading('I Introduction and data')
para('A breast lesion classifier can miss malignant cases or falsely flag benign cases. When specialist review capacity is limited, referral policies must choose which predictions to defer. This study asks whether a learned referral gate reduces retained weighted error more than simpler rules at the same referral budget. BrEaST and BUS-BRA ultrasound features [1, 2] and UCI Mammographic Mass records [3] are analysed separately. Selective classification [4, 5] provides the framework for jointly examining prediction error and the fraction of cases retained without referral.')
table(['Cohort','Unit','Development','Holdout','Holdout malignant'],[[n,'Case' if n=='BrEaST' else 'Image' if n=='BUS-BRA' else 'Record',META['cohorts'][n]['dev_n'],int(M.loc[n,'n']),int(M.loc[n,'malignant'])] for n in NAMES],[1.5,1.1,1.4,1.3,1.77])
para('BUS-BRA development and holdout sets contain 851 and 213 disjoint patients. The BrEaST analytic cohort contains 240 cases after excluding four normal cases and 12 additional cases in the source cohort. Some exclusions were informed by outcomes, creating possible selection bias. The analysis uses pre-extracted feature tables; raw ultrasound images and masks were not reprocessed.')
fig('08_model_workflow.png','Figure 1. Executed model and referral workflow. OOF means out-of-fold predictions; AP means average precision. The historical holdout contributes neither fitting data nor threshold tuning.')

page();heading('II Training and model selection')
para('Five-fold stratified development cross-validation compared logistic regression, RBF SVM, random forest, histogram gradient boosting and XGBoost. Each training fold used three inner folds for sigmoid calibration. Median imputation and standardisation were fitted within those inner folds. BUS-BRA used patient-disjoint folds at both levels. Default classification used probability 0.5; model selection used development OOF average precision, with no holdout-based selection.')
para('The BrEaST margin indicator uses exact matching: only “circumscribed” maps to 0; non-circumscribed descriptions map to 1. Ultrasound classifiers use 16 radiomic features describing lesion geometry and intensity within the lesion and a surrounding 10-pixel ring. BrEaST additionally includes age and binary shape and margin indicators. UCI uses age, shape, margin, density and two binary indicators, with coded categories represented numerically. Outcome labels, pathology and BI-RADS are excluded from classifier inputs.')
fig('07_model_selection.png','Figure 2. Actual five-fold development selection scores. Logistic regression was selected in all cohorts. These scores guided family selection and are not unbiased nested estimates of the final selected procedure.')
heading('III Discrimination on the historical holdouts')
table(['Cohort','ROC AUC','95% interval','AP','Sensitivity','FN / FP'],[[n,f'{M.loc[n,"AUC"]:.3f}',f'{M.loc[n,"AUC_CI_low"]:.3f}–{M.loc[n,"AUC_CI_high"]:.3f}',f'{M.loc[n,"AP"]:.3f}',f'{int(M.loc[n,"TP"])}/{int(M.loc[n,"malignant"])}',f'{int(M.loc[n,"FN"])} / {int(M.loc[n,"FP"])}'] for n in NAMES],[1.3,.9,1.5,.8,1.35,1.22])
fig('01_discrimination.png','Figure 3. Curves calculated from holdout probabilities. Dotted precision baselines show each cohort’s malignant prevalence. AUC intervals use 1,000 bootstrap samples; BUS-BRA resamples whole patients, retaining all their images.',width=6.85)
para('These historical holdouts had been examined previously and are not untouched external validation sets. Their records were excluded from fitting, calibration and threshold tuning in this experiment.')

page();heading('IV Errors and referral capacity')
fig('02_confusion_matrices.png','Figure 4. Confusion matrices at probability 0.5 before referral. TN and TP are correct classifications; FN and FP are missed malignant cases and falsely flagged benign cases.')
para('Symmetric uncertainty prioritises probabilities near 0.5. Asymmetric priority ranks a development-tuned grey zone first: the lower boundary is the largest grid threshold retaining at least 95% development OOF sensitivity, and the upper boundary is 0.70. The learned logistic gate fits development OOF error labels using classifier inputs, predicted probability and distance from 0.5, with balanced class weights and an additional 5× weight on false negatives. Gate performance is evaluated on the historical holdout only.')
fig('03_referral_tradeoff.png','Figure 5. Retained weighted error, 10 × FN + FP, across requested referral budgets from 0% to 50%. Lower is better within a cohort. Budgets are rounded to whole cases or images. The random line is the exact expected error under uniformly random referral, calculated from this run’s predictions.')
fig('04_referral_errors_20pct.png','Figure 6. Error counts after approximately 20% referral: 10/48 BrEaST cases, 75/375 BUS-BRA images and 39/193 UCI records. Decimal random counts are expectations; all other counts are observed model errors in the retained subset.')

page();heading('V Referral results and model interpretation')
rows=[]
for n in NAMES:
    d=P[(P.cohort==n)&(P.capacity==.2)].set_index('policy')
    a=d.loc['Asymmetric priority'];g=d.loc['Learned gate']
    rows.append([n,f'{int(a.FN)} / {int(a.FP)}',f'{int(g.FN)} / {int(g.FP)}',int(a.weighted_error),int(g.weighted_error)])
table(['Cohort','Asymmetric FN / FP','Learned FN / FP','Asymmetric error','Learned error'],rows,[1.25,1.55,1.5,1.4,1.37])
b=P[(P.cohort=='BUS-BRA')&(P.capacity==.2)].set_index('policy')
reduction=100*(1-b.loc['Learned gate','weighted_error']/b.loc['Random expectation','weighted_error'])
para(f'At 20% referral, the learned gate has {reduction:.1f}% lower BUS-BRA weighted error than random referral in expectation. Its score is {int(b.loc["Learned gate","weighted_error"])} versus {int(b.loc["Asymmetric priority","weighted_error"])} for asymmetric priority: one fewer retained false negative, with one additional false positive. BrEaST favours asymmetric priority, while UCI gives identical FN/FP totals. These comparisons do not establish statistical superiority or clinician benefit.')
fig('05_calibration.png','Figure 7. Holdout reliability plots using five quantile bins. The diagonal denotes perfect calibration; Brier score is the mean squared probability error. Small cohorts make the empirical bin estimates unstable.')
fig('06_feature_importance.png','Figure 8. Top six features by decrease in holdout AP after permutation, with 20 repeats. Error bars are permutation standard deviations, not confidence intervals. Correlated or redundant features can share importance; these are model associations, not causal effects. BUS-BRA permutations act on image rows, so these descriptive bars do not provide patient-level inference.')
para('The largest permutation effects occur for BrEaST’s binary margin, BUS-BRA’s aspect ratio and UCI age. No features were removed or models retuned after inspecting these holdout plots.')

page();heading('VI Discussion and limitations')
para('Referral rules do not show a universal winner. At approximately 20% capacity, asymmetric priority avoids the BrEaST false negative that the learned gate retains. On BUS-BRA the learned gate retains one fewer false negative, and on UCI the two policies tie. This ordering is unchanged when the evaluation penalty for a false negative is 5, 10 or 20 false positives, with rankings and referrals held fixed.')
rows=[]
for n in NAMES:
    d=P[(P.cohort==n)&(P.capacity==.2)].set_index('policy');a=d.loc['Asymmetric priority'];g=d.loc['Learned gate']
    rows.append([n]+[f'{int(w*(g.FN-a.FN)+g.FP-a.FP):+d}' for w in [5,10,20]])
table(['Cohort','Difference at 5 to 1','Difference at 10 to 1','Difference at 20 to 1'],rows,[1.6,1.82,1.82,1.83])
para('Differences are learned minus asymmetric weighted error; negative values favour the learned gate. This is sensitivity analysis of the evaluation weight, not a rerun with different gate training weights.')
para('The holdouts contain only 48, 375 and 193 cases, images or records. BUS-BRA has repeated images per patient: an image referral budget is not a patient or appointment budget. No paired bootstrap of policy differences, prospective evaluation, specialist decisions, review times or costs were measured. Referral removes cases from the retained-error calculation; it does not assume a clinician correctly resolves them.')
para('Cohort exclusions, reliance on pre-extracted features, numeric coding of mammographic categories and fixed historical splits limit interpretation. Feature extraction was not independently audited against raw masks. The fixed 10-pixel tissue ring may have different physical widths across scanners. Future validation should predefine inclusion rules, use untouched patient cohorts and evaluate patient-level referral budgets.')
heading('VII Reproducibility and execution')
linked_paragraph('Public project and execution evidence: ', 'https://github.com/KavMann/Breast-Cancer-Diagnostic-Triage')
para('Download all files using Code > Download ZIP on the repository page. The README provides installation, verification and rerun instructions; data/README.md provides dataset attribution and licensing.')
para(f'The complete run took {META["elapsed_seconds"]:.1f} seconds, including fitting, bootstrap AUC intervals, permutation importance and figure export. The recorded platform was {META["hardware"]["os"]}. The exposed CPU was {META["hardware"]["cpu"]}; {META["hardware"]["threads_requested"]} computation threads were requested. XGBoost device: {META["hardware"]["xgboost_device_requested"]}. GPU probe: {META["hardware"]["gpu"]}.')
para('The accompanying package contains the input feature tables, fixed split manifest, executable training script, saved classifiers and gates, development OOF probabilities, row-level holdout predictions, all metric tables, eight PNG/PDF figures and the execution log. SHA-256 input hashes and exact package versions are stored in run_metadata.json. The command is python run_models.py --device cpu --threads 4.')
para('The reproducible evaluation begins with the feature tables and fixed split manifest. The training script produces classifier probabilities, referral rankings and all numerical results. Development cross-validation is used for model selection; a fully nested estimate of the selected procedure is outside the scope of this experiment. Models are trained and evaluated separately by cohort, without a cross-cohort transfer analysis.')
para('AI use declaration. ChatGPT assisted with implementing and checking the pipeline, executing training, calculating metrics and preparing the figures and report. Numerical findings were generated by model execution and checked against saved row-level predictions.')
page();heading('VIII Conclusion')
para('At approximately 20% referral, the preferred policy depends on the cohort. Asymmetric priority yields lower retained weighted error on BrEaST, the learned gate yields lower error on BUS-BRA, and the policies tie on UCI Mammographic Mass. These findings support evaluating referral policies alongside classifier discrimination and calibration. Independent patient-level validation is needed before drawing conclusions about clinical use.')

heading('References')
refs=[
'[1] A. Pawłowska et al., “Curated benchmark dataset for ultrasound based breast lesion analysis,” Scientific Data, vol. 11, art. 148, 2024. doi: 10.1038/s41597-024-02984-z.',
'[2] W. Gómez-Flores et al., “BUS-BRA: A breast ultrasound dataset for assessing computer-aided diagnosis systems,” Medical Physics, vol. 51, pp. 3110–3123, 2024. doi: 10.1002/mp.16812.',
'[3] M. Elter, “Mammographic Mass,” UCI Machine Learning Repository, 2007. doi: 10.24432/C53K6Z.',
'[4] Y. Geifman and R. El-Yaniv, “Selective classification for deep neural networks,” Advances in Neural Information Processing Systems, vol. 30, 2017.',
'[5] Y. Geifman and R. El-Yaniv, “SelectiveNet: A deep neural network with an integrated reject option,” Proceedings of ICML, vol. 97, pp. 2151–2159, 2019.'
]
for r in refs:para(r)
heading('Figure and evidence index')
table(['Figure','Evidence file'],[['1 Model workflow','run_models.py'],['2 Model selection','tables/model_selection.csv'],['3 ROC and precision recall','predictions/*_holdout_predictions.csv'],['4 Confusion matrices','tables/holdout_metrics.csv'],['5 Referral curves','tables/referral_curves.csv'],['6 Errors at 20 percent','predictions/*_holdout_predictions.csv'],['7 Calibration','predictions/*_holdout_predictions.csv'],['8 Feature importance','tables/permutation_importance.csv']],[2.65,4.42])
para('Evidence paths are relative to outputs/ in the accompanying package, except run_models.py at the package root. Figures are also supplied individually in PNG and vector PDF format for insertion into presentations or another report layout.')
DOC.core_properties.title='Breast Cancer Detection Model'
DOC.core_properties.subject='Breast lesion classification and specialist referral under limited capacity'
DOC.core_properties.author='Kavneer Singh Mann; Divyank Singh; Shreya Singhal'
DOC.save(OUT/'Breast_Cancer_Triage_Report.docx')
print(OUT/'Breast_Cancer_Triage_Report.docx')
