* GNU PSPP 2.1.3 syntax for the paper's Fig. 4: gain in macro AUROC of each shortcut over the honest model.
* Input: shortcut_gain.csv, written by scripts/make_paper_assets.py from reports/inflation_audit_*.json.
* Run from this folder:  pspp shortcut_chart.sps -o out.svg -O paper-size=270x170mm
* then python remove_legend_frame.py out.svg out_clean.svg (PSPP's Windows build draws the legend box narrower than
* its text; that script removes only the legend border).
GET DATA /TYPE=TXT /FILE="shortcut_gain.csv" /ARRANGEMENT=DELIMITED /DELCASE=LINE /FIRSTCASE=2 /DELIMITERS="," /VARIABLES=Code F1.0 Gain F8.4.
COMPUTE Shortcut = Code.
COMPUTE Audit = 1.
FORMATS Shortcut Audit (F1.0) Gain (F8.4).
VARIABLE LABELS Gain "Gain in macro AUROC over the honest model" Shortcut "Shortcut" Audit "Shortcut".
VALUE LABELS Audit 1 "Each shortcut alone, then all together"
 /Shortcut 1 "S1 Label inputs" 2 "S2 Care inputs" 3 "S3 Random split" 4 "S4 SMOTE first" 5 "S5 Test peeking" 6 "All shortcuts".
GRAPH /BAR=MEAN(Gain) BY Audit BY Shortcut.
