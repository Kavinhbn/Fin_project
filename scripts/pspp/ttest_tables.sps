* GNU PSPP 2.1.3 syntax for the paper's Tables 5-6 and Figs. 2-3 (bar_chart.sps, boxplot_normality.sps).
* Inputs: the 30-part macro AUROC values of reports/fold_ttest_20261224_072948.json, in this folder as CSV.
* Run from this folder:  pspp ttest_tables.sps -o out.csv   (or -o out.svg for the printed tables).
* Paired-samples t-test of the macro AUROC over 30 parts of the 2017-18 test adults.
GET DATA /TYPE=TXT
  /FILE="ttest_data_30parts_wide.csv"
  /ARRANGEMENT=DELIMITED /DELCASE=LINE /FIRSTCASE=2 /DELIMITERS=","
  /VARIABLES=Part F3.0 Adults F4.0 Group1_LogisticRegression F8.6 Group2_Cascade F8.6 Independent_XGBoost F8.6.
FORMATS Group1_LogisticRegression Group2_Cascade Independent_XGBoost (F10.4).
SET FORMAT=F10.4.
VARIABLE LABELS
  Group1_LogisticRegression "Group 1: logistic regression"
  Group2_Cascade "Group 2: proposed cascade"
  Independent_XGBoost "Independent XGBoost".
DESCRIPTIVES /VARIABLES=Group1_LogisticRegression Group2_Cascade Independent_XGBoost
  /STATISTICS=MEAN STDDEV VARIANCE SEMEAN MIN MAX.
T-TEST PAIRS=Group2_Cascade Group2_Cascade WITH Group1_LogisticRegression Independent_XGBoost (PAIRED)
  /CRITERIA=CI(.95).
* Shapiro-Wilk test of normality for each model (added 2026-12-24 so Table 5 has it for independent XGBoost too).
* One EXAMINE per variable: with three variables in one EXAMINE, PSPP 2.1.3 printed only one row, under the wrong
* label (the XGBoost values .9707/.5598 labelled as Group 1; checked against scipy.stats.shapiro).
EXAMINE VARIABLES=Group1_LogisticRegression /PLOT=NPPLOT /STATISTICS=NONE.
EXAMINE VARIABLES=Group2_Cascade /PLOT=NPPLOT /STATISTICS=NONE.
EXAMINE VARIABLES=Independent_XGBoost /PLOT=NPPLOT /STATISTICS=NONE.
* Normality of the 30 paired differences, and the Wilcoxon signed-rank test, which does not assume normality
* (added 2026-12-24 after the outside review).
COMPUTE Diff_Group2_minus_Group1 = Group2_Cascade - Group1_LogisticRegression.
FORMATS Diff_Group2_minus_Group1 (F10.4).
VARIABLE LABELS Diff_Group2_minus_Group1 "Group 2 minus Group 1".
EXAMINE VARIABLES=Diff_Group2_minus_Group1 /PLOT=NPPLOT /STATISTICS=NONE.
NPAR TESTS /WILCOXON=Group2_Cascade WITH Group1_LogisticRegression (PAIRED).

* Long layout for the charts by group.
GET DATA /TYPE=TXT
  /FILE="ttest_data_30parts_long.csv"
  /ARRANGEMENT=DELIMITED /DELCASE=LINE /FIRSTCASE=2 /DELIMITERS=","
  /VARIABLES=Part F3.0 Group F1.0 MacroAUROC F8.6.
FORMATS MacroAUROC (F10.4).
VARIABLE LABELS MacroAUROC "Macro AUROC" Group "Group".
VALUE LABELS Group 1 "Group 1: logistic regression" 2 "Group 2: proposed cascade".
GRAPH /BAR=MEAN(MacroAUROC) BY Group.
EXAMINE VARIABLES=MacroAUROC BY Group /PLOT=BOXPLOT /STATISTICS=NONE.
