* GNU PSPP 2.1.3 syntax for the paper's Fig. 5: the macro AUROC of Group 1 and Group 2 in each of the 30 test parts.
* Run from this folder:  pspp part_scatter.sps -o out.svg -O paper-size=270x170mm
* then python remove_legend_frame.py out.svg out_clean.svg (removes only the legend border, see that file).
* The point colours are PSPP's fixed palette (yellow for the first group, green for the second).
GET DATA /TYPE=TXT /FILE="ttest_data_30parts_long.csv" /ARRANGEMENT=DELIMITED /DELCASE=LINE /FIRSTCASE=2 /DELIMITERS="," /VARIABLES=Part F3.0 Group F1.0 MacroAUROC F8.6.
FORMATS MacroAUROC (F10.4).
VARIABLE LABELS MacroAUROC "Macro AUROC" Group "Group" Part "Part".
VALUE LABELS Group 1 "Group 1" 2 "Group 2".
GRAPH /SCATTERPLOT(BIVARIATE) = Part WITH MacroAUROC BY Group.
