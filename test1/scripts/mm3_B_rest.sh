#!/bin/bash
# MiniMax B: finish T12-T14 after the T11 infrastructure halt; infrastructure reruns follow separately.
E=~/pca_agent_eval/pcab10
for t in P10-T12 P10-T13 P10-T14; do $E/resume_ab.sh $E/fin_mm3 MiniMax-M3 B --task $t; mv $E/fin_mm3_B.log $E/fin_mm3_B_$t.log; mv $E/fin_mm3_B.done $E/fin_mm3_B_$t.done; done
