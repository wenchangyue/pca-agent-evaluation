#!/bin/bash
cd ~/pca_agent_eval/pcab10
( ARMSPEC=B DIRSPEC=fin_qwen bash ./score_qwen.sh ) & ( ARMSPEC=C DIRSPEC=finC_qwen bash ./score_qwen.sh ) & wait
