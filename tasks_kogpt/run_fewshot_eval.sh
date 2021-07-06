#!/bin/bash
sh tasks_kogpt/scripts_sample/fewshot.sh 8B kobest_nsmc &&
sh tasks_kogpt/scripts_sample/fewshot.sh 8B kobest_copa &&
sh tasks_kogpt/scripts_sample/fewshot.sh 8B kobest_hellaswag &&
sh tasks_kogpt/scripts_sample/fewshot.sh 8B kobest_boolq &&
sh tasks_kogpt/scripts_sample/fewshot.sh 8B korsts &&
sh tasks_kogpt/scripts_sample/fewshot.sh 8B kornli &&
sh tasks_kogpt/scripts_sample/fewshot.sh 8B paws &&
sh tasks_kogpt/scripts_sample/fewshot.sh 8B qpairs
